# ********************************************************************************
# * Copyright (c) 2026 the Qrisp authors
# *
# * This program and the accompanying materials are made available under the
# * terms of the Eclipse Public License 2.0 which is available at
# * http://www.eclipse.org/legal/epl-2.0.
# *
# * This Source Code may also be made available under the following Secondary
# * Licenses when the conditions for such availability set forth in the Eclipse
# * Public License, v. 2.0 are satisfied: GNU General Public License, version 2
# * with the GNU Classpath Exception which is
# * available at https://www.gnu.org/software/classpath/license.html.
# *
# * SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
# ********************************************************************************

"""Time-dependent and time-indexed (HAM-T) block encodings for Hamiltonian simulation.

Provides two layers:
- :class:`TimeDependentBlockEncoding`: grid-free continuous-time operator ``H(t) = sum_k f_k(t) H_k``.
- :class:`TimeIndexedBlockEncoding`: eager HAM-T oracle ``sum_j |j><j|_t (x) O_j`` on fixed ``(T, J)``
  (Chen-Gao-Wang-Zhou, arXiv:2608.06094, Def. 3).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import jax
import numpy as np
from jax.tree_util import register_pytree_node_class

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings._backends._clocks import time_ordered_clock
from qrisp.block_encodings._backends._unitary_transducer import (
    _allocate_error_budget,
    _UnitaryTransducer,
)
from qrisp.block_encodings.ancilla_layout import _AncillaLayout, _maximum_layout_size, _qf_template
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.block_encoding_linear_combination import _make_lcu_branch
from qrisp.block_encodings.predicates import _is_real, _is_static_scalar
from qrisp.core.gate_application_functions import gphase, ry, x, z
from qrisp.environments import conjugate
from qrisp.jasp import q_switch
from qrisp.qtypes import QuantumBool

_MIN_TIME_STEPS = 2
_MAX_AUTO_TIME_STEPS = 1 << 16
_EMPTY_TOL = 1e-12
_PROBE_MIN_POINTS = 128
_PROBE_MAX_POINTS = 2048
_PROBE_REL_TOL = 0.05
_PROBE_BETA_SAFETY = 1.05
_SIM_METHODS = ("transducer",)


def _check_finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, jax.core.Tracer)) or not _is_static_scalar(value):
        raise ValueError(f"{name} must be a static, finite real number, but got {value!r}.")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a static, finite real number, but got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a static, finite real number, but got {value!r}.")
    return val


def _check_positive_time(T: Any, name: str = "T") -> float:
    val = _check_finite_real(T, name)
    if not val > 0:
        raise ValueError(f"{name} must be a static, finite, positive number, but got {T!r}.")
    return val


def _check_non_negative_real(value: Any, name: str) -> float:
    val = _check_finite_real(value, name)
    if val < 0:
        raise ValueError(f"{name} must be a static, finite, non-negative real number, but got {value!r}.")
    return val


def _check_grid(T: float, J: int) -> None:
    """Raise unless ``J`` is a Python int power of two >= 2 and ``T`` is static, finite, and positive."""
    if not (isinstance(J, int) and not isinstance(J, bool) and J >= _MIN_TIME_STEPS and J & (J - 1) == 0):
        raise ValueError(f"J must be a Python int power of two with J >= {_MIN_TIME_STEPS}, but got {J!r}.")
    _check_positive_time(T, "T")


def _static_positive_alpha(be: BlockEncoding, idx: int) -> float:
    if isinstance(be.alpha, jax.core.Tracer) or not _is_real(be.alpha):
        raise NotImplementedError(f"Block {idx}: requires a static, real normalization.")
    value = float(np.real(be.alpha))
    if not value > 0:
        raise ValueError(f"Block {idx}: the normalization must be positive, but got {value}.")
    return value


def _shared_workspace(blocks: Sequence[BlockEncoding]) -> tuple[list[_AncillaLayout], int]:
    layouts = [_AncillaLayout.from_templates(be._anc_templates) for be in blocks]
    if not all(layout.has_static_sizes for layout in layouts):
        raise NotImplementedError("Requires blocks with static ancilla sizes.")
    return layouts, int(_maximum_layout_size(layouts))


def _identity_branch(first, *args) -> None:
    pass


def _sign_branch(first, *args) -> None:
    gphase(np.pi, first[0])


def _prepare_branch(vector: np.ndarray) -> Callable[..., None]:
    def branch(sel):
        prepare(sel, vector)

    return branch


def _encode_time_prep(prep_vectors: Sequence[np.ndarray]) -> Callable[..., None]:
    """Private hook implementing ``PREP(t): |j>_t |0>_sel -> |j>_t |psi_j>_sel``.

    Uses ``q_switch`` (O(J) gates) in v1; decoupled here so QROAM (#1078) can drop in
    without changing :meth:`TimeIndexedBlockEncoding.from_separable`.
    """
    prep_branches = [_prepare_branch(v) for v in prep_vectors]

    def prep(t, sel):
        q_switch(t, prep_branches, sel)

    return prep


def _encode_time_signs(negative_row: np.ndarray) -> Callable[..., None]:
    """Private hook implementing ``|j>_t -> (-1)^{negative_row[j]} |j>_t``.

    Uses ``q_switch`` (O(J) gates) in v1; decoupled here so ``phase_lookup`` (#1078)
    can drop in without changing :meth:`TimeIndexedBlockEncoding.from_separable`.
    """
    signs = [_sign_branch if neg else _identity_branch for neg in negative_row]

    def apply_signs(t, *operands):
        q_switch(t, signs, *operands)

    return apply_signs


def _lift_static_block(be: BlockEncoding, T: float, J: int, t0: float = 0.0) -> TimeIndexedBlockEncoding:
    """Lift a static ``BlockEncoding`` to ``I_t (x) B`` on grid ``(T, J, t0)``.

    Adds zero extra gates when ``be.is_hermitian`` is ``True``; non-Hermitian blocks
    undergo one-flag Hermitian dilation in :class:`TimeIndexedBlockEncoding`.
    """
    n_anc = be.num_ancs
    inner = be.unitary

    def unitary(*args):
        ancs, operands = args[:n_anc], args[n_anc + 1 :]
        inner(*ancs, *operands)

    return TimeIndexedBlockEncoding(
        be.alpha, list(be._anc_templates), unitary, T, J, num_ops=be.num_ops, is_hermitian=be.is_hermitian, t0=t0
    )


def _separable_table(
    terms: Sequence, T: float, J: int, *, t0: float = 0.0
) -> tuple[float, list[np.ndarray], np.ndarray, bool]:
    times = float(t0) + (np.arange(J) + 0.5) * float(T) / J
    F = np.array([[float(fk(t)) for t in times] for fk, _ in terms])
    if not np.all(np.isfinite(F)):
        raise ValueError("The envelopes must be finite on the time grid.")
    lambdas = np.array([_static_positive_alpha(bk, k) for k, (_, bk) in enumerate(terms)])
    weights = np.abs(F) * lambdas[:, None]
    alpha = float(weights.sum(axis=0).max())
    if not alpha > 0:
        raise ValueError("H(t) vanishes on the whole time grid.")
    K = len(terms)
    amps = np.sqrt(weights / alpha)
    empty_weight = np.clip(1 - (amps**2).sum(axis=0), 0, None)
    has_empty = bool(np.any(empty_weight > _EMPTY_TOL))
    empty = np.sqrt(empty_weight)
    n_sel = max(1, math.ceil(math.log2(K + int(has_empty))))
    vectors = []
    for j in range(J):
        vec = np.zeros(1 << n_sel)
        vec[:K] = amps[:, j]
        if has_empty:
            vec[K] = empty[j]
        vectors.append(vec / np.linalg.norm(vec))
    return alpha, vectors, F < 0, has_empty


def _separable_select_branches(  # noqa: PLR0913, PLR0917
    blocks: list, layouts: list, negative: np.ndarray, has_ws: bool, has_empty: bool, size: int
) -> list[Callable[..., None]]:
    """Build SELECT branches with signature ``branch(*[ws], *[flag], t, *operands)``."""

    def select_branch(k):
        core = _make_lcu_branch(blocks[k].unitary, layouts[k], has_ws, 0.0, False)
        mixed = bool(negative[k].any() and not negative[k].all())
        apply_signs = _encode_time_signs(negative[k]) if mixed else None

        def branch(first, *args):
            rest = [first, *args]
            ws = [rest.pop(0)] if has_ws else []
            if has_empty:
                rest.pop(0)
            t, operands = rest[0], rest[1:]
            core(*ws, *operands)
            if apply_signs is not None:
                apply_signs(t, *operands)
            elif negative[k].all():
                gphase(np.pi, operands[0][0])

        return branch

    def empty_branch(first, *args):
        x(args[0] if has_ws else first)

    branches = [select_branch(k) for k in range(len(blocks))]
    if has_empty:
        branches.append(empty_branch)
    return branches + [_identity_branch] * (size - len(branches))


_PAIR_LEN = 2


def _check_separable_terms(terms: Sequence) -> list[tuple[Callable[[float], float], BlockEncoding]]:
    terms = list(terms)
    if not terms:
        raise ValueError("At least one (envelope, block encoding) term is required.")
    valid = all(
        isinstance(item, tuple) and len(item) == _PAIR_LEN and callable(item[0]) and isinstance(item[1], BlockEncoding)
        for item in terms
    )
    if not valid:
        raise TypeError("Expected (callable envelope, BlockEncoding) pairs.")
    if len({bk.num_ops for _, bk in terms}) > 1:
        raise ValueError("All blocks must act on the same number of operands.")
    return terms


def _real_static_scalar(value: Any) -> float | None:
    if isinstance(value, (bool, jax.core.Tracer)) or not _is_static_scalar(value):
        return None
    if isinstance(value, (complex, np.complexfloating)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


@register_pytree_node_class
class TimeIndexedBlockEncoding(BlockEncoding):
    r"""Eager time-indexed block encoding :math:`\sum_j |j\rangle\langle j|_t \otimes O_j` (HAM-T).

    Each :math:`O_j` is a self-inverse (Hermitian unitary) block encoding of the Hermitian
    operator :math:`H(t_j)/\alpha` sampled at the midpoint :math:`t_j = t_0 + (j + \tfrac{1}{2})T/J`.
    The time register ``t`` (``log2(J)`` qubits) is the first operand of
    ``unitary(*ancillas, t, *operands)``.

    Parameters
    ----------
    alpha : float
        Common normalization :math:`\alpha \ge \max_j \|H(t_j)\|`.
    ancillas : Sequence
        Ancilla variables or templates of the oracle.
    unitary : callable
        ``unitary(*ancillas, t, *operands)`` implementing the HAM-T oracle.
    T : float
        Total evolution duration (positive real).
    J : int
        Number of time steps (power of two, ``J >= 2``).
    num_ops : int, optional
        Number of system operands (excluding ``t``). Default is 1.
    is_hermitian : bool, optional
        Whether ``unitary`` is self-inverse. If ``False``, one-flag Hermitian dilation is applied
        replacing the encoded operator by :math:`(H + H^\dagger)/2` (doubling oracle calls; valid
        only when :math:`H(t_j)` is Hermitian). Default is ``True``.
    t0 : float, optional
        Start time of the interval ``[t0, t0 + T]``. Default is ``0.0``.

    """

    _lifts_static_operands: bool = True

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        alpha: float,
        ancillas: Sequence,
        unitary: Callable[..., None],
        T: float,
        J: int,
        num_ops: int = 1,
        is_hermitian: bool = True,
        t0: float = 0.0,
    ) -> None:
        """Initialize an eager HAM-T block encoding on grid ``(T, J, t0)``."""
        _check_grid(T, J)
        t0_val = _check_finite_real(t0, "t0")
        base = BlockEncoding(alpha, ancillas, unitary, num_ops=num_ops + 1, is_hermitian=is_hermitian)
        base = base._hermitian_dilation()
        super().__init__(base.alpha, base._anc_templates, base.unitary, num_ops=num_ops + 1, is_hermitian=True)
        self.T = float(T)
        self.J = J
        self.t0 = t0_val

    @property
    def num_system_ops(self) -> int:
        """Number of system operands (excluding the time register)."""
        return self.num_ops - 1

    @property
    def time_qubits(self) -> int:
        """Width ``log2(J)`` of the time register."""
        return self.J.bit_length() - 1

    @property
    def dt(self) -> float:
        """Time step ``T / J``."""
        return self.T / self.J

    @property
    def times(self) -> np.ndarray:
        """Midpoint time grid ``t_j = t0 + (j + 0.5) * T / J`` for ``j = 0, ..., J - 1``."""
        return self.t0 + (np.arange(self.J) + 0.5) * self.dt

    def __repr__(self) -> str:
        """Return a concise summary of the time-indexed block encoding."""
        t0_part = f", t0={self.t0:g}" if self.t0 != 0.0 else ""
        return (
            f"TimeIndexedBlockEncoding(T={self.T:g}, J={self.J}{t0_part}, "
            f"alpha={self.alpha:g}, num_system_ops={self.num_system_ops})"
        )

    def dagger(self) -> TimeIndexedBlockEncoding:
        """Return the Hermitian conjugate (identity, as HAM-T oracles are self-inverse)."""
        return self

    # -- constructors --------------------------------------------------------------------------------
    @classmethod
    def from_blocks(cls, blocks: Sequence[BlockEncoding], T: float, *, t0: float = 0.0) -> TimeIndexedBlockEncoding:
        r"""Build a HAM-T oracle from ``J`` per-step block encodings ``B_j`` at midpoints ``t0 + (j + 0.5) * T / J``.

        Parameters
        ----------
        blocks : Sequence[BlockEncoding]
            ``J`` static block encodings of Hermitian operators :math:`H(t_j)` sampled at midpoints
            :math:`t_j = t_0 + (j + \tfrac{1}{2})T/J` (``J >= 2`` a power of two, matching operand
            counts). Blocks with ``is_hermitian=False`` undergo one-flag Hermitian dilation
            (replacing :math:`A` by :math:`(A + A^\dagger)/2` and doubling oracle calls), and blocks
            with smaller ``alpha`` are attenuated automatically to ``max_j alpha_j``.
        T : float
            Total evolution duration (positive real).
        t0 : float, optional
            Start time of the evolution interval ``[t0, t0 + T]``. Default is ``0.0``.

        Returns
        -------
        TimeIndexedBlockEncoding
            Eager HAM-T oracle on grid ``(T, J, t0)``.

        Raises
        ------
        TypeError
            If an element of ``blocks`` is not a :class:`BlockEncoding`.
        ValueError
            If ``J`` is not a power of two >= 2, ``T <= 0``, ``t0`` is non-finite, or operand counts differ.

        Examples
        --------
        Build a HAM-T from explicit per-step Pauli block encodings:

        ::

            import numpy as np
            from qrisp.block_encodings import BlockEncoding, TimeIndexedBlockEncoding
            from qrisp.operators import X, Z

            T, J = 1.0, 4
            times = (np.arange(J) + 0.5) * T / J
            blocks = [BlockEncoding.from_operator(np.cos(t) * Z(0) + np.sin(t) * X(0)) for t in times]
            HT = TimeIndexedBlockEncoding.from_blocks(blocks, T)
            U_t = HT.sim(eps=1e-2)

        """
        blocks = list(blocks)
        J = len(blocks)
        _check_grid(T, J)
        t0_val = _check_finite_real(t0, "t0")
        if not all(isinstance(be, BlockEncoding) for be in blocks):
            raise TypeError("Every time step needs a BlockEncoding.")
        if len({be.num_ops for be in blocks}) > 1:
            raise ValueError("All blocks must act on the same number of operands.")
        alphas = [_static_positive_alpha(be, j) for j, be in enumerate(blocks)]
        alpha = max(alphas)
        ratios = [a / alpha for a in alphas]
        attenuate = any(not math.isclose(r, 1.0) for r in ratios)
        blocks = [be._hermitian_dilation() for be in blocks]
        layouts, ws_size = _shared_workspace(blocks)
        has_ws = ws_size > 0

        def make_branch(be, layout, ratio):
            core = _make_lcu_branch(be.unitary, layout, has_ws, 0.0, False)
            phi = 2 * math.acos(min(ratio, 1.0))

            # Required first argument: static-mode session search probes callables with no args.
            def branch(first, *args):
                rest = [first, *args]
                atten = rest.pop(1 if has_ws else 0) if attenuate else None
                core(*rest)
                if attenuate and phi:
                    z(atten)
                    ry(phi, atten)

            return branch

        branches = [make_branch(be, layout, r) for be, layout, r in zip(blocks, layouts, ratios)]

        def unitary(*args):
            n_anc = int(has_ws) + int(attenuate)
            ancs, (t, *operands) = args[:n_anc], args[n_anc:]
            q_switch(t, branches, *ancs, *operands)

        templates = ([_qf_template(ws_size)] if has_ws else []) + ([QuantumBool().template()] if attenuate else [])
        return cls(alpha, templates, unitary, T, J, num_ops=blocks[0].num_ops, is_hermitian=True, t0=t0_val)

    @classmethod
    def from_separable(cls, terms: Sequence, T: float, J: int, *, t0: float = 0.0) -> TimeIndexedBlockEncoding:
        r"""Build a HAM-T oracle for separable $H(t) = \sum_k f_k(t) H_k$ via ``PREP(t)^dagger SELECT PREP(t)``.

        Parameters
        ----------
        terms : Sequence[tuple[Callable[[float], float], BlockEncoding]]
            Non-empty sequence of ``(f_k, B_k)`` pairs with real-valued envelopes ``f_k(t)``
            and static :class:`BlockEncoding` operators ``B_k`` of Hermitian operators :math:`H_k`.
            Blocks with ``is_hermitian=False`` undergo Hermitian dilation (doubling oracle calls).
        T : float
            Total evolution duration (positive real).
        J : int
            Number of uniform time steps (power of two, ``J >= 2``).
        t0 : float, optional
            Initial time offset; samples envelopes at midpoints ``t0 + (j + 0.5) * T / J``.
            Default is ``0.0``.

        Returns
        -------
        TimeIndexedBlockEncoding
            Eager HAM-T oracle on grid ``(T, J, t0)`` with ``alpha = max_j sum_k |f_k(t_j)| alpha_k``.

        Raises
        ------
        TypeError
            If ``terms`` does not contain ``(callable, BlockEncoding)`` pairs.
        ValueError
            If ``(T, J)`` or ``t0`` is invalid, envelopes are non-finite, or $H(t)$ vanishes on the grid.

        Notes
        -----
        The current ``PREP(t)`` and sign lookup use ``q_switch`` (scaling as :math:`O(J)` gates per
        query); replacing them with QROAM data loading is planned as a drop-in backend upgrade.

        Examples
        --------
        Discretize a rotating single-qubit drive directly onto ``J = 4`` midpoints:

        ::

            import numpy as np
            from qrisp.block_encodings import BlockEncoding, TimeIndexedBlockEncoding
            from qrisp.operators import X, Z

            terms = [
                (lambda t: np.cos(1.5 * t), BlockEncoding.from_operator(Z(0))),
                (lambda t: np.sin(1.5 * t), BlockEncoding.from_operator(X(0))),
            ]
            HT = TimeIndexedBlockEncoding.from_separable(terms, T=1.0, J=4)
            U_t = HT.sim(eps=1e-2)

        """
        terms = _check_separable_terms(terms)
        _check_grid(T, J)
        t0_val = _check_finite_real(t0, "t0")
        alpha, prep_vectors, negative, has_empty = _separable_table(terms, T, J, t0=t0_val)
        blocks = [bk._hermitian_dilation() for _, bk in terms]
        layouts, ws_size = _shared_workspace(blocks)
        has_ws = ws_size > 0
        n_sel = len(prep_vectors[0]).bit_length() - 1
        prep = _encode_time_prep(prep_vectors)
        branches = _separable_select_branches(blocks, layouts, negative, has_ws, has_empty, 1 << n_sel)

        def unitary(*args):
            n_anc = 1 + int(has_ws) + int(has_empty)
            sel, ws_flag = args[0], args[1:n_anc]
            t, operands = args[n_anc], args[n_anc + 1 :]
            with conjugate(prep)(t, sel):
                q_switch(sel, branches, *ws_flag, t, *operands)

        templates = (
            [_qf_template(n_sel)]
            + ([_qf_template(ws_size)] if has_ws else [])
            + ([QuantumBool().template()] if has_empty else [])
        )
        return cls(alpha, templates, unitary, T, J, num_ops=blocks[0].num_ops, is_hermitian=True, t0=t0_val)

    # -- arithmetic (preserves TimeIndexedBlockEncoding and lifts static BlockEncodings) -------------
    def _combine(self, other: BlockEncoding, sign: float) -> TimeIndexedBlockEncoding:
        if isinstance(other, TimeIndexedBlockEncoding):
            if not (math.isclose(self.T, other.T) and self.J == other.J and math.isclose(self.t0, other.t0)):
                raise ValueError(
                    f"Cannot combine TimeIndexedBlockEncodings with different grids: "
                    f"(T={self.T}, J={self.J}, t0={self.t0}) vs (T={other.T}, J={other.J}, t0={other.t0})."
                )
            rhs = other
        elif isinstance(other, BlockEncoding):
            if other.num_ops != self.num_system_ops:
                raise ValueError(
                    f"Operand count mismatch: TimeIndexedBlockEncoding has {self.num_system_ops} "
                    f"system operands, got {other.num_ops}."
                )
            rhs = _lift_static_block(other, self.T, self.J, t0=self.t0)
        else:
            return NotImplemented
        combined = BlockEncoding._from_lcu_terms([(1.0, self), (sign, rhs)])
        return TimeIndexedBlockEncoding(
            combined.alpha,
            combined._anc_templates,
            combined.unitary,
            self.T,
            self.J,
            num_ops=self.num_system_ops,
            is_hermitian=combined.is_hermitian,
            t0=self.t0,
        )

    def __add__(self, other: BlockEncoding) -> TimeIndexedBlockEncoding:
        """Add a static or same-grid time-indexed block encoding."""
        return self._combine(other, 1.0)

    def __radd__(self, other: BlockEncoding) -> TimeIndexedBlockEncoding:
        """Right-add a static or same-grid time-indexed block encoding."""
        return self._combine(other, 1.0)

    def __sub__(self, other: BlockEncoding) -> TimeIndexedBlockEncoding:
        """Subtract a static or same-grid time-indexed block encoding."""
        return self._combine(other, -1.0)

    def __rsub__(self, other: BlockEncoding) -> TimeIndexedBlockEncoding:
        """Right-subtract from a static or same-grid time-indexed block encoding."""
        if not isinstance(other, BlockEncoding):
            return NotImplemented
        return (-self)._combine(other, 1.0)

    def __mul__(self, scalar: Any) -> TimeIndexedBlockEncoding:
        """Scale by a nonzero real static scalar."""
        val = _real_static_scalar(scalar)
        if val is None:
            return NotImplemented
        if val == 0:
            raise ValueError("Cannot scale a TimeIndexedBlockEncoding by zero.")
        inner = self.unitary
        if val > 0:
            unitary = inner
        else:

            def unitary(*args):
                inner(*args)
                gphase(np.pi, args[-1][0])

        return TimeIndexedBlockEncoding(
            abs(val) * self.alpha,
            list(self._anc_templates),
            unitary,
            self.T,
            self.J,
            num_ops=self.num_system_ops,
            is_hermitian=True,
            t0=self.t0,
        )

    def __rmul__(self, scalar: Any) -> TimeIndexedBlockEncoding:
        """Right-scale by a nonzero real static scalar."""
        return self.__mul__(scalar)

    def __pos__(self) -> TimeIndexedBlockEncoding:
        """Return the time-indexed block encoding unchanged."""
        return self

    def __neg__(self) -> TimeIndexedBlockEncoding:
        """Negate the encoded time-indexed operator."""
        return self.__mul__(-1.0)

    # -- simulation ----------------------------------------------------------------------------------
    def sim(
        self,
        *,
        eps: float = 1e-3,
        coherent: bool = False,
        factorization: str = "dyadic",
        method: str = "transducer",
    ) -> BlockEncoding:
        r"""Simulate time-ordered evolution on this HAM-T's fixed ``(T, J)`` grid to clock precision ``eps``.

        Compiles the time-ordered Cayley chain of Chen-Gao-Wang-Zhou (arXiv:2608.06094) with
        the $O(a + \log J)$ dyadic factorization (arXiv:2608.30629) and a validated rank-one
        transducer clock (Low, arXiv:2610.01125).

        Parameters
        ----------
        eps : float, optional
            Keyword-only target clock/transducer approximation error on this fixed ``(T, J)``
            grid. Default is ``1e-3``.
        coherent : bool, optional
            When ``True``, selects a clock with ``alpha <= 2`` and applies one step of Oblivious
            Amplitude Amplification (OAA), returning a near-unitary :class:`BlockEncoding` with
            ``alpha = 1.0``. Default is ``False``.
        factorization : {"dyadic", "naive"}, optional
            Chain circuit factorization. ``"dyadic"`` (default) uses $O(a + \log J)$ gates per round
            and requires $J \ge \alpha T$; ``"naive"`` uses $O(J)$ taps and accepts any $J \ge 2$.
        method : {"transducer"}, optional
            Compilation backend. Default is ``"transducer"``.

        Returns
        -------
        BlockEncoding
            Block encoding approximating the time-ordered Cayley product on ``(T, J)``.

        Raises
        ------
        ValueError
            If ``method`` or ``factorization`` is unknown, ``eps <= 0``, or ``factorization="dyadic"``
            with ``alpha * T > J``.

        Examples
        --------
        Simulate evolution directly from an eager HAM-T oracle:

        ::

            import numpy as np
            from qrisp import QuantumFloat, terminal_sampling
            from qrisp.block_encodings import BlockEncoding, TimeIndexedBlockEncoding
            from qrisp.operators import X, Z

            HT = TimeIndexedBlockEncoding.from_separable(
                [(np.cos, BlockEncoding.from_operator(Z(0))), (np.sin, BlockEncoding.from_operator(X(0)))],
                T=1.0,
                J=8,
            )
            U_t = HT.sim(eps=1e-2)

            @terminal_sampling
            def main():
                return U_t.apply_rus(lambda: QuantumFloat(1))()

            main()

        """
        if method not in _SIM_METHODS:
            raise ValueError(f"Unknown simulation method {method!r}; use one of {_SIM_METHODS}.")
        budget = _allocate_error_budget(eps, has_disc=False, has_oaa=coherent)
        chain = _UnitaryTransducer.time_ordered(self, factorization=factorization)
        clock, _ = time_ordered_clock(self.alpha * self.T, self.J, budget.eps_clk, coherent=coherent)
        return chain.to_block_encoding(clock=clock, coherent=coherent)

    # -- pytree --------------------------------------------------------------------------------------
    def tree_flatten(self):
        """Flatten into JAX PyTree leaves and static grid metadata ``(T, J, t0)``."""
        children, aux_data = super().tree_flatten()
        return children, (*aux_data, self.T, self.J, self.t0)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct a :class:`TimeIndexedBlockEncoding` from JAX PyTree data."""
        *base_aux, T, J, t0 = aux_data
        base = BlockEncoding.tree_unflatten(tuple(base_aux), children)
        return cls(base.alpha, base._anc_templates, base.unitary, T, J, num_ops=base.num_ops - 1, t0=t0)


def _merge_terms(
    terms: Sequence[tuple[Callable[[float], float], BlockEncoding]],
) -> tuple[tuple[Callable[[float], float], BlockEncoding], ...]:
    """Merge envelopes for identical ``BlockEncoding`` instances (by ``id``) while preserving order."""
    by_id: dict[int, tuple[list[Callable[[float], float]], BlockEncoding]] = {}
    for fk, bk in terms:
        key = id(bk)
        if key in by_id:
            by_id[key][0].append(fk)
        else:
            by_id[key] = ([fk], bk)
    merged = []
    for funcs, bk in by_id.values():
        if len(funcs) == 1:
            merged.append((funcs[0], bk))
        else:
            fs = tuple(funcs)
            merged.append((lambda t, fs=fs: sum(float(f(t)) for f in fs), bk))
    return tuple(merged)


def _zero_block(num_ops: int) -> BlockEncoding:
    """Return an exact self-inverse ``BlockEncoding`` of the zero operator with ``alpha = 1.0``."""

    def unitary(flag, *_operands):
        x(flag)

    return BlockEncoding(1.0, [QuantumBool().template()], unitary, num_ops=num_ops, is_hermitian=True)


class TimeDependentBlockEncoding:
    r"""Grid-free continuous-time operator $H(t) = \sum_k f_k(t) H_k$ for time-dependent simulation.

    Returned by :meth:`BlockEncoding.from_time_dependent`. Supports pointwise evaluation
    ``H_t(t)``, algebraic composition with static :class:`BlockEncoding` instances
    (``H_0 + H_t``, ``c * H_t``, ``g * H_t``), explicit discretization via :meth:`discretize`,
    and time-ordered simulation via :meth:`sim`.

    Parameters
    ----------
    terms : Sequence[tuple[Callable[[float], float], BlockEncoding]]
        Non-empty sequence of ``(f_k, B_k)`` pairs where ``f_k(t)`` is a real-valued
        envelope and ``B_k`` is a static :class:`BlockEncoding` of a Hermitian operator
        :math:`H_k`. Blocks with ``is_hermitian=False`` undergo Hermitian dilation
        (replacing :math:`A` by :math:`(A + A^\dagger)/2` and doubling oracle calls) upon
        discretization.

    Examples
    --------
    Build a driven Hamiltonian, add a static drift, and simulate evolution:

    ::

        import numpy as np
        from qrisp.block_encodings import BlockEncoding
        from qrisp.operators import X, Z

        BE_Z = BlockEncoding.from_operator(Z(0))
        BE_X = BlockEncoding.from_operator(X(0))
        H_drive = BlockEncoding.from_time_dependent([
            (lambda t: np.cos(1.5 * t), BE_Z),
            (lambda t: np.sin(1.5 * t), BE_X),
        ])
        H_total = 0.25 * BE_Z + H_drive
        U_t = H_total.sim(t=1.0, eps=1e-2)

    """

    def __init__(self, terms: Sequence[tuple[Callable[[float], float], BlockEncoding]]) -> None:
        """Initialize a grid-free continuous-time operator from ``(envelope, BlockEncoding)`` terms."""
        self.terms = _merge_terms(_check_separable_terms(terms))

    def __repr__(self) -> str:
        """Return a concise summary of the time-dependent operator."""
        return f"TimeDependentBlockEncoding(num_terms={len(self.terms)}, num_ops={self.num_ops})"

    @property
    def num_ops(self) -> int:
        """Number of system operands."""
        return self.terms[0][1].num_ops

    def __call__(self, t: float) -> BlockEncoding:
        """Evaluate ``H(t)`` as a static :class:`BlockEncoding`."""
        t_val = float(t)
        evaluated = [(float(fk(t_val)), bk) for fk, bk in self.terms]
        active = [(c, bk) for c, bk in evaluated if c != 0.0]
        if not active:
            return _zero_block(self.num_ops)
        coeffs, blocks = zip(*active)
        return BlockEncoding.linear_combination(list(blocks), list(coeffs))

    def discretize(self, T: float, J: int, *, t0: float = 0.0) -> TimeIndexedBlockEncoding:
        """Discretize ``H(t)`` onto ``J`` midpoints on ``[t0, t0 + T]`` as a HAM-T oracle.

        Parameters
        ----------
        T : float
            Positive evolution duration.
        J : int
            Number of uniform time steps (power of two, ``J >= 2``).
        t0 : float, optional
            Start time of the interval ``[t0, t0 + T]``. Default is ``0.0``.

        Returns
        -------
        TimeIndexedBlockEncoding
            Eager HAM-T oracle sampled at ``t0 + (j + 0.5) * T / J``.

        Examples
        --------
        Discretize a driven Hamiltonian onto ``J = 8`` midpoints:

        ::

            import numpy as np
            from qrisp.block_encodings import BlockEncoding
            from qrisp.operators import X, Z

            H_t = BlockEncoding.from_time_dependent([
                (np.cos, BlockEncoding.from_operator(Z(0))),
                (np.sin, BlockEncoding.from_operator(X(0))),
            ])
            HT = H_t.discretize(T=1.0, J=8)

        """
        return TimeIndexedBlockEncoding.from_separable(self.terms, T, J, t0=t0)

    # -- arithmetic ----------------------------------------------------------------------------------
    def _as_terms(self, other: Any, sign: float = 1.0):
        if isinstance(other, TimeDependentBlockEncoding):
            if other.num_ops != self.num_ops:
                raise ValueError(f"Operand count mismatch: {self.num_ops} vs {other.num_ops}.")
            if sign == 1.0:
                return other.terms
            return tuple((lambda t, f=f, s=sign: s * float(f(t)), bk) for f, bk in other.terms)
        if isinstance(other, BlockEncoding):
            if other.num_ops != self.num_ops:
                raise ValueError(f"Operand count mismatch: {self.num_ops} vs {other.num_ops}.")
            return ((lambda _t, s=sign: s, other),)
        return None

    def __add__(self, other: Any) -> TimeDependentBlockEncoding:
        """Add a static or time-dependent block encoding."""
        rhs = self._as_terms(other, 1.0)
        return NotImplemented if rhs is None else TimeDependentBlockEncoding((*self.terms, *rhs))

    def __radd__(self, other: Any) -> TimeDependentBlockEncoding:
        """Right-add a static or time-dependent block encoding."""
        lhs = self._as_terms(other, 1.0)
        return NotImplemented if lhs is None else TimeDependentBlockEncoding((*lhs, *self.terms))

    def __sub__(self, other: Any) -> TimeDependentBlockEncoding:
        """Subtract a static or time-dependent block encoding."""
        rhs = self._as_terms(other, -1.0)
        return NotImplemented if rhs is None else TimeDependentBlockEncoding((*self.terms, *rhs))

    def __rsub__(self, other: Any) -> TimeDependentBlockEncoding:
        """Right-subtract from a static or time-dependent block encoding."""
        lhs = self._as_terms(other, 1.0)
        if lhs is None:
            return NotImplemented
        neg_self = tuple((lambda t, f=f: -float(f(t)), bk) for f, bk in self.terms)
        return TimeDependentBlockEncoding((*lhs, *neg_self))

    def __mul__(self, factor: Any) -> TimeDependentBlockEncoding:
        """Scale by a real scalar or a callable envelope ``g(t)``."""
        if isinstance(factor, (TimeDependentBlockEncoding, BlockEncoding)):
            return NotImplemented
        if callable(factor):
            return TimeDependentBlockEncoding(
                tuple((lambda t, f=f, g=factor: float(g(t)) * float(f(t)), bk) for f, bk in self.terms)
            )
        val = _real_static_scalar(factor)
        if val is None:
            return NotImplemented
        return TimeDependentBlockEncoding(tuple((lambda t, f=f, s=val: s * float(f(t)), bk) for f, bk in self.terms))

    def __rmul__(self, factor: Any) -> TimeDependentBlockEncoding:
        """Right-scale by a real scalar or a callable envelope ``g(t)``."""
        return self.__mul__(factor)

    def __pos__(self) -> TimeDependentBlockEncoding:
        """Return the time-dependent operator unchanged."""
        return self

    def __neg__(self) -> TimeDependentBlockEncoding:
        """Negate the time-dependent operator."""
        return self.__mul__(-1.0)

    # -- simulation ----------------------------------------------------------------------------------
    def _probe_envelopes(self, T: float, t0: float, lambdas: np.ndarray) -> tuple[float, float, float | None]:
        """Adaptively probe ``(alpha, lipschitz, second_deriv)`` on ``[t0, t0 + T]``.

        Returns ``second_deriv=None`` when the second derivative does not converge (e.g., drives
        with kinks or jumps), signaling :meth:`_discretization_error` to fall back to the
        first-order midpoint bound.
        """

        def sample(n_pts: int) -> tuple[float, float, float]:
            grid = np.linspace(t0, t0 + T, n_pts)
            dt = grid[1] - grid[0]
            F = np.array([[float(fk(s)) for s in grid] for fk, _ in self.terms])
            if not np.all(np.isfinite(F)):
                raise ValueError("The envelopes must be finite on [t0, t0 + t].")
            alpha_s = float((np.abs(F) * lambdas[:, None]).sum(axis=0).max())
            dF = np.gradient(F, dt, axis=1, edge_order=2)
            beta_s = float((np.abs(dF) * lambdas[:, None]).sum(axis=0).max())
            d2F = np.gradient(dF, dt, axis=1, edge_order=2)
            gamma_s = float((np.abs(d2F) * lambdas[:, None]).sum(axis=0).max())
            return alpha_s, beta_s, gamma_s

        n_pts = _PROBE_MIN_POINTS
        prev_a, prev_b, prev_g = sample(n_pts)
        ab_converged = False
        g_converged = False
        while n_pts < _PROBE_MAX_POINTS:
            n_pts *= 2
            cur_a, cur_b, cur_g = sample(n_pts)
            a_ok = abs(cur_a - prev_a) <= _PROBE_REL_TOL * max(cur_a, _EMPTY_TOL)
            b_ok = abs(cur_b - prev_b) <= _PROBE_REL_TOL * max(cur_b, _EMPTY_TOL)
            g_ok = abs(cur_g - prev_g) <= _PROBE_REL_TOL * max(cur_g, _EMPTY_TOL)
            prev_a, prev_b, prev_g = cur_a, cur_b, cur_g
            ab_converged = a_ok and b_ok
            g_converged = g_ok
            if ab_converged and g_converged:
                break
        if not ab_converged:
            warnings.warn(
                f"Adaptive envelope probing did not converge within {_PROBE_MAX_POINTS} points on "
                f"[{t0:g}, {t0 + T:g}]; falling back to the first-order midpoint bound "
                "(pass explicit alpha=, lipschitz=, and second_deriv= bounds for rapidly varying drives).",
                UserWarning,
                stacklevel=3,
            )
        gamma_out = _PROBE_BETA_SAFETY * prev_g if (ab_converged and g_converged) else None
        return prev_a, _PROBE_BETA_SAFETY * prev_b, gamma_out

    def _estimate_bounds(
        self,
        T: float,
        *,
        t0: float = 0.0,
        alpha: float | None = None,
        lipschitz: float | None = None,
        second_deriv: float | None = None,
    ) -> tuple[float, float, float | None]:
        """Return ``(alpha, lipschitz, second_deriv)`` on ``[t0, t0 + T]``, probing when not given."""
        if alpha is None or lipschitz is None or second_deriv is None:
            lambdas = np.array([_static_positive_alpha(bk, k) for k, (_, bk) in enumerate(self.terms)])
            probed_alpha, probed_beta, probed_gamma = self._probe_envelopes(T, t0, lambdas)
        else:
            probed_alpha, probed_beta, probed_gamma = 0.0, 0.0, None

        alpha_bound = probed_alpha if alpha is None else _check_positive_time(alpha, "alpha")
        if not alpha_bound > 0:
            raise ValueError("H(t) vanishes on [t0, t0 + t].")
        beta_bound = probed_beta if lipschitz is None else _check_non_negative_real(lipschitz, "lipschitz")
        gamma_bound = probed_gamma if second_deriv is None else _check_non_negative_real(second_deriv, "second_deriv")
        return alpha_bound, beta_bound, gamma_bound

    @staticmethod
    def _discretization_error(
        T: float, J: int, alpha_bound: float, beta_bound: float, gamma_bound: float | None = 0.0
    ) -> float:
        """Implicit-midpoint / Cayley discretization error bound (2nd-order if ``gamma_bound`` is finite, else 1st)."""
        if gamma_bound is None:
            return beta_bound * T**2 / (4.0 * J) + (alpha_bound * T) ** 3 / (12.0 * J**2)
        return (T**3 / J**2) * (gamma_bound / 24.0 + alpha_bound * beta_bound / 6.0 + alpha_bound**3 / 12.0)

    def _select_time_steps(  # noqa: PLR0913
        self,
        T: float,
        eps_disc: float,
        *,
        t0: float = 0.0,
        alpha: float | None = None,
        lipschitz: float | None = None,
        second_deriv: float | None = None,
    ) -> int:
        """Choose the smallest power-of-two ``J >= 2`` meeting ``w <= 1`` and ``eps_disc``."""
        alpha_bound, beta_bound, gamma_bound = self._estimate_bounds(
            T, t0=t0, alpha=alpha, lipschitz=lipschitz, second_deriv=second_deriv
        )
        J = _MIN_TIME_STEPS
        while J <= _MAX_AUTO_TIME_STEPS:
            w = alpha_bound * T / J
            if w <= 1.0 and self._discretization_error(T, J, alpha_bound, beta_bound, gamma_bound) <= eps_disc:
                return J
            J *= 2
        raise ValueError(
            f"Automatic time-step selection exceeded J = {_MAX_AUTO_TIME_STEPS} for t = {T}, eps = {eps_disc}. "
            "Pass an explicit J or construct a custom TimeIndexedBlockEncoding oracle."
        )

    def sim(  # noqa: PLR0913
        self,
        t: float,
        eps: float = 1e-3,
        *,
        t0: float = 0.0,
        J: int | None = None,
        coherent: bool = False,
        method: str = "transducer",
        alpha: float | None = None,
        lipschitz: float | None = None,
        second_deriv: float | None = None,
    ) -> BlockEncoding:
        r"""Simulate time-ordered evolution $\mathcal{T}\exp(-i\int_{t_0}^{t_0 + t} H(s)\,ds)$ to precision ``eps``.

        Uses midpoint sampling :math:`t_j = t_0 + (j + \tfrac{1}{2})t/J`, making the Cayley
        chain a second-order implicit-midpoint integrator whose discretization error scales as
        :math:`O(t^3 / J^2)`. When ``t == 0``, returns the exact identity :class:`BlockEncoding`.
        When ``J`` is omitted, ``eps`` is split between time-slicing discretization and clock
        approximation (reserving a margin for OAA when ``coherent=True``). When an explicit
        ``J`` is supplied, ``eps`` bounds only the clock/transducer error on that fixed grid
        (matching :meth:`TimeIndexedBlockEncoding.sim`), and a ``UserWarning`` is emitted if the
        estimated discretization error on ``J`` exceeds ``eps``.

        Parameters
        ----------
        t : float
            Non-negative evolution duration $t \ge 0$.
        eps : float, optional
            Target spectral-norm error. Default is ``1e-3``.
        t0 : float, optional
            Start time of the evolution interval ``[t0, t0 + t]``. Default is ``0.0``.
        J : int, optional
            Explicit power-of-two time-step count (``J >= 2``). If omitted, selected
            automatically from the second-order midpoint error bound.
        coherent : bool, optional
            If ``True``, applies one step of Oblivious Amplitude Amplification (OAA) so the
            returned :class:`BlockEncoding` has exact normalization ``alpha = 1.0``. Default is ``False``.
        method : {"transducer"}, optional
            Compilation backend. Default is ``"transducer"``.
        alpha : float, optional
            Optional explicit upper bound on $\max_{s \in [t_0, t_0 + t]} \sum_k |f_k(s)| \alpha_k$.
        lipschitz : float, optional
            Optional explicit upper bound on $\max_{s \in [t_0, t_0 + t]} \sum_k |f_k'(s)| \alpha_k$.
        second_deriv : float, optional
            Optional explicit upper bound on $\max_{s \in [t_0, t_0 + t]} \sum_k |f_k''(s)| \alpha_k$.

        Returns
        -------
        BlockEncoding
            Block encoding approximating $\mathcal{T}\exp(-i\int_{t_0}^{t_0 + t} H(s)\,ds)$.

        Raises
        ------
        ValueError
            If ``t < 0``, ``eps <= 0``, ``t0`` is non-finite, ``method`` is unknown, ``H(t)``
            vanishes on ``[t0, t0 + t]``, or automatic ``J`` selection exceeds ``65536``.

        References
        ----------
        - Chen, Gao, Wang, Zhou (2026), `Time-Dependent Hamiltonian Simulation with Optimal Query Complexity <https://arxiv.org/abs/2608.06094>`_.
        - Low (2026), `Multivariate Quantum Signal Processing <https://arxiv.org/abs/2610.01125>`_.

        Examples
        --------
        Simulate a driven single-qubit Hamiltonian to precision ``1e-2``:

        ::

            import numpy as np
            from qrisp import QuantumFloat, terminal_sampling
            from qrisp.block_encodings import BlockEncoding
            from qrisp.operators import X, Z

            H_t = BlockEncoding.from_time_dependent([
                (lambda t: np.cos(1.5 * t), BlockEncoding.from_operator(Z(0))),
                (lambda t: np.sin(1.5 * t), BlockEncoding.from_operator(X(0))),
            ])
            U_t = H_t.sim(t=1.0, eps=1e-2)

            @terminal_sampling
            def main():
                return U_t.apply_rus(lambda: QuantumFloat(1))()

            main()

        """
        if method not in _SIM_METHODS:
            raise ValueError(f"Unknown simulation method {method!r}; use one of {_SIM_METHODS}.")
        T = _check_non_negative_real(t, "t")
        t0_val = _check_finite_real(t0, "t0")
        eps_val = _check_positive_time(eps, "eps")
        if T == 0.0:
            if self.num_ops == 1:
                return BlockEncoding.from_eye()
            return BlockEncoding(1.0, [], lambda *_ops: None, num_ops=self.num_ops, is_hermitian=True)
        auto_j = J is None
        budget = _allocate_error_budget(eps_val, has_disc=auto_j, has_oaa=coherent)
        if auto_j:
            J = self._select_time_steps(
                T, budget.eps_disc, t0=t0_val, alpha=alpha, lipschitz=lipschitz, second_deriv=second_deriv
            )
        else:
            _check_grid(T, J)
            alpha_b, beta_b, gamma_b = self._estimate_bounds(
                T, t0=t0_val, alpha=alpha, lipschitz=lipschitz, second_deriv=second_deriv
            )
            est_disc = self._discretization_error(T, J, alpha_b, beta_b, gamma_b)
            if est_disc > eps_val:
                warnings.warn(
                    f"Explicit J = {J} has estimated discretization error {est_disc:.3g} > eps = {eps_val:.3g}; "
                    "eps only bounds the clock error on a fixed grid (omit J for automatic step selection).",
                    UserWarning,
                    stacklevel=2,
                )
        ham_t = self.discretize(T, J, t0=t0_val)
        while auto_j and ham_t.alpha * T / J > 1.0:
            J *= 2
            if J > _MAX_AUTO_TIME_STEPS:
                raise ValueError(
                    f"Discretized alpha * T / J > 1 even at J = {_MAX_AUTO_TIME_STEPS}; "
                    "pass an explicit J or alpha bound."
                )
            ham_t = self.discretize(T, J, t0=t0_val)
        clock, _ = time_ordered_clock(ham_t.alpha * T, J, budget.eps_clk, coherent=coherent)
        return _UnitaryTransducer.time_ordered(ham_t).to_block_encoding(clock=clock, coherent=coherent)

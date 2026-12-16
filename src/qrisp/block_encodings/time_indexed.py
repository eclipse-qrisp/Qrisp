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
from qrisp.core.gate_application_functions import gphase, h, ry, x, z
from qrisp.environments import conjugate, control, invert
from qrisp.jasp import q_switch

_MIN_TIME_STEPS = 2
_MAX_AUTO_TIME_STEPS = 1 << 16
_EMPTY_TOL = 1e-12
_PROBE_POINTS = 256
_SIM_METHODS = ("transducer",)


def _check_positive_time(T: Any, name: str = "T") -> float:
    if isinstance(T, jax.core.Tracer) or isinstance(T, bool) or not _is_static_scalar(T):
        raise ValueError(f"{name} must be a static, finite, positive number, but got {T!r}.")
    if isinstance(T, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a real, finite, positive number, but got {T!r}.")
    val = float(T)
    if not (math.isfinite(val) and val > 0):
        raise ValueError(f"{name} must be a static, finite, positive number, but got {T!r}.")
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

    Uses ``q_switch`` in v1; decoupled here so QROAM (#1078) can drop in without
    changing :meth:`TimeIndexedBlockEncoding.from_separable`.
    """
    prep_branches = [_prepare_branch(v) for v in prep_vectors]

    def prep(t, sel):
        q_switch(t, prep_branches, sel)

    return prep


def _hermitian_dilation(be: BlockEncoding) -> BlockEncoding:
    """Return a self-inverse block encoding of the same Hermitian operator using one flag qubit."""
    if be.is_hermitian:
        return be
    inner = be.unitary

    def unitary(flag, *args):
        with conjugate(h)(flag):
            with control(flag[0]):
                inner(*args)
            with control(flag[0], ctrl_state=0):
                with invert():
                    inner(*args)
            x(flag)

    templates = [_qf_template(1), *be._anc_templates]
    return BlockEncoding(be.alpha, templates, unitary, num_ops=be.num_ops, is_hermitian=True)


def _lift_static_block(be: BlockEncoding, T: float, J: int) -> TimeIndexedBlockEncoding:
    """Lift a static ``BlockEncoding`` to ``I_t (x) B`` on grid ``(T, J)``.

    Adds zero extra gates when ``be.is_hermitian`` is ``True``; non-Hermitian blocks
    undergo one-flag Hermitian dilation in :class:`TimeIndexedBlockEncoding`.
    """
    n_anc = be.num_ancs
    inner = be.unitary

    def unitary(*args):
        ancs, operands = args[:n_anc], args[n_anc + 1 :]
        inner(*ancs, *operands)

    return TimeIndexedBlockEncoding(
        be.alpha, list(be._anc_templates), unitary, T, J, num_ops=be.num_ops, is_hermitian=be.is_hermitian
    )


def _separable_table(terms: Sequence, T: float, J: int) -> tuple[float, list[np.ndarray], np.ndarray, bool]:
    times = np.arange(J) * float(T) / J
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
        signs = [_sign_branch if neg else _identity_branch for neg in negative[k]]

        def branch(first, *args):
            rest = [first, *args]
            ws = [rest.pop(0)] if has_ws else []
            if has_empty:
                rest.pop(0)
            t, operands = rest[0], rest[1:]
            core(*ws, *operands)
            if mixed:
                q_switch(t, signs, *operands)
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
        isinstance(item, tuple)
        and len(item) == _PAIR_LEN
        and callable(item[0])
        and isinstance(item[1], BlockEncoding)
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

    Each :math:`O_j` is a Hermitian unitary block encoding of :math:`H(t_j)/\alpha` at
    :math:`t_j = jT/J`. The time register ``t`` (``log2(J)`` qubits) is the first operand of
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
        Total evolution time.
    J : int
        Number of time steps (power of two, ``J >= 2``).
    num_ops : int, optional
        Number of system operands (excluding ``t``). Default is 1.
    is_hermitian : bool, optional
        Whether ``unitary`` is self-inverse. If ``False``, one-flag Hermitian dilation is applied
        (valid only for Hermitian :math:`H(t_j)`). Default is ``True``.

    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        alpha: float,
        ancillas: Sequence,
        unitary: Callable[..., None],
        T: float,
        J: int,
        num_ops: int = 1,
        is_hermitian: bool = True,
    ) -> None:
        """Initialize an eager HAM-T block encoding on grid ``(T, J)``."""
        _check_grid(T, J)
        base = BlockEncoding(alpha, ancillas, unitary, num_ops=num_ops + 1, is_hermitian=is_hermitian)
        base = _hermitian_dilation(base)
        super().__init__(base.alpha, base._anc_templates, base.unitary, num_ops=num_ops + 1, is_hermitian=True)
        self.T = float(T)
        self.J = J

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
        """Time grid ``t_j = j T / J`` for ``j = 0, ..., J - 1``."""
        return np.arange(self.J) * self.dt

    # -- constructors --------------------------------------------------------------------------------
    @classmethod
    def from_blocks(cls, blocks: Sequence[BlockEncoding], T: float) -> TimeIndexedBlockEncoding:
        """Build a HAM-T oracle from ``J`` per-step block encodings ``B_j`` of ``H(jT/J)``."""
        blocks = list(blocks)
        J = len(blocks)
        _check_grid(T, J)
        if not all(isinstance(be, BlockEncoding) for be in blocks):
            raise TypeError("Every time step needs a BlockEncoding.")
        if len({be.num_ops for be in blocks}) > 1:
            raise ValueError("All blocks must act on the same number of operands.")
        alphas = [_static_positive_alpha(be, j) for j, be in enumerate(blocks)]
        alpha = max(alphas)
        ratios = [a / alpha for a in alphas]
        attenuate = any(not math.isclose(r, 1.0) for r in ratios)
        blocks = [_hermitian_dilation(be) for be in blocks]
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

        templates = ([_qf_template(ws_size)] if has_ws else []) + ([_qf_template(1)] if attenuate else [])
        return cls(alpha, templates, unitary, T, J, num_ops=blocks[0].num_ops, is_hermitian=True)

    @classmethod
    def from_separable(cls, terms: Sequence, T: float, J: int) -> TimeIndexedBlockEncoding:
        """Build a HAM-T oracle for separable ``H(t) = sum_k f_k(t) H_k`` via ``PREP(t)^dagger SELECT PREP(t)``."""
        terms = _check_separable_terms(terms)
        _check_grid(T, J)
        alpha, prep_vectors, negative, has_empty = _separable_table(terms, T, J)
        blocks = [_hermitian_dilation(bk) for _, bk in terms]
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
            + ([_qf_template(1)] if has_empty else [])
        )
        return cls(alpha, templates, unitary, T, J, num_ops=blocks[0].num_ops, is_hermitian=True)

    # -- arithmetic (preserves TimeIndexedBlockEncoding and lifts static BlockEncodings) -------------
    def _combine(self, other: BlockEncoding, sign: float) -> TimeIndexedBlockEncoding:
        if isinstance(other, TimeIndexedBlockEncoding):
            if not (math.isclose(self.T, other.T) and self.J == other.J):
                raise ValueError(
                    f"Cannot combine TimeIndexedBlockEncodings with different grids: "
                    f"(T={self.T}, J={self.J}) vs (T={other.T}, J={other.J})."
                )
            rhs = other
        elif isinstance(other, BlockEncoding):
            if other.num_ops != self.num_system_ops:
                raise ValueError(
                    f"Operand count mismatch: TimeIndexedBlockEncoding has {self.num_system_ops} "
                    f"system operands, got {other.num_ops}."
                )
            rhs = _lift_static_block(other, self.T, self.J)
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
        return (-self)._combine(other, 1.0)

    def __mul__(self, scalar: Any) -> TimeIndexedBlockEncoding:
        """Scale by a nonzero real static scalar."""
        val = _real_static_scalar(scalar)
        if val is None or val == 0:
            return NotImplemented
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
        )

    def __rmul__(self, scalar: Any) -> TimeIndexedBlockEncoding:
        """Right-scale by a nonzero real static scalar."""
        return self.__mul__(scalar)

    def __neg__(self) -> TimeIndexedBlockEncoding:
        """Negate the encoded time-indexed operator."""
        return self.__mul__(-1.0)

    # -- simulation ----------------------------------------------------------------------------------
    def sim(
        self,
        eps: float = 1e-3,
        *,
        coherent: bool = False,
        factorization: str = "dyadic",
        method: str = "transducer",
    ) -> BlockEncoding:
        """Simulate time-ordered evolution on this HAM-T's fixed ``(T, J)`` grid to clock precision ``eps``.

        When ``coherent=True``, selects a clock with ``alpha <= 2`` and applies one step of Oblivious
        Amplitude Amplification (OAA), returning a near-unitary :class:`BlockEncoding` with ``alpha = 1.0``.
        """
        if method not in _SIM_METHODS:
            raise ValueError(f"Unknown simulation method {method!r}; use one of {_SIM_METHODS}.")
        budget = _allocate_error_budget(eps, has_disc=False, has_oaa=coherent)
        clock, _ = time_ordered_clock(self.alpha * self.T, self.J, budget.eps_clk, coherent=coherent)
        return _UnitaryTransducer.time_ordered(self, factorization=factorization).to_block_encoding(
            clock=clock, coherent=coherent
        )

    # -- pytree --------------------------------------------------------------------------------------
    def tree_flatten(self):
        """Flatten into JAX PyTree leaves and static grid metadata ``(T, J)``."""
        children, aux_data = super().tree_flatten()
        return children, (*aux_data, self.T, self.J)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct a :class:`TimeIndexedBlockEncoding` from JAX PyTree data."""
        *base_aux, T, J = aux_data
        base = BlockEncoding.tree_unflatten(tuple(base_aux), children)
        return cls(base.alpha, base._anc_templates, base.unitary, T, J, num_ops=base.num_ops - 1)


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

    return BlockEncoding(1.0, [_qf_template(1)], unitary, num_ops=num_ops, is_hermitian=True)


class TimeDependentBlockEncoding:
    """Grid-free continuous-time operator ``H(t) = sum_k f_k(t) H_k`` for time-dependent simulation.

    Returned by :meth:`BlockEncoding.from_time_dependent`. Supports evaluation ``H_t(t)``,
    arithmetic with static :class:`BlockEncoding` instances, explicit discretization via
    :meth:`discretize`, and time-ordered simulation via :meth:`sim`.
    """

    def __init__(self, terms: Sequence[tuple[Callable[[float], float], BlockEncoding]]) -> None:
        """Initialize a grid-free continuous-time operator from ``(envelope, BlockEncoding)`` terms."""
        self.terms = _merge_terms(_check_separable_terms(terms))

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

    def discretize(self, T: float, J: int) -> TimeIndexedBlockEncoding:
        """Discretize ``H(t)`` onto a uniform power-of-two grid ``(T, J)`` as a HAM-T oracle."""
        return TimeIndexedBlockEncoding.from_separable(self.terms, T, J)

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
        return TimeDependentBlockEncoding(
            tuple((lambda t, f=f, s=val: s * float(f(t)), bk) for f, bk in self.terms)
        )

    def __rmul__(self, factor: Any) -> TimeDependentBlockEncoding:
        """Right-scale by a real scalar or a callable envelope ``g(t)``."""
        return self.__mul__(factor)

    def __neg__(self) -> TimeDependentBlockEncoding:
        """Negate the time-dependent operator."""
        return self.__mul__(-1.0)

    # -- simulation ----------------------------------------------------------------------------------
    def _estimate_bounds(
        self,
        T: float,
        *,
        alpha: float | None = None,
        lipschitz: float | None = None,
    ) -> tuple[float, float]:
        """Return ``(alpha_bound, beta_bound)`` on ``[0, T]``, probing envelopes when not given."""
        if alpha is None or lipschitz is None:
            grid = np.linspace(0.0, T, _PROBE_POINTS)
            dt = grid[1] - grid[0]
            F = np.array([[float(fk(t)) for t in grid] for fk, _ in self.terms])
            if not np.all(np.isfinite(F)):
                raise ValueError("The envelopes must be finite on [0, t].")
            lambdas = np.array([_static_positive_alpha(bk, k) for k, (_, bk) in enumerate(self.terms)])
            probed_alpha = float((np.abs(F) * lambdas[:, None]).sum(axis=0).max())
            dF = np.gradient(F, dt, axis=1)
            probed_beta = float((np.abs(dF) * lambdas[:, None]).sum(axis=0).max())
        else:
            probed_alpha, probed_beta = 0.0, 0.0

        alpha_bound = probed_alpha if alpha is None else _check_positive_time(alpha, "alpha")
        if not alpha_bound > 0:
            raise ValueError("H(t) vanishes on [0, t].")
        if lipschitz is None:
            beta_bound = probed_beta
        else:
            val = _real_static_scalar(lipschitz)
            if val is None or val < 0:
                raise ValueError(f"lipschitz must be a finite, non-negative real number, but got {lipschitz!r}.")
            beta_bound = val
        return alpha_bound, beta_bound

    @staticmethod
    def _discretization_error(T: float, J: int, alpha_bound: float, beta_bound: float) -> float:
        return beta_bound * T**2 / (2 * J) + (alpha_bound * T) ** 3 / (12 * J**2)

    def _select_time_steps(
        self,
        T: float,
        eps_disc: float,
        *,
        alpha: float | None = None,
        lipschitz: float | None = None,
    ) -> int:
        """Choose the smallest power-of-two ``J >= 2`` meeting ``w <= 1`` and ``eps_disc``."""
        alpha_bound, beta_bound = self._estimate_bounds(T, alpha=alpha, lipschitz=lipschitz)
        J = _MIN_TIME_STEPS
        while J <= _MAX_AUTO_TIME_STEPS:
            w = alpha_bound * T / J
            if w <= 1.0 and self._discretization_error(T, J, alpha_bound, beta_bound) <= eps_disc:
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
        J: int | None = None,
        coherent: bool = False,
        method: str = "transducer",
        alpha: float | None = None,
        lipschitz: float | None = None,
    ) -> BlockEncoding:
        """Simulate time-ordered evolution ``T exp(-i int_0^t H(s) ds)`` to precision ``eps``.

        When ``J`` is omitted, ``eps`` is split between time-slicing discretization and clock
        approximation (reserving a margin for OAA when ``coherent=True``). When an explicit
        ``J`` is supplied, ``eps`` bounds only the clock/transducer error on that fixed grid
        (matching :meth:`TimeIndexedBlockEncoding.sim`), and a ``UserWarning`` is emitted if
        the estimated discretization error on ``J`` exceeds ``eps``.
        """
        if method not in _SIM_METHODS:
            raise ValueError(f"Unknown simulation method {method!r}; use one of {_SIM_METHODS}.")
        T = _check_positive_time(t, "t")
        eps_val = _check_positive_time(eps, "eps")
        auto_j = J is None
        budget = _allocate_error_budget(eps_val, has_disc=auto_j, has_oaa=coherent)
        if auto_j:
            J = self._select_time_steps(T, budget.eps_disc, alpha=alpha, lipschitz=lipschitz)
        else:
            _check_grid(T, J)
            alpha_b, beta_b = self._estimate_bounds(T, alpha=alpha, lipschitz=lipschitz)
            est_disc = self._discretization_error(T, J, alpha_b, beta_b)
            if est_disc > eps_val:
                warnings.warn(
                    f"Explicit J = {J} has estimated discretization error {est_disc:.3g} > eps = {eps_val:.3g}; "
                    "eps only bounds the clock error on a fixed grid (omit J for automatic step selection).",
                    UserWarning,
                    stacklevel=2,
                )
        ham_t = self.discretize(T, J)
        while auto_j and ham_t.alpha * T / J > 1.0:
            J *= 2
            if J > _MAX_AUTO_TIME_STEPS:
                raise ValueError(
                    f"Discretized alpha * T / J > 1 even at J = {_MAX_AUTO_TIME_STEPS}; "
                    "pass an explicit J or alpha bound."
                )
            ham_t = self.discretize(T, J)
        clock, _ = time_ordered_clock(ham_t.alpha * T, J, budget.eps_clk, coherent=coherent)
        return _UnitaryTransducer.time_ordered(ham_t).to_block_encoding(clock=clock, coherent=coherent)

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

r"""Time-indexed block encodings ("HAM-T") for time-dependent Hamiltonian simulation (prototype, H1).

A HAM-T oracle (Chen-Gao-Wang-Zhou, arXiv:2608.06094, Def. 3) is
:math:`\sum_j |j\rangle\langle j|_t \otimes O_j` on a time register :math:`t` of :math:`\log_2 J` qubits, where
every :math:`O_j` is a **Hermitian unitary** block encoding of :math:`H(t_j)/\alpha` with one common
normalization :math:`\alpha` and :math:`t_j = jT/J`.

Calling convention: ``unitary(*ancillas, t, *operands)``, i.e. the time register is the first operand.
The block encoding therefore encodes :math:`\sum_j |j\rangle\langle j| \otimes H(t_j)/\alpha` on
``(t, *operands)`` and can be applied, tested and composed like any other block encoding.

Two adapters keep every :math:`O_j` a Hermitian unitary with a common :math:`\alpha`:

* **Dilation** (Chen et al., footnote 1): a block encoding :math:`U` of a Hermitian :math:`H/\alpha` whose
  unitary is not self-inverse becomes one with a flag qubit :math:`f`,
  :math:`W = (\mathrm H_f \otimes I)(|0\rangle\langle 1| \otimes U + |1\rangle\langle 0| \otimes U^\dagger)
  (\mathrm H_f \otimes I)`, whose block is :math:`(H/\alpha + (H/\alpha)^\dagger)/2 = H/\alpha`. It costs one
  controlled :math:`U` and one controlled :math:`U^\dagger` per call. It is only correct for Hermitian
  :math:`H`; that cannot be checked cheaply and is the caller's responsibility.
* **Common-alpha attenuation**: block :math:`j` with :math:`\alpha_j < \alpha` is tensored with the
  one-qubit Hermitian unitary :math:`R_j = R_y(\varphi_j) Z`, :math:`\cos(\varphi_j/2) = \alpha_j/\alpha`.
  A tensor product of Hermitian unitaries is a Hermitian unitary, and its block is
  :math:`(\alpha_j/\alpha) \cdot H_j/\alpha_j = H_j/\alpha`.

Tier 2 (milestone H3), :meth:`TimeIndexedBlockEncoding.from_separable`: for
:math:`H(t) = \sum_k f_k(t) H_k` with static block encodings :math:`B_k` of :math:`H_k/\lambda_k`, HAM-T is
:math:`\mathrm{PREP}(t)^\dagger \cdot \mathrm{SELECT} \cdot \mathrm{PREP}(t)` with
:math:`\mathrm{PREP}(t_j)|0\rangle = \sum_k \sqrt{|f_k(t_j)|\lambda_k/\alpha}\,|k\rangle
+ \sqrt{1 - \sum_k |f_k(t_j)|\lambda_k/\alpha}\,|\varnothing\rangle` and
:math:`\alpha = \max_j \sum_k |f_k(t_j)|\lambda_k`. SELECT applies :math:`\operatorname{sign}(f_k(t_j)) B_k`
on branch :math:`k` and :math:`X` on a flag qubit on the empty branch :math:`\varnothing` (a Hermitian unitary with
zero block). SELECT is Hermitian and diagonal in :math:`t`, so HAM-T is a Hermitian unitary with block
:math:`H(t_j)/\alpha` for one constant :math:`\alpha`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import jax
import numpy as np
from jax.tree_util import register_pytree_node_class

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.ancilla_layout import _AncillaLayout, _maximum_layout_size, _qf_template
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.block_encoding_linear_combination import _make_lcu_branch
from qrisp.block_encodings.predicates import _is_real
from qrisp.core.gate_application_functions import gphase, h, ry, x, z
from qrisp.environments import control, invert
from qrisp.jasp import q_switch

_MIN_TIME_STEPS = 2
_EMPTY_TOL = 1e-12  # below this the empty (zero-block) branch is dropped


def _check_grid(T: float, J: int) -> None:
    """Raise unless J is a Python int power of two >= 2 and T is static, finite and positive."""
    if not (isinstance(J, int) and not isinstance(J, bool) and J >= _MIN_TIME_STEPS and J & (J - 1) == 0):
        raise ValueError(f"J must be a Python int power of two with J >= {_MIN_TIME_STEPS}, but got {J!r}.")
    if isinstance(T, jax.core.Tracer) or not (math.isfinite(float(T)) and float(T) > 0):
        raise ValueError(f"T must be a static, finite, positive number, but got {T!r}.")


def _identity_branch(first, *args) -> None:
    """A switch branch that does nothing (a required first argument; see ``from_blocks``)."""


def _separable_table(terms: Sequence, T: float, J: int) -> tuple[float, list[np.ndarray], np.ndarray, bool]:
    """Classical tables of the separable HAM-T: alpha, PREP vectors per time step, signs, empty branch."""
    times = np.arange(J) * float(T) / J
    F = np.array([[float(fk(t)) for t in times] for fk, _ in terms])  # K x J envelope table
    if not np.all(np.isfinite(F)):
        raise ValueError("The envelopes must be finite on the time grid.")
    lambdas = np.array([_static_positive_alpha(bk, k) for k, (_, bk) in enumerate(terms)])
    weights = np.abs(F) * lambdas[:, None]
    alpha = float(weights.sum(axis=0).max())
    if not alpha > 0:
        raise ValueError("H(t) vanishes on the whole time grid.")
    K = len(terms)
    amps = np.sqrt(weights / alpha)  # K x J
    empty_weight = np.clip(1 - (amps**2).sum(axis=0), 0, None)  # probability of the zero-block branch
    has_empty = bool(np.any(empty_weight > _EMPTY_TOL))  # threshold the weight: sqrt would amplify rounding
    empty = np.sqrt(empty_weight)
    n_sel = max(1, math.ceil(math.log2(K + int(has_empty))))
    vectors = []
    for j in range(J):
        vec = np.zeros(2**n_sel)
        vec[:K] = amps[:, j]
        if has_empty:
            vec[K] = empty[j]
        vectors.append(vec / np.linalg.norm(vec))
    return alpha, vectors, F < 0, has_empty


def _prepare_branch(vector: np.ndarray) -> Callable[..., None]:
    """A switch branch preparing ``vector`` on the selector."""

    def branch(sel):
        prepare(sel, vector)

    return branch


def _sign_branch(first, *args) -> None:
    """A switch branch applying the sign -1 (a required first argument; see ``from_blocks``)."""
    gphase(np.pi, first[0])


def _separable_select_branches(  # noqa: PLR0913, PLR0917
    blocks: list, layouts: list, negative: np.ndarray, has_ws: bool, has_empty: bool, size: int
) -> list[Callable[..., None]]:
    """SELECT branches ``branch(*[ws], *[flag], t, *operands)``: signed blocks, the empty branch, padding."""

    def select_branch(k):
        core = _make_lcu_branch(blocks[k].unitary, layouts[k], has_ws, 0.0, False)
        mixed = bool(negative[k].any() and not negative[k].all())
        signs = [_sign_branch if neg else _identity_branch for neg in negative[k]]

        def branch(first, *args):
            rest = [first, *args]
            ws = [rest.pop(0)] if has_ws else []
            if has_empty:
                rest.pop(0)  # the empty-branch flag is untouched here
            t, operands = rest[0], rest[1:]
            core(*ws, *operands)
            if mixed:  # sign(f_k(t_j)) depends on j
                q_switch(t, signs, *operands)
            elif negative[k].all():
                gphase(np.pi, operands[0][0])

        return branch

    def empty_branch(first, *args):  # X on the flag: a Hermitian unitary with zero block
        x(args[0] if has_ws else first)

    branches = [select_branch(k) for k in range(len(blocks))]
    if has_empty:
        branches.append(empty_branch)
    return branches + [_identity_branch] * (size - len(branches))  # never populated by PREP


def _hermitian_dilation(be: BlockEncoding) -> BlockEncoding:
    r"""Return a self-inverse block encoding of the same Hermitian operator, using one extra flag qubit.

    The flag is the first ancilla. The circuit is
    :math:`\mathrm H_f \cdot X_f \cdot (|1\rangle\langle 1|_f \otimes U + |0\rangle\langle 0|_f \otimes U^\dagger)
    \cdot \mathrm H_f`, i.e. :math:`W = |0\rangle\langle 1| \otimes U + |1\rangle\langle 0| \otimes U^\dagger`
    conjugated by a Hadamard on the flag.
    """
    if be.is_hermitian:
        return be
    inner = be.unitary

    def unitary(flag, *args):
        h(flag)
        with control(flag[0]):
            inner(*args)
        with control(flag[0], ctrl_state=0):
            with invert():
                inner(*args)
        x(flag)
        h(flag)

    templates = [_qf_template(1), *be._anc_templates]
    return BlockEncoding(be.alpha, templates, unitary, num_ops=be.num_ops, is_hermitian=True)


def _static_positive_alpha(be: BlockEncoding, j: int) -> float:
    """Return ``be.alpha`` as a positive Python float, or raise."""
    if isinstance(be.alpha, jax.core.Tracer) or not _is_real(be.alpha):
        raise NotImplementedError(f"Block {j}: the prototype needs a static, real normalization.")
    value = float(np.real(be.alpha))
    if not value > 0:
        raise ValueError(f"Block {j}: the normalization must be positive, but got {value}.")
    return value


@register_pytree_node_class
class TimeIndexedBlockEncoding(BlockEncoding):
    r"""A time-indexed block encoding :math:`\sum_j |j\rangle\langle j| \otimes O_j` (HAM-T, tier 1).

    Every :math:`O_j` block-encodes :math:`H(t_j)/\alpha` as a Hermitian unitary, with :math:`t_j = jT/J`.

    Parameters
    ----------
    alpha : float
        The common normalization :math:`\alpha \ge \max_j \|H(t_j)\|`.
    ancillas : list[QuantumVariable | QuantumVariableTemplate]
        The ancillas of the oracle.
    unitary : callable
        ``unitary(*ancillas, t, *operands)`` applying :math:`\sum_j |j\rangle\langle j|_t \otimes O_j`, where
        ``t`` is a :class:`QuantumFloat` of :math:`\log_2 J` qubits.
    T : float
        The total evolution time.
    J : int
        The number of time steps, a power of two with :math:`J \ge 2`.
    num_ops : int, optional
        The number of system operands, excluding the time register. The default is 1.
    is_hermitian : bool, optional
        Whether ``unitary`` is self-inverse. If ``False``, the one-flag Hermitian dilation is applied, which
        is correct only if every :math:`H(t_j)` is Hermitian. The default is ``True``.

    Attributes
    ----------
    num_system_ops : int
        The number of system operands. ``num_ops`` (of the underlying block encoding) is one larger.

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
        """Validate the time grid, dilate a non-self-inverse unitary, and store the HAM-T oracle."""
        _check_grid(T, J)
        base = BlockEncoding(alpha, ancillas, unitary, num_ops=num_ops + 1, is_hermitian=is_hermitian)
        base = _hermitian_dilation(base)
        super().__init__(base.alpha, base._anc_templates, base.unitary, num_ops=num_ops + 1, is_hermitian=True)
        self.T = float(T)
        self.J = J

    # -- grid ----------------------------------------------------------------------------------------
    @property
    def num_system_ops(self) -> int:
        """The number of system operands (excluding the time register)."""
        return self.num_ops - 1

    @property
    def time_qubits(self) -> int:
        r"""The width :math:`\log_2 J` of the time register."""
        return int(math.log2(self.J))

    @property
    def dt(self) -> float:
        """The time step :math:`T/J`."""
        return self.T / self.J

    @property
    def times(self) -> np.ndarray:
        r"""The grid :math:`t_j = jT/J`, :math:`j = 0, \dots, J - 1`."""
        return np.arange(self.J) * self.dt

    # -- constructors --------------------------------------------------------------------------------
    @classmethod
    def from_blocks(cls, blocks: Sequence[BlockEncoding], T: float) -> TimeIndexedBlockEncoding:
        r"""Build HAM-T from one block encoding :math:`B_j` of :math:`H(t_j)` per time step.

        The common normalization is :math:`\alpha = \max_j \alpha_j`; blocks with :math:`\alpha_j < \alpha`
        are attenuated by one shared qubit, and blocks whose unitary is not self-inverse are dilated by one
        flag qubit each (see the module docstring). All blocks share one #1041 workspace, sized to the
        largest block.

        Parameters
        ----------
        blocks : list[BlockEncoding]
            ``J`` block encodings (``J`` a power of two) acting on the same number of operands.
        T : float
            The total evolution time; block :math:`j` is :math:`H(jT/J)`.

        Returns
        -------
        TimeIndexedBlockEncoding

        """
        blocks = list(blocks)
        J = len(blocks)
        if not all(isinstance(be, BlockEncoding) for be in blocks):
            raise TypeError("Every time step needs a BlockEncoding.")
        if len({be.num_ops for be in blocks}) > 1:
            raise ValueError("All blocks must act on the same number of operands.")
        alphas = [_static_positive_alpha(be, j) for j, be in enumerate(blocks)]
        alpha = max(alphas)
        ratios = [a / alpha for a in alphas]
        attenuate = any(not math.isclose(r, 1.0) for r in ratios)
        blocks = [_hermitian_dilation(be) for be in blocks]
        layouts = [_AncillaLayout.from_templates(be._anc_templates) for be in blocks]
        if not all(layout.has_static_sizes for layout in layouts):
            raise NotImplementedError("The prototype requires blocks with static ancilla sizes.")
        ws_size = int(_maximum_layout_size(layouts))
        has_ws = ws_size > 0

        def make_branch(be, layout, ratio):
            core = _make_lcu_branch(be.unitary, layout, has_ws, 0.0, False)
            phi = 2 * math.acos(min(ratio, 1.0))

            # A required first argument: static-mode session search calls callables with no arguments and
            # only tolerates a TypeError.
            def branch(first, *args):
                rest = [first, *args]
                atten = rest.pop(1 if has_ws else 0) if attenuate else None
                core(*rest)
                if attenuate and phi:
                    z(atten)  # R_y(phi) Z = [[cos, sin], [sin, -cos]]: Hermitian, top-left alpha_j / alpha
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
        r"""Build HAM-T for a separable :math:`H(t) = \sum_k f_k(t) H_k` (tier 2, see the module docstring).

        Parameters
        ----------
        terms : list[tuple[callable, BlockEncoding]]
            Pairs :math:`(f_k, B_k)`: a real envelope :math:`f_k(t)`, evaluated classically on the grid
            :math:`t_j = jT/J`, and a static block encoding :math:`B_k` of :math:`H_k/\lambda_k` with
            :math:`\lambda_k` = ``B_k.alpha``.
        T : float
            The total evolution time.
        J : int
            The number of time steps, a power of two with :math:`J \ge 2`.

        Returns
        -------
        TimeIndexedBlockEncoding
            With :math:`\alpha = \max_j \sum_k |f_k(t_j)|\lambda_k`.

        Notes
        -----
        Prototype costs: PREP(t) is a ``q_switch`` over the :math:`J` time labels (:math:`O(J)` gates per call),
        the place where a QROM/QROAM loader (#1078) fits. A term whose envelope changes sign adds a
        :math:`t`-controlled sign (another ``q_switch`` over :math:`J`); constant signs cost one global phase.

        """
        terms = list(terms)
        if not terms:
            raise ValueError("At least one (envelope, block encoding) term is required.")
        if not all(callable(fk) and isinstance(bk, BlockEncoding) for fk, bk in terms):
            raise TypeError("Expected (callable envelope, BlockEncoding) pairs.")
        if len({bk.num_ops for _, bk in terms}) > 1:
            raise ValueError("All blocks must act on the same number of operands.")
        _check_grid(T, J)
        alpha, prep_vectors, negative, has_empty = _separable_table(terms, T, J)
        blocks = [_hermitian_dilation(bk) for _, bk in terms]
        layouts = [_AncillaLayout.from_templates(bk._anc_templates) for bk in blocks]
        if not all(layout.has_static_sizes for layout in layouts):
            raise NotImplementedError("The prototype requires blocks with static ancilla sizes.")
        ws_size = int(_maximum_layout_size(layouts))
        has_ws = ws_size > 0
        n_sel = int(math.log2(len(prep_vectors[0])))
        prep_branches = [_prepare_branch(v) for v in prep_vectors]
        branches = _separable_select_branches(blocks, layouts, negative, has_ws, has_empty, 2**n_sel)

        def unitary(*args):
            n_anc = 1 + int(has_empty) + int(has_ws)
            sel, rest = args[0], args[1:n_anc]
            t, operands = args[n_anc], args[n_anc + 1 :]
            ws_flag = list(rest[::-1])  # templates are (sel, flag, ws); branches take (ws, flag, t, *operands)
            q_switch(t, prep_branches, sel)  # PREP(t)
            q_switch(sel, branches, *ws_flag, t, *operands)  # SELECT
            with invert():
                q_switch(t, prep_branches, sel)  # PREP(t)^dagger

        templates = [_qf_template(n_sel)] + ([_qf_template(1)] if has_empty else [])
        templates += [_qf_template(ws_size)] if has_ws else []
        return cls(alpha, templates, unitary, T, J, num_ops=blocks[0].num_ops, is_hermitian=True)

    # -- pytree --------------------------------------------------------------------------------------
    def tree_flatten(self):
        """PyTree flatten for JAX; the static grid ``(T, J)`` travels in ``aux_data``."""
        children, aux_data = super().tree_flatten()
        return children, (*aux_data, self.T, self.J)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """PyTree unflatten for JAX (no re-dilation: the stored unitary is already self-inverse)."""
        *base_aux, T, J = aux_data
        base = BlockEncoding.tree_unflatten(tuple(base_aux), children)
        return cls(base.alpha, base._anc_templates, base.unitary, T, J, num_ops=base.num_ops - 1)

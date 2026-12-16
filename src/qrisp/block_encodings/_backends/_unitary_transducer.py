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

"""Composable unitary feedback transducer backend with rank-one clock unrolling.

Implements:

- Low (arXiv:2610.01125) multiport unitary feedback transducers as a small node
  hierarchy: leaf modules (:class:`_Query`, :class:`_WeightedCayley`,
  :class:`_TimeOrderedChain`, :class:`_Exp`) and lossless/contractive combinators
  (:class:`_Cascade`, :class:`_Parallel`, :class:`_LinearCombination`,
  :class:`_Feedback`), with power-of-two port delays and cost-aware scheduling.
- Chen-Gao-Wang-Zhou (arXiv:2608.06094) time-ordered Cayley chain with the
  O(a + log J) dyadic factorization (arXiv:2608.30629).
- Exact one-step Oblivious Amplitude Amplification (OAA) for near-unitary block
  encodings with ``1 < alpha <= 2`` and centralized error-budget allocation.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings._backends._clocks import analytic_clock
from qrisp.block_encodings.ancilla_layout import _AncillaLayout, _maximum_layout_size, _qf_template
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.block_encoding_linear_combination import _make_lcu_branch
from qrisp.block_encodings.predicates import _is_real
from qrisp.core.gate_application_functions import cx, gphase, h, mcx, p, ry, x, z
from qrisp.environments import control, invert
from qrisp.jasp import jrange, q_switch, qache
from qrisp.qtypes import QuantumBool

_CHAIN_FACTORIZATIONS = ("dyadic", "naive")
_MAX_PLAIN_MCX_CONTROLS = 2  # wider all-zero checks use linear balauca decomposition
_MIN_HORIZON = 2
_BINARY_ARITY = 2
_OAA_ALPHA_MAX = 2.0
_OAA_BUDGET_FACTOR = 0.9  # reserve 10% margin for O(eps^2) robust-OAA terms


# ---------------------------------------------------------------------------------------------------
# Shared data structures, error budget, cost-aware delays, Hermitian embedding, and 1-step OAA
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _PortSpec:
    """Private descriptor for one oracle port of a unitary transducer."""

    block_encoding: BlockEncoding
    coeff: float = 1.0
    delay: int = 1
    adjoint: bool = False
    cost: float | None = None
    indexed: bool = False


@dataclass(frozen=True)
class _ErrorBudget:
    """Error allocation across discretization and clock approximation."""

    eps_disc: float
    eps_clk: float


@dataclass(frozen=True)
class _Regs:
    """Register bundle for one leaf transducer step."""

    is_port: Any
    idx: Any
    idx_port: Any
    workspace: Any
    scratch: list
    k_idx: int
    extra_zeros: tuple = ()
    active_ctrl: Any = None


def _allocate_error_budget(
    eps: float,
    *,
    has_disc: bool = False,
    has_oaa: bool = False,
) -> _ErrorBudget:
    """Split target error ``eps`` across discretization, clock approximation, and OAA margin."""
    total = _check_positive_real(eps, "eps")
    eff = _OAA_BUDGET_FACTOR * total if has_oaa else total
    if has_disc:
        return _ErrorBudget(eps_disc=eff / 2.0, eps_clk=eff / 2.0)
    return _ErrorBudget(eps_disc=0.0, eps_clk=eff)


def _flag_all_zero(qubits: list, flag: QuantumBool, active_ctrl: Any = None) -> None:
    """Toggle ``flag`` iff every qubit in ``qubits`` is 0 (and ``active_ctrl == 1`` if given)."""
    if active_ctrl is None:
        if len(qubits) == 0:
            x(flag)
        elif len(qubits) <= _MAX_PLAIN_MCX_CONTROLS:
            mcx(qubits, flag, ctrl_state=0)
        else:
            mcx(qubits, flag, ctrl_state=0, method="balauca")
        return

    all_bits = [active_ctrl, *qubits]
    x(active_ctrl)
    if len(all_bits) <= _MAX_PLAIN_MCX_CONTROLS:
        mcx(all_bits, flag, ctrl_state=0)
    else:
        mcx(all_bits, flag, ctrl_state=0, method="balauca")
    x(active_ctrl)


def _noop(*_args) -> None:
    pass


def _pad_clock(g: np.ndarray, h_out: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad length-N clock vectors to ``2**k`` slots and left-rotate ``h_out`` by ``N``."""
    N, M = len(g), 1 << k
    g_pad, h_pad = np.zeros(M), np.zeros(M)
    g_pad[:N], h_pad[:N] = g, h_out
    return g_pad, np.roll(h_pad, -N)


def _check_power_of_two_int(value: Any, name: str = "delay", *, minimum: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum or (value & (value - 1)):
        raise ValueError(f"{name} must be a Python int power of two >= {minimum}, but got {value!r}.")
    return value


def _check_positive_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, jax.core.Tracer)) or not _is_real(value):
        raise ValueError(f"{name} must be a finite, positive real number, but got {value!r}.")
    val = float(np.real(value))
    if not (math.isfinite(val) and val > 0):
        raise ValueError(f"{name} must be a finite, positive real number, but got {value!r}.")
    return val


def _make_port_branch(
    be: BlockEncoding,
    layout: _AncillaLayout,
    has_ws: bool,
    phase: float,
    *,
    adjoint: bool = False,
) -> Callable[..., None]:
    """Build one oracle branch applying ``be.unitary`` (or its adjoint) on shared-workspace views."""
    if not adjoint:
        return _make_lcu_branch(be.unitary, layout, has_ws, phase, phase != 0.0)
    inner = be.unitary

    def inv_unitary(*args):
        with invert():
            inner(*args)

    return _make_lcu_branch(inv_unitary, layout, has_ws, phase, phase != 0.0)


def _with_port_prepare(is_port, idx_port, amps: np.ndarray | None, body: Callable[[], None]) -> None:
    """Conjugate ``body`` by controlled ``prepare(idx_port, amps)^dagger`` when ``amps`` is given."""
    if amps is None:
        body()
        return

    def inv_prepare():
        with control(is_port[0]):
            with invert():
                prepare(idx_port, amps)

    inv_prepare()
    body()
    with invert():
        inv_prepare()


def _sub_views(port_idx, port_width: int, sub_width: int):
    """Split a binary sector ``port_idx`` into ``(sub_bit, sub_qv, sub_idx, upper_bits)``."""
    sub_bit = port_idx[sub_width]
    sub_qv = _qf_template(1).construct(reg=port_idx.reg[sub_width : sub_width + 1])
    sub_idx = _qf_template(sub_width).construct(reg=port_idx.reg[:sub_width]) if sub_width else None
    upper = tuple(port_idx[i] for i in range(sub_width + 1, port_width))
    return sub_bit, sub_qv, sub_idx, upper


def _dyadic_w_dagger(  # noqa: PLR0913, PLR0917
    is_port, tap_idx, n_bits: int, eff_ws_bits: list, flags, angles, active_ctrl: Any = None
) -> None:
    """Apply ``W^dagger`` via incremental time-bit flags in O(a + log J) gates."""
    x(is_port)
    _flag_all_zero([is_port[0], *eff_ws_bits], flags[0], active_ctrl)
    x(is_port)
    for ell in range(n_bits):
        if ell:
            mcx([flags[ell - 1][0], tap_idx[ell - 1]], flags[ell][0], ctrl_state="10")
        with control(flags[ell][0]):
            z(tap_idx[ell])
            ry(angles[ell], tap_idx[ell])
    for ell in range(n_bits - 1, 0, -1):
        mcx([flags[ell - 1][0], tap_idx[ell - 1]], flags[ell][0], ctrl_state="10")
    x(is_port)
    _flag_all_zero([is_port[0], *eff_ws_bits], flags[0], active_ctrl)
    x(is_port)


def _dyadic_chain_core(  # noqa: PLR0913, PLR0917
    is_port,
    tap_idx,
    n_bits: int,
    idx_bits: list,
    eff_ws_bits: list,
    ws_bits: list,
    m_in_angles: list[float],
    m_out_angles: list[float],
    rot_angle: float,
    scratch: list,
    active_ctrl: Any = None,
) -> None:
    """Apply ``S^o = W_out Rot(c^J) Phi_P W_in^dagger`` in O(a + log J) gates."""
    zq, flags = scratch[0], scratch[1 : 1 + n_bits]
    _dyadic_w_dagger(is_port, tap_idx, n_bits, eff_ws_bits, flags, m_in_angles, active_ctrl)
    if active_ctrl is None:
        p(np.pi / 2, is_port)
    else:
        with control(active_ctrl):
            p(np.pi / 2, is_port)
    _flag_all_zero(idx_bits + ws_bits, zq, active_ctrl)
    with control(zq):
        ry(rot_angle, is_port)
    _flag_all_zero(idx_bits + ws_bits, zq, active_ctrl)
    with invert():
        _dyadic_w_dagger(is_port, tap_idx, n_bits, eff_ws_bits, flags, m_out_angles, active_ctrl)


def _naive_chain_core(  # noqa: PLR0913, PLR0917
    is_port,
    tap_idx,
    n_bits: int,
    tap_only_bits: list,
    eff_ws_bits: list,
    J: int,
    tap_angle: float,
    zq: QuantumBool,
    active_ctrl: Any = None,
) -> None:
    """Apply naive tap product ``S^o = R_{J-1} ... R_0`` in O(J (a + log J)) gates."""
    previous = 0
    for j in range(J):
        mask = previous ^ j
        for bit in range(n_bits):
            if (mask >> bit) & 1:
                cx(is_port[0], tap_idx[bit])
        previous = j
        _flag_all_zero(tap_only_bits, zq, active_ctrl)
        with control(zq):
            p(np.pi / 2, is_port)
        if eff_ws_bits:
            _flag_all_zero(tap_only_bits, zq, active_ctrl)
            _flag_all_zero(tap_only_bits + eff_ws_bits, zq, active_ctrl)
        with control(zq):
            ry(tap_angle, is_port)
        _flag_all_zero(tap_only_bits + eff_ws_bits, zq, active_ctrl)
    for bit in range(n_bits):
        if (previous >> bit) & 1:
            cx(is_port[0], tap_idx[bit])


def _chain_angles(w: float, n_bits: int, J: int, factorization: str) -> tuple[float, list[float], list[float], float]:
    """Compute tap and dyadic rotation angles for a J-tap Cayley chain with step weight ``w``."""
    c, s = (1 - w / 2) / (1 + w / 2), math.sqrt(2 * w) / (1 + w / 2)
    tap_angle = 2 * math.atan2(s, c)
    if factorization != "dyadic":
        return tap_angle, [], [], 0.0
    if w > 1:
        raise ValueError(f"The dyadic chain needs J >= alpha T (w <= 1), but w = {w}; increase J.")
    powers = [c ** (1 << ell) for ell in range(n_bits)]
    m_in = [2 * math.atan2(1.0, r) for r in powers]
    m_out = [2 * math.atan2(r, 1.0) for r in powers]
    rot_angle = 2 * math.acos(c**J)
    return tap_angle, m_in, m_out, rot_angle


def select_optimal_delays(
    weights: Sequence[float],
    costs: Sequence[float],
    *,
    max_delay: int = 64,
) -> list[int]:
    """Choose power-of-two port delays minimizing ``(sum w_j r_j) * (sum c_j / r_j)`` (Low, 2610.01125)."""
    _check_power_of_two_int(max_delay, "max_delay")
    ws = [_check_positive_real(w, "weight") for w in weights]
    cs = [_check_positive_real(c, "cost") for c in costs]
    if len(ws) != len(cs) or not ws:
        raise ValueError("weights and costs must be non-empty sequences of equal length.")
    raw = [math.sqrt(c / w) for w, c in zip(ws, cs)]
    lo = min(raw)
    return [min(max_delay, 1 << max(0, round(math.log2(ratio / lo)))) for ratio in raw]


def _hermitian_embedding(be: BlockEncoding) -> BlockEncoding:
    r"""Off-diagonal Hermitian embedding :math:`\begin{pmatrix}0 & A \\ A^\dagger & 0\end{pmatrix}`.

    Works for arbitrary non-Hermitian / non-normal block encodings. The prepended 1-qubit
    embedding register becomes the first operand (``num_ops = be.num_ops + 1``).
    """
    inner = be.unitary
    n_anc = be.num_ancs

    def unitary(*args):
        ancs, flag, operands = args[:n_anc], args[n_anc], args[n_anc + 1 :]
        with control(flag[0]):
            inner(*ancs, *operands)
        with control(flag[0], ctrl_state=0):
            with invert():
                inner(*ancs, *operands)
        x(flag)

    return BlockEncoding(be.alpha, list(be._anc_templates), unitary, num_ops=be.num_ops + 1, is_hermitian=True)


def _oaa_one_step(be: BlockEncoding) -> BlockEncoding:
    """Apply exact one-step Oblivious Amplitude Amplification to a near-unitary ``BlockEncoding``.

    Valid for ``1 <= alpha <= 2``. Prepends one attenuation qubit when ``1 < alpha < 2`` so
    the amplified block encoding has exact normalization ``alpha = 1.0`` without needing
    ``operand_prep``.
    """
    alpha = _check_positive_real(be.alpha, "alpha")
    if alpha <= 1.0 + 1e-12:
        return be
    if alpha > _OAA_ALPHA_MAX + 1e-12:
        raise ValueError(f"One-step OAA requires alpha <= 2, but got alpha = {alpha}.")

    needs_atten = not math.isclose(alpha, _OAA_ALPHA_MAX, rel_tol=0.0, abs_tol=1e-12)
    phi = 2.0 * math.acos(min(alpha / _OAA_ALPHA_MAX, 1.0)) if needs_atten else 0.0
    n_inner_anc = be.num_ancs
    inner = be.unitary
    templates = ([_qf_template(1)] if needs_atten else []) + list(be._anc_templates)
    anc_sizes = [int(t.qv_size) for t in templates]

    def u_prime(*args):
        if needs_atten:
            atten, rest = args[0], args[1:]
            inner(*rest)
            ry(phi, atten)
        else:
            inner(*args)

    def oaa_unitary(*args):
        n_total_anc = n_inner_anc + int(needs_atten)
        all_ancs, operands = args[:n_total_anc], args[n_total_anc:]
        anc_qubits = [qv[i] for qv, sz in zip(all_ancs, anc_sizes) for i in range(sz)]
        zq = QuantumBool()

        def reflect_zero():
            _flag_all_zero(anc_qubits, zq)
            z(zq)
            _flag_all_zero(anc_qubits, zq)

        u_prime(*args)
        reflect_zero()
        with invert():
            u_prime(*args)
        reflect_zero()
        u_prime(*args)
        gphase(np.pi, operands[0][0])
        zq.delete()

    return BlockEncoding(1.0, templates, oaa_unitary, num_ops=be.num_ops, is_hermitian=False)


# ---------------------------------------------------------------------------------------------------
# Base class & shared compilation interface
# ---------------------------------------------------------------------------------------------------


class _UnitaryTransducer(ABC):
    """Abstract base for composable unitary (and contractive) feedback transducers.

    Factory constructors:
        :meth:`query`, :meth:`cayley`, :meth:`weighted_cayley`, :meth:`time_ordered`, :meth:`exp`.

    Combinators:
        :meth:`with_delay`, :meth:`cascade` (``@``), :meth:`parallel`,
        :meth:`linear_combination`, :meth:`feedback`.
    """

    num_ops: int
    port_qubits: int
    ws_size: int
    R: int
    b: int
    _scratch_need: int
    ports: tuple[_PortSpec, ...]

    @abstractmethod
    def _apply_system_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, active_ctrl, extra_zeros=()
    ) -> None:
        """Apply system unitary S on ``P_ready (+) L`` gated by single qubit ``active_ctrl``."""

    @abstractmethod
    def _apply_oracles_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, oracle_ctrl, k_mod: int
    ) -> None:
        """Apply due oracle ports gated by single qubit ``oracle_ctrl``."""

    @abstractmethod
    def _apply_delay_shifts_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, operands, scratch, oracle_ctrl
    ) -> None:
        """Advance ring-buffer port delays gated by single qubit ``oracle_ctrl``."""

    @abstractmethod
    def with_delay(self, factor: int) -> _UnitaryTransducer:
        """Return a transducer whose port delays are multiplied by power-of-two ``factor``."""

    @abstractmethod
    def catalyst_weight_bound(self) -> float:
        """Return an upper bound on catalyst weight W."""

    @abstractmethod
    def _compile(self, g: np.ndarray, h_out: np.ndarray, alpha_clk: float, uniform_pow2: bool) -> BlockEncoding:
        """Compile this transducer for the given resolved rank-one clock."""

    # -- compilation entry point ---------------------------------------------------------------------

    def to_block_encoding(
        self,
        N: int | None = None,
        clock: tuple | None = None,
        *,
        eps: float | None = None,
        coherent: bool = False,
    ) -> BlockEncoding:
        """Unroll the transducer over ``N`` rounds, rank-one ``clock=(g, h, alpha)``, or precision ``eps``."""
        if eps is not None and (N is not None or clock is not None):
            raise ValueError("Specify only one of N, clock, or eps.")
        if eps is not None:
            budget = _allocate_error_budget(eps, has_disc=False, has_oaa=coherent)
            clock, _ = analytic_clock(self.catalyst_weight_bound(), budget.eps_clk, coherent=coherent)
        g, h_out, alpha_clk = self._resolve_clock(N, clock)
        uniform_pow2 = clock is None and eps is None and len(g) == (1 << max(1, math.ceil(math.log2(len(g)))))
        be = self._compile(g, h_out, alpha_clk, uniform_pow2)
        return _oaa_one_step(be) if coherent else be

    @staticmethod
    def _resolve_clock(N: int | None, clock: tuple | None) -> tuple[np.ndarray, np.ndarray, float]:
        if clock is None:
            if not (isinstance(N, int) and not isinstance(N, bool) and N >= _MIN_HORIZON):
                raise ValueError(f"N must be a Python int with N >= {_MIN_HORIZON}, but got {N!r}.")
            uniform = np.full(N, 1 / math.sqrt(N))
            return uniform, uniform, 1.0
        g, h_out, alpha_clk = clock
        g, h_out = np.asarray(g, dtype=float), np.asarray(h_out, dtype=float)
        if g.ndim != 1 or g.shape != h_out.shape or len(g) < _MIN_HORIZON:
            raise ValueError("Clock vectors must be one-dimensional, of equal length, and at least 2 long.")
        if not (np.isclose(np.linalg.norm(g), 1) and np.isclose(np.linalg.norm(h_out), 1)):
            raise ValueError("Clock vectors must have unit norm.")
        alpha_clk = float(alpha_clk)
        if not (math.isfinite(alpha_clk) and alpha_clk > 0):
            raise ValueError(f"The clock normalization must be finite and positive, but got {alpha_clk}.")
        return g, h_out, alpha_clk

    # -- factory constructors & combinators ----------------------------------------------------------

    @classmethod
    def query(
        cls,
        block_encoding: BlockEncoding,
        *,
        adjoint: bool = False,
        delay: int = 1,
        cost: float | None = None,
    ) -> _Query:
        """Direct oracle query, ``F(z) = z^r O`` (or ``z^r O^dagger``). Accepts non-Hermitian ports."""
        return _Query(block_encoding, adjoint=adjoint, delay=delay, cost=cost)

    @classmethod
    def cayley(cls, block_encoding: BlockEncoding, *, delay: int = 1, cost: float | None = None) -> _WeightedCayley:
        """Cayley junction on one Hermitian port, ``F(1) = (I - iA/alpha)(I + iA/alpha)^{-1}``."""
        return _WeightedCayley([(1.0, block_encoding)], delays=[delay], costs=[cost])

    @classmethod
    def weighted_cayley(
        cls,
        terms: Sequence | BlockEncoding,
        delays: Sequence | None = None,
        *,
        costs: Sequence[float | None] | None = None,
    ) -> _WeightedCayley:
        """Weighted Cayley junction over ``(coeff, BlockEncoding)`` terms with optional power-of-2 ``delays``."""
        if isinstance(terms, BlockEncoding):
            terms = terms._get_lcu_terms()
        return _WeightedCayley(terms, delays=delays, costs=costs)

    @classmethod
    def time_ordered(cls, ham_t, factorization: str = "dyadic") -> _TimeOrderedChain:
        """Time-ordered Cayley chain on one indexed HAM-T port (``factorization``: ``'dyadic'`` or ``'naive'``)."""
        return _TimeOrderedChain(ham_t, factorization=factorization)

    @classmethod
    def exp(  # noqa: PLR0913
        cls,
        terms: Sequence | BlockEncoding,
        t: float,
        *,
        steps: int | None = None,
        eps: float = 1e-3,
        delays: Sequence | None = None,
        costs: Sequence[float | None] | None = None,
        factorization: str = "dyadic",
    ) -> _Exp:
        """Static Hamiltonian exponential ``exp(-i t H)`` via J-tap Cayley chain with optional port delays."""
        if isinstance(terms, BlockEncoding):
            terms = terms._get_lcu_terms()
        return _Exp(terms, t, steps=steps, eps=eps, delays=delays, costs=costs, factorization=factorization)

    @classmethod
    def cascade(cls, *transducers: _UnitaryTransducer) -> _UnitaryTransducer:
        """Lossless series composition: ``cascade(T_left, T_right)`` realizes ``F_left(z) @ F_right(z)``."""
        if not transducers:
            raise ValueError("cascade requires at least one transducer.")
        if not all(isinstance(t, _UnitaryTransducer) for t in transducers):
            raise TypeError("All cascade arguments must be _UnitaryTransducer instances.")
        acc = transducers[-1]
        for left in reversed(transducers[:-1]):
            acc = _cascade_pair(left, acc)
        return acc

    def __matmul__(self, other: _UnitaryTransducer) -> _UnitaryTransducer:
        """Compose ``self`` after ``other`` in circuit order (transfer function ``F_self @ F_other``)."""
        if not isinstance(other, _UnitaryTransducer):
            return NotImplemented
        return _UnitaryTransducer.cascade(self, other)

    @classmethod
    def parallel(cls, *transducers: _UnitaryTransducer) -> _UnitaryTransducer:
        """Lossless direct sum ``diag(F_0, ..., F_{K-1})`` indexed by a prepended channel operand."""
        if not transducers:
            raise ValueError("parallel requires at least one transducer.")
        if not all(isinstance(t, _UnitaryTransducer) for t in transducers):
            raise TypeError("All parallel arguments must be _UnitaryTransducer instances.")
        return transducers[0] if len(transducers) == 1 else _Parallel(tuple(transducers))

    @classmethod
    def linear_combination(
        cls,
        weights: Sequence[float],
        transducers: Sequence[_UnitaryTransducer],
    ) -> _UnitaryTransducer:
        """Closed single-clock linear combination ``sum_k w_k F_k(z)`` composable under ``@`` and ``with_delay``."""
        return _LinearCombination.from_terms(weights, transducers)

    @classmethod
    def feedback(
        cls,
        router_unitary: Callable[..., None],
        inner: _UnitaryTransducer,
        *,
        feedback_oracle: BlockEncoding | None = None,
        feedback_delay: int = 1,
        catalyst_bound: float | None = None,
    ) -> _Feedback:
        r"""Lossless Redheffer star product :math:`M \star F_{\text{inner}}`."""
        return _Feedback(
            router_unitary,
            inner,
            feedback_oracle=feedback_oracle,
            feedback_delay=feedback_delay,
            catalyst_bound=catalyst_bound,
        )


# ---------------------------------------------------------------------------------------------------
# Leaf nodes (fast-path multiplexed (is_port, idx, workspace) compilation)
# ---------------------------------------------------------------------------------------------------


class _LeafTransducer(_UnitaryTransducer):
    """Base for leaf transducers compiling via the qubit-optimal multiplexed ``(is_port, idx, ws)`` lift."""

    def __init__(  # noqa: PLR0913
        self,
        terms: Sequence,
        delays: Sequence | None,
        *,
        require_hermitian: bool,
        adjoint: bool = False,
        costs: Sequence[float | None] | None = None,
        indexed: bool = False,
        tap_bits: int = 0,
    ) -> None:
        terms = list(terms)
        if not terms:
            raise ValueError("At least one port is required.")
        delays_list = [1] * len(terms) if delays is None else list(delays)
        if len(delays_list) != len(terms):
            raise ValueError(f"Got {len(delays_list)} delays for {len(terms)} ports.")
        for r in delays_list:
            if not isinstance(r, int) or isinstance(r, bool) or r < 1 or (r & (r - 1)):
                raise ValueError(f"Port delays must be Python int powers of two, but got {delays_list}.")
        if len({be.num_ops for _, be in terms}) != 1:
            raise ValueError("All ports must act on the same number of operands.")

        weights, phases = _validate_port_weights(terms, require_hermitian=require_hermitian)
        layouts = [_AncillaLayout.from_templates(be._anc_templates) for _, be in terms]
        if not all(layout.has_static_sizes for layout in layouts):
            raise NotImplementedError("Transducer ports must have static ancilla sizes.")

        if costs is None:
            cost_list: list[float | None] = [None] * len(terms)
        else:
            cost_list = list(costs)
            if len(cost_list) != len(terms):
                raise ValueError(f"Got {len(cost_list)} costs for {len(terms)} ports.")
            for c in cost_list:
                if c is not None:
                    _check_positive_real(c, "cost")

        self.terms = terms
        self.Lambda = float(sum(weights))
        self.weights = np.array(weights) / self.Lambda
        self.phases = phases
        self.layouts = layouts
        self.m = len(terms)
        self.p = math.ceil(math.log2(self.m)) if self.m > 1 else 0
        self.m_pad = 1 << self.p
        self.ws_size = int(_maximum_layout_size(layouts))
        self.num_ops = terms[0][1].num_ops
        self.indexed = indexed
        self.adjoint = bool(adjoint)
        self.delays = delays_list
        self.R = max(delays_list)
        self.b = self.R.bit_length() - 1
        self.tap_bits = tap_bits
        self.port_qubits = tap_bits + self.p + self.b
        self.ports = tuple(
            _PortSpec(be, float(c), r, adjoint=self.adjoint, cost=cost, indexed=indexed)
            for (c, be), r, cost in zip(terms, delays_list, cost_list)
        )

    @abstractmethod
    def _leaf_system(self, regs: _Regs) -> None:
        """Apply this leaf's system matrix S on ready states (gated by ``regs.active_ctrl``)."""

    def _port_amplitudes(self) -> np.ndarray | None:
        if self.m <= 1:
            return None
        amps = np.zeros(self.m_pad)
        amps[: self.m] = np.sqrt(self.weights)
        return amps

    def _leaf_port_view(self, idx, k_idx: int):
        if self.p == 0:
            return None
        if self.tap_bits == 0 and self.p == k_idx:
            return idx
        return _qf_template(self.p).construct(reg=idx.reg[self.tap_bits : self.tap_bits + self.p])

    def _dispatch_port(self, ctrl_qubit, idx_port, branches: list, *args) -> None:
        with control(ctrl_qubit):
            if self.m == 1:
                branches[0](*args)
            else:
                q_switch(idx_port, branches, *args)

    def _leaf_oracles(self, regs: _Regs, operands, scheduled: Sequence[bool]) -> None:
        if not any(scheduled):
            return
        has_ws = regs.workspace is not None
        branches = [
            _make_port_branch(be, layout, has_ws, phase, adjoint=self.adjoint) if due else _noop
            for (_, be), layout, phase, due in zip(self.terms, self.layouts, self.phases, scheduled)
        ]
        args = ([regs.workspace] if has_ws else []) + ([regs.idx_port] if self.indexed else []) + list(operands)
        ctrl = regs.is_port[0] if regs.active_ctrl is None else regs.active_ctrl
        self._dispatch_port(ctrl, regs.idx_port, branches, *args)

    def _leaf_shift_delays(self, regs: _Regs) -> None:
        delay_offset = self.tap_bits + self.p

        def shifter(r: int):
            b_j = r.bit_length() - 1
            if b_j == 0:
                return _noop

            def shift(idx_arg):
                slot = _qf_template(b_j).construct(reg=idx_arg.reg[delay_offset : delay_offset + b_j])
                slot -= 1

            return shift

        branches = [shifter(r) for r in self.delays]
        ctrl = regs.is_port[0] if regs.active_ctrl is None else regs.active_ctrl
        self._dispatch_port(ctrl, regs.idx_port, branches, regs.idx)

    def _leaf_system_on_ready(self, regs: _Regs) -> None:
        if self.b == 0:
            self._leaf_system(regs)
            return
        slot_zero, ready_ctrl = regs.scratch[-2], regs.scratch[-1]
        delay_offset = self.tap_bits + self.p
        delay_bits = [regs.idx[i] for i in range(delay_offset, delay_offset + self.b)]
        act = regs.active_ctrl

        _flag_all_zero(delay_bits, slot_zero)
        if act is None:
            x(ready_ctrl)
            mcx([regs.is_port[0], slot_zero[0]], ready_ctrl[0], ctrl_state="10")
        else:
            cx(act, ready_ctrl[0])
            mcx([act, regs.is_port[0], slot_zero[0]], ready_ctrl[0], ctrl_state="110")

        ready_regs = _Regs(
            regs.is_port,
            regs.idx,
            regs.idx_port,
            regs.workspace,
            regs.scratch[:-2],
            regs.k_idx,
            regs.extra_zeros,
            ready_ctrl[0],
        )
        self._leaf_system(ready_regs)

        if act is None:
            mcx([regs.is_port[0], slot_zero[0]], ready_ctrl[0], ctrl_state="10")
            x(ready_ctrl)
        else:
            mcx([act, regs.is_port[0], slot_zero[0]], ready_ctrl[0], ctrl_state="110")
            cx(act, ready_ctrl[0])
        _flag_all_zero(delay_bits, slot_zero)

    def _ws_view(self, ws, ws_width: int):
        if self.ws_size == 0:
            return None
        return ws if ws_width == self.ws_size else _qf_template(self.ws_size).construct(reg=ws.reg[: self.ws_size])

    def _apply_system_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, active_ctrl, extra_zeros=()
    ) -> None:
        idx_port = self._leaf_port_view(port_idx, port_width) if port_idx is not None else None
        ws_extra = (
            tuple(ws[i] for i in range(self.ws_size, ws_width)) if (ws is not None and ws_width > self.ws_size) else ()
        )
        regs = _Regs(
            is_port,
            port_idx,
            idx_port,
            self._ws_view(ws, ws_width),
            scratch[: self._scratch_need],
            port_width,
            extra_zeros + ws_extra,
            active_ctrl,
        )
        self._leaf_system_on_ready(regs)

    def _apply_oracles_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, oracle_ctrl, k_mod: int
    ) -> None:
        scheduled = [k_mod % r == r - 1 for r in self.delays]
        if not any(scheduled):
            return
        idx_port = self._leaf_port_view(port_idx, port_width) if port_idx is not None else None
        regs = _Regs(
            is_port, port_idx, idx_port, self._ws_view(ws, ws_width), [], port_width, active_ctrl=oracle_ctrl
        )
        self._leaf_oracles(regs, operands, scheduled)

    def _apply_delay_shifts_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, operands, scratch, oracle_ctrl
    ) -> None:
        if self.b == 0:
            return
        idx_port = self._leaf_port_view(port_idx, port_width) if port_idx is not None else None
        regs = _Regs(is_port, port_idx, idx_port, None, [], port_width, active_ctrl=oracle_ctrl)
        self._leaf_shift_delays(regs)

    def _compile(self, g: np.ndarray, h_out: np.ndarray, alpha_clk: float, uniform_pow2: bool) -> BlockEncoding:
        """Fast-path multiplexed ``(is_port, idx, workspace)`` lowering."""
        N = len(g)
        k = max(1, math.ceil(math.log2(N)))
        g_pad, h_circ = _pad_clock(g, h_out, k)
        ws_size, R, b = self.ws_size, self.R, self.b
        k_idx = max(k, self.port_qubits)
        n_scratch = self._scratch_need

        def split(args):
            return (args[0], args[1], args[2], args[3:]) if ws_size else (args[0], args[1], None, args[2:])

        def clk_view(idx):
            return idx if k == k_idx else _qf_template(k).construct(reg=idx.reg[:k])

        def step(is_port, idx, workspace, scratch, operands, k_mod: int, oracles: bool):  # noqa: PLR0913, PLR0917
            regs = _Regs(is_port, idx, self._leaf_port_view(idx, k_idx), workspace, scratch, k_idx)
            self._leaf_system_on_ready(regs)
            if oracles:
                self._leaf_oracles(regs, operands, [k_mod % r == r - 1 for r in self.delays])
            idx_clk = clk_view(idx)
            with control(is_port[0], ctrl_state=0):
                idx_clk -= 1
            if b and oracles:
                self._leaf_shift_delays(regs)

        @qache
        def macro_round(*args):
            core, scratch = args[:-n_scratch], args[-n_scratch:]
            is_port, idx, workspace, operands = split(core)
            for k_mod in range(R):
                step(is_port, idx, workspace, scratch, operands, k_mod, True)

        def unitary(*args):
            is_port, idx, workspace, operands = split(args)
            idx_clk = clk_view(idx)
            scratch = [QuantumBool() for _ in range(n_scratch)]
            if uniform_pow2:
                h(idx_clk)
            else:
                prepare(idx_clk, g_pad)
            for _ in jrange((N - 1) // R):
                macro_round(*args, *scratch)
            for k_mod in range((N - 1) % R):
                step(is_port, idx, workspace, scratch, operands, k_mod, True)
            step(is_port, idx, workspace, scratch, operands, (N - 1) % R, False)
            if uniform_pow2:
                h(idx_clk)
            else:
                with invert():
                    prepare(idx_clk, h_circ)
            for flag in scratch:
                flag.delete()

        ancillas = [_qf_template(1), _qf_template(k_idx)] + ([_qf_template(ws_size)] if ws_size else [])
        return BlockEncoding(alpha_clk, ancillas, unitary, num_ops=self.num_ops, is_hermitian=False)


def _validate_port_weights(terms: list, *, require_hermitian: bool) -> tuple[list[float], list[float]]:
    weights, phases = [], []
    for c, be in terms:
        if not isinstance(be, BlockEncoding):
            raise TypeError(f"Expected a BlockEncoding port, but got {type(be).__name__}.")
        if require_hermitian and not be.is_hermitian:
            raise NotImplementedError("Hermitian (self-inverse) block encoding required.")
        eff = c * be.alpha
        if isinstance(eff, jax.core.Tracer) or not _is_real(eff):
            raise NotImplementedError("Transducer ports require real, static coefficients.")
        eff = float(np.real(eff))
        if eff == 0:
            raise ValueError("Port coefficients must be nonzero.")
        weights.append(abs(eff))
        phases.append(0.0 if eff > 0 else np.pi)
    return weights, phases


class _Query(_LeafTransducer):
    """Direct oracle query ``F(z) = z^r O`` (or ``z^r O^dagger``), allowing non-Hermitian ports."""

    def __init__(
        self,
        block_encoding: BlockEncoding,
        *,
        adjoint: bool = False,
        delay: int = 1,
        cost: float | None = None,
    ) -> None:
        super().__init__(
            [(1.0, block_encoding)], [delay], require_hermitian=False, adjoint=adjoint, costs=[cost]
        )
        self._scratch_need = 1 if self.b == 0 else 3

    def _leaf_system(self, regs: _Regs) -> None:
        zero_bits = (
            [regs.idx[i] for i in range(regs.k_idx)]
            + list(regs.extra_zeros)
            + ([regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else [])
        )
        zq = regs.scratch[0]
        _flag_all_zero(zero_bits, zq, regs.active_ctrl)
        with control(zq):
            x(regs.is_port)
        _flag_all_zero(zero_bits, zq, regs.active_ctrl)

    def with_delay(self, factor: int) -> _Query:
        r = _check_power_of_two_int(factor, "delay factor")
        return self if r == 1 else _Query(
            self.terms[0][1], adjoint=self.adjoint, delay=self.delays[0] * r, cost=self.ports[0].cost
        )

    def catalyst_weight_bound(self) -> float:
        return float(self.delays[0])


class _WeightedCayley(_LeafTransducer):
    """Weighted Cayley junction ``F(1) = (I - iY)(I + iY)^{-1}`` over Hermitian ports."""

    def __init__(
        self,
        terms: Sequence,
        delays: Sequence | None = None,
        *,
        costs: Sequence[float | None] | None = None,
    ) -> None:
        super().__init__(terms, delays, require_hermitian=True, costs=costs)
        self._scratch_need = 1 if self.b == 0 else 3

    def _leaf_system(self, regs: _Regs) -> None:
        zero_bits = (
            [regs.idx[i] for i in range(regs.k_idx)]
            + list(regs.extra_zeros)
            + ([regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else [])
        )
        zq, act = regs.scratch[0], regs.active_ctrl

        def core():
            if act is None:
                p(np.pi / 2, regs.is_port)
            else:
                with control(act):
                    p(np.pi / 2, regs.is_port)
            _flag_all_zero(zero_bits, zq, act)
            with control(zq):
                z(regs.is_port)
                x(regs.is_port)
            _flag_all_zero(zero_bits, zq, act)

        _with_port_prepare(regs.is_port, regs.idx_port, self._port_amplitudes(), core)

    def with_delay(self, factor: int) -> _WeightedCayley:
        r = _check_power_of_two_int(factor, "delay factor")
        if r == 1:
            return self
        return _WeightedCayley(self.terms, [d * r for d in self.delays], costs=[pt.cost for pt in self.ports])

    def catalyst_weight_bound(self) -> float:
        return float(2.0 * sum(w * r for w, r in zip(self.weights, self.delays)))


class _TimeOrderedChain(_LeafTransducer):
    """Time-ordered Cayley chain on one indexed HAM-T port (dyadic O(a + log J) or naive O(J))."""

    def __init__(self, ham_t, factorization: str = "dyadic") -> None:
        from qrisp.block_encodings.time_indexed import TimeIndexedBlockEncoding  # noqa: PLC0415

        if not isinstance(ham_t, TimeIndexedBlockEncoding):
            raise TypeError("The time-ordered chain needs a TimeIndexedBlockEncoding (HAM-T) port.")
        if factorization not in _CHAIN_FACTORIZATIONS:
            raise ValueError(f"Unknown chain factorization {factorization!r}; use one of {_CHAIN_FACTORIZATIONS}.")
        super().__init__([(1.0, ham_t)], [1], require_hermitian=True, indexed=True)
        self.factorization = factorization
        self.J = ham_t.J
        self.p = ham_t.time_qubits
        self.m_pad = self.J
        self.num_ops = ham_t.num_system_ops
        self.port_qubits = self.p
        self.w = ham_t.alpha * ham_t.T / ham_t.J
        self.tap_angle, self.m_in_angles, self.m_out_angles, self.rot_angle = _chain_angles(
            self.w, self.p, self.J, factorization
        )
        self._scratch_need = 1 + self.p if factorization == "dyadic" else 1

    def _leaf_system(self, regs: _Regs) -> None:
        idx_bits = [regs.idx[i] for i in range(regs.k_idx)] + list(regs.extra_zeros)
        ws_bits = [regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else []
        if self.factorization == "dyadic":
            _dyadic_chain_core(
                regs.is_port,
                regs.idx,
                self.p,
                idx_bits,
                ws_bits,
                ws_bits,
                self.m_in_angles,
                self.m_out_angles,
                self.rot_angle,
                regs.scratch,
                regs.active_ctrl,
            )
        else:
            _naive_chain_core(
                regs.is_port,
                regs.idx,
                self.p,
                idx_bits,
                ws_bits,
                self.J,
                self.tap_angle,
                regs.scratch[0],
                regs.active_ctrl,
            )

    def with_delay(self, factor: int) -> _TimeOrderedChain:
        r = _check_power_of_two_int(factor, "delay factor")
        if r == 1:
            return self
        raise NotImplementedError("Port delays are not supported on the time-ordered chain.")

    def catalyst_weight_bound(self) -> float:
        ham_t = self.terms[0][1]
        return float(ham_t.alpha * ham_t.T)


class _Exp(_LeafTransducer):
    """Static Hamiltonian exponential ``exp(-i t H)`` via J-tap Cayley chain with optional port delays."""

    def __init__(  # noqa: PLR0913
        self,
        terms: Sequence,
        t: float,
        *,
        steps: int | None = None,
        eps: float = 1e-3,
        delays: Sequence | None = None,
        costs: Sequence[float | None] | None = None,
        factorization: str = "dyadic",
    ) -> None:
        if factorization not in _CHAIN_FACTORIZATIONS:
            raise ValueError(f"Unknown chain factorization {factorization!r}; use one of {_CHAIN_FACTORIZATIONS}.")
        T = _check_positive_real(t, "t")
        terms_list = list(terms)
        weights, _ = _validate_port_weights(terms_list, require_hermitian=True)
        Lambda = float(sum(weights))
        if steps is None:
            budget = _allocate_error_budget(eps, has_disc=True)
            J = _MIN_HORIZON
            while Lambda * T / J > 1.0 or (Lambda * T) ** 3 / (12.0 * J**2) > budget.eps_disc:
                J *= 2
        else:
            J = _check_power_of_two_int(steps, "exp steps J", minimum=_MIN_HORIZON)
        tap_bits = J.bit_length() - 1
        super().__init__(terms_list, delays, require_hermitian=True, costs=costs, tap_bits=tap_bits)
        self.factorization = factorization
        self.exp_time = T
        self.J = J
        self.w = self.Lambda * T / J
        self.tap_angle, self.m_in_angles, self.m_out_angles, self.rot_angle = _chain_angles(
            self.w, tap_bits, J, factorization
        )
        base_scratch = 1 + tap_bits if factorization == "dyadic" else 1
        self._scratch_need = base_scratch + (2 if self.b > 0 else 0)

    def _leaf_system(self, regs: _Regs) -> None:
        idx_bits = [regs.idx[i] for i in range(regs.k_idx)] + list(regs.extra_zeros)
        port_bits = [regs.idx[i] for i in range(self.tap_bits, self.tap_bits + self.p)]
        ws_bits = [regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else []
        eff_ws_bits = port_bits + ws_bits

        def core():
            if self.factorization == "dyadic":
                _dyadic_chain_core(
                    regs.is_port,
                    regs.idx,
                    self.tap_bits,
                    idx_bits,
                    eff_ws_bits,
                    ws_bits,
                    self.m_in_angles,
                    self.m_out_angles,
                    self.rot_angle,
                    regs.scratch,
                    regs.active_ctrl,
                )
            else:
                tap_only = (
                    [regs.idx[i] for i in range(self.tap_bits)]
                    + [regs.idx[i] for i in range(self.tap_bits + self.p, regs.k_idx)]
                    + list(regs.extra_zeros)
                )
                _naive_chain_core(
                    regs.is_port,
                    regs.idx,
                    self.tap_bits,
                    tap_only,
                    eff_ws_bits,
                    self.J,
                    self.tap_angle,
                    regs.scratch[0],
                    regs.active_ctrl,
                )

        _with_port_prepare(regs.is_port, regs.idx_port, self._port_amplitudes(), core)

    def with_delay(self, factor: int) -> _Exp:
        r = _check_power_of_two_int(factor, "delay factor")
        if r == 1:
            return self
        return _Exp(
            self.terms,
            self.exp_time,
            steps=self.J,
            delays=[d * r for d in self.delays],
            costs=[pt.cost for pt in self.ports],
            factorization=self.factorization,
        )

    def catalyst_weight_bound(self) -> float:
        return float(self.Lambda * self.exp_time * sum(w * r for w, r in zip(self.weights, self.delays)))


# ---------------------------------------------------------------------------------------------------
# Composed lossless & contractive nodes (orthogonal (is_port, clk, port_idx, ws) lowering)
# ---------------------------------------------------------------------------------------------------


class _ComposedTransducer(_UnitaryTransducer):
    """Base for composed transducers compiling via the orthogonal ``(is_port, clk, port_idx, ws)`` lift."""

    def _compile(self, g: np.ndarray, h_out: np.ndarray, alpha_clk: float, uniform_pow2: bool) -> BlockEncoding:
        N = len(g)
        k = max(1, math.ceil(math.log2(N)))
        g_pad, h_circ = _pad_clock(g, h_out, k)
        port_q, ws_size, R, b = self.port_qubits, self.ws_size, self.R, self.b
        n_scratch = 1 + self._scratch_need

        def split_composed(args):
            pos = 2
            is_port, clk = args[0], args[1]
            port_idx = args[pos] if port_q else None
            pos += int(port_q > 0)
            ws = args[pos] if ws_size else None
            pos += int(ws_size > 0)
            return is_port, clk, port_idx, ws, args[pos:]

        def step(is_port, clk, port_idx, ws, scratch, operands, k_mod: int, oracles: bool):  # noqa: PLR0913, PLR0917
            clk_zero, tree_scratch = scratch[0], scratch[1:]
            clk_bits = [clk[i] for i in range(k)]
            _flag_all_zero(clk_bits, clk_zero)
            self._apply_system_active(is_port, port_idx, port_q, ws, ws_size, operands, tree_scratch, clk_zero[0])
            _flag_all_zero(clk_bits, clk_zero)
            if oracles:
                self._apply_oracles_active(
                    is_port, port_idx, port_q, ws, ws_size, operands, tree_scratch, is_port[0], k_mod
                )
            with control(is_port[0], ctrl_state=0):
                clk -= 1
            if b and oracles:
                self._apply_delay_shifts_active(is_port, port_idx, port_q, operands, tree_scratch, is_port[0])

        @qache
        def macro_round(*args):
            core, scratch = args[:-n_scratch], args[-n_scratch:]
            is_port, clk, port_idx, ws, operands = split_composed(core)
            for k_mod in range(R):
                step(is_port, clk, port_idx, ws, scratch, operands, k_mod, True)

        def unitary(*args):
            is_port, clk, port_idx, ws, operands = split_composed(args)
            scratch = [QuantumBool() for _ in range(n_scratch)]
            if uniform_pow2:
                h(clk)
            else:
                prepare(clk, g_pad)
            for _ in jrange((N - 1) // R):
                macro_round(*args, *scratch)
            for k_mod in range((N - 1) % R):
                step(is_port, clk, port_idx, ws, scratch, operands, k_mod, True)
            step(is_port, clk, port_idx, ws, scratch, operands, (N - 1) % R, False)
            if uniform_pow2:
                h(clk)
            else:
                with invert():
                    prepare(clk, h_circ)
            for flag in scratch:
                flag.delete()

        ancillas = (
            [_qf_template(1), _qf_template(k)]
            + ([_qf_template(port_q)] if port_q else [])
            + ([_qf_template(ws_size)] if ws_size else [])
        )
        return BlockEncoding(alpha_clk, ancillas, unitary, num_ops=self.num_ops, is_hermitian=False)


class _Cascade(_ComposedTransducer):
    """Binary lossless series composition ``F_left(z) @ F_right(z)`` (``right`` runs first)."""

    def __init__(self, left: _UnitaryTransducer, right: _UnitaryTransducer) -> None:
        if left.num_ops != right.num_ops:
            raise ValueError(f"Operand count mismatch in cascade: {left.num_ops} vs {right.num_ops}.")
        self.left = left
        self.right = right
        self.num_ops = left.num_ops
        self._sub_width = max(left.port_qubits, right.port_qubits)
        self.port_qubits = 1 + self._sub_width
        self.ws_size = max(left.ws_size, right.ws_size)
        self.R = max(left.R, right.R)
        self.b = self.R.bit_length() - 1
        self._scratch_need = 1 + max(left._scratch_need, right._scratch_need)
        self.ports = right.ports + left.ports

    def _apply_system_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, active_ctrl, extra_zeros=()
    ) -> None:
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        sub_bit, _, sub_idx, upper = _sub_views(port_idx, port_width, self._sub_width)
        sub_extra = extra_zeros + upper

        mcx([active_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
        self.right._apply_system_active(
            is_port, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], sub_extra
        )
        mcx([active_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")

        cx(is_port[0], sub_bit)
        mcx([active_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
        self.left._apply_system_active(
            is_port, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], sub_extra
        )
        mcx([active_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
        cx(is_port[0], sub_bit)

    def _apply_oracles_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, oracle_ctrl, k_mod: int
    ) -> None:
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        sub_bit, _, sub_idx, _ = _sub_views(port_idx, port_width, self._sub_width)
        for state, child in (("10", self.right), ("11", self.left)):
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state=state)
            child._apply_oracles_active(
                is_port, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], k_mod
            )
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state=state)

    def _apply_delay_shifts_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, operands, scratch, oracle_ctrl
    ) -> None:
        if self.b == 0:
            return
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        sub_bit, _, sub_idx, _ = _sub_views(port_idx, port_width, self._sub_width)
        for state, child in (("10", self.right), ("11", self.left)):
            if child.b:
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state=state)
                child._apply_delay_shifts_active(
                    is_port, sub_idx, self._sub_width, operands, child_scratch, child_ctrl[0]
                )
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state=state)

    def with_delay(self, factor: int) -> _Cascade:
        r = _check_power_of_two_int(factor, "delay factor")
        return self if r == 1 else _Cascade(self.left.with_delay(r), self.right.with_delay(r))

    def catalyst_weight_bound(self) -> float:
        return self.left.catalyst_weight_bound() + self.right.catalyst_weight_bound()


class _Parallel(_ComposedTransducer):
    """Lossless direct sum ``diag(F_0, ..., F_{K-1})`` on a prepended channel operand."""

    def __init__(self, children: tuple[_UnitaryTransducer, ...]) -> None:
        if len(children) < _BINARY_ARITY:
            raise ValueError("parallel requires at least two child transducers.")
        if len({ch.num_ops for ch in children}) != 1:
            raise ValueError("All transducers in parallel must act on the same number of operands.")
        self.children = children
        self._channel_bits = math.ceil(math.log2(len(children)))
        self.num_ops = children[0].num_ops + 1
        self.port_qubits = max(ch.port_qubits for ch in children)
        self.ws_size = max(ch.ws_size for ch in children)
        self.R = max(ch.R for ch in children)
        self.b = self.R.bit_length() - 1
        self._scratch_need = 1 + max(ch._scratch_need for ch in children)
        self.ports = tuple(pt for ch in children for pt in ch.ports)

    def _dispatch_children(self, ch, ctrl, child_ctrl, body: Callable[[_UnitaryTransducer], None]) -> None:
        ch_bits = [ch[i] for i in range(self._channel_bits)]
        for idx, child in enumerate(self.children):
            toggled = [ch_bits[b] for b in range(self._channel_bits) if (idx >> b) & 1]
            for qb in toggled:
                x(qb)
            _flag_all_zero(ch_bits, child_ctrl, ctrl)
            body(child)
            _flag_all_zero(ch_bits, child_ctrl, ctrl)
            for qb in toggled:
                x(qb)

    def _apply_system_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, active_ctrl, extra_zeros=()
    ) -> None:
        ch, inner_ops = operands[0], operands[1:]
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        self._dispatch_children(
            ch,
            active_ctrl,
            child_ctrl,
            lambda c: c._apply_system_active(
                is_port, port_idx, port_width, ws, ws_width, inner_ops, child_scratch, child_ctrl[0], extra_zeros
            ),
        )

    def _apply_oracles_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, oracle_ctrl, k_mod: int
    ) -> None:
        ch, inner_ops = operands[0], operands[1:]
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        self._dispatch_children(
            ch,
            oracle_ctrl,
            child_ctrl,
            lambda c: c._apply_oracles_active(
                is_port, port_idx, port_width, ws, ws_width, inner_ops, child_scratch, child_ctrl[0], k_mod
            ),
        )

    def _apply_delay_shifts_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, operands, scratch, oracle_ctrl
    ) -> None:
        if self.b == 0:
            return
        ch, inner_ops = operands[0], operands[1:]
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        self._dispatch_children(
            ch,
            oracle_ctrl,
            child_ctrl,
            lambda c: c._apply_delay_shifts_active(
                is_port, port_idx, port_width, inner_ops, child_scratch, child_ctrl[0]
            )
            if c.b
            else None,
        )

    def with_delay(self, factor: int) -> _Parallel:
        r = _check_power_of_two_int(factor, "delay factor")
        return self if r == 1 else _Parallel(tuple(c.with_delay(r) for c in self.children))

    def catalyst_weight_bound(self) -> float:
        return max(c.catalyst_weight_bound() for c in self.children)


class _Feedback(_ComposedTransducer):
    r"""Lossless 2-port Redheffer star product :math:`M \star F_{\text{inner}}`."""

    def __init__(
        self,
        router_unitary: Callable[..., None],
        inner: _UnitaryTransducer,
        *,
        feedback_oracle: BlockEncoding | None = None,
        feedback_delay: int = 1,
        catalyst_bound: float | None = None,
    ) -> None:
        if not callable(router_unitary):
            raise TypeError("router_unitary must be callable with signature (fb_bit, *operands).")
        if not isinstance(inner, _UnitaryTransducer):
            raise TypeError(f"inner must be a _UnitaryTransducer, got {type(inner).__name__}.")
        _check_power_of_two_int(feedback_delay, "feedback_delay")
        self.router_unitary = router_unitary
        self.inner = inner
        self.feedback_oracle = feedback_oracle
        self.feedback_delay = feedback_delay
        self._catalyst_override = (
            None if catalyst_bound is None else _check_positive_real(catalyst_bound, "catalyst_bound")
        )
        self.num_ops = inner.num_ops
        self._fb_b = feedback_delay.bit_length() - 1
        if feedback_oracle is not None:
            if not isinstance(feedback_oracle, BlockEncoding):
                raise TypeError(f"feedback_oracle must be a BlockEncoding, got {type(feedback_oracle).__name__}.")
            if feedback_oracle.num_ops != inner.num_ops:
                raise ValueError("feedback_oracle operand count must match the inner transducer.")
            fb_layout = _AncillaLayout.from_templates(feedback_oracle._anc_templates)
            if not fb_layout.has_static_sizes:
                raise NotImplementedError("feedback_oracle must have static ancilla sizes.")
            self._fb_layout: _AncillaLayout | None = fb_layout
            fb_ws = int(fb_layout.total_size)
            fb_ports = (_PortSpec(feedback_oracle, 1.0, feedback_delay),)
        else:
            self._fb_layout = None
            fb_ws = 0
            fb_ports = ()
        self._sub_width = max(inner.port_qubits, self._fb_b)
        self.port_qubits = 1 + self._sub_width
        self.ws_size = max(inner.ws_size, fb_ws)
        self.R = max(inner.R, feedback_delay)
        self.b = self.R.bit_length() - 1
        self._scratch_need = 1 + inner._scratch_need
        self.ports = fb_ports + inner.ports

    def _apply_system_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, active_ctrl, extra_zeros=()
    ) -> None:
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        sub_bit, sub_qv, sub_idx, upper = _sub_views(port_idx, port_width, self._sub_width)
        all_zero_bits = (
            [sub_bit]
            + [port_idx[i] for i in range(self._sub_width)]
            + list(upper)
            + list(extra_zeros)
            + ([ws[i] for i in range(ws_width)] if ws is not None else [])
        )
        _flag_all_zero(all_zero_bits, child_ctrl, active_ctrl)
        with control(child_ctrl[0]):
            self.router_unitary(is_port, *operands)
        _flag_all_zero(all_zero_bits, child_ctrl, active_ctrl)

        mcx([active_ctrl, is_port[0]], child_ctrl[0], ctrl_state="11")
        self.inner._apply_system_active(
            sub_qv, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], extra_zeros + upper
        )
        mcx([active_ctrl, is_port[0]], child_ctrl[0], ctrl_state="11")

    def _apply_oracles_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, oracle_ctrl, k_mod: int
    ) -> None:
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        sub_bit, sub_qv, sub_idx, _ = _sub_views(port_idx, port_width, self._sub_width)
        if self.feedback_oracle is not None and (k_mod % self.feedback_delay == self.feedback_delay - 1):
            has_fb_ws = self._fb_layout is not None and int(self._fb_layout.total_size) > 0
            branch = _make_port_branch(self.feedback_oracle, self._fb_layout, has_fb_ws, 0.0)
            fb_args = ([ws] if has_fb_ws else []) + list(operands)
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            with control(child_ctrl[0]):
                branch(*fb_args)
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
        mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
        self.inner._apply_oracles_active(
            sub_qv, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], k_mod
        )
        mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")

    def _apply_delay_shifts_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, operands, scratch, oracle_ctrl
    ) -> None:
        if self.b == 0:
            return
        child_ctrl, child_scratch = scratch[0], scratch[1:]
        sub_bit, sub_qv, sub_idx, _ = _sub_views(port_idx, port_width, self._sub_width)
        if self._fb_b > 0:
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            with control(child_ctrl[0]):
                slot = _qf_template(self._fb_b).construct(reg=port_idx.reg[: self._fb_b])
                slot -= 1
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
        if self.inner.b:
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
            self.inner._apply_delay_shifts_active(
                sub_qv, sub_idx, self._sub_width, operands, child_scratch, child_ctrl[0]
            )
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")

    def with_delay(self, factor: int) -> _Feedback:
        r = _check_power_of_two_int(factor, "delay factor")
        if r == 1:
            return self
        return _Feedback(
            self.router_unitary,
            self.inner.with_delay(r),
            feedback_oracle=self.feedback_oracle,
            feedback_delay=self.feedback_delay * r,
            catalyst_bound=None if self._catalyst_override is None else self._catalyst_override * r,
        )

    def catalyst_weight_bound(self) -> float:
        if self._catalyst_override is not None:
            return self._catalyst_override
        return float(self.feedback_delay + self.inner.catalyst_weight_bound())


class _SelectOperands(_ComposedTransducer):
    """Zero-gate wrapper forwarding a static index subset of ``operands`` to ``inner``."""

    def __init__(self, inner: _UnitaryTransducer, total_ops: int, indices: tuple[int, ...]) -> None:
        self.inner = inner
        self._indices = indices
        self.num_ops = total_ops
        self.port_qubits = inner.port_qubits
        self.ws_size = inner.ws_size
        self.R = inner.R
        self.b = inner.b
        self._scratch_need = inner._scratch_need
        self.ports = inner.ports

    def _pick(self, operands):
        return tuple(operands[i] for i in self._indices)

    def _apply_system_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, active_ctrl, extra_zeros=()
    ) -> None:
        self.inner._apply_system_active(
            is_port, port_idx, port_width, ws, ws_width, self._pick(operands), scratch, active_ctrl, extra_zeros
        )

    def _apply_oracles_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, oracle_ctrl, k_mod: int
    ) -> None:
        self.inner._apply_oracles_active(
            is_port, port_idx, port_width, ws, ws_width, self._pick(operands), scratch, oracle_ctrl, k_mod
        )

    def _apply_delay_shifts_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, operands, scratch, oracle_ctrl
    ) -> None:
        self.inner._apply_delay_shifts_active(
            is_port, port_idx, port_width, self._pick(operands), scratch, oracle_ctrl
        )

    def with_delay(self, factor: int) -> _SelectOperands:
        return _SelectOperands(self.inner.with_delay(factor), self.num_ops, self._indices)

    def catalyst_weight_bound(self) -> float:
        return self.inner.catalyst_weight_bound()


@dataclass(frozen=True)
class _ChannelPrep:
    """Deferred public-ancilla state preparation for a closed ``_LinearCombination`` node."""

    width: int
    amps: np.ndarray
    phases: tuple[float, ...]


class _LinearCombination(_UnitaryTransducer):
    """Closed contractive linear-combination node compiled under a single root clock.

    Carries unprojected public channel ancillas ``_preps`` on top of a lossless ``_inner``
    transducer, allowing ``(A + B) @ C`` and ``C @ (A + B)`` to stay single-clock without
    nesting clocks or multiplying clock normalizations.
    """

    def __init__(
        self,
        inner: _UnitaryTransducer,
        preps: tuple[_ChannelPrep, ...],
        alpha_scale: float,
    ) -> None:
        self._inner = inner
        self._preps = preps
        self._alpha_scale = float(alpha_scale)
        self.num_ops = inner.num_ops - sum(1 for pr in preps if pr.width > 0)
        self.port_qubits = inner.port_qubits
        self.ws_size = inner.ws_size
        self.R = inner.R
        self.b = inner.b
        self._scratch_need = inner._scratch_need
        self.ports = inner.ports

    @classmethod
    def from_terms(cls, weights: Sequence[float], transducers: Sequence[_UnitaryTransducer]) -> _LinearCombination:
        """Build a closed linear-combination transducer ``sum_k w_k F_k(z)``."""
        t_list = list(transducers)
        if len(weights) != len(t_list) or not t_list:
            raise ValueError("weights and transducers must be non-empty sequences of equal length.")
        if not all(isinstance(t, _UnitaryTransducer) for t in t_list):
            raise TypeError("All linear_combination arguments must be _UnitaryTransducer instances.")
        if any(isinstance(t, _LinearCombination) for t in t_list):
            raise NotImplementedError("Nested linear_combination inside linear_combination is not yet supported.")
        eff_weights, phases = [], []
        for w in weights:
            if isinstance(w, (bool, jax.core.Tracer)) or not _is_real(w):
                raise NotImplementedError("linear_combination requires real, static weights.")
            wf = float(np.real(w))
            if wf == 0.0:
                raise ValueError("linear_combination weights must be nonzero.")
            eff_weights.append(abs(wf))
            phases.append(0.0 if wf > 0 else np.pi)

        total = float(sum(eff_weights))
        if len(t_list) == 1:
            prep = _ChannelPrep(0, np.array([1.0]), (phases[0],))
            return cls(t_list[0], (prep,), total)

        q_ch = math.ceil(math.log2(len(t_list)))
        amps = np.zeros(1 << q_ch)
        amps[: len(t_list)] = np.sqrt(np.array(eff_weights) / total)
        return cls(_Parallel(tuple(t_list)), (_ChannelPrep(q_ch, amps, tuple(phases)),), total)

    def _apply_system_active(self, *_args, **_kwargs) -> None:
        raise NotImplementedError("_LinearCombination must be composed via cascade() or compiled at the root.")

    def _apply_oracles_active(self, *_args, **_kwargs) -> None:
        raise NotImplementedError("_LinearCombination must be composed via cascade() or compiled at the root.")

    def _apply_delay_shifts_active(self, *_args, **_kwargs) -> None:
        raise NotImplementedError("_LinearCombination must be composed via cascade() or compiled at the root.")

    def with_delay(self, factor: int) -> _LinearCombination:
        return _LinearCombination(self._inner.with_delay(factor), self._preps, self._alpha_scale)

    def catalyst_weight_bound(self) -> float:
        return self._inner.catalyst_weight_bound()

    def _compile(self, g: np.ndarray, h_out: np.ndarray, alpha_clk: float, uniform_pow2: bool) -> BlockEncoding:
        inner_be = self._inner._compile(g, h_out, alpha_clk, uniform_pow2)
        n_inner_anc = inner_be.num_ancs
        active_preps = [pr for pr in self._preps if pr.width > 0]
        scalar_sign = sum(pr.phases[0] for pr in self._preps if pr.width == 0) % (2 * np.pi)
        n_ch = len(active_preps)

        def make_sign_branches(pr: _ChannelPrep):
            size = 1 << pr.width
            return [
                (lambda first, *_a: gphase(np.pi, first[0])) if ph != 0.0 else _noop for ph in pr.phases
            ] + [_noop] * (size - len(pr.phases))

        sign_tables = [
            (make_sign_branches(pr) if any(ph != 0.0 for ph in pr.phases) else None) for pr in active_preps
        ]

        def unitary(*args):
            chs = args[:n_ch]
            inner_ancs = args[n_ch : n_ch + n_inner_anc]
            operands = args[n_ch + n_inner_anc :]
            for ch, pr in zip(chs, active_preps):
                prepare(ch, pr.amps)
            for ch, table in zip(chs, sign_tables):
                if table is not None:
                    q_switch(ch, table, operands[0])
            if scalar_sign != 0.0:
                gphase(scalar_sign, operands[0][0])
            inner_be.unitary(*inner_ancs, *chs, *operands)
            for ch, pr in zip(chs, active_preps):
                with invert():
                    prepare(ch, pr.amps)

        templates = [_qf_template(pr.width) for pr in active_preps] + list(inner_be._anc_templates)
        return BlockEncoding(
            self._alpha_scale * inner_be.alpha,
            templates,
            unitary,
            num_ops=self.num_ops,
            is_hermitian=False,
        )


def _cascade_pair(left: _UnitaryTransducer, right: _UnitaryTransducer) -> _UnitaryTransducer:
    """Compose ``left @ right``, preserving single-clock closure for ``_LinearCombination`` nodes."""
    if not isinstance(left, _LinearCombination) and not isinstance(right, _LinearCombination):
        return _Cascade(left, right)
    if left.num_ops != right.num_ops:
        raise ValueError(f"Operand count mismatch in cascade: {left.num_ops} vs {right.num_ops}.")

    sys_ops = left.num_ops
    l_preps = left._preps if isinstance(left, _LinearCombination) else ()
    r_preps = right._preps if isinstance(right, _LinearCombination) else ()
    l_inner = left._inner if isinstance(left, _LinearCombination) else left
    r_inner = right._inner if isinstance(right, _LinearCombination) else right
    l_alpha = left._alpha_scale if isinstance(left, _LinearCombination) else 1.0
    r_alpha = right._alpha_scale if isinstance(right, _LinearCombination) else 1.0

    n_l = sum(1 for pr in l_preps if pr.width > 0)
    n_r = sum(1 for pr in r_preps if pr.width > 0)
    total_ops = n_l + n_r + sys_ops
    sys_idx = tuple(range(n_l + n_r, total_ops))

    l_lifted = (
        l_inner if n_r == 0 else _SelectOperands(l_inner, total_ops, tuple(range(n_l)) + sys_idx)
    )
    r_lifted = (
        r_inner if n_l == 0 else _SelectOperands(r_inner, total_ops, tuple(range(n_l, n_l + n_r)) + sys_idx)
    )
    return _LinearCombination(_Cascade(l_lifted, r_lifted), l_preps + r_preps, l_alpha * r_alpha)

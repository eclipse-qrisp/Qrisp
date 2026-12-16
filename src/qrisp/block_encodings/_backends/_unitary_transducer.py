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

- Low (arXiv:2610.01125) multiport unitary feedback transducers: primitive modules
  (``query``, ``cayley``, ``weighted_cayley``, ``exp``), port delays with periodic
  ring-buffer scheduling, cost-aware delay selection, and lossless combinators
  (``cascade``, ``parallel``, ``feedback`` / Redheffer star product).
- Chen-Gao-Wang-Zhou (arXiv:2608.06094) time-ordered Cayley chain with the
  O(a + log J) dyadic factorization (arXiv:2608.30629).
- Exact one-step Oblivious Amplitude Amplification (OAA) for near-unitary block
  encodings with ``1 < alpha <= 2``.
"""

from __future__ import annotations

import math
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
from qrisp.environments import conjugate, control, invert
from qrisp.jasp import jrange, q_switch, qache
from qrisp.qtypes import QuantumBool

_LEAF_KINDS = ("query", "cayley", "chain", "exp")
_COMPOSED_KINDS = ("cascade", "parallel", "feedback")
_KINDS = _LEAF_KINDS + _COMPOSED_KINDS
_CHAIN_FACTORIZATIONS = ("dyadic", "naive")
_MAX_PLAIN_MCX_CONTROLS = 2  # wider all-zero checks use linear balauca decomposition
_MIN_HORIZON = 2
_BINARY_ARITY = 2
_OAA_ALPHA_MAX = 2.0


# ---------------------------------------------------------------------------------------------------
# Port metadata, cost-aware delay selection, Hermitian embedding, and 1-step OAA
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
class _Regs:
    """Register bundle for one transducer step."""

    is_port: Any
    idx: Any
    idx_port: Any
    workspace: Any
    scratch: list
    k_idx: int
    extra_zeros: tuple = ()
    active_ctrl: Any = None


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


def _check_power_of_two_int(value: Any, name: str = "delay") -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1 or (value & (value - 1)):
        raise ValueError(f"{name} must be a Python int power of two >= 1, but got {value!r}.")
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


def select_optimal_delays(
    weights: Sequence[float],
    costs: Sequence[float],
    *,
    max_delay: int = 64,
) -> list[int]:
    """Choose power-of-two port delays minimizing ``(sum w_j r_j) * (sum c_j / r_j)`` (Low, 2610.01125).

    The continuous optimum scales as ``r_j ~ sqrt(c_j / w_j)``; values are normalized so the
    cheapest-per-weight port has delay 1 and rounded to the nearest power of two up to ``max_delay``.
    """
    _check_power_of_two_int(max_delay, "max_delay")
    ws = [_check_positive_real(w, "weight") for w in weights]
    cs = [_check_positive_real(c, "cost") for c in costs]
    if len(ws) != len(cs) or not ws:
        raise ValueError("weights and costs must be non-empty sequences of equal length.")
    raw = [math.sqrt(c / w) for w, c in zip(ws, cs)]
    lo = min(raw)
    delays = []
    for ratio in raw:
        scaled = ratio / lo
        exp = max(0, round(math.log2(scaled)))
        delays.append(min(max_delay, 1 << exp))
    return delays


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

    Valid for ``1 <= alpha <= 2``. When ``1 < alpha < 2``, prepends one attenuation qubit
    rotating ``|0> -> (alpha/2)|0> + sqrt(1 - (alpha/2)^2)|1>`` so the amplified block encoding
    has exact normalization ``alpha = 1.0`` (``sin(3 * pi/6) = 1``) without requiring
    ``operand_prep``.
    """
    alpha = _check_positive_real(be.alpha, "alpha")
    if alpha <= 1.0 + 1e-12:
        return be
    if alpha > 2.0 + 1e-12:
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
# Composable Unitary Feedback Transducer IR & Compiler
# ---------------------------------------------------------------------------------------------------


class _UnitaryTransducer:
    """Private composable unitary feedback transducer over block-encoded oracle ports.

    Primitive constructors (fast-path multiplexed / dyadic lowering):
        :meth:`query`, :meth:`cayley`, :meth:`weighted_cayley`, :meth:`time_ordered`, :meth:`exp`.

    Lossless combinators (single-clock composed lowering):
        :meth:`with_delay`, :meth:`cascade` (``@``), :meth:`parallel`, :meth:`feedback`,
        and :meth:`linear_combination`.

    Compile to an eager :class:`BlockEncoding` via :meth:`to_block_encoding`.
    """

    def __init__(  # noqa: PLR0913
        self,
        kind: str,
        terms: Sequence = (),
        delays: Sequence | None = None,
        factorization: str = "dyadic",
        *,
        adjoint: bool = False,
        costs: Sequence[float | None] | None = None,
        exp_time: float | None = None,
        exp_steps: int | None = None,
        children: tuple[_UnitaryTransducer, ...] = (),
        router_unitary: Callable[..., None] | None = None,
        feedback_oracle: BlockEncoding | None = None,
        feedback_delay: int = 1,
        catalyst_override: float | None = None,
    ) -> None:
        """Initialize a leaf or composed unitary transducer."""
        if kind not in _KINDS:
            raise ValueError(f"Unknown transducer module {kind!r}.")
        self.kind = kind
        self.factorization = factorization
        self.children = children
        self.router_unitary = router_unitary
        self.feedback_oracle = feedback_oracle
        self.feedback_delay = feedback_delay
        self._catalyst_override = catalyst_override

        if kind in _LEAF_KINDS:
            self._init_leaf(
                kind,
                terms,
                delays,
                factorization,
                adjoint=adjoint,
                costs=costs,
                exp_time=exp_time,
                exp_steps=exp_steps,
            )
        else:
            self._init_composed(kind, children, router_unitary, feedback_oracle, feedback_delay)

    # -- leaf initialization -------------------------------------------------------------------------

    def _init_leaf(  # noqa: PLR0913
        self,
        kind: str,
        terms: Sequence,
        delays: Sequence | None,
        factorization: str,
        *,
        adjoint: bool,
        costs: Sequence[float | None] | None,
        exp_time: float | None,
        exp_steps: int | None,
    ) -> None:
        terms, delays = self._validate_module(kind, terms, delays)
        if factorization not in _CHAIN_FACTORIZATIONS:
            raise ValueError(f"Unknown chain factorization {factorization!r}; use one of {_CHAIN_FACTORIZATIONS}.")
        weights, phases = self._port_weights(kind, terms)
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
        self.indexed = kind == "chain"
        self.adjoint = bool(adjoint)
        self.delays = delays
        self.R = max(delays)
        self.b = self.R.bit_length() - 1
        self.tap_bits = 0
        self.J = 1
        self.exp_time = exp_time
        self.ports = tuple(
            _PortSpec(be, float(c), r, adjoint=self.adjoint, cost=cost, indexed=self.indexed)
            for (c, be), r, cost in zip(terms, delays, cost_list)
        )

        if kind == "chain":
            self._setup_chain(terms[0][1])
        elif kind == "exp":
            self._setup_exp(exp_time, exp_steps)

        self.port_qubits = self.tap_bits + self.p + self.b
        self._scratch_need = self._compute_leaf_scratch()

    def _compute_leaf_scratch(self) -> int:
        if self.kind == "chain" and self.factorization == "dyadic":
            return 1 + self.p
        if self.kind == "exp" and self.factorization == "dyadic":
            base = 1 + self.tap_bits
            return base + (2 if self.b > 0 else 0)
        return 1 if self.b == 0 else 3

    @staticmethod
    def _validate_module(kind: str, terms: Sequence, delays: Sequence | None) -> tuple[list, list[int]]:
        from qrisp.block_encodings.time_indexed import TimeIndexedBlockEncoding  # noqa: PLC0415

        terms = list(terms)
        if not terms:
            raise ValueError("At least one port is required.")
        if kind in {"query", "chain"} and len(terms) != 1:
            raise ValueError(f"The {kind} module has exactly one port.")
        if kind == "chain" and not isinstance(terms[0][1], TimeIndexedBlockEncoding):
            raise TypeError("The time-ordered chain needs a TimeIndexedBlockEncoding (HAM-T) port.")
        if kind == "chain" and delays is not None:
            raise NotImplementedError("Port delays are not supported on the time-ordered chain.")
        delays = [1] * len(terms) if delays is None else list(delays)
        if len(delays) != len(terms):
            raise ValueError(f"Got {len(delays)} delays for {len(terms)} ports.")
        if any(not isinstance(r, int) or isinstance(r, bool) or r < 1 or r & (r - 1) for r in delays):
            raise ValueError(f"Port delays must be Python int powers of two, but got {delays}.")
        if len({be.num_ops for _, be in terms}) != 1:
            raise ValueError("All ports must act on the same number of operands.")
        return terms, delays

    @staticmethod
    def _port_weights(kind: str, terms: list) -> tuple[list[float], list[float]]:
        weights, phases = [], []
        for c, be in terms:
            if not isinstance(be, BlockEncoding):
                raise TypeError(f"Expected a BlockEncoding port, but got {type(be).__name__}.")
            if kind in {"cayley", "chain", "exp"} and not be.is_hermitian:
                msg = f"{kind.capitalize()} junctions require a Hermitian (self-inverse) block encoding."
                raise NotImplementedError(msg)
            eff = c * be.alpha
            if isinstance(eff, jax.core.Tracer) or not _is_real(eff):
                raise NotImplementedError("Transducer ports require real, static coefficients.")
            eff = float(np.real(eff))
            if eff == 0:
                raise ValueError("Port coefficients must be nonzero.")
            weights.append(abs(eff))
            phases.append(0.0 if eff > 0 else np.pi)
        return weights, phases

    def _setup_chain_angles(self, w: float, n_bits: int, J: int) -> None:
        self.w = w
        c, s = (1 - w / 2) / (1 + w / 2), math.sqrt(2 * w) / (1 + w / 2)
        self.tap_angle = 2 * math.atan2(s, c)
        if self.factorization == "dyadic":
            if w > 1:
                raise ValueError(f"The dyadic chain needs J >= alpha T (w <= 1), but w = {w}; increase J.")
            powers = [c ** (1 << ell) for ell in range(n_bits)]
            self.m_in_angles = [2 * math.atan2(1.0, r) for r in powers]
            self.m_out_angles = [2 * math.atan2(r, 1.0) for r in powers]
            self.rot_angle = 2 * math.acos(c**J)

    def _setup_chain(self, ham_t) -> None:
        self.J = ham_t.J
        self.p = ham_t.time_qubits
        self.m_pad = self.J
        self.num_ops = ham_t.num_system_ops
        self._setup_chain_angles(ham_t.alpha * ham_t.T / ham_t.J, self.p, self.J)

    def _setup_exp(self, exp_time: float | None, exp_steps: int | None) -> None:
        T = _check_positive_real(exp_time, "t")
        if exp_steps is None:
            raise ValueError("exp requires an explicit power-of-two step count J >= 2.")
        valid_j = (
            isinstance(exp_steps, int)
            and not isinstance(exp_steps, bool)
            and exp_steps >= _MIN_HORIZON
            and (exp_steps & (exp_steps - 1)) == 0
        )
        if not valid_j:
            raise ValueError(f"exp steps J must be a Python int power of two >= 2, but got {exp_steps!r}.")
        self.exp_time = T
        self.J = exp_steps
        self.tap_bits = self.J.bit_length() - 1
        self._setup_chain_angles(self.Lambda * T / self.J, self.tap_bits, self.J)

    # -- composed initialization ---------------------------------------------------------------------

    def _init_composed(  # noqa: PLR0912, PLR0915
        self,
        kind: str,
        children: tuple[_UnitaryTransducer, ...],
        router_unitary: Callable[..., None] | None,
        feedback_oracle: BlockEncoding | None,
        feedback_delay: int,
    ) -> None:
        if kind == "cascade":
            if len(children) != _BINARY_ARITY:
                raise ValueError("Binary cascade requires exactly two child transducers.")
            left, right = children  # circuit order: right first, then left (F = F_left @ F_right)
            if left.num_ops != right.num_ops:
                raise ValueError(f"Operand count mismatch in cascade: {left.num_ops} vs {right.num_ops}.")
            self.num_ops = left.num_ops
            self._sub_width = max(left.port_qubits, right.port_qubits)
            self.port_qubits = 1 + self._sub_width
            self.ws_size = max(left.ws_size, right.ws_size)
            self.R = max(left.R, right.R)
            self.b = self.R.bit_length() - 1
            self._scratch_need = 1 + max(left._scratch_need, right._scratch_need)
            self.ports = right.ports + left.ports
        elif kind == "parallel":
            if len(children) < _BINARY_ARITY:
                raise ValueError("parallel requires at least two child transducers.")
            if len({ch.num_ops for ch in children}) != 1:
                raise ValueError("All transducers in parallel must act on the same number of operands.")
            self._channel_bits = math.ceil(math.log2(len(children)))
            self.num_ops = children[0].num_ops + 1  # prepended public channel operand
            self.port_qubits = max(ch.port_qubits for ch in children)
            self.ws_size = max(ch.ws_size for ch in children)
            self.R = max(ch.R for ch in children)
            self.b = self.R.bit_length() - 1
            self._scratch_need = 1 + max(ch._scratch_need for ch in children)
            self.ports = tuple(p for ch in children for p in ch.ports)
        elif kind == "feedback":
            if len(children) != 1 or router_unitary is None:
                raise ValueError("feedback requires a router_unitary and one inner transducer.")
            inner = children[0]
            _check_power_of_two_int(feedback_delay, "feedback_delay")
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

        # Compatibility attributes
        self.terms = ()
        self.m = len(self.ports)
        self.p = self.port_qubits
        self.m_pad = 1 << self.p
        self.indexed = False
        self.delays = [p.delay for p in self.ports] or [1]

    # -- primitive constructors ----------------------------------------------------------------------

    @classmethod
    def query(
        cls,
        block_encoding: BlockEncoding,
        *,
        adjoint: bool = False,
        delay: int = 1,
        cost: float | None = None,
    ) -> _UnitaryTransducer:
        """Direct oracle query, ``F(z) = z^r O`` (or ``z^r O^dagger``). Accepts non-Hermitian ports."""
        return cls("query", [(1.0, block_encoding)], delays=[delay], adjoint=adjoint, costs=[cost])

    @classmethod
    def cayley(
        cls,
        block_encoding: BlockEncoding,
        *,
        delay: int = 1,
        cost: float | None = None,
    ) -> _UnitaryTransducer:
        """Cayley junction on one Hermitian port, ``F(1) = (I - iA/alpha)(I + iA/alpha)^{-1}``."""
        return cls("cayley", [(1.0, block_encoding)], delays=[delay], costs=[cost])

    @classmethod
    def weighted_cayley(
        cls,
        terms: Sequence | BlockEncoding,
        delays: Sequence | None = None,
        *,
        costs: Sequence[float | None] | None = None,
    ) -> _UnitaryTransducer:
        """Weighted Cayley junction over ``(coeff, BlockEncoding)`` terms with optional power-of-2 ``delays``."""
        if isinstance(terms, BlockEncoding):
            terms = terms._get_lcu_terms()
        return cls("cayley", terms, delays, costs=costs)

    @classmethod
    def time_ordered(cls, ham_t, factorization: str = "dyadic") -> _UnitaryTransducer:
        """Time-ordered Cayley chain on one indexed HAM-T port (``factorization``: ``'dyadic'`` or ``'naive'``)."""
        return cls("chain", [(1.0, ham_t)], factorization=factorization)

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
    ) -> _UnitaryTransducer:
        """Static Hamiltonian exponential ``exp(-i t H)`` via J-tap Cayley chain with optional port delays.

        Supports both single Hermitian ``BlockEncoding`` inputs and multi-oracle ``(coeff, BE)`` sums
        (with power-of-two ``delays`` for cost-aware multi-oracle scheduling as in Low, arXiv:2610.01125).
        """
        T = _check_positive_real(t, "t")
        if isinstance(terms, BlockEncoding):
            terms = terms._get_lcu_terms()
        terms = list(terms)
        weights, _ = cls._port_weights("exp", terms)
        Lambda = float(sum(weights))
        if steps is None:
            eps_val = _check_positive_real(eps, "eps")
            J = 2
            while Lambda * T / J > 1.0 or (Lambda * T) ** 3 / (12.0 * J**2) > eps_val:
                J *= 2
            steps = J
        return cls(
            "exp",
            terms,
            delays=delays,
            factorization=factorization,
            costs=costs,
            exp_time=T,
            exp_steps=steps,
        )

    # -- lossless combinators ------------------------------------------------------------------------

    def with_delay(self, factor: int) -> _UnitaryTransducer:
        """Return a transducer whose port delays are multiplied by power-of-two ``factor``."""
        r = _check_power_of_two_int(factor, "delay factor")
        if r == 1:
            return self
        if self.kind == "chain":
            raise NotImplementedError("Port delays are not supported on the time-ordered chain.")
        if self.kind in _LEAF_KINDS:
            return _UnitaryTransducer(
                self.kind,
                self.terms,
                delays=[d * r for d in self.delays],
                factorization=self.factorization,
                adjoint=self.adjoint,
                costs=[p.cost for p in self.ports],
                exp_time=self.exp_time,
                exp_steps=self.J if self.kind == "exp" else None,
            )
        if self.kind == "cascade":
            return _UnitaryTransducer.cascade(self.children[0].with_delay(r), self.children[1].with_delay(r))
        if self.kind == "parallel":
            return _UnitaryTransducer.parallel(*(ch.with_delay(r) for ch in self.children))
        return _UnitaryTransducer.feedback(
            self.router_unitary,
            self.children[0].with_delay(r),
            feedback_oracle=self.feedback_oracle,
            feedback_delay=self.feedback_delay * r,
            catalyst_bound=None if self._catalyst_override is None else self._catalyst_override * r,
        )

    @classmethod
    def cascade(cls, *transducers: _UnitaryTransducer) -> _UnitaryTransducer:
        """Lossless series composition: ``cascade(T_left, T_right)`` realizes ``F_left(z) @ F_right(z)``.

        Circuit order applies the rightmost transducer first; catalyst weights add:
        ``W(T_left @ T_right) = W(T_left) + W(T_right)``.
        """
        if not transducers:
            raise ValueError("cascade requires at least one transducer.")
        if not all(isinstance(t, _UnitaryTransducer) for t in transducers):
            raise TypeError("All cascade arguments must be _UnitaryTransducer instances.")
        acc = transducers[-1]
        for left in reversed(transducers[:-1]):
            acc = cls("cascade", children=(left, acc))
        return acc

    def __matmul__(self, other: _UnitaryTransducer) -> _UnitaryTransducer:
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
        if len(transducers) == 1:
            return transducers[0]
        return cls("parallel", children=tuple(transducers))

    @classmethod
    def feedback(
        cls,
        router_unitary: Callable[..., None],
        inner: _UnitaryTransducer,
        *,
        feedback_oracle: BlockEncoding | None = None,
        feedback_delay: int = 1,
        catalyst_bound: float | None = None,
    ) -> _UnitaryTransducer:
        r"""Lossless Redheffer star product :math:`M \star F_{\text{inner}}`.

        ``router_unitary(fb_bit, *operands)`` implements a 2-port unitary scattering matrix
        :math:`M = \begin{pmatrix} M_{00} & M_{01} \\ M_{10} & M_{11} \end{pmatrix}` where
        ``fb_bit == 0`` is the external public channel and ``fb_bit == 1`` is the internal
        feedback wire closed through ``K = z^{feedback_delay} * feedback_oracle`` (default ``z I``)
        and ``inner``. Transfer function:

        .. math::

            F_{\text{closed}}(z) = M_{00} + M_{01} K F_{\text{inner}}(z)
                                   (I - M_{11} K F_{\text{inner}}(z))^{-1} M_{10}.
        """
        if not callable(router_unitary):
            raise TypeError("router_unitary must be callable with signature (fb_bit, *operands).")
        if not isinstance(inner, _UnitaryTransducer):
            raise TypeError(f"inner must be a _UnitaryTransducer, got {type(inner).__name__}.")
        if catalyst_bound is not None:
            catalyst_bound = _check_positive_real(catalyst_bound, "catalyst_bound")
        return cls(
            "feedback",
            children=(inner,),
            router_unitary=router_unitary,
            feedback_oracle=feedback_oracle,
            feedback_delay=feedback_delay,
            catalyst_override=catalyst_bound,
        )

    @classmethod
    def linear_combination(  # noqa: PLR0913
        cls,
        weights: Sequence[float],
        transducers: Sequence[_UnitaryTransducer],
        *,
        N: int | None = None,
        clock: tuple | None = None,
        eps: float | None = None,
        coherent: bool = False,
    ) -> BlockEncoding:
        """Compile ``sum_k w_k F_k(z)`` under a single shared clock via ``parallel`` + PREP conjugation."""
        transducers = list(transducers)
        if len(weights) != len(transducers) or not transducers:
            raise ValueError("weights and transducers must be non-empty sequences of equal length.")
        eff_weights = []
        phases = []
        for w in weights:
            if isinstance(w, (bool, jax.core.Tracer)) or not _is_real(w):
                raise NotImplementedError("linear_combination requires real, static weights.")
            wf = float(np.real(w))
            if wf == 0.0:
                raise ValueError("linear_combination weights must be nonzero.")
            eff_weights.append(abs(wf))
            phases.append(0.0 if wf > 0 else np.pi)

        if len(transducers) == 1:
            be = transducers[0].to_block_encoding(N=N, clock=clock, eps=eps, coherent=coherent)
            return (eff_weights[0] if phases[0] == 0.0 else -eff_weights[0]) * be

        total = float(sum(eff_weights))
        q_ch = math.ceil(math.log2(len(transducers)))
        amps = np.zeros(1 << q_ch)
        amps[: len(transducers)] = np.sqrt(np.array(eff_weights) / total)
        par_be = cls.parallel(*transducers).to_block_encoding(N=N, clock=clock, eps=eps, coherent=False)
        n_par_anc = par_be.num_ancs
        has_neg = any(ph != 0.0 for ph in phases)
        sign_branches = [
            (lambda first, *_a: gphase(np.pi, first[0])) if ph != 0.0 else _noop for ph in phases
        ] + [_noop] * ((1 << q_ch) - len(phases))

        def unitary(*args):
            ch, par_ancs, operands = args[0], args[1 : 1 + n_par_anc], args[1 + n_par_anc :]
            with conjugate(prepare)(ch, amps):
                if has_neg:
                    q_switch(ch, sign_branches, operands[0])
                par_be.unitary(*par_ancs, ch, *operands)

        templates = [_qf_template(q_ch), *par_be._anc_templates]
        out = BlockEncoding(
            total * par_be.alpha, templates, unitary, num_ops=transducers[0].num_ops, is_hermitian=False
        )
        return _oaa_one_step(out) if coherent and out.alpha <= _OAA_ALPHA_MAX else out

    # -- leaf circuit pieces -------------------------------------------------------------------------

    def _port_amplitudes(self) -> np.ndarray:
        amps = np.zeros(self.m_pad)
        amps[: self.m] = np.sqrt(self.weights)
        return amps

    def _dispatch_port(self, ctrl_qubit, idx_port, branches: list, *args) -> None:
        with control(ctrl_qubit):
            if self.m == 1:
                branches[0](*args)
            else:
                q_switch(idx_port, branches, *args)

    def _leaf_system(self, regs: _Regs) -> None:
        """Apply one leaf system matrix S on the active subspace (respecting extra_zeros & ws)."""
        if self.kind == "chain":
            self._chain_system(regs)
            return
        if self.kind == "exp":
            self._exp_system(regs)
            return

        idx_bits = [regs.idx[i] for i in range(regs.k_idx)]
        ws_bits = [regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else []
        zero_bits = idx_bits + list(regs.extra_zeros) + ws_bits
        zq = regs.scratch[0]
        act = regs.active_ctrl

        if self.kind == "query":
            _flag_all_zero(zero_bits, zq, act)
            with control(zq):
                x(regs.is_port)
            _flag_all_zero(zero_bits, zq, act)
            return

        amps = self._port_amplitudes() if self.m > 1 else None

        def inv_prepare():
            with control(regs.is_port[0]):
                with invert():
                    prepare(regs.idx_port, amps)

        def core():
            # diag(1, i) on active states, then Z then X on zq == 1 gives [[0, -i], [1, 0]].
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

        if self.m > 1:
            inv_prepare()
            core()
            with invert():
                inv_prepare()
        else:
            core()

    def _xor_port_label(self, is_port, idx, n_bits: int, mask: int) -> None:
        for bit in range(n_bits):
            if (mask >> bit) & 1:
                cx(is_port[0], idx[bit])

    def _chain_system(self, regs: _Regs) -> None:
        """Apply naive tap product ``S^o = R_{J-1} ... R_0`` (O(J (a + log J)) gates)."""
        idx_bits = [regs.idx[i] for i in range(regs.k_idx)] + list(regs.extra_zeros)
        ws_bits = [regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else []
        zq = regs.scratch[0]
        act = regs.active_ctrl
        previous = 0
        for j in range(self.J):
            self._xor_port_label(regs.is_port, regs.idx, self.p, previous ^ j)
            previous = j
            _flag_all_zero(idx_bits, zq, act)
            with control(zq):
                p(np.pi / 2, regs.is_port)
            if ws_bits:
                _flag_all_zero(idx_bits, zq, act)
                _flag_all_zero(idx_bits + ws_bits, zq, act)
            with control(zq):
                ry(self.tap_angle, regs.is_port)
            _flag_all_zero(idx_bits + ws_bits, zq, act)
        self._xor_port_label(regs.is_port, regs.idx, self.p, previous)

    def _time_bit_gate(self, flag, idx, ell: int, angle: float) -> None:
        with control(flag[0]):
            z(idx[ell])
            ry(angle, idx[ell])

    def _next_flag(self, flags, idx, ell: int) -> None:
        mcx([flags[ell][0], idx[ell]], flags[ell + 1][0], ctrl_state="10")

    def _dyadic_w_dagger(  # noqa: PLR0913, PLR0917
        self, is_port, tap_idx, n_bits: int, eff_ws_bits: list, flags, angles, active_ctrl: Any = None
    ) -> None:
        """Apply ``W^dagger`` via incremental time-bit flags (O(a + log J) gates)."""
        x(is_port)
        _flag_all_zero([is_port[0], *eff_ws_bits], flags[0], active_ctrl)
        x(is_port)
        for ell in range(n_bits):
            if ell:
                self._next_flag(flags, tap_idx, ell - 1)
            self._time_bit_gate(flags[ell], tap_idx, ell, angles[ell])
        for ell in range(n_bits - 1, 0, -1):
            self._next_flag(flags, tap_idx, ell - 1)
        x(is_port)
        _flag_all_zero([is_port[0], *eff_ws_bits], flags[0], active_ctrl)
        x(is_port)

    def _dyadic_chain_system(self, regs: _Regs) -> None:
        """Apply ``S^o = W_out Rot(c^J) Phi_P W_in^dagger`` in O(a + log J) gates."""
        zq, flags = regs.scratch[0], regs.scratch[1 : 1 + self.p]
        idx_bits = [regs.idx[i] for i in range(regs.k_idx)] + list(regs.extra_zeros)
        ws_bits = [regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else []
        act = regs.active_ctrl
        self._dyadic_w_dagger(regs.is_port, regs.idx, self.p, ws_bits, flags, self.m_in_angles, act)
        if act is None:
            p(np.pi / 2, regs.is_port)
        else:
            with control(act):
                p(np.pi / 2, regs.is_port)
        _flag_all_zero(idx_bits + ws_bits, zq, act)
        with control(zq):
            ry(self.rot_angle, regs.is_port)
        _flag_all_zero(idx_bits + ws_bits, zq, act)
        with invert():
            self._dyadic_w_dagger(regs.is_port, regs.idx, self.p, ws_bits, flags, self.m_out_angles, act)

    def _exp_system(self, regs: _Regs) -> None:
        """Apply the static J-tap Cayley chain conjugated by PREP(idx_port) when ``m > 1``."""
        idx_bits = [regs.idx[i] for i in range(regs.k_idx)] + list(regs.extra_zeros)
        port_bits = [regs.idx[i] for i in range(self.tap_bits, self.tap_bits + self.p)]
        ws_bits = [regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else []
        eff_ws_bits = port_bits + ws_bits
        amps = self._port_amplitudes() if self.m > 1 else None
        act = regs.active_ctrl

        def inv_prepare():
            with control(regs.is_port[0]):
                with invert():
                    prepare(regs.idx_port, amps)

        def core():
            if self.factorization == "dyadic":
                zq = regs.scratch[0]
                flags = regs.scratch[1 : 1 + self.tap_bits]
                self._dyadic_w_dagger(regs.is_port, regs.idx, self.tap_bits, eff_ws_bits, flags, self.m_in_angles, act)
                if act is None:
                    p(np.pi / 2, regs.is_port)
                else:
                    with control(act):
                        p(np.pi / 2, regs.is_port)
                _flag_all_zero(idx_bits + ws_bits, zq, act)
                with control(zq):
                    ry(self.rot_angle, regs.is_port)
                _flag_all_zero(idx_bits + ws_bits, zq, act)
                with invert():
                    self._dyadic_w_dagger(
                        regs.is_port, regs.idx, self.tap_bits, eff_ws_bits, flags, self.m_out_angles, act
                    )
            else:
                zq = regs.scratch[0]
                tap_only_bits = (
                    [regs.idx[i] for i in range(self.tap_bits)]
                    + [regs.idx[i] for i in range(self.tap_bits + self.p, regs.k_idx)]
                    + list(regs.extra_zeros)
                )
                previous = 0
                for j in range(self.J):
                    self._xor_port_label(regs.is_port, regs.idx, self.tap_bits, previous ^ j)
                    previous = j
                    _flag_all_zero(tap_only_bits, zq, act)
                    with control(zq):
                        p(np.pi / 2, regs.is_port)
                    if eff_ws_bits:
                        _flag_all_zero(tap_only_bits, zq, act)
                        _flag_all_zero(tap_only_bits + eff_ws_bits, zq, act)
                    with control(zq):
                        ry(self.tap_angle, regs.is_port)
                    _flag_all_zero(tap_only_bits + eff_ws_bits, zq, act)
                self._xor_port_label(regs.is_port, regs.idx, self.tap_bits, previous)

        if self.m > 1:
            inv_prepare()
            core()
            with invert():
                inv_prepare()
        else:
            core()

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
        """Advance each port's ring buffer ``s_j -> s_j - 1 mod r_j`` on its delay bits."""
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

    def _leaf_port_view(self, idx, k_idx: int):
        if self.p == 0:
            return None
        if self.tap_bits == 0 and self.p == k_idx:
            return idx
        return _qf_template(self.p).construct(reg=idx.reg[self.tap_bits : self.tap_bits + self.p])

    def _leaf_system_on_ready(self, regs: _Regs) -> None:
        """Apply S to public slot 0 and ready port states (delay slot 0)."""
        if self.kind == "chain" and self.factorization == "dyadic":
            self._dyadic_chain_system(regs)
            return
        if self.b == 0:
            self._leaf_system(regs)
            return
        slot_zero, ready_ctrl = regs.scratch[-2], regs.scratch[-1]
        delay_offset = self.tap_bits + self.p
        delay_bits = [regs.idx[i] for i in range(delay_offset, delay_offset + self.b)]
        act = regs.active_ctrl

        # ready_ctrl = (act == 1 if given else True) AND NOT (is_port == 1 AND delay != 0).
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

    # -- recursive active-space operations (for composed transducers) --------------------------------

    def _apply_system_active(  # noqa: PLR0913, PLR0917
        self,
        is_port,
        port_idx,
        port_width: int,
        ws,
        ws_width: int,
        operands,
        scratch,
        active_ctrl,
        extra_zeros: tuple = (),
    ) -> None:
        """Apply system unitary S on ``P_ready (+) L`` gated by single qubit ``active_ctrl``.

        Invariant: when ``is_port == 0``, acts as identity whenever any bit in
        ``port_idx``, ``extra_zeros``, or ``ws`` is 1, and whenever ``active_ctrl == 0``.
        """
        if self.kind in _LEAF_KINDS:
            idx_port = self._leaf_port_view(port_idx, port_width) if port_idx is not None else None
            ws_view = (
                None
                if self.ws_size == 0
                else (
                    ws
                    if ws_width == self.ws_size
                    else _qf_template(self.ws_size).construct(reg=ws.reg[: self.ws_size])
                )
            )
            ws_extra = (
                tuple(ws[i] for i in range(self.ws_size, ws_width))
                if (ws is not None and ws_width > self.ws_size)
                else ()
            )
            regs = _Regs(
                is_port,
                port_idx,
                idx_port,
                ws_view,
                scratch[: self._scratch_need],
                port_width,
                extra_zeros + ws_extra,
                active_ctrl,
            )
            self._leaf_system_on_ready(regs)
            return

        child_ctrl, child_scratch = scratch[0], scratch[1:]

        if self.kind == "cascade":
            left, right = self.children
            sub_bit = port_idx[self._sub_width]
            upper = tuple(port_idx[i] for i in range(self._sub_width + 1, port_width))
            sub_idx = (
                _qf_template(self._sub_width).construct(reg=port_idx.reg[: self._sub_width])
                if self._sub_width
                else None
            )
            sub_extra = extra_zeros + upper
            # Right transducer runs first in circuit order on sector sub == 0.
            mcx([active_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            right._apply_system_active(
                is_port, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], sub_extra
            )
            mcx([active_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")

            # Flip sub iff is_port == 1: maps (0,0)->(0,0), (1,1)->(1,0), (1,0)->(1,1).
            cx(is_port[0], sub_bit)
            mcx([active_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            left._apply_system_active(
                is_port, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], sub_extra
            )
            mcx([active_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            cx(is_port[0], sub_bit)
            return

        if self.kind == "parallel":
            ch, inner_ops = operands[0], operands[1:]
            ch_bits = [ch[i] for i in range(self._channel_bits)]
            n_ch = self._channel_bits
            for k_idx_ch, child in enumerate(self.children):
                toggled = [ch_bits[b] for b in range(n_ch) if (k_idx_ch >> b) & 1]
                for qb in toggled:
                    x(qb)
                _flag_all_zero(ch_bits, child_ctrl, active_ctrl)
                child._apply_system_active(
                    is_port, port_idx, port_width, ws, ws_width, inner_ops, child_scratch, child_ctrl[0], extra_zeros
                )
                _flag_all_zero(ch_bits, child_ctrl, active_ctrl)
                for qb in toggled:
                    x(qb)
            return

        if self.kind == "feedback":
            inner = self.children[0]
            sub_bit = port_idx[self._sub_width]
            sub_qv = _qf_template(1).construct(reg=port_idx.reg[self._sub_width : self._sub_width + 1])
            upper = tuple(port_idx[i] for i in range(self._sub_width + 1, port_width))
            sub_idx = (
                _qf_template(self._sub_width).construct(reg=port_idx.reg[: self._sub_width])
                if self._sub_width
                else None
            )
            all_zero_bits = (
                [sub_bit]
                + [port_idx[i] for i in range(self._sub_width)]
                + list(upper)
                + list(extra_zeros)
                + ([ws[i] for i in range(ws_width)] if ws is not None else [])
            )
            # Step 1: apply 2-port scattering router M on ready P_ext (+) P_fb (sub=0, inner=0, ws=0).
            _flag_all_zero(all_zero_bits, child_ctrl, active_ctrl)
            with control(child_ctrl[0]):
                self.router_unitary(is_port, *operands)
            _flag_all_zero(all_zero_bits, child_ctrl, active_ctrl)

            # Step 2: apply S_inner on P_fb (+) L_inner (active_ctrl=1 & is_port=1; sub acts as inner's is_port).
            mcx([active_ctrl, is_port[0]], child_ctrl[0], ctrl_state="11")
            inner._apply_system_active(
                sub_qv,
                sub_idx,
                self._sub_width,
                ws,
                ws_width,
                operands,
                child_scratch,
                child_ctrl[0],
                extra_zeros + upper,
            )
            mcx([active_ctrl, is_port[0]], child_ctrl[0], ctrl_state="11")
            return

    def _apply_oracles_active(  # noqa: PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, ws, ws_width: int, operands, scratch, oracle_ctrl, k_mod: int
    ) -> None:
        """Apply all due oracle ports gated by single qubit ``oracle_ctrl``."""
        if self.kind in _LEAF_KINDS:
            scheduled = [k_mod % r == r - 1 for r in self.delays]
            if not any(scheduled):
                return
            idx_port = self._leaf_port_view(port_idx, port_width) if port_idx is not None else None
            ws_view = (
                None
                if self.ws_size == 0
                else (
                    ws
                    if ws_width == self.ws_size
                    else _qf_template(self.ws_size).construct(reg=ws.reg[: self.ws_size])
                )
            )
            regs = _Regs(is_port, port_idx, idx_port, ws_view, [], port_width, active_ctrl=oracle_ctrl)
            self._leaf_oracles(regs, operands, scheduled)
            return

        child_ctrl, child_scratch = scratch[0], scratch[1:]

        if self.kind == "cascade":
            left, right = self.children
            sub_bit = port_idx[self._sub_width]
            sub_idx = (
                _qf_template(self._sub_width).construct(reg=port_idx.reg[: self._sub_width])
                if self._sub_width
                else None
            )
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            right._apply_oracles_active(
                is_port, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], k_mod
            )
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")

            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
            left._apply_oracles_active(
                is_port, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], k_mod
            )
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
            return

        if self.kind == "parallel":
            ch, inner_ops = operands[0], operands[1:]
            ch_bits = [ch[i] for i in range(self._channel_bits)]
            n_ch = self._channel_bits
            for k_idx_ch, child in enumerate(self.children):
                toggled = [ch_bits[b] for b in range(n_ch) if (k_idx_ch >> b) & 1]
                for qb in toggled:
                    x(qb)
                _flag_all_zero(ch_bits, child_ctrl, oracle_ctrl)
                child._apply_oracles_active(
                    is_port, port_idx, port_width, ws, ws_width, inner_ops, child_scratch, child_ctrl[0], k_mod
                )
                _flag_all_zero(ch_bits, child_ctrl, oracle_ctrl)
                for qb in toggled:
                    x(qb)
            return

        if self.kind == "feedback":
            inner = self.children[0]
            sub_bit = port_idx[self._sub_width]
            sub_qv = _qf_template(1).construct(reg=port_idx.reg[self._sub_width : self._sub_width + 1])
            sub_idx = (
                _qf_template(self._sub_width).construct(reg=port_idx.reg[: self._sub_width])
                if self._sub_width
                else None
            )
            if self.feedback_oracle is not None and (k_mod % self.feedback_delay == self.feedback_delay - 1):
                has_fb_ws = self._fb_layout is not None and int(self._fb_layout.total_size) > 0
                branch = _make_port_branch(self.feedback_oracle, self._fb_layout, has_fb_ws, 0.0)
                fb_args = ([ws] if has_fb_ws else []) + list(operands)
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
                with control(child_ctrl[0]):
                    branch(*fb_args)
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
            inner._apply_oracles_active(
                sub_qv, sub_idx, self._sub_width, ws, ws_width, operands, child_scratch, child_ctrl[0], k_mod
            )
            mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
            return

    def _apply_delay_shifts_active(  # noqa: PLR0912, PLR0913, PLR0917
        self, is_port, port_idx, port_width: int, operands, scratch, oracle_ctrl
    ) -> None:
        """Advance all ring-buffer port delays gated by single qubit ``oracle_ctrl``."""
        if self.b == 0:
            return
        if self.kind in _LEAF_KINDS:
            idx_port = self._leaf_port_view(port_idx, port_width) if port_idx is not None else None
            regs = _Regs(is_port, port_idx, idx_port, None, [], port_width, active_ctrl=oracle_ctrl)
            self._leaf_shift_delays(regs)
            return

        child_ctrl, child_scratch = scratch[0], scratch[1:]

        if self.kind == "cascade":
            left, right = self.children
            sub_bit = port_idx[self._sub_width]
            sub_idx = (
                _qf_template(self._sub_width).construct(reg=port_idx.reg[: self._sub_width])
                if self._sub_width
                else None
            )
            if right.b:
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
                right._apply_delay_shifts_active(
                    is_port, sub_idx, self._sub_width, operands, child_scratch, child_ctrl[0]
                )
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            if left.b:
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
                left._apply_delay_shifts_active(
                    is_port, sub_idx, self._sub_width, operands, child_scratch, child_ctrl[0]
                )
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
            return

        if self.kind == "parallel":
            ch, inner_ops = operands[0], operands[1:]
            ch_bits = [ch[i] for i in range(self._channel_bits)]
            n_ch = self._channel_bits
            for k_idx_ch, child in enumerate(self.children):
                if not child.b:
                    continue
                toggled = [ch_bits[b] for b in range(n_ch) if (k_idx_ch >> b) & 1]
                for qb in toggled:
                    x(qb)
                _flag_all_zero(ch_bits, child_ctrl, oracle_ctrl)
                child._apply_delay_shifts_active(is_port, port_idx, port_width, inner_ops, child_scratch, child_ctrl[0])
                _flag_all_zero(ch_bits, child_ctrl, oracle_ctrl)
                for qb in toggled:
                    x(qb)
            return

        if self.kind == "feedback":
            inner = self.children[0]
            sub_bit = port_idx[self._sub_width]
            sub_qv = _qf_template(1).construct(reg=port_idx.reg[self._sub_width : self._sub_width + 1])
            sub_idx = (
                _qf_template(self._sub_width).construct(reg=port_idx.reg[: self._sub_width])
                if self._sub_width
                else None
            )
            if self._fb_b > 0:
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
                with control(child_ctrl[0]):
                    slot = _qf_template(self._fb_b).construct(reg=port_idx.reg[: self._fb_b])
                    slot -= 1
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="10")
            if inner.b:
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
                inner._apply_delay_shifts_active(
                    sub_qv, sub_idx, self._sub_width, operands, child_scratch, child_ctrl[0]
                )
                mcx([oracle_ctrl, sub_bit], child_ctrl[0], ctrl_state="11")
            return

    # -- fast-path multiplexed helpers (leaf transducers) --------------------------------------------

    def _views(self, idx, k: int, k_idx: int):
        idx_clk = idx if k == k_idx else _qf_template(k).construct(reg=idx.reg[:k])
        return idx_clk, self._leaf_port_view(idx, k_idx)

    def _split_args(self, args):
        is_port, idx = args[0], args[1]
        if self.ws_size:
            return is_port, idx, args[2], args[3:]
        return is_port, idx, None, args[2:]

    # -- compilation ---------------------------------------------------------------------------------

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
            clock, _ = analytic_clock(self.catalyst_weight_bound(), eps, coherent=coherent)
        g, h_out, alpha_clk = self._resolve_clock(N, clock)
        uniform_pow2 = clock is None and eps is None and len(g) == (1 << max(1, math.ceil(math.log2(len(g)))))

        if self.kind in _LEAF_KINDS:
            be = self._compile_leaf(g, h_out, alpha_clk, uniform_pow2)
        else:
            be = self._compile_composed(g, h_out, alpha_clk, uniform_pow2)
        return _oaa_one_step(be) if coherent else be

    def _compile_leaf(
        self,
        g: np.ndarray,
        h_out: np.ndarray,
        alpha_clk: float,
        uniform_pow2: bool,
    ) -> BlockEncoding:
        """Fast-path multiplexed ``(is_port, idx, workspace)`` lowering for leaf modules."""
        N = len(g)
        k = max(1, math.ceil(math.log2(N)))
        g_pad, h_circ = _pad_clock(g, h_out, k)
        ws_size, R, b = self.ws_size, self.R, self.b
        k_idx = max(k, self.port_qubits)
        n_scratch = self._scratch_need

        def step(is_port, idx, workspace, scratch, operands, k_mod: int, oracles: bool):  # noqa: PLR0913, PLR0917
            idx_clk, idx_port = self._views(idx, k, k_idx)
            regs = _Regs(is_port, idx, idx_port, workspace, scratch, k_idx)
            self._leaf_system_on_ready(regs)
            if oracles:
                scheduled = [k_mod % r == r - 1 for r in self.delays]
                self._leaf_oracles(regs, operands, scheduled)
            with control(is_port[0], ctrl_state=0):
                idx_clk -= 1
            if b and oracles:
                self._leaf_shift_delays(regs)

        split = self._split_args

        @qache
        def macro_round(*args):
            core, scratch = args[:-n_scratch], args[-n_scratch:]
            is_port, idx, workspace, operands = split(core)
            for k_mod in range(R):
                step(is_port, idx, workspace, scratch, operands, k_mod, True)

        def unitary(*args):
            is_port, idx, workspace, operands = split(args)
            idx_clk, _ = self._views(idx, k, k_idx)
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

    def _compile_composed(
        self,
        g: np.ndarray,
        h_out: np.ndarray,
        alpha_clk: float,
        uniform_pow2: bool,
    ) -> BlockEncoding:
        """General orthogonal ``(is_port, clk, port_idx, workspace)`` lowering for composed transducers."""
        N = len(g)
        k = max(1, math.ceil(math.log2(N)))
        g_pad, h_circ = _pad_clock(g, h_out, k)
        port_q, ws_size, R, b = self.port_qubits, self.ws_size, self.R, self.b
        n_scratch = 1 + self._scratch_need  # scratch[0] = clk_zero flag; scratch[1:] = tree scratch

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
            # In the port sector clk is identically 0, so clk == 0 selects P_slot0 (+) L exactly.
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

    def catalyst_weight_bound(self) -> float:
        """Upper bound on catalyst weight W (additive under cascade, max under parallel)."""
        if self._catalyst_override is not None:
            return self._catalyst_override
        bounds = {
            "query": lambda: float(self.delays[0]),
            "cayley": lambda: float(2.0 * sum(w * r for w, r in zip(self.weights, self.delays))),
            "chain": lambda: float(self.terms[0][1].alpha * self.terms[0][1].T),
            "exp": lambda: float(self.Lambda * self.exp_time * sum(w * r for w, r in zip(self.weights, self.delays))),
            "cascade": lambda: sum(ch.catalyst_weight_bound() for ch in self.children),
            "parallel": lambda: max(ch.catalyst_weight_bound() for ch in self.children),
            "feedback": lambda: float(self.feedback_delay + self.children[0].catalyst_weight_bound()),
        }
        return bounds[self.kind]()


# Preserve internal alias used across backends and tests.
_Transducer = _UnitaryTransducer

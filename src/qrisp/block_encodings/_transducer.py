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

r"""Private transducer core with rank-one clock unrolling (prototype, milestone M0).

A transducer is a known unitary system matrix :math:`S` on a public space :math:`\mathcal P` and private
oracle spaces :math:`\mathcal L_j`, closed by feedback through the oracles :math:`O_j` ("ports"). With
:math:`S = \begin{pmatrix} A & B \\ C & D \end{pmatrix}` and :math:`\hat O(z) = \bigoplus_j z O_j`, the
transfer function is :math:`F(z) = A + B\hat O(z)(I - D\hat O(z))^{-1}C = \sum_n G_n z^n`
(Low, arXiv:2610.01125, eqs. 1.1-1.4). Unrolling the feedback for :math:`N` rounds between a rank-one input
clock :math:`g` and output clock :math:`h` block-encodes :math:`\tilde G_N / \alpha_{\text{clk}}` with
:math:`\tilde G_N = \sum_{n<N} c_n G_n`, :math:`c_n = \alpha_{\text{clk}} \sum_i h_{i+n} g_i` (eqs. 1.9-1.10).
The uniform clock gives :math:`c_n = 1 - n/N` at normalization one, within :math:`2\sqrt{W/N}` of
:math:`F(1)` (Belovs-Jeffery-Yolcu) for catalyst weight :math:`W`; flat and smoothed clocks
(:mod:`qrisp.block_encodings._clocks`) trade normalization for faster convergence.

Register layout (see the M0 design note):

* ``is_port`` (1 qubit): 0 = public sector, 1 = port sector.
* ``idx`` (``k_idx = max(ceil(log2 N), ceil(log2 m_pad))`` qubits): clock slot in the public sector (lower
  ``ceil(log2 N)`` bits, active slot 0), port index in the port sector (lower ``ceil(log2 m_pad)`` bits).
  Bits above a view stay 0; every comparison uses the full register. A horizon below a power of two is
  handled by zero-padding the clocks and rotating the output clock by ``N``.
* ``workspace``: #1041 shared workspace sized to the largest port; persistent across rounds.
* scratch (one flag): allocated once outside ``jrange``.

Modules: ``query`` (:math:`F = zO`), ``cayley`` / ``weighted_cayley``
(:math:`F(1) = (I - iY)(I + iY)^{-1}`, :math:`Y = \sum_j c_j A_j / \Lambda`), and ``time_ordered``
(milestone H1): Chen-Gao-Wang-Zhou's chain :math:`S^\circ = R_{J-1} \cdots R_0` of partially transmitting
Cayley taps on one *indexed* HAM-T port (arXiv:2608.06094, eqs. 18-22), with
:math:`F(1) = U_C = \prod_j (I - iwH_j/2\alpha)(I + iwH_j/2\alpha)^{-1}`, :math:`w = \alpha T/J`. The time
label of the port lives in the port field of ``idx``, and the HAM-T oracle receives that view as its first
operand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import numpy as np

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings._time_indexed import TimeIndexedBlockEncoding
from qrisp.block_encodings.ancilla_layout import _AncillaLayout, _maximum_layout_size, _qf_template
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.block_encoding_linear_combination import _make_lcu_branch
from qrisp.block_encodings.block_encoding_oracle import OracleBlockEncoding, _validate_cost
from qrisp.block_encodings.predicates import _is_real
from qrisp.core.gate_application_functions import cx, h, mcx, p, ry, x, z
from qrisp.environments import control, invert
from qrisp.jasp import jrange, q_switch, qache
from qrisp.qtypes import QuantumBool

_KINDS = ("query", "cayley", "chain")
_CHAIN_FACTORIZATIONS = ("dyadic", "naive")
_MAX_PLAIN_MCX_CONTROLS = 2  # wider all-zero checks use the linear balauca decomposition
_MIN_HORIZON = 2


def _flag_all_zero(qubits: list, flag: QuantumBool) -> None:
    """Toggle ``flag`` iff every qubit in ``qubits`` is 0 (an empty list counts as all-zero)."""
    if len(qubits) == 0:
        x(flag)
    elif len(qubits) <= _MAX_PLAIN_MCX_CONTROLS:
        mcx(qubits, flag, ctrl_state=0)
    else:
        # The default decomposition of a wide qubit-list mcx grows exponentially in Jasp; balauca is linear.
        mcx(qubits, flag, ctrl_state=0, method="balauca")


def _resolve_port_costs(terms: Sequence, costs: Sequence | None = None) -> list[float]:
    """Resolve one cost per port from ``costs`` and costs attached via :meth:`BlockEncoding.as_oracle`.

    Unspecified costs default to 1 (pure query counting). A length mismatch or a conflict between an
    attached cost and ``costs[j]`` raises, listing the flattened terms.
    """
    attached = [be.cost if isinstance(be, OracleBlockEncoding) else None for _, be in terms]
    if costs is None:
        costs = [None] * len(terms)
    elif len(costs) != len(terms):
        listing = "\n".join(
            f"  term {j}: coefficient {c}, {type(be).__name__}, num_ancs={be.num_ancs}"
            for j, (c, be) in enumerate(terms)
        )
        raise ValueError(f"Got {len(costs)} costs for {len(terms)} terms after flattening:\n{listing}")
    resolved = []
    for j, (raw, att) in enumerate(zip(costs, attached)):
        given = _validate_cost(raw)
        if given is not None and att is not None and given != att:
            raise ValueError(f"Term {j} has attached cost {att} but costs[{j}] = {given}.")
        resolved.append(given if given is not None else (att if att is not None else 1.0))
    return resolved


def _noop(*args) -> None:
    """Switch branch for a port with nothing to do this round."""


def _pad_clock(g: np.ndarray, h_out: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad clock vectors of length N to 2^k slots; rotate the output clock by N.

    After the last of N rounds, the public output of round o sits at slot (o - N) mod 2^k, because
    ``idx_clk -= 1`` wraps modulo 2^k. Rotating the output clock left by N aligns it with those slots.
    """
    N, M = len(g), 2**k
    g_pad, h_pad = np.zeros(M), np.zeros(M)
    g_pad[:N], h_pad[:N] = g, h_out
    return g_pad, np.roll(h_pad, -N)


class _Transducer:
    """A transducer over block-encoded oracle ports (private, M0).

    Use the constructors :meth:`query`, :meth:`cayley` and :meth:`weighted_cayley`, then
    :meth:`to_block_encoding`.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        kind: str,
        terms: Sequence,
        costs: Sequence | None = None,
        delays: Sequence | None = None,
        factorization: str = "dyadic",
    ) -> None:
        terms, delays = self._validate_module(kind, terms, delays)
        if factorization not in _CHAIN_FACTORIZATIONS:
            raise ValueError(f"Unknown chain factorization {factorization!r}; use one of {_CHAIN_FACTORIZATIONS}.")
        self.factorization = factorization
        weights, phases = self._port_weights(kind, terms)
        layouts = [_AncillaLayout.from_templates(be._anc_templates) for _, be in terms]
        if not all(layout.has_static_sizes for layout in layouts):
            raise NotImplementedError("M0 requires ports with static ancilla sizes.")

        self.kind = kind
        self.terms = terms
        self.costs = _resolve_port_costs(terms, costs)
        self.Lambda = float(sum(weights))
        self.weights = np.array(weights) / self.Lambda
        self.phases = phases
        self.layouts = layouts
        self.m = len(terms)
        self.p = math.ceil(math.log2(self.m)) if self.m > 1 else 0  # idx_port width
        self.m_pad = 2**self.p
        self.ws_size = int(_maximum_layout_size(layouts))
        self.num_ops = terms[0][1].num_ops
        self.indexed = kind == "chain"  # the port oracle also receives the idx_port view (time label)
        if self.indexed:
            self._setup_chain(terms[0][1])
        self.delays = delays
        self.R = max(delays)  # macro-round length: every delay divides it
        self.b = int(math.log2(self.R))  # delay-field width, stored in idx above the port bits

    @staticmethod
    def _validate_module(kind: str, terms: Sequence, delays: Sequence | None) -> tuple[list, list[int]]:
        """Check the module kind, the port list and the port delays; return them as lists."""
        if kind not in _KINDS:
            raise ValueError(f"Unknown transducer module {kind!r}.")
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
            raise ValueError(f"Port delays must be Python int powers of two (prototype), but got {delays}.")
        if len({be.num_ops for _, be in terms}) != 1:
            raise ValueError("All ports must act on the same number of operands.")
        return terms, delays

    @staticmethod
    def _port_weights(kind: str, terms: list) -> tuple[list[float], list[float]]:
        """Return the port weights |c_j alpha_j| and sign phases; check port types and hermiticity."""
        weights, phases = [], []
        for c, be in terms:
            if not isinstance(be, BlockEncoding):
                raise TypeError(f"Expected a BlockEncoding port, but got {type(be).__name__}.")
            if kind in {"cayley", "chain"} and not be.is_hermitian:
                raise NotImplementedError(
                    "A Cayley junction requires a Hermitian (self-inverse) block-encoding unitary; "
                    "dilation of non-Hermitian ports arrives in M1."
                )
            eff = c * be.alpha
            if isinstance(eff, jax.core.Tracer) or not _is_real(eff):
                raise NotImplementedError("M0 supports real, static coefficients only.")
            eff = float(np.real(eff))
            if eff == 0:
                raise ValueError("Port coefficients must be nonzero.")
            weights.append(abs(eff))
            phases.append(0.0 if eff > 0 else np.pi)  # -V_j is still self-inverse
        return weights, phases

    def _setup_chain(self, ham_t: TimeIndexedBlockEncoding) -> None:
        """Time grid and tap rotation of the time-ordered chain (Chen et al., eq. 18)."""
        self.J = ham_t.J
        self.p = ham_t.time_qubits  # the port field holds the time label
        self.num_ops = ham_t.num_system_ops
        self.w = ham_t.alpha * ham_t.T / ham_t.J
        c, s = (1 - self.w / 2) / (1 + self.w / 2), math.sqrt(2 * self.w) / (1 + self.w / 2)
        self.tap_angle = 2 * math.atan2(s, c)  # R_y(tap_angle) diag(1, i) = [[c, -is], [s, ic]]
        # Dyadic factorization (arXiv:2608.30629, Lemma 10): M_in(r) = R_y(2 atan2(1, r)) Z and
        # M_out(r) = R_y(2 atan2(r, 1)) Z on time bit l with r = c^(2^l); Rot(c^J) = R_y(2 acos(c^J)).
        powers = [c ** (2**ell) for ell in range(self.p)]
        self.m_in_angles = [2 * math.atan2(1.0, r) for r in powers]
        self.m_out_angles = [2 * math.atan2(r, 1.0) for r in powers]
        if self.factorization == "dyadic" and self.w > 1:
            raise ValueError(f"The dyadic chain needs J >= alpha T (w <= 1), but w = {self.w}; increase J.")
        self.rot_angle = 2 * math.acos(c**self.J) if c > 0 else float("nan")

    # -- constructors --------------------------------------------------------------------------------
    @classmethod
    def query(cls, block_encoding: BlockEncoding) -> _Transducer:
        """Direct oracle query, :math:`F(z) = zO` (Low eq. 5.4)."""
        return cls("query", [(1.0, block_encoding)])

    @classmethod
    def cayley(cls, block_encoding: BlockEncoding) -> _Transducer:
        r"""Cayley junction on one Hermitian port, :math:`F(1) = (I - iA/\alpha)(I + iA/\alpha)^{-1}`."""
        return cls("cayley", [(1.0, block_encoding)])

    @classmethod
    def time_ordered(cls, ham_t: TimeIndexedBlockEncoding, factorization: str = "dyadic") -> _Transducer:
        r"""Time-ordered Cayley chain on one indexed HAM-T port (Chen-Gao-Wang-Zhou, arXiv:2608.06094).

        The transfer function at :math:`z = 1` is the time-ordered Cayley product
        :math:`U_C = \prod_{j=J-1}^{0} (I - iwH_j/2\alpha)(I + iwH_j/2\alpha)^{-1}` with :math:`w = \alpha T/J`,
        which approximates :math:`\mathcal T e^{-i\int_0^T H(t)\,dt}` to
        :math:`\beta T^2/2J + (\alpha T)^3/12J^2` (their eq. 13). One HAM-T query per round.

        ``factorization="dyadic"`` (default) applies :math:`S^\circ` with :math:`O(a + \log J)` gates through the
        dyadic factorization of arXiv:2608.30629 (Lemma 10, Prop. 11); ``"naive"`` applies the :math:`J` taps
        one by one (:math:`O(J(a + \log J))` gates), kept as a reference.
        """
        return cls("chain", [(1.0, ham_t)], factorization=factorization)

    @classmethod
    def weighted_cayley(
        cls, terms: Sequence | BlockEncoding, costs: Sequence | None = None, delays: Sequence | None = None
    ) -> _Transducer:
        r"""Weighted Cayley junction (Low eq. 1.51b / Lemma 5.2) over ``(coefficient, BlockEncoding)`` terms.

        ``terms`` may also be a block encoding, whose ``.terms`` (#1041) are used as ports. Optional port
        ``delays`` :math:`r_j` (powers of two in the prototype) realize :math:`G(z) = F(z^{r_1}, \dots, z^{r_m})`:
        port :math:`j` is queried :math:`\lfloor (N-1)/r_j \rfloor` times (Low, Thm 2.2, Sec. 6.1.1).
        """
        if isinstance(terms, BlockEncoding):
            terms = terms._get_lcu_terms()
        return cls("cayley", terms, costs, delays)

    # -- circuit pieces ------------------------------------------------------------------------------
    def _port_amplitudes(self) -> np.ndarray:
        amps = np.zeros(self.m_pad)
        amps[: self.m] = np.sqrt(self.weights)
        return amps

    def _system(self, is_port, idx, idx_port, workspace, zq, k_idx: int) -> None:  # noqa: PLR0913, PLR0917
        """One application of the system matrix S on the active subspace (sizes passed statically)."""
        if self.kind == "chain":
            self._chain_system(is_port, idx, workspace, zq, k_idx)
            return
        idx_bits = [idx[i] for i in range(k_idx)]
        if self.kind == "query":
            _flag_all_zero(idx_bits, zq)  # public slot 0 <-> port 0
            with control(zq):
                x(is_port)
            _flag_all_zero(idx_bits, zq)
            return
        if self.m > 1:
            with control(is_port[0]):
                with invert():
                    prepare(idx_port, self._port_amplitudes())
        ws_bits = [workspace[i] for i in range(self.ws_size)] if workspace is not None else []
        _flag_all_zero(idx_bits + ws_bits, zq)
        with control(zq):  # public slot 0 <-> port 0 with zero workspace; -i on port -> public
            p(-np.pi / 2, is_port)
            x(is_port)
        x(zq)
        with control(zq):  # every other port state: phase i
            p(np.pi / 2, is_port)
        x(zq)
        _flag_all_zero(idx_bits + ws_bits, zq)
        if self.m > 1:
            with control(is_port[0]):
                prepare(idx_port, self._port_amplitudes())

    def _xor_port_label(self, is_port, idx, mask: int) -> None:
        """XOR the port field of ``idx`` with the static ``mask`` on the port sector only."""
        for bit in range(self.p):
            if (mask >> bit) & 1:
                cx(is_port[0], idx[bit])

    def _chain_system(self, is_port, idx, workspace, zq, k_idx: int) -> None:  # noqa: PLR0913, PLR0917
        r"""One application of :math:`S^\circ = R_{J-1} \cdots R_0` (Chen et al., eqs. 18, 21-22).

        Tap :math:`R_j` acts on public slot 0 and port label :math:`j`: with a zero workspace it applies
        :math:`\begin{pmatrix} c & -is \\ s & ic \end{pmatrix}` on ``is_port``; port label :math:`j` with a
        nonzero workspace gets the phase :math:`i`; all other states are untouched. Each tap is realized at
        label 0 between XOR relabellings of the port field (verified classically in H0).
        """
        idx_bits = [idx[i] for i in range(k_idx)]
        ws_bits = [workspace[i] for i in range(self.ws_size)] if workspace is not None else []
        previous = 0
        for j in range(self.J):  # R_0 first
            self._xor_port_label(is_port, idx, previous ^ j)
            previous = j
            _flag_all_zero(idx_bits, zq)  # public slot 0 or port label j
            with control(zq):
                p(np.pi / 2, is_port)  # phase i on port label j, any workspace
            if ws_bits:
                _flag_all_zero(idx_bits, zq)
                _flag_all_zero(idx_bits + ws_bits, zq)
            with control(zq):
                ry(self.tap_angle, is_port)  # (c, s) rotation with the public slot, zero workspace only
            _flag_all_zero(idx_bits + ws_bits, zq)
        self._xor_port_label(is_port, idx, previous)

    def _time_bit_gate(self, flag, idx, ell: int, angle: float) -> None:
        """Apply the self-inverse M(r) = R_y(angle) Z to time bit ``ell``, controlled on ``flag``."""
        with control(flag[0]):
            z(idx[ell])
            ry(angle, idx[ell])

    def _next_flag(self, flags, idx, ell: int) -> None:
        """Toggle flags[ell + 1] iff flags[ell] = 1 and time bit ``ell`` = 0."""
        x(idx[ell])
        mcx([flags[ell][0], idx[ell]], flags[ell + 1][0])
        x(idx[ell])

    def _dyadic_w_dagger(self, is_port, idx, ws_bits, flags, angles) -> None:  # noqa: PLR0913, PLR0917
        r"""Apply :math:`\widehat W^\dagger` (arXiv:2608.30629, Sec. 3.2).

        For l = 0, ..., m - 1: M(c^{2^l}) on time bit l, controlled on ``is_port = 1``, a zero workspace and
        time bits below l all zero. The flags f_l are built incrementally (f_{l+1} = f_l and T_l = 0) after
        T_l's gate has acted, and uncomputed in reverse order at the end: f_{l+1} depends only on bits that no
        later gate touches.
        """
        m = self.p
        x(is_port)
        _flag_all_zero([is_port[0], *ws_bits], flags[0])  # f_0 = [port sector] and [ws = 0]
        x(is_port)
        for ell in range(m):
            if ell:
                self._next_flag(flags, idx, ell - 1)
            self._time_bit_gate(flags[ell], idx, ell, angles[ell])
        for ell in range(m - 1, 0, -1):
            self._next_flag(flags, idx, ell - 1)
        x(is_port)
        _flag_all_zero([is_port[0], *ws_bits], flags[0])
        x(is_port)

    def _dyadic_chain_system(self, is_port, idx, workspace, scratch, k_idx: int) -> None:  # noqa: PLR0913, PLR0917
        r"""Apply the dyadic factorization of the chain with :math:`O(a + \log J)` gates.

        :math:`S^\circ = \widehat W_{out}\,\widehat{Rot}(c^J)\,\Phi_P\,\widehat W_{in}^\dagger`
        (arXiv:2608.30629, eq. 35). Verified classically against the naive tap product in our encoding
        (Drafts, h2/check_dyadic.py).
        """
        zq, flags = scratch[0], scratch[1:]
        idx_bits = [idx[i] for i in range(k_idx)]
        ws_bits = [workspace[i] for i in range(self.ws_size)] if workspace is not None else []
        self._dyadic_w_dagger(is_port, idx, ws_bits, flags, self.m_in_angles)  # W_in^dagger
        p(np.pi / 2, is_port)  # Phi_P: phase i on the whole port sector
        _flag_all_zero(idx_bits + ws_bits, zq)
        with control(zq):
            ry(self.rot_angle, is_port)  # Rot(c^J) between public slot 0 and port label 0
        _flag_all_zero(idx_bits + ws_bits, zq)
        with invert():
            self._dyadic_w_dagger(is_port, idx, ws_bits, flags, self.m_out_angles)  # W_out

    def _oracles(self, is_port, idx_port, workspace, operands, scheduled: Sequence[bool]) -> None:  # noqa: PLR0913, PLR0917
        """Apply the scheduled ports to their whole sector (all delay slots at once)."""
        if not any(scheduled):
            return
        has_ws = workspace is not None
        branches = [
            _make_lcu_branch(be.unitary, layout, has_ws, phase, phase != 0.0) if due else _noop
            for (_, be), layout, phase, due in zip(self.terms, self.layouts, self.phases, scheduled)
        ]
        args = ([workspace] if has_ws else []) + ([idx_port] if self.indexed else []) + list(operands)
        with control(is_port[0]):
            if self.m == 1:
                branches[0](*args)
            else:
                q_switch(idx_port, branches, *args)

    def _shift_delays(self, is_port, idx, idx_port) -> None:
        """Advance every port's ring buffer: s_j -> s_j - 1 mod r_j on its lower log2(r_j) delay bits."""
        p_bits = self.p

        def shifter(r):
            b_j = int(math.log2(r))
            if b_j == 0:
                return _noop

            def shift(idx_arg):
                slot = _qf_template(b_j).construct(reg=idx_arg.reg[p_bits : p_bits + b_j])
                slot -= 1

            return shift

        branches = [shifter(r) for r in self.delays]
        with control(is_port[0]):
            if self.m == 1:
                branches[0](idx)
            else:
                q_switch(idx_port, branches, idx)

    def _views(self, idx, k: int, k_idx: int):
        """Return the clock view (lower k bits) and the port view (lower p bits) of ``idx``."""
        idx_clk = idx if k == k_idx else _qf_template(k).construct(reg=idx.reg[:k])
        if self.p == 0:
            return idx_clk, None
        if self.p == k_idx:
            return idx_clk, idx
        return idx_clk, _qf_template(self.p).construct(reg=idx.reg[: self.p])

    def _split_args(self, args):
        """Split ``(is_port, idx, [workspace], *operands)`` into its parts."""
        is_port, idx = args[0], args[1]
        if self.ws_size:
            return is_port, idx, args[2], args[3:]
        return is_port, idx, None, args[2:]

    def _system_on_ready(self, is_port, idx, idx_port, workspace, scratch, k_idx: int) -> None:  # noqa: PLR0913, PLR0917
        """Apply S to public slot 0 and to port states at delay slot 0; buffered states wait untouched."""
        if self.kind == "chain" and self.factorization == "dyadic":
            self._dyadic_chain_system(is_port, idx, workspace, scratch, k_idx)
            return
        if self.b == 0:  # without delays every port state is ready
            self._system(is_port, idx, idx_port, workspace, scratch[0], k_idx)
            return
        zq, slot_zero, waiting = scratch
        delay_bits = [idx[i] for i in range(self.p, self.p + self.b)]
        _flag_all_zero(delay_bits, slot_zero)
        x(slot_zero)
        mcx([is_port[0], slot_zero[0]], waiting[0])  # waiting = port sector and delay slot != 0
        x(slot_zero)
        with control(waiting[0], ctrl_state=0):
            self._system(is_port, idx, idx_port, workspace, zq, k_idx)
        x(slot_zero)  # S keeps ready states ready, so the same flags uncompute
        mcx([is_port[0], slot_zero[0]], waiting[0])
        x(slot_zero)
        _flag_all_zero(delay_bits, slot_zero)

    # -- compilation -----------------------------------------------------------------------------------
    def to_block_encoding(self, N: int | None = None, clock: tuple | None = None) -> BlockEncoding:
        r"""Unroll the feedback over ``N`` rounds with a rank-one clock.

        The result block-encodes :math:`\tilde G_N / \alpha_{\text{clk}}` with
        :math:`\tilde G_N = \sum_{n<N} c_n G_n` and :math:`c_n = \alpha_{\text{clk}} \sum_i h_{i+n} g_i`
        (Low, arXiv:2610.01125, eqs. 1.9-1.10), using ``N`` applications of :math:`S` and ``N - 1``
        controlled calls per port.

        Parameters
        ----------
        N : int, optional
            Horizon for the uniform clock :math:`g = h = (1, \dots, 1)/\sqrt N`, which gives
            :math:`c_n = 1 - n/N` and :math:`\alpha_{\text{clk}} = 1`. Ignored if ``clock`` is given.
        clock : tuple(ndarray, ndarray, float), optional
            A rank-one clock ``(g, h, alpha_clk)``: real input and output clock vectors of equal length
            ``N`` with unit norm, and the clock normalization. See :mod:`qrisp.block_encodings._clocks`.

        Returns
        -------
        BlockEncoding
            The unrolled transducer with ``alpha = alpha_clk``.

        """
        g, h_out, alpha_clk = self._resolve_clock(N, clock)
        N = len(g)
        k = max(1, math.ceil(math.log2(N)))  # idx_clk width; idx_clk -= 1 wraps mod 2^k
        uniform_pow2 = clock is None and N == 2**k
        g_pad, h_circ = _pad_clock(g, h_out, k)
        ws_size, p_bits, R, b = self.ws_size, self.p, self.R, self.b
        k_idx = max(k, p_bits + b)  # public: clock slot; port: port index, then delay slot
        n_scratch = 1 if b == 0 else 3  # zero-check flag (+ ready flags with delays)
        if self.kind == "chain" and self.factorization == "dyadic":
            n_scratch = 1 + p_bits  # zero-check flag + one dyadic flag per time bit

        def views(idx):
            return self._views(idx, k, k_idx)

        def step(is_port, idx, workspace, scratch, operands, k_mod, oracles):  # noqa: PLR0913, PLR0917
            idx_clk, idx_port = views(idx)
            self._system_on_ready(is_port, idx, idx_port, workspace, scratch, k_idx)
            if oracles:  # port j fires in rounds k = r_j - 1 (mod r_j): once per buffered amplitude
                scheduled = [k_mod % r == r - 1 for r in self.delays]
                self._oracles(is_port, idx_port, workspace, operands, scheduled)
            with control(is_port[0], ctrl_state=0):
                idx_clk -= 1  # wraps mod 2^k
            if b:
                self._shift_delays(is_port, idx, idx_port)

        split = self._split_args

        @qache
        def macro_round(*args):  # R rounds; every delay divides R, so the oracle schedule is static
            core, scratch = args[:-n_scratch], args[-n_scratch:]
            is_port, idx, workspace, operands = split(core)
            for k_mod in range(R):
                step(is_port, idx, workspace, scratch, operands, k_mod, True)

        def unitary(*args):
            is_port, idx, workspace, operands = split(args)
            idx_clk, _ = views(idx)
            scratch = [QuantumBool() for _ in range(n_scratch)]  # allocated once, |0> after every round
            if uniform_pow2:
                h(idx_clk)  # P_in: uniform clock
            else:
                prepare(idx_clk, g_pad)  # P_in
            for _ in jrange((N - 1) // R):
                macro_round(*args, *scratch)
            for k_mod in range((N - 1) % R):  # remaining oracle rounds; (N - 1) // R * R = 0 mod r_j
                step(is_port, idx, workspace, scratch, operands, k_mod, True)
            step(is_port, idx, workspace, scratch, operands, (N - 1) % R, False)  # last round: S only
            if uniform_pow2:
                h(idx_clk)  # P_out^dagger
            else:
                with invert():
                    prepare(idx_clk, h_circ)  # P_out^dagger
            for flag in scratch:
                flag.delete()

        ancillas = [_qf_template(1), _qf_template(k_idx)] + ([_qf_template(ws_size)] if ws_size else [])
        return BlockEncoding(alpha_clk, ancillas, unitary, num_ops=self.num_ops, is_hermitian=False)

    @staticmethod
    def _resolve_clock(N: int | None, clock: tuple | None) -> tuple[np.ndarray, np.ndarray, float]:
        """Validate ``clock`` or build the uniform clock of horizon ``N``."""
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

    # -- classical reference -----------------------------------------------------------------------
    def catalyst_weight_bound(self) -> float:
        """Upper bound on the catalyst weight W (query: 1, Cayley: 2, chain: alpha T by Chen et al. eq. 24)."""
        if self.kind == "chain":
            ham_t = self.terms[0][1]
            return float(ham_t.alpha * ham_t.T)
        return 1.0 if self.kind == "query" else 2.0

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

r"""Private transducer core with uniform-clock unrolling (prototype, milestone M0).

A transducer is a known unitary system matrix :math:`S` on a public space :math:`\mathcal P` and private
oracle spaces :math:`\mathcal L_j`, closed by feedback through the oracles :math:`O_j` ("ports"). With
:math:`S = \begin{pmatrix} A & B \\ C & D \end{pmatrix}` and :math:`\hat O(z) = \bigoplus_j z O_j`, the
transfer function is :math:`F(z) = A + B\hat O(z)(I - D\hat O(z))^{-1}C = \sum_n G_n z^n`
(Low, arXiv:2610.01125, eqs. 1.1-1.4). Unrolling the feedback for :math:`N` rounds with uniform input and
output clocks block-encodes :math:`\tilde G_N = \sum_{n<N} (1 - n/N) G_n` at normalization one; its distance
to :math:`F(1)` is at most :math:`2\sqrt{W/N}` (Belovs-Jeffery-Yolcu) for catalyst weight :math:`W`.

Register layout (see the M0 design note):

* ``is_port`` (1 qubit): 0 = public sector, 1 = port sector.
* ``idx`` (``k_idx = max(log2 N, ceil(log2 m_pad))`` qubits): clock slot in the public sector (lower
  ``log2 N`` bits, active slot 0), port index in the port sector (lower ``ceil(log2 m_pad)`` bits).
  Bits above a view stay 0; every comparison uses the full register.
* ``workspace``: #1041 shared workspace sized to the largest port; persistent across rounds.
* scratch (one flag): allocated once outside ``jrange``.

Modules: ``query`` (:math:`F = zO`), ``cayley`` / ``weighted_cayley``
(:math:`F(1) = (I - iY)(I + iY)^{-1}`, :math:`Y = \sum_j c_j A_j / \Lambda`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import numpy as np

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.ancilla_layout import _AncillaLayout, _maximum_layout_size, _qf_template
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.block_encoding_linear_combination import _make_lcu_branch
from qrisp.block_encodings.block_encoding_oracle import OracleBlockEncoding, _validate_cost
from qrisp.block_encodings.predicates import _is_real
from qrisp.core.gate_application_functions import h, mcx, p, x
from qrisp.environments import control, invert
from qrisp.jasp import jrange, q_switch, qache
from qrisp.qtypes import QuantumBool

_KINDS = ("query", "cayley")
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


class _Transducer:
    """A transducer over block-encoded oracle ports (private, M0).

    Use the constructors :meth:`query`, :meth:`cayley` and :meth:`weighted_cayley`, then
    :meth:`to_block_encoding`.
    """

    def __init__(self, kind: str, terms: Sequence, costs: Sequence | None = None) -> None:
        if kind not in _KINDS:
            raise ValueError(f"Unknown transducer module {kind!r}.")
        terms = list(terms)
        if not terms:
            raise ValueError("At least one port is required.")
        if kind == "query" and len(terms) != 1:
            raise ValueError("The query module has exactly one port.")
        if len({be.num_ops for _, be in terms}) != 1:
            raise ValueError("All ports must act on the same number of operands.")
        weights, phases = [], []
        for c, be in terms:
            if not isinstance(be, BlockEncoding):
                raise TypeError(f"Expected a BlockEncoding port, but got {type(be).__name__}.")
            if kind == "cayley" and not be.is_hermitian:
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
    def weighted_cayley(cls, terms: Sequence | BlockEncoding, costs: Sequence | None = None) -> _Transducer:
        """Weighted Cayley junction (Low eq. 1.51b / Lemma 5.2) over ``(coefficient, BlockEncoding)`` terms.

        ``terms`` may also be a block encoding, whose ``.terms`` (#1041) are used as ports.
        """
        if isinstance(terms, BlockEncoding):
            terms = terms._get_lcu_terms()
        return cls("cayley", terms, costs)

    # -- circuit pieces ------------------------------------------------------------------------------
    def _port_amplitudes(self) -> np.ndarray:
        amps = np.zeros(self.m_pad)
        amps[: self.m] = np.sqrt(self.weights)
        return amps

    def _system(self, is_port, idx, idx_port, workspace, zq, k_idx: int) -> None:  # noqa: PLR0913, PLR0917
        """One application of the system matrix S on the active subspace (sizes passed statically)."""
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

    def _oracles(self, is_port, idx_port, workspace, operands) -> None:
        has_ws = workspace is not None
        branches = [
            _make_lcu_branch(be.unitary, layout, has_ws, phase, phase != 0.0)
            for (_, be), layout, phase in zip(self.terms, self.layouts, self.phases)
        ]
        args = ([workspace] if has_ws else []) + list(operands)
        with control(is_port[0]):
            if self.m == 1:
                branches[0](*args)
            else:
                q_switch(idx_port, branches, *args)

    # -- compilation -----------------------------------------------------------------------------------
    def to_block_encoding(self, N: int) -> BlockEncoding:
        r"""Uniform-clock unrolling over ``N`` rounds: a block encoding of :math:`\tilde G_N` with alpha = 1.

        Uses ``N`` applications of :math:`S` and ``N - 1`` controlled calls per port.
        """
        if not (isinstance(N, int) and N >= _MIN_HORIZON and N & (N - 1) == 0):
            raise ValueError(f"N must be a Python int power of two with N >= 2, but got {N!r}.")
        k = int(math.log2(N))
        k_idx = max(k, self.p)
        ws_size, p_bits = self.ws_size, self.p

        def views(idx):
            idx_clk = idx if k == k_idx else _qf_template(k).construct(reg=idx.reg[:k])
            if p_bits == 0:
                idx_port = None
            elif p_bits == k_idx:
                idx_port = idx
            else:
                idx_port = _qf_template(p_bits).construct(reg=idx.reg[:p_bits])
            return idx_clk, idx_port

        def step(is_port, idx, workspace, zq, operands, oracles):  # noqa: PLR0913, PLR0917
            idx_clk, idx_port = views(idx)
            self._system(is_port, idx, idx_port, workspace, zq, k_idx)
            if oracles:
                self._oracles(is_port, idx_port, workspace, operands)
            with control(is_port[0], ctrl_state=0):
                idx_clk -= 1  # wraps mod N = 2^k

        def split(args):
            is_port, idx = args[0], args[1]
            workspace = args[2] if ws_size else None
            rest = args[3:] if ws_size else args[2:]
            return is_port, idx, workspace, rest

        @qache
        def round_with_oracles(*args):
            *core, zq = args
            is_port, idx, workspace, operands = split(core)
            step(is_port, idx, workspace, zq, operands, True)

        def unitary(*args):
            is_port, idx, workspace, operands = split(args)
            idx_clk, _ = views(idx)
            zq = QuantumBool()  # scratch: allocated once, returned to |0> every round
            h(idx_clk)  # P_in: uniform clock
            for _ in jrange(N - 1):
                round_with_oracles(*args, zq)
            step(is_port, idx, workspace, zq, operands, False)  # last round: S only
            h(idx_clk)  # P_out^dagger
            zq.delete()

        ancillas = [_qf_template(1), _qf_template(k_idx)] + ([_qf_template(ws_size)] if ws_size else [])
        return BlockEncoding(1.0, ancillas, unitary, num_ops=self.num_ops, is_hermitian=False)

    # -- classical reference -----------------------------------------------------------------------
    def catalyst_weight_bound(self) -> float:
        """Upper bound on the catalyst weight W used for the uniform-clock error bound (Cayley: 2)."""
        return 1.0 if self.kind == "query" else 2.0

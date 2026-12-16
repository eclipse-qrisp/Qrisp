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

"""Private unitary feedback transducer backend for time-dependent Hamiltonian simulation.

Implements Low (arXiv:2610.01125) rank-one clock-unrolled unitary transducers, the
time-ordered Cayley chain of Chen-Gao-Wang-Zhou (arXiv:2608.06094) with the
O(a + log J) dyadic factorization (arXiv:2608.30629), one-step Oblivious Amplitude
Amplification (OAA), and centralized error-budget allocation.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from qrisp.alg_primitives.amplitude_amplification import amplitude_amplification
from qrisp.alg_primitives.reflection import reflection
from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.ancilla_layout import _AncillaLayout, _qf_template
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.block_encoding_linear_combination import _make_lcu_branch
from qrisp.block_encodings.predicates import _is_real
from qrisp.core.gate_application_functions import cx, gphase, h, mcx, p, ry, x, z
from qrisp.environments import conjugate, control, invert
from qrisp.jasp import jrange, qache
from qrisp.qtypes import QuantumBool

_CHAIN_FACTORIZATIONS = ("dyadic", "naive")
_MAX_PLAIN_MCX_CONTROLS = 2  # wider all-zero checks use linear balauca decomposition
_MIN_HORIZON = 2
_OAA_ALPHA_MAX = 2.0
_OAA_BUDGET_FACTOR = 0.9  # reserve 10% margin for O(eps^2) robust-OAA terms


@dataclass(frozen=True)
class _ErrorBudget:
    """Error allocation across discretization and clock approximation."""

    eps_disc: float
    eps_clk: float


@dataclass(frozen=True)
class _Regs:
    """Register bundle for one transducer step."""

    is_port: Any
    idx: Any
    idx_port: Any
    workspace: Any
    scratch: list
    k_idx: int


def _check_positive_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, jax.core.Tracer)) or not _is_real(value):
        raise ValueError(f"{name} must be a finite, positive real number, but got {value!r}.")
    val = float(np.real(value))
    if not (math.isfinite(val) and val > 0):
        raise ValueError(f"{name} must be a finite, positive real number, but got {value!r}.")
    return val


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


def _flag_all_zero(qubits: list, flag: QuantumBool) -> None:
    """Toggle ``flag`` iff every qubit in ``qubits`` is 0 (empty list counts as all-zero)."""
    if len(qubits) == 0:
        x(flag)
    elif len(qubits) <= _MAX_PLAIN_MCX_CONTROLS:
        mcx(qubits, flag, ctrl_state=0)
    else:
        mcx(qubits, flag, ctrl_state=0, method="balauca")


def _pad_clock(g: np.ndarray, h_out: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad length-N clock vectors to ``2**k`` slots and left-rotate ``h_out`` by ``N``."""
    N, M = len(g), 1 << k
    g_pad, h_pad = np.zeros(M), np.zeros(M)
    g_pad[:N], h_pad[:N] = g, h_out
    return g_pad, np.roll(h_pad, -N)


def _oaa_one_step(be: BlockEncoding) -> BlockEncoding:
    """Apply exact one-step Oblivious Amplitude Amplification to a near-unitary ``BlockEncoding``.

    Valid for ``1 <= alpha <= 2``. Prepends one attenuation qubit when ``1 < alpha < 2`` so
    the amplified block encoding has exact normalization ``alpha = 1.0`` without needing
    ``operand_prep``. Reuses Qrisp's :func:`amplitude_amplification` and :func:`reflection`.
    """
    alpha = _check_positive_real(be.alpha, "alpha")
    if alpha <= 1.0 + 1e-12:
        return be
    if alpha > _OAA_ALPHA_MAX + 1e-12:
        raise ValueError(f"One-step OAA requires alpha <= 2, but got alpha = {alpha}.")

    needs_atten = not math.isclose(alpha, _OAA_ALPHA_MAX, rel_tol=0.0, abs_tol=1e-12)
    n_total_anc = be.num_ancs + int(needs_atten)
    if n_total_anc == 0:
        raise ValueError("One-step OAA requires at least one ancilla qubit.")

    phi = 2.0 * math.acos(min(alpha / _OAA_ALPHA_MAX, 1.0)) if needs_atten else 0.0
    inner = be.unitary
    templates = ([QuantumBool().template()] if needs_atten else []) + list(be._anc_templates)
    anc_indices = list(range(n_total_anc))

    def u_prime(*args):
        if needs_atten:
            atten, rest = args[0], args[1:]
            inner(*rest)
            ry(phi, atten)
        else:
            inner(*args)

    def reflect_ancs(*args):
        reflection(args[:n_total_anc])

    def oaa_unitary(*args):
        u_prime(*args)
        amplitude_amplification(
            list(args),
            state_function=u_prime,
            oracle_function=reflect_ancs,
            iter=1,
            reflection_indices=anc_indices,
        )
        gphase(np.pi, args[n_total_anc][0])

    return BlockEncoding(1.0, templates, oaa_unitary, num_ops=be.num_ops, is_hermitian=False)


class _UnitaryTransducer(ABC):
    """Abstract base for single-port unitary feedback transducers with rank-one clock unrolling."""

    num_ops: int
    p: int
    ws_size: int
    indexed: bool
    _scratch_need: int
    _port_be: BlockEncoding
    _layout: _AncillaLayout

    @classmethod
    def time_ordered(cls, ham_t, factorization: str = "dyadic") -> _TimeOrderedChain:
        """Time-ordered Cayley chain on one indexed HAM-T port (``factorization``: ``'dyadic'`` or ``'naive'``)."""
        return _TimeOrderedChain(ham_t, factorization=factorization)

    @abstractmethod
    def _system(self, regs: _Regs) -> None:
        """Apply one system matrix S on the active subspace."""

    @abstractmethod
    def catalyst_weight_bound(self) -> float:
        """Return an upper bound on catalyst weight W."""

    def _oracle(self, regs: _Regs, operands) -> None:
        has_ws = regs.workspace is not None
        branch = _make_lcu_branch(self._port_be.unitary, self._layout, has_ws, 0.0, False)
        args = ([regs.workspace] if has_ws else []) + ([regs.idx_port] if self.indexed else []) + list(operands)
        with control(regs.is_port):
            branch(*args)

    def _port_view(self, idx, k_idx: int):
        if self.p == 0:
            return None
        return idx if self.p == k_idx else _qf_template(self.p).construct(reg=idx.reg[: self.p])

    def to_block_encoding(
        self,
        N: int | None = None,
        clock: tuple | None = None,
        *,
        coherent: bool = False,
    ) -> BlockEncoding:
        """Unroll the transducer over ``N`` uniform rounds or a rank-one ``clock=(g, h, alpha)``."""
        if N is not None and clock is not None:
            raise ValueError("Specify only one of N or clock.")
        g, h_out, alpha_clk = self._resolve_clock(N, clock)
        N = len(g)
        k = max(1, math.ceil(math.log2(N)))
        uniform_pow2 = clock is None and N == (1 << k)
        g_pad, h_circ = _pad_clock(g, h_out, k)
        ws_size = self.ws_size
        k_idx = max(k, self.p)
        n_scratch = self._scratch_need

        def split(args):
            return (args[0], args[1], args[2], args[3:]) if ws_size else (args[0], args[1], None, args[2:])

        def clk_view(idx):
            return idx if k == k_idx else _qf_template(k).construct(reg=idx.reg[:k])

        def step(is_port, idx, workspace, scratch, operands, apply_oracle: bool):  # noqa: PLR0913, PLR0917
            regs = _Regs(is_port, idx, self._port_view(idx, k_idx), workspace, scratch, k_idx)
            self._system(regs)
            if apply_oracle:
                self._oracle(regs, operands)
            idx_clk = clk_view(idx)
            with control(is_port, ctrl_state=0):
                idx_clk -= 1

        @qache
        def round_body(*args):
            core, scratch = args[:-n_scratch], args[-n_scratch:]
            is_port, idx, workspace, operands = split(core)
            step(is_port, idx, workspace, scratch, operands, True)

        def unitary(*args):
            is_port, idx, workspace, operands = split(args)
            idx_clk = clk_view(idx)
            scratch = [QuantumBool() for _ in range(n_scratch)]
            if uniform_pow2:
                h(idx_clk)
            else:
                prepare(idx_clk, g_pad)
            for _ in jrange(N - 1):
                round_body(*args, *scratch)
            step(is_port, idx, workspace, scratch, operands, False)
            if uniform_pow2:
                h(idx_clk)
            else:
                with invert():
                    prepare(idx_clk, h_circ)
            for flag in scratch:
                flag.delete()

        ancillas = [QuantumBool().template(), _qf_template(k_idx)] + ([_qf_template(ws_size)] if ws_size else [])
        be = BlockEncoding(alpha_clk, ancillas, unitary, num_ops=self.num_ops, is_hermitian=False)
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


class _TimeOrderedChain(_UnitaryTransducer):
    """Time-ordered Cayley chain on one indexed HAM-T port (dyadic O(a + log J) or naive O(J))."""

    def __init__(self, ham_t, factorization: str = "dyadic") -> None:
        from qrisp.block_encodings.time_indexed import TimeIndexedBlockEncoding  # noqa: PLC0415

        if not isinstance(ham_t, TimeIndexedBlockEncoding):
            raise TypeError("The time-ordered chain needs a TimeIndexedBlockEncoding (HAM-T) port.")
        if factorization not in _CHAIN_FACTORIZATIONS:
            raise ValueError(f"Unknown chain factorization {factorization!r}; use one of {_CHAIN_FACTORIZATIONS}.")
        layout = _AncillaLayout.from_templates(ham_t._anc_templates)
        if not layout.has_static_sizes:
            raise NotImplementedError("Transducer ports must have static ancilla sizes.")

        self._port_be = ham_t
        self._layout = layout
        self.factorization = factorization
        self.J = ham_t.J
        self.p = ham_t.time_qubits
        self.ws_size = int(layout.total_size)
        self.num_ops = ham_t.num_system_ops
        self.indexed = True
        self.w = ham_t.alpha * ham_t.T / ham_t.J
        c, s = (1 - self.w / 2) / (1 + self.w / 2), math.sqrt(2 * self.w) / (1 + self.w / 2)
        self.tap_angle = 2 * math.atan2(s, c)
        if factorization == "dyadic":
            if self.w > 1:
                raise ValueError(f"The dyadic chain needs J >= alpha T (w <= 1), but w = {self.w}; increase J.")
            powers = [c ** (1 << ell) for ell in range(self.p)]
            self.m_in_angles = [2 * math.atan2(1.0, r) for r in powers]
            self.m_out_angles = [2 * math.atan2(r, 1.0) for r in powers]
            self.rot_angle = 2 * math.acos(c**self.J)
            self._scratch_need = 1 + self.p
        else:
            self._scratch_need = 1

    def _dyadic_w_dagger(self, is_port, idx, ws_bits: list, flags, angles: list[float]) -> None:  # noqa: PLR0913, PLR0917
        def set_flag0():
            if ws_bits:
                with conjugate(x)(is_port):
                    _flag_all_zero([is_port[0], *ws_bits], flags[0])
            else:
                cx(is_port[0], flags[0][0])

        with conjugate(set_flag0)():
            for ell in range(self.p):
                if ell:
                    mcx([flags[ell - 1][0], idx[ell - 1]], flags[ell][0], ctrl_state="10")
                with control(flags[ell][0]):
                    z(idx[ell])
                    ry(angles[ell], idx[ell])
            for ell in range(self.p - 1, 0, -1):
                mcx([flags[ell - 1][0], idx[ell - 1]], flags[ell][0], ctrl_state="10")

    def _system(self, regs: _Regs) -> None:
        idx_bits = [regs.idx[i] for i in range(regs.k_idx)]
        ws_bits = [regs.workspace[i] for i in range(self.ws_size)] if regs.workspace is not None else []
        if self.factorization == "dyadic":
            zq, flags = regs.scratch[0], regs.scratch[1 : 1 + self.p]
            self._dyadic_w_dagger(regs.is_port, regs.idx, ws_bits, flags, self.m_in_angles)
            p(np.pi / 2, regs.is_port)
            with conjugate(_flag_all_zero)(idx_bits + ws_bits, zq):
                with control(zq):
                    ry(self.rot_angle, regs.is_port)
            with invert():
                self._dyadic_w_dagger(regs.is_port, regs.idx, ws_bits, flags, self.m_out_angles)
            return

        zq = regs.scratch[0]
        previous = 0
        for j in range(self.J):
            mask = previous ^ j
            for bit in range(self.p):
                if (mask >> bit) & 1:
                    cx(regs.is_port[0], regs.idx[bit])
            previous = j
            _flag_all_zero(idx_bits, zq)
            with control(zq):
                p(np.pi / 2, regs.is_port)
            if ws_bits:
                _flag_all_zero(idx_bits, zq)
                _flag_all_zero(idx_bits + ws_bits, zq)
            with control(zq):
                ry(self.tap_angle, regs.is_port)
            _flag_all_zero(idx_bits + ws_bits, zq)
        for bit in range(self.p):
            if (previous >> bit) & 1:
                cx(regs.is_port[0], regs.idx[bit])

    def catalyst_weight_bound(self) -> float:
        return float(self._port_be.alpha * self._port_be.T)

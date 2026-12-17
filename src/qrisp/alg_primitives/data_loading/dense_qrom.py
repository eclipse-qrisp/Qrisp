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

"""QROMs on borrowed (dirty) qubits: dense encoding and dirty SelectSwap."""

import functools
from collections.abc import Sequence

import numpy as np

from qrisp.alg_primitives.data_loading._routing import swap_network, swap_network_dg
from qrisp.alg_primitives.data_loading._utils import (
    _and,
    _and_dg,
    _bit_width,
    _blocks,
    _check_engine,
    _check_size,
    _index_bits,
    _index_slice,
    _is_power_of_two,
    _lookup_table,
    _normalize_data,
    _static_size,
    _tracing,
    _with_width,
    _write,
)
from qrisp.alg_primitives.data_loading.select import _select, _unary_iterate
from qrisp.circuit import Qubit
from qrisp.core import QuantumVariable, cx, cz, h, x, z
from qrisp.environments import custom_control
from qrisp.jasp import q_cond
from qrisp.qtypes import QuantumBool


def _validate_1d(data) -> tuple[int, ...]:
    table, is_2d = _normalize_data(data)
    if is_2d:
        raise ValueError("Argument 'data' must be a 1D table")
    return tuple(row[0] for row in table)


# ----------------------------------------------------------------------------------------
# Dense encoding
# ----------------------------------------------------------------------------------------


def _packet_tables(values: tuple[int, ...], rows: int, mu: int):
    """Split the table into packets of ``mu`` output bits, laid out as Pauli X / Z components.

    ``A[j][q, r, c]`` is bit ``j*mu + c`` of ``data[2*rows*q + 2*r]`` and ``Z[j][q, r, c]`` the same
    bit of ``data[2*rows*q + 2*r + 1]``.
    """
    b = _bit_width(values)
    alpha = -(-b // mu)
    Q = -(-len(values) // (2 * rows))
    padded = list(values) + [0] * (Q * 2 * rows - len(values))
    arr = np.asarray(padded, dtype=object).reshape(Q, rows, 2)  # Python ints of any size
    shifts = np.asarray(list(range(alpha * mu)), dtype=object)
    bits = (arr[..., None] >> shifts) & 1  # (Q, rows, 2, alpha*mu), padded bits are 0
    A = [bits[:, :, 0, j * mu : (j + 1) * mu] for j in range(alpha)]
    Z = [bits[:, :, 1, j * mu : (j + 1) * mu] for j in range(alpha)]
    return A, Z, Q, alpha


def _pauli_step(high, dirty, prev, nxt, Q: int, rows: int, mu: int, engine: str, ctrl=None) -> None:  # noqa: PLR0913, PLR0917
    """``S = P_next P_prev^dagger`` as one SELECT over the block index (Pauli writes only).

    ``prev`` / ``nxt`` are ``(A, Z)`` tables or ``None``. ``P = Z^z X^a`` as an operator (X first in
    time), so ``P^dagger`` applies Z first: ``XZ = -ZX`` matters once the step is controlled.
    """
    traced = engine == "tree" and _tracing()
    tabs = []
    for t, dag in ((prev, True), (nxt, False)):
        if t is not None:
            tabs.append(((_lookup_table(t[0], engine), _lookup_table(t[1], engine)), dag))

    def apply(i, *regs):
        for (A, Zt), dag in tabs:
            for row in range(rows):
                for c in range(mu):
                    qb = regs[row][c]
                    if traced:
                        ops = [(A[i, row, c], lambda qb=qb: x(qb)), (Zt[i, row, c], lambda qb=qb: z(qb))]
                        for v, f in ops[::-1] if dag else ops:
                            q_cond(v == 1, f, lambda: None)
                    else:
                        ops = [(int(A[i, row, c]), x), (int(Zt[i, row, c]), z)]
                        for v, f in ops[::-1] if dag else ops:
                            if v:
                                f(qb)

    _select(high, apply, Q, *dirty, engine=engine, ctrl=ctrl)


def _read(row_bits, log_rows: int, p, controls: list, dirty) -> None:
    """``R = prod_c B_p^{controls[c]}`` on ``dirty[r][c]``: Z if ``p = 0``, X if ``p = 1`` (paper Fig. 4)."""

    def leaf(row, s):
        for c, v in enumerate(controls):
            d = dirty[row][c]
            if s is None:
                t_q, t_anc = v, None
            else:
                t_anc = QuantumBool()
                _and(s, v, t_anc[0])
                t_q = t_anc[0]
            u = QuantumBool()
            _and(p, t_q, u[0])  # u = p AND t
            cx(u[0], d)  # X if p = 1
            cx(t_q, u[0])  # u = (1 - p) AND t
            cz(u[0], d)  # Z if p = 0
            cx(t_q, u[0])
            _and_dg(p, t_q, u[0])
            u.delete()
            if t_anc is not None:
                _and_dg(s, v, t_anc[0])
                t_anc.delete()

    if log_rows == 0:
        leaf(0, None)
    else:
        _unary_iterate(None, row_bits, log_rows - 1, 0, 1 << log_rows, leaf)


def dense_qrom(  # noqa: PLR0912, PLR0913
    address: QuantumVariable | list[Qubit],
    target: QuantumVariable | list[Qubit],
    dirty: list[QuantumVariable],
    data: Sequence[int],
    *,
    engine: str = "elbow",
    packet_size: int | None = None,
    address_width: int | None = None,
) -> None:
    r"""Dense-encoding QROM on borrowed (dirty) qubits.

    Performs $|x\rangle|t\rangle \mapsto |x\rangle|t \oplus \text{data}[x]\rangle$ using dirty
    qubits in an arbitrary, unknown state, which are returned exactly to that state (including any
    entanglement with the rest of the computation). This is the construction of
    `Motlagh, "Halving the cost of QROM again via dense encoding" <https://arxiv.org/abs/2610.02321>`_.
    Dirty SelectSwap (:func:`~.dirty_select_swap_qrom`) stores one table bit per dirty qubit; dense
    encoding stores **two**, one in the X and one in the Z component of a Pauli operator, so one
    pass over $\lambda$ dirty rows covers $2\lambda$ table entries.

    Write the address as $x = 2\lambda q + 2r + p$ with $p$ the lowest bit, $r$ the row (the next
    $\log_2 \lambda$ bits) and $q$ the block index (the high bits). The circuit is
    $H^{\otimes b}$ on the target, then $R\,P\,R\,P^\dagger$, then $H^{\otimes b}$, where

    * $P(q) = \prod_{r,c} X^{a} Z^{z}$ is a SELECT over $q$ that writes the table bits
      $a = f_c(2\lambda q + 2r)$ and $z = f_c(2\lambda q + 2r + 1)$ as Paulis onto dirty qubit
      $(r, c)$, and
    * $R$ reads row $r$: a $Z$ (if $p=0$) or $X$ (if $p=1$) on dirty qubit $(r, c)$, controlled on
      target qubit $c$, using two elbows per row and bit.

    Per qubit $P^\dagger R P R = (-1)^{v \cdot f_p}$, so the target picks up $Z^{f(x)}$ in the
    Hadamard basis, i.e. ``target ^= data[x]``. With one packet the paper bounds the Toffoli count
    (elbows counted as one) by $L/\lambda + (4b+2)\lambda - 6$ (Eq. 6).

    **Sequential packets** (paper Sec. II.B). With $\mu < b$ qubits per dirty row, the output bits
    are split into $m = \lceil b/\mu \rceil$ packets of $\mu$ bits that reuse the same dirty rows,
    so for a fixed budget $D = \mu\lambda$ each SELECT has only $Q = \lceil L/2\lambda \rceil$
    leaves. The paper bounds the Toffoli count by $(m+1)(Q+\lambda-3) + 2\lambda(b+\mu)$ (Eq. 9).

    **Controlled use.** The function supports :func:`custom_control <qrisp.custom_control>`:
    inside a :func:`control <qrisp.control>` environment only the Pauli-write SELECTs are
    controlled. With the control off they cancel pairwise and the reads multiply to the identity.

    Parameters
    ----------
    address : QuantumVariable or list[Qubit]
        The address register, with at least $\max(1, \lceil \log_2 L \rceil)$ qubits. Surplus
        high bits are allowed: addresses $\geq L$ load 0.
    target : QuantumVariable or list[Qubit]
        The register ``data[x]`` is XORed into, with at least $b$ qubits.
    dirty : list[QuantumVariable]
        $\lambda$ = ``len(dirty)`` rows of $\mu$ qubits each, in any state. $\lambda$ must be a
        power of two with $2\lambda \leq 2^{\max(1, \lceil \log_2 L \rceil)}$.
    data : sequence of int
        The 1D table of non-negative integers.
    engine : str, optional
        The SELECT engine for the Pauli writes, ``"elbow"`` or ``"tree"``. The row reads always
        use unary iteration. Default is ``"elbow"``.
    packet_size : int, optional
        The packet width $\mu$. By default it is the size of the smallest dirty row (at most $b$)
        where that is known at trace time, i.e. in static mode or for lists of qubits. In Jasp
        mode the size of a QuantumVariable is only known at run time, so there the default is $b$
        (a single packet) and packets have to be requested explicitly.
    address_width : int, optional
        Use only the low ``address_width`` qubits of ``address`` as the address (see :func:`~.select`).

    Examples
    --------
    ::

        from qrisp import QuantumFloat, QuantumVariable, h, multi_measurement, ry

        from qrisp.alg_primitives.data_loading import dense_qrom

        data = [3, 5, 0, 7, 6, 2, 1]
        address = QuantumFloat(3)
        target = QuantumFloat(3)
        dirty = [QuantumVariable(3) for _ in range(2)]
        ry(0.7, dirty[1][2])  # some state the borrowed qubits happen to be in
        h(address)
        dense_qrom(address, target, dirty, data)
        ry(-0.7, dirty[1][2])
        print(multi_measurement([address, target, dirty[0], dirty[1]]))
        # {(0, 3, '000', '000'): 0.125, (1, 5, '000', '000'): 0.125, ..., (7, 0, '000', '000'): 0.125}

    """
    values = _validate_1d(data)
    _check_engine(engine)
    b = _bit_width(values)
    n = max(1, _index_bits(len(values)))
    dirty = list(dirty)
    rows = len(dirty)
    if not _is_power_of_two(rows):
        raise ValueError(f"The number of dirty rows must be a power of two, got {rows}")
    log_rows = rows.bit_length() - 1
    if 1 + log_rows > n:
        raise ValueError(f"At most {2 ** (n - 1)} dirty rows can be used for a table of length {len(values)}")
    if packet_size is None:
        sizes = [_static_size(reg) for reg in dirty]
        mu = b if None in sizes else min(b, *sizes)
    else:
        mu = int(packet_size)
    if not 1 <= mu <= b:
        raise ValueError(f"The packet size must be between 1 and {b}, got {mu}")
    _check_size("address", _with_width(address, address_width), n)
    _check_size("target", target, b)
    for reg in dirty:
        _check_size("dirty", reg, mu)
    _dense_operation(values, rows, mu, engine, address_width)(address, target, dirty)


@functools.lru_cache(maxsize=128)
def _dense_operation(values: tuple[int, ...], rows: int, mu: int, engine: str, address_width: int | None):
    # Under a control qubit only the Pauli steps are controlled: with the control off they cancel
    # pairwise (S_1 S_2 ... S_alpha P_alpha^dagger = 1) and the reads multiply to the identity, so
    # each controlled SELECT costs one extra elbow instead of controlling every gate.
    def operation(address, target, dirty, ctrl=None):
        _dense_circuit(_with_width(address, address_width), target, dirty, values, rows, mu, engine, ctrl)

    return custom_control(operation)


def _dense_circuit(address, target, dirty, values, rows: int, mu: int, engine: str, ctrl) -> None:  # noqa: PLR0913, PLR0917
    b = _bit_width(values)
    log_rows = rows.bit_length() - 1
    A, Zt, Q, alpha = _packet_tables(values, rows, mu)
    p = address[0]
    row_bits = _index_slice(address, 1, 1 + log_rows)
    high = _index_slice(address, 1 + log_rows)
    packets = [[target[j * mu + c] for c in range(mu) if j * mu + c < b] for j in range(alpha)]

    for c in range(b):
        h(target[c])
    # R_Sigma: one read controlled on the XOR of all packets (formed and undone with CNOTs)
    for j in range(1, alpha):
        for c, v in enumerate(packets[j]):
            cx(v, packets[0][c])
    _read(row_bits, log_rows, p, packets[0], dirty)
    for j in range(1, alpha):
        for c, v in enumerate(packets[j]):
            cx(v, packets[0][c])
    # S_1 = P_1, S_j = P_j P_{j-1}^dagger, each followed by the read R_j; finally P_alpha^dagger
    prev = None
    for j in range(alpha):
        _pauli_step(high, dirty, prev, (A[j], Zt[j]), Q, rows, mu, engine, ctrl)
        _read(row_bits, log_rows, p, packets[j], dirty)
        prev = (A[j], Zt[j])
    _pauli_step(high, dirty, prev, None, Q, rows, mu, engine, ctrl)
    for c in range(b):
        h(target[c])


# ----------------------------------------------------------------------------------------
# Dirty SelectSwap
# ----------------------------------------------------------------------------------------


def dirty_select_swap_qrom(  # noqa: PLR0913
    address: QuantumVariable | list[Qubit],
    target: QuantumVariable | list[Qubit],
    dirty: list[QuantumVariable],
    data: Sequence[int],
    *,
    engine: str = "elbow",
    address_width: int | None = None,
) -> None:
    r"""SelectSwap QROM on borrowed (dirty) qubits.

    Performs $|x\rangle|t\rangle \mapsto |x\rangle|t \oplus \text{data}[x]\rangle$ using
    $2^k$ = ``len(dirty)`` registers in an arbitrary, unknown state, which are returned exactly to
    that state (including any entanglement with the rest of the computation). This is the
    toggle-detection construction of `Low, Kliuchnikov and Schaeffer
    <https://arxiv.org/abs/1812.00954>`_: $S\,\mathrm{CX}\,S^\dagger\,\mathrm{SEL}\,S\,\mathrm{CX}\,
    S^\dagger\,\mathrm{SEL}$, with $\mathrm{SEL}$ a SELECT over the high address bits that XORs a
    block of the table into the dirty registers and $S$ the swap network on the low bits. It costs
    about $2\lceil L/2^k\rceil + 4b(2^k-1)$ Toffolis. :func:`~.dense_qrom` is usually cheaper for the
    same number of dirty qubits.

    **Controlled use.** The function supports :func:`custom_control <qrisp.custom_control>`:
    inside a :func:`control <qrisp.control>` environment only the two SELECTs are controlled.
    With the control off they cancel, and so do the two copy rounds.

    Parameters
    ----------
    address : QuantumVariable or list[Qubit]
        The address register, with at least $\lceil \log_2 L \rceil$ qubits. Surplus high bits are
        allowed: addresses $\geq L$ load 0.
    target : QuantumVariable or list[Qubit]
        The register ``data[x]`` is XORed into, with at least $b$ qubits.
    dirty : list[QuantumVariable]
        $2^k$ registers of at least $b$ qubits each, in any state, with
        $2^k \leq 2^{\lceil \log_2 L \rceil}$.
    data : sequence of int
        The 1D table of non-negative integers.
    engine : str, optional
        The SELECT engine, ``"elbow"`` or ``"tree"`` (see :func:`~.select`). Default is ``"elbow"``.
    address_width : int, optional
        Use only the low ``address_width`` qubits of ``address`` as the address (see :func:`~.select`).

    Examples
    --------
    The dirty register is entangled with another qubit, and stays so:

    ::

        from qrisp import QuantumBool, QuantumFloat, QuantumVariable, cx, h, multi_measurement

        from qrisp.alg_primitives.data_loading import dirty_select_swap_qrom

        data = [3, 5, 0, 7, 6, 2, 1]
        address = QuantumFloat(3)
        target = QuantumFloat(3)
        dirty = [QuantumVariable(3) for _ in range(2)]
        ref = QuantumBool()
        h(ref)
        cx(ref[0], dirty[0][0])
        address[:] = 3
        dirty_select_swap_qrom(address, target, dirty, data)
        cx(ref[0], dirty[0][0])
        h(ref)
        print(multi_measurement([target, ref, dirty[0], dirty[1]]))
        # {(7, False, '000', '000'): 1.0}

    """
    values = _validate_1d(data)
    _check_engine(engine)
    n, b = _index_bits(len(values)), _bit_width(values)
    dirty = list(dirty)
    if not _is_power_of_two(len(dirty)):
        raise ValueError(f"The number of dirty registers must be a power of two, got {len(dirty)}")
    k = len(dirty).bit_length() - 1
    if k > n:
        raise ValueError(f"At most {2**n} dirty registers can be used for a table of length {len(values)}")
    _check_size("address", _with_width(address, address_width), n)
    _check_size("target", target, b)
    for reg in dirty:
        _check_size("dirty", reg, b)
    _dirty_select_swap_operation(values, k, engine, address_width)(address, target, dirty)


@functools.lru_cache(maxsize=128)
def _dirty_select_swap_operation(values: tuple[int, ...], k: int, engine: str, address_width: int | None):
    # Under a control qubit only the two SELECTs are controlled: with the control off they cancel,
    # and so do the two copy rounds S CX S^dagger.
    b, K = _bit_width(values), 1 << k
    table, nblocks = _blocks(values, k)

    def operation(address, target, dirty, ctrl=None):
        address = _with_width(address, address_width)
        tab = _lookup_table(table, engine)
        low = _index_slice(address, 0, k)
        high = _index_slice(address, k)

        def branch(i, *rs):
            for j in range(K):
                _write(tab[i, j], rs[j], b)

        for _ in range(2):
            # Each swap network is undone right after the copy, which only uses the swapped
            # registers as CNOT controls, so 4-T relative-phase swaps are exact (see _routing).
            swap_network(low, dirty, b, relative_phase=True)
            for j in range(b):
                cx(dirty[0][j], target[j])
            swap_network_dg(low, dirty, b, relative_phase=True)
            _select(high, branch, nblocks, *dirty, engine=engine, ctrl=ctrl)

    return custom_control(operation)

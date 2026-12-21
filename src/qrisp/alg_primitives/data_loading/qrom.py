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

"""Phase lookup and QROM with a measurement-based adjoint."""

import functools
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np

from qrisp.alg_primitives.data_loading._routing import swap_network, swap_network_dg
from qrisp.alg_primitives.data_loading._utils import (
    UNCOMPUTE_MODES,
    _check_engine,
    _check_size,
    _encode_columns,
    _index_bits,
    _index_slice,
    _is_static,
    _lookup_table,
    _masked_parity,
    _measure_x_and_reset,
    _measure_x_parity_and_reset,
    _normalize_data,
    _phase_if,
    _tracing,
    _with_width,
    _write_column,
)
from qrisp.alg_primitives.data_loading.select import _select
from qrisp.circuit import Qubit
from qrisp.core import QuantumVariable, x
from qrisp.environments import custom_control, custom_inversion
from qrisp.qtypes import QuantumBool

# ----------------------------------------------------------------------------------------
# Phase lookup
# ----------------------------------------------------------------------------------------


def _phase_lookup(address, phases: list, k: int, engine: str, ctrl=None) -> None:  # noqa: PLR0913, PLR0917
    r"""$|x\rangle \mapsto (-1)^{\text{phases}[x]} |x\rangle$; entries of ``phases`` may be traced."""
    K = 1 << k
    nblocks = -(-len(phases) // K)
    phases = list(phases) + [0] * (nblocks * K - len(phases))
    if engine == "tree" and _tracing():
        # Traced leaf index: stack the (possibly traced) phase bits into an array.
        tab = jnp.stack([jnp.asarray(v, dtype=jnp.int64) for v in phases]).reshape(nblocks, K)
    else:
        tab = [[phases[i * K + j] for j in range(K)] for i in range(nblocks)]

    flag = QuantumBool()
    x(flag)
    if k == 0:
        _select(address, lambda i, fl: _phase_if(tab[i][0], fl[0]), nblocks, flag, engine=engine, ctrl=ctrl)
    else:
        # Unary-encode the low k bits into a one-hot register, then select over the high bits only.
        unary = [QuantumBool() for _ in range(K)]
        low = _index_slice(address, 0, k)
        x(unary[0])
        # The unary encoding is undone below and the SELECT in between only applies diagonal
        # phases, so the swaps may be 4-T relative-phase ones (see _routing).
        swap_network_dg(low, unary, 1, relative_phase=True)

        def branch(i, *u):
            for j in range(K):
                _phase_if(tab[i][j], u[j][0])

        _select(_index_slice(address, k), branch, nblocks, *unary, engine=engine, ctrl=ctrl)
        swap_network(low, unary, 1, relative_phase=True)
        x(unary[0])
        for u in unary:
            u.delete()
    x(flag)
    flag.delete()


def phase_lookup(
    address: QuantumVariable | list[Qubit],
    phases: Sequence,
    *,
    k: int = 0,
    engine: str = "elbow",
    address_width: int | None = None,
) -> None:
    r"""Apply a classically tabulated sign: $|x\rangle \mapsto (-1)^{f(x)} |x\rangle$.

    The phase table $f$ = ``phases`` holds one bit per address; addresses beyond the table get no
    phase. Entries may be traced values, which is how the measurement-based adjoint of :func:`~.qrom`
    uses it: there the table is computed at run time from mid-circuit measurement outcomes
    (`Berry et al. <https://arxiv.org/abs/1902.02134>`_, App. C).

    With ``k > 0`` the low $k$ address bits are first unary encoded into $2^k$ qubits by a swap
    network, and the SELECT runs only over the high bits, writing the phases of a whole block onto
    that one-hot register. This costs about $\lceil L/2^k \rceil + 2(2^k-1)$ Toffolis instead of
    $L$.

    **Controlled use.** The function supports :func:`custom_control <qrisp.custom_control>`:
    inside a :func:`control <qrisp.control>` environment only the SELECT is controlled.

    Parameters
    ----------
    address : QuantumVariable or list[Qubit]
        The address register, with at least $\lceil \log_2 L \rceil$ qubits for $L$ = ``len(phases)``.
    phases : sequence of int
        The phase bits $f(x) \in \{0, 1\}$. Entries may be traced in Jasp mode.
    k : int, optional
        Number of low address bits handled by the swap network. Default is 0.
    engine : str, optional
        The SELECT engine, ``"elbow"`` or ``"tree"`` (see :func:`~.select`). Default is ``"elbow"``.
    address_width : int, optional
        Use only the low ``address_width`` qubits of ``address`` as the address (see :func:`~.select`).

    Examples
    --------
    Interfering the phases with Hadamards reveals the Walsh-Hadamard spectrum of $(-1)^{f}$:

    ::

        from qrisp import QuantumFloat, h

        from qrisp.alg_primitives.data_loading import phase_lookup
        from qrisp.jasp import terminal_sampling

        @terminal_sampling
        def main():
            a = QuantumFloat(3)
            h(a)
            phase_lookup(a, [1, 0, 1, 1, 0, 0, 1, 0], k=1)
            h(a)
            return a

        print(main())
        # {1.0: 0.25, 2.0: 0.25, 4.0: 0.25, 7.0: 0.25}

    """
    _check_engine(engine)
    phases = list(phases)
    if not phases:
        raise ValueError("Argument 'phases' must not be empty")
    n = _index_bits(len(phases))
    if not 0 <= k <= n:
        raise ValueError(f"Argument 'k' must be between 0 and {n}, got {k}")
    _check_size("address", _with_width(address, address_width), n)
    if all(_is_static(v) for v in phases):
        _static_phase_lookup_operation(tuple(int(v) for v in phases), k, engine, address_width)(address)
    else:
        _traced_phase_lookup_operation(k, engine, address_width)(address, phases)


# custom_control qaches the function. Phase tables known at trace time are closed over, so a 0 entry
# costs nothing; traced tables (as in measurement-based uncomputation) are passed as arguments.
@functools.lru_cache(maxsize=128)
def _static_phase_lookup_operation(phases: tuple[int, ...], k: int, engine: str, address_width: int | None):
    def operation(address, ctrl=None):
        _phase_lookup(_with_width(address, address_width), list(phases), k, engine, ctrl)

    return custom_control(operation)


@functools.lru_cache(maxsize=128)
def _traced_phase_lookup_operation(k: int, engine: str, address_width: int | None):
    def operation(address, phases, ctrl=None):
        _phase_lookup(_with_width(address, address_width), list(phases), k, engine, ctrl)

    return custom_control(operation)


# ----------------------------------------------------------------------------------------
# QROM
# ----------------------------------------------------------------------------------------


def _auto_mbu_k(n_entries: int) -> int:
    """Split of the phase lookup that minimises its T count.

    The SELECT costs ``4 ceil(L / 2^k)`` T (elbows), the two 4-T swap networks ``8 (2^k - 1)`` T.
    """
    n = _index_bits(n_entries)
    return min(range(n + 1), key=lambda k: 4 * -(-n_entries // (1 << k)) + 8 * ((1 << k) - 1))


def _prepare_targets(target, data) -> tuple[tuple, tuple, tuple[int, ...], tuple[bool, ...]]:
    """Validate ``data`` against ``target``: returns ``(targets, encoded table, widths, extend)``.

    1D data goes to a single target, 2D data of shape ``(L, m)`` to a sequence of ``m`` targets.
    Columns with negative entries are two's complement encoded for signed targets (see
    :func:`_encode_columns`).
    """
    table, is_2d = _normalize_data(data, allow_negative=True)
    m = len(table[0])
    if is_2d:
        if not isinstance(target, (list, tuple)) or len(target) != m:
            raise TypeError(f"For 2D data with {m} columns, 'target' must be a sequence of {m} registers")
        targets = tuple(target)
    else:
        targets = (target,)
    table, widths, extend = _encode_columns(table, targets)
    for tgt, nbits in zip(targets, widths):
        _check_size("target", tgt, nbits)
    return targets, table, widths, extend


def _qrom_write(address, targets, table: np.ndarray, widths, extend, engine: str, ctrl=None) -> None:  # noqa: PLR0913, PLR0917
    """``targets[j] ^= table[x, j]`` (sign extended where ``extend[j]``) by a SELECT over the address."""
    tab = _lookup_table(table, engine)

    def branch(i, *tgts):
        for j, (nbits, ext) in enumerate(zip(widths, extend)):
            _write_column(tab[i, j], tgts[j], nbits, ext)

    _select(address, branch, table.shape[0], *targets, engine=engine, ctrl=ctrl)


def _qrom_mbu_erase(address, targets, table: tuple, widths, extend, k: int, engine: str, ctrl=None) -> None:  # noqa: PLR0913, PLR0917
    """Erase ``targets[j] = table[x][j]`` (Jasp only): X-basis measurements plus one phase lookup.

    For a sign-extended column the higher qubits all hold the sign bit, so only the parity of
    their outcomes matters. Under a control qubit only the phase lookup is controlled: with the
    control off the targets hold 0, and measuring them in the X basis reveals nothing about it.
    """
    outcomes = _measure_x_and_reset(targets, widths)
    upper = [_measure_x_parity_and_reset(t, w) if ext else None for t, w, ext in zip(targets, widths, extend)]
    phases = []
    for row in table:
        p = jnp.int64(0)
        for value, bits, nbits, up in zip(row, outcomes, widths, upper):
            p = p ^ _masked_parity(value, bits)
            if up is not None and (value >> (nbits - 1)) & 1:
                p = p ^ up
        phases.append(p)
    _phase_lookup(address, phases, k, engine, ctrl)


@functools.lru_cache(maxsize=128)
def _qrom_operation(  # noqa: PLR0913, PLR0917
    table: tuple, widths: tuple, extend: tuple, engine: str, uncompute: str, mbu_k: int, address_width: int | None
):
    # custom_inversion traces the inverse with all arguments abstract, so the table and the
    # parameters are closed over. The cache keeps one operation (and one qache entry) per table.
    table_np = np.asarray(table, dtype=object)  # Python ints: no size limit on the elbow path

    def operation(address, targets, inv=False, ctrl=None):
        address = _with_width(address, address_width)
        if inv and uncompute == "mbu":
            _qrom_mbu_erase(address, targets, table, widths, extend, mbu_k, engine, ctrl)
        else:
            # targets ^= data[x] is an involution, so the forward circuit is also its inverse.
            _qrom_write(address, targets, table_np, widths, extend, engine, ctrl)

    return custom_control(custom_inversion(operation))


def qrom(  # noqa: PLR0913
    address: QuantumVariable | list[Qubit],
    target,
    data,
    *,
    engine: str = "elbow",
    uncompute: str = "mbu",
    mbu_k: int | None = None,
    address_width: int | None = None,
) -> None:
    r"""Quantum read-only memory: load a classical table into a quantum register.

    Performs

    .. math::

        |x\rangle |t\rangle \mapsto |x\rangle |t \oplus \text{data}[x]\rangle,

    with $\text{data}[x] = 0$ for every address $x \geq L$ = ``len(data)``. The table is classical
    and fixed when the circuit is built.

    * **1D data** and a single ``target`` register: the plain QROM.
    * **2D data** of shape $(L, m)$ and a sequence of $m$ target registers: entry
      ``data[x][j]`` is loaded into ``target[j]``, all with one SELECT.
    * **Negative entries** are loaded in two's complement into signed targets (e.g.
      ``QuantumFloat(n, signed=True)``): the minimal two's complement pattern is written and its
      sign bit is extended into the remaining qubits of the target, which works without knowing
      the target width (a tracer in Jasp mode).

    The SELECT is :func:`~.select`: with ``engine="elbow"`` (default) this is unary iteration with
    Gidney elbows (`Babbush et al. <https://arxiv.org/abs/1805.03662>`_), $4(L-2)$ T gates for a
    power-of-two $L$ (at most $4(2^{\lceil \log_2 L \rceil} - 2)$ otherwise); with ``engine="tree"``
    it is a :func:`q_switch <qrisp.q_switch>` tree, about 2.5 times the T count but with a compact
    Jasp program. For fewer T gates at the price of
    $2^k$ temporary registers, see :func:`~.qroam`.

    **Adjoint.** With ``uncompute="mbu"`` (default), the inverse (e.g. inside
    :func:`invert <qrisp.invert>` or as the second half of :func:`conjugate <qrisp.conjugate>`) is
    measurement-based uncomputation (`Berry et al. <https://arxiv.org/abs/1902.02134>`_, App. C):
    the targets are measured in the X basis and reset, and the phase this leaves on the address
    is removed by a :func:`~.phase_lookup` split at ``mbu_k``. That costs far less than a second
    load, but the correction is computed from the table, so it is only valid if, at erase time,
    the targets hold exactly ``data[x]`` for the current address (and control): they must have
    held $|0\rangle$ before the load, and nothing in between may change their computational-basis
    contents (using them as controls or applying phases is fine). This is the case whenever the
    inverse *uncomputes* them. If, for example, the body of a ``conjugate(qrom)`` block flips a
    target, the measurement-based inverse resets it to 0 while the unitary inverse would not; use
    ``uncompute="unitary"`` then. The measurement-based inverse only takes effect in Jasp mode;
    static mode cannot branch on measurement outcomes and uses the unitary inverse. With
    ``uncompute="unitary"`` the inverse is the load itself (the operation is an involution), which
    is valid for any target state.

    **Controlled use.** The function supports :func:`custom_control <qrisp.custom_control>`.
    Inside a :func:`control <qrisp.control>` environment only the SELECT is controlled, at the
    cost of one extra elbow. The measurement-based inverse keeps its X-basis measurements
    uncontrolled (with the control off the targets hold $|0\rangle$, so the outcomes reveal
    nothing) and controls only the phase lookup.

    Parameters
    ----------
    address : QuantumVariable or list[Qubit]
        The address register, with at least $\lceil \log_2 L \rceil$ qubits. Surplus high bits are
        allowed: addresses $\geq L$ load 0 (see :func:`~.select`).
    target : QuantumVariable or list[Qubit], or a sequence of them
        For 1D data, the register ``data[x]`` is XORed into, with at least as many qubits as the
        bit length of the largest entry. For 2D data, a sequence of $m$ such registers, one per
        column. A column with negative entries needs a signed target. A signed target of $w$
        qubits holds $-2^{w-1} \dots 2^{w-1}-1$; static mode checks that every entry fits, but in
        Jasp mode the width is a tracer and cannot be checked, so a positive entry that reaches the
        sign qubit is read back as negative.
    data : sequence of int, or sequence of sequences of int
        The table of integers: 1D of length $L$, or 2D of shape $(L, m)$.
    engine : str, optional
        The SELECT engine, ``"elbow"`` or ``"tree"``. Default is ``"elbow"``.
    uncompute : str, optional
        The inverse: ``"mbu"`` (measurement based, Jasp only) or ``"unitary"``. Default is ``"mbu"``.
    mbu_k : int, optional
        The ``k`` of the :func:`~.phase_lookup` used by the measurement-based inverse. By default it
        is chosen to minimise the T count of that lookup.
    address_width : int, optional
        Use only the low ``address_width`` qubits of ``address`` as the address (see :func:`~.select`).

    Examples
    --------
    Load a table for all addresses in superposition:

    ::

        from qrisp import QuantumFloat, h, multi_measurement

        from qrisp.alg_primitives.data_loading import qrom

        data = [3, 5, 0, 7, 6, 2, 1]
        address = QuantumFloat(3)
        target = QuantumFloat(3)
        h(address)
        qrom(address, target, data)
        print(multi_measurement([address, target]))
        # {(0, 3): 0.125, (1, 5): 0.125, (2, 0): 0.125, (3, 7): 0.125,
        #  (4, 6): 0.125, (5, 2): 0.125, (6, 1): 0.125, (7, 0): 0.125}

    Two columns at once, and the measurement-based uncomputation in Jasp mode. The round trip
    leaves no trace on the address:

    ::

        from qrisp import QuantumFloat, h, invert, measure

        from qrisp.alg_primitives.data_loading import qrom
        from qrisp.jasp import jaspify

        table = [[1, 2], [3, 0], [2, 3], [0, 1]]

        @jaspify
        def main():
            address = QuantumFloat(2)
            targets = [QuantumFloat(2), QuantumFloat(2)]
            h(address)
            qrom(address, targets, table)
            with invert():
                qrom(address, targets, table)
            h(address)
            return measure(address), measure(targets[0]), measure(targets[1])

        print(main())
        # (Array(0., dtype=float64), Array(0., dtype=float64), Array(0., dtype=float64))

    """
    _check_engine(engine)
    if uncompute not in UNCOMPUTE_MODES:
        raise ValueError(f"Argument 'uncompute' must be one of {UNCOMPUTE_MODES}, got {uncompute!r}")
    targets, table, widths, extend = _prepare_targets(target, data)
    n = _index_bits(len(table))
    if mbu_k is None:
        mbu_k = _auto_mbu_k(len(table))
    if not 0 <= mbu_k <= n:
        raise ValueError(f"Argument 'mbu_k' must be between 0 and {n}, got {mbu_k}")
    _check_size("address", _with_width(address, address_width), n)
    _qrom_operation(table, widths, extend, engine, uncompute, int(mbu_k), address_width)(address, targets)

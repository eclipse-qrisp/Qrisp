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

"""SelectSwap QROM (QROAM): an explicit-workspace version and a clean-output wrapper."""

import functools
import math
from collections.abc import Sequence

import jax.numpy as jnp

from qrisp.alg_primitives.data_loading._routing import _swapped_contents, swap_network, swap_network_dg
from qrisp.alg_primitives.data_loading._utils import (
    UNCOMPUTE_MODES,
    _bit_width,
    _blocks,
    _check_engine,
    _check_size,
    _index_bits,
    _index_slice,
    _is_power_of_two,
    _lookup_table,
    _masked_parity,
    _measure_x_and_reset,
    _normalize_data,
    _tracing,
    _upper_qubits,
    _with_width,
    _write,
)
from qrisp.alg_primitives.data_loading.qrom import _auto_mbu_k, _phase_lookup, _prepare_targets, _qrom_mbu_erase
from qrisp.alg_primitives.data_loading.select import _select
from qrisp.circuit import Qubit
from qrisp.core import QuantumVariable, cx
from qrisp.environments import custom_control, custom_inversion, invert

# ----------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------


def _ss_forward(  # noqa: PLR0913, PLR0917
    address, regs, values: tuple[int, ...], k: int, engine: str, ctrl=None, relative_phase: bool = False
) -> None:
    """SELECT block ``h`` of ``2**k`` entries into ``regs``, then swap register ``l`` to position 0.

    ``relative_phase`` uses 4-T controlled swaps; it is only allowed if the swap network is undone
    later by :func:`_ss_mbu_unswap` or the unitary inverse (see ``_routing``).
    """
    b, K = _bit_width(values), 1 << k
    table, nblocks = _blocks(values, k)
    tab = _lookup_table(table, engine)

    def branch(i, *rs):
        for j in range(K):
            _write(tab[i, j], rs[j], b)

    _select(_index_slice(address, k), branch, nblocks, *regs, engine=engine, ctrl=ctrl)
    swap_network(_index_slice(address, 0, k), regs, b, relative_phase=relative_phase)


def _release(regs) -> None:
    """Hand registers that are back in ``|0>`` to the allocator, so later ancillas can reuse them."""
    for reg in regs:
        reg.delete()


def _ss_mbu_unswap(  # noqa: PLR0913, PLR0917
    address, regs, values: tuple[int, ...], k: int, engine: str, ctrl=None, relative_phase=False, release=False
) -> None:
    """Undo the swap network, measure every register in X, fix the phase with a lookup over the high bits.

    With ``release`` the registers (reset to ``|0>`` by the measurement) are deleted before the phase
    lookup allocates its ancillas, which lowers the peak number of qubits.
    """
    b, K = _bit_width(values), 1 << k
    table, nblocks = _blocks(values, k)
    swap_network_dg(_index_slice(address, 0, k), regs, b, relative_phase=relative_phase)
    outcomes = _measure_x_and_reset(regs, [b] * K)
    if release:
        _release(regs)
    phases = []
    for i in range(nblocks):
        p = jnp.int64(0)
        for j in range(K):
            p = p ^ _masked_parity(table[i, j], outcomes[j])
        phases.append(p)
    _phase_lookup(_index_slice(address, k), phases, 0, engine, ctrl)


def _ss_mbu_direct(  # noqa: PLR0913, PLR0917
    address, regs, values: tuple[int, ...], k: int, k_adj: int, engine: str, ctrl=None, release=False
) -> None:
    """Measure every register in X without un-swapping; one phase lookup over the full address split at ``k_adj``.

    The contents of every register are known classically for every address, so the phase is
    ``XOR_j parity(m_j & reg_j(x))``. The swap network is never undone here, so the load must have
    used exact Toffolis. ``release`` as in :func:`_ss_mbu_unswap`.
    """
    b, K = _bit_width(values), 1 << k
    table, nblocks = _blocks(values, k)
    outcomes = _measure_x_and_reset(regs, [b] * K)
    if release:
        _release(regs)
    phases = []
    for addr in range(nblocks * K):
        contents = _swapped_contents(table[addr >> k], addr & (K - 1), k)
        p = jnp.int64(0)
        for j in range(K):
            p = p ^ _masked_parity(contents[j], outcomes[j])
        phases.append(p)
    _phase_lookup(address, phases, k_adj, engine, ctrl)


def _ss_erase(  # noqa: PLR0913, PLR0917
    address,
    regs,
    values: tuple[int, ...],
    k: int,
    k_adj: int | None,
    engine: str,
    ctrl=None,
    relative_phase: bool = False,
    release: bool = False,
) -> None:
    """Return the registers written by :func:`_ss_forward` to ``|0>`` (and delete them with ``release``).

    Jasp mode: measurement based (``k_adj=None`` un-swaps first, an int measures directly).
    Static mode: the unitary inverse. Under ``ctrl`` only the phase lookup (or, in static mode, the
    SELECT) is controlled: with the control off the registers hold 0. ``relative_phase`` must match
    the load, and is not allowed with the direct variant, which never undoes the swap network.
    """
    if not _tracing():
        with invert():
            _ss_forward(address, regs, values, k, engine, ctrl, relative_phase)
        if release:
            _release(regs)
    elif k_adj is None:
        _ss_mbu_unswap(address, regs, values, k, engine, ctrl, relative_phase, release)
    else:
        assert not relative_phase, "the direct erase cannot cancel the phase of relative-phase swaps"
        _ss_mbu_direct(address, regs, values, k, k_adj, engine, ctrl, release)


def _validate_1d(data) -> tuple[int, ...]:
    table, is_2d = _normalize_data(data)
    if is_2d:
        raise ValueError("Argument 'data' must be a 1D table")
    return tuple(row[0] for row in table)


def _resolve_k_adj(k_adj, n: int, auto) -> int | None:
    """Map the public ``k_adj`` to the internal one: ``None`` = un-swap, an int = direct with that split.

    ``"auto"`` resolves to ``auto``, the cheaper variant for the calling function.
    """
    if k_adj == "auto":
        return auto
    if k_adj == "unswap":
        return None
    if isinstance(k_adj, str) or k_adj is None:
        raise ValueError(f"Argument 'k_adj' must be 'auto', 'unswap' or an int, got {k_adj!r}")
    if not 0 <= k_adj <= n:
        raise ValueError(f"Argument 'k_adj' must be 'auto', 'unswap' or between 0 and {n}, got {k_adj}")
    return int(k_adj)


# The direct erase precomputes ceil(L / 2^k) * 2^k * 2^k parity terms classically, as scalar
# operations in the jaspr. custom_inversion traces the inverse already on the first forward call,
# so these terms are paid even by code that never inverts. "auto" therefore only picks the direct
# erase while that precomputation stays small.
_DIRECT_ERASE_MAX_TERMS = 1024


def _auto_select_swap_k_adj(n_entries: int, k: int) -> int | None:
    """``k_adj="auto"`` for :func:`select_swap_qrom`: direct with ``k' = k`` for small workspaces, else un-swap."""
    K = 1 << k
    terms = -(-n_entries // K) * K * K
    return k if terms <= _DIRECT_ERASE_MAX_TERMS else None


# ----------------------------------------------------------------------------------------
# Explicit workspace
# ----------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=128)
def _select_swap_operation(values: tuple[int, ...], k: int, k_adj: int | None, engine: str, address_width):
    def operation(address, regs, inv=False, ctrl=None):
        address = _with_width(address, address_width)
        if inv:
            _ss_erase(address, regs, values, k, k_adj, engine, ctrl)
        else:
            _ss_forward(address, regs, values, k, engine, ctrl)

    return custom_control(custom_inversion(operation))


def select_swap_qrom(  # noqa: PLR0913
    address: QuantumVariable | list[Qubit],
    regs: list[QuantumVariable],
    data: Sequence[int],
    *,
    k_adj: int | str = "auto",
    engine: str = "elbow",
    address_width: int | None = None,
) -> None:
    r"""SelectSwap QROM into an explicit workspace of $2^k$ registers.

    This is the construction of `Low, Kliuchnikov and Schaeffer <https://arxiv.org/abs/1812.00954>`_.
    The address $x$ is split into high bits $h$ and low bits $l$ ($k$ bits), with
    $2^k$ = ``len(regs)``:

    #. A SELECT over $h$ only writes the block ``data[h * 2**k : (h + 1) * 2**k]``, entry $j$ into
       ``regs[j]``. That is $\lceil L/2^k \rceil$ leaves instead of $L$.
    #. A swap network of $2^k-1$ register swaps controlled by $l$ brings register $l$ to position 0.

    Afterwards ``regs[0]`` holds ``data[x]`` and the other registers hold the rest of the block. The
    Toffoli count is about $\lceil L/2^k \rceil + b(2^k-1)$ for $b$ output bits. Use this version
    when the workspace has to stay alive, e.g. across a compute/uncompute block; :func:`~.qroam`
    manages it internally.

    **Adjoint.** In Jasp mode the inverse is measurement-based uncomputation of all registers
    (`Berry et al. <https://arxiv.org/abs/1902.02134>`_, App. C). It computes its phase correction
    from the table, so it is only valid if the registers held $|0\rangle$ before the load *and*
    still hold the loaded values when they are erased: in between, use them only as controls (for
    example to copy ``regs[0]`` out). Any operation that changes their computational-basis contents
    makes the correction wrong; use the unitary inverse (static mode) or undo that operation first.
    In static mode the inverse is always the unitary inverse.

    * ``k_adj="unswap"``: undo the swap network, measure all registers in the X basis, and fix the
      phase with a :func:`~.phase_lookup` over the high address bits.
    * ``k_adj=k'`` (an int): measure all registers without un-swapping. What every register holds is
      known classically for every address, so one :func:`~.phase_lookup` over the full address,
      split at its own $k'$, fixes the phase.
    * ``k_adj="auto"`` (default): the direct variant with $k' = k$ while the workspace is small,
      otherwise ``"unswap"``. The load's swap network uses exact 7-T Toffolis, because the caller
      decides what happens between load and erase, so un-swapping costs a full 7-T network and
      the direct variant has the lower T count. But the direct variant precomputes
      $\lceil L/2^k \rceil \cdot 4^k$ classical parity terms, and Jasp traces the inverse already
      when the load is traced, even if it is never inverted. Above 1024 such terms, ``"auto"``
      therefore un-swaps, which keeps tracing fast; pass an int to choose the direct variant
      anyway.

    **Controlled use.** The function supports :func:`custom_control <qrisp.custom_control>`:
    inside a :func:`control <qrisp.control>` environment only the SELECT (and, for the
    measurement-based inverse, only the phase lookup) is controlled.

    Parameters
    ----------
    address : QuantumVariable or list[Qubit]
        The address register, with at least $\lceil \log_2 L \rceil$ qubits. Surplus high bits
        are allowed: addresses $\geq L$ load 0.
    regs : list[QuantumVariable]
        $2^k$ registers of at least $b$ qubits each, with $2^k \leq 2^{\lceil \log_2 L \rceil}$.
    data : sequence of int
        The 1D table of non-negative integers.
    k_adj : int or str, optional
        How the measurement-based inverse erases the workspace: ``"unswap"``, an int (the split
        $k'$ of the direct variant), or ``"auto"``. Default is ``"auto"``.
    engine : str, optional
        The SELECT engine, ``"elbow"`` or ``"tree"`` (see :func:`~.select`). Default is ``"elbow"``.
    address_width : int, optional
        Use only the low ``address_width`` qubits of ``address`` as the address (see :func:`~.select`).

    Examples
    --------
    ::

        from qrisp import QuantumFloat, multi_measurement

        from qrisp.alg_primitives.data_loading import select_swap_qrom

        data = [3, 5, 0, 7, 6, 2, 1]
        address = QuantumFloat(3)
        regs = [QuantumFloat(3) for _ in range(2)]
        address[:] = 5
        select_swap_qrom(address, regs, data)
        print(multi_measurement([address, regs[0], regs[1]]))
        # {(5, 2, 6): 1.0}

    The second register holds the other entry of the block ``data[4:6]``.

    """
    values = _validate_1d(data)
    _check_engine(engine)
    regs = list(regs)
    if not _is_power_of_two(len(regs)):
        raise ValueError(f"The number of registers must be a power of two, got {len(regs)}")
    n, b = _index_bits(len(values)), _bit_width(values)
    k = len(regs).bit_length() - 1
    if k > n:
        raise ValueError(f"At most {2**n} registers can be used for a table of length {len(values)}")
    k_adj = _resolve_k_adj(k_adj, n, auto=_auto_select_swap_k_adj(len(values), k))
    _check_size("address", _with_width(address, address_width), n)
    for reg in regs:
        _check_size("regs", reg, b)
    _select_swap_operation(values, k, k_adj, engine, address_width)(address, regs)


# ----------------------------------------------------------------------------------------
# Clean output
# ----------------------------------------------------------------------------------------


def _auto_k(n_entries: int, nbits: int) -> int:
    """``k`` near ``log2(L / b) / 2``, which balances the SELECT and the swap network."""
    n = _index_bits(n_entries)
    return min(n, max(0, round(0.5 * math.log2(max(n_entries / nbits, 1)))))


def _pack_rows(table: tuple, widths: tuple[int, ...]) -> tuple[int, ...]:
    """Bit-pack every row of an ``(L, m)`` table into one integer, column ``j`` at offset ``sum(widths[:j])``."""
    packed = []
    for row in table:
        value, shift = 0, 0
        for entry, width in zip(row, widths):
            value |= entry << shift
            shift += width
        packed.append(value)
    return tuple(packed)


@functools.lru_cache(maxsize=128)
def _qroam_operation(  # noqa: PLR0913, PLR0917
    table: tuple,
    widths: tuple[int, ...],
    extend: tuple[bool, ...],
    k: int,
    k_adj: int | None,
    engine: str,
    uncompute: str,
    mbu_k: int,
    address_width: int | None,
):
    # Several columns share one SelectSwap pass: the workspace registers hold the packed rows.
    packed = _pack_rows(table, widths)
    total = sum(widths)
    # Un-swapping the workspace before erasing it pairs every swap network with its inverse, and in
    # between the workspace is only used as CNOT controls, so 4-T relative-phase swaps are exact.
    relative_phase = k_adj is None

    def operation(address, targets, inv=False, ctrl=None):
        address = _with_width(address, address_width)
        if inv and uncompute == "mbu":
            _qrom_mbu_erase(address, targets, table, widths, extend, mbu_k, engine, ctrl)
            return
        # targets ^= data[x] with a clean workspace is an involution, so the unitary inverse is the same circuit.
        regs = [QuantumVariable(total) for _ in range(1 << k)]
        # Under ctrl only the SELECT is controlled: with the control off the workspace stays 0,
        # so the copy, the sign extension and the erase act trivially.
        _ss_forward(address, regs, packed, k, engine, ctrl, relative_phase)
        offset = 0
        for tgt, width, ext in zip(targets, widths, extend):
            for j in range(width):
                cx(regs[0][offset + j], tgt[j])
            if ext:  # sign extension: the sign bit of the column goes into the remaining target qubits
                for j in _upper_qubits(tgt, width):
                    cx(regs[0][offset + width - 1], tgt[j])
            offset += width
        # The erase deletes the workspace as soon as it is back in |0>, before the phase lookup
        # allocates its own ancillas, so the two never coexist.
        _ss_erase(address, regs, packed, k, k_adj, engine, ctrl, relative_phase, release=True)

    return custom_control(custom_inversion(operation))


def qroam(  # noqa: PLR0913
    address: QuantumVariable | list[Qubit],
    target,
    data,
    *,
    k: int | None = None,
    k_adj: int | str = "auto",
    engine: str = "elbow",
    uncompute: str = "mbu",
    mbu_k: int | None = None,
    address_width: int | None = None,
) -> None:
    r"""Clean-output SelectSwap QROM: $|x\rangle|t\rangle \mapsto |x\rangle|t \oplus \text{data}[x]\rangle$.

    Loads with :func:`~.select_swap_qrom` into $2^k$ temporary registers, copies the selected one
    into ``target``, and erases the workspace (measurement based in Jasp mode, see
    :func:`~.select_swap_qrom`; unitary in static mode). Nothing but ``target`` stays entangled with
    the address. The Toffoli count is about $2\lceil L/2^k \rceil + b(2^k-1)$ plus the erase,
    fewer than :func:`~.qrom` once $L$ is large compared to $b$.

    Targets and data follow :func:`~.qrom`: 1D data for one target, 2D data of shape $(L, m)$ for $m$
    targets, and negative entries in two's complement for signed targets. The columns of a 2D
    table are bit-packed into one workspace word, so all of them are loaded with a single
    SelectSwap pass ($b$ is then the total width of a row).

    **Adjoint.** As for :func:`~.qrom`: with ``uncompute="mbu"`` (default) the inverse measures
    ``target`` in the X basis and removes the phase with a :func:`~.phase_lookup` split at ``mbu_k``
    (Jasp mode only; valid if ``target`` still holds exactly the loaded value when it is erased,
    see :func:`~.qrom`). With
    ``uncompute="unitary"`` the inverse is the load itself, since the operation is an involution.

    **Controlled use.** The function supports :func:`custom_control <qrisp.custom_control>`:
    inside a :func:`control <qrisp.control>` environment only the SELECT and the phase lookups
    are controlled. With the control off the workspace stays $|0\rangle$, so the copy and the
    erase act trivially.

    Parameters
    ----------
    address : QuantumVariable or list[Qubit]
        The address register, with at least $\lceil \log_2 L \rceil$ qubits. Surplus high bits are
        allowed: addresses $\geq L$ load 0.
    target : QuantumVariable or list[Qubit], or a sequence of them
        The register ``data[x]`` is XORed into, or one register per column of 2D data (see
        :func:`~.qrom`).
    data : sequence of int, or sequence of sequences of int
        The table of integers: 1D of length $L$, or 2D of shape $(L, m)$.
    k : int, optional
        $\log_2$ of the number of temporary registers. By default $k \approx \frac{1}{2}\log_2(L/b)$.
    k_adj : int or str, optional
        How the workspace is erased in Jasp mode (see :func:`~.select_swap_qrom`): ``"unswap"``, an int
        (the split of the direct variant), or ``"auto"`` (default), which un-swaps. Load and un-swap
        then form a pair, so both swap networks use 4-T relative-phase Toffolis, which makes this
        the cheaper variant.
    engine : str, optional
        The SELECT engine, ``"elbow"`` or ``"tree"`` (see :func:`~.select`). Default is ``"elbow"``.
    uncompute : str, optional
        The inverse: ``"mbu"`` (measurement based, Jasp only) or ``"unitary"``. Default is ``"mbu"``.
    mbu_k : int, optional
        The ``k`` of the :func:`~.phase_lookup` used by the measurement-based inverse. By default it
        is chosen to minimise the T count of that lookup.
    address_width : int, optional
        Use only the low ``address_width`` qubits of ``address`` as the address (see :func:`~.select`).

    Examples
    --------
    ::

        from qrisp import QuantumFloat, h, multi_measurement

        from qrisp.alg_primitives.data_loading import qroam

        data = [3, 5, 0, 7, 6, 2, 1]
        address = QuantumFloat(3)
        target = QuantumFloat(3)
        h(address)
        qroam(address, target, data, k=1)
        print(multi_measurement([address, target]))
        # {(0, 3): 0.125, (1, 5): 0.125, (2, 0): 0.125, (3, 7): 0.125,
        #  (4, 6): 0.125, (5, 2): 0.125, (6, 1): 0.125, (7, 0): 0.125}

    """
    _check_engine(engine)
    targets, table, widths, extend = _prepare_targets(target, data)
    n, total = _index_bits(len(table)), sum(widths)
    if k is None:
        k = _auto_k(len(table), total)
    if not 0 <= k <= n:
        raise ValueError(f"Argument 'k' must be between 0 and {n}, got {k}")
    k_adj = _resolve_k_adj(k_adj, n, auto=None)
    if uncompute not in UNCOMPUTE_MODES:
        raise ValueError(f"Argument 'uncompute' must be one of {UNCOMPUTE_MODES}, got {uncompute!r}")
    mbu_k = _auto_mbu_k(len(table)) if mbu_k is None else mbu_k
    if not 0 <= mbu_k <= n:
        raise ValueError(f"Argument 'mbu_k' must be between 0 and {n}, got {mbu_k}")
    _check_size("address", _with_width(address, address_width), n)
    _qroam_operation(table, widths, extend, int(k), k_adj, engine, uncompute, int(mbu_k), address_width)(
        address, targets
    )

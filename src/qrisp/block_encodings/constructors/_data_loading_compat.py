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

r"""Unary iteration with Gidney elbows (Babbush et al., arXiv:1805.03662), as in the data-loading PR (#1078).

``_and``, ``_and_dg`` and ``_unary_iterate`` are copies of the helpers of ``qrisp.alg_primitives.data_loading``
from #1078, which is not merged yet. ``_unary_iterate`` takes one extra, optional argument ``occupied``: the sorted
addresses that have a table entry. Subtrees without an entry are skipped, so a sparse table with $s$ entries costs
$O(s\log L)$ instead of $O(L)$ elbows for $L$ addresses. With ``occupied=None`` it is the function of #1078.

``_unary_lookup`` is new: a sparse table lookup built on the pruned iteration. A lookup XORs a table into its
targets, so it is its own inverse; under Jasp it is a ``custom_inversion`` whose inverse is the forward circuit.
Otherwise inverting it (as ``conjugate`` and ``BlockEncoding.dagger`` do) reverses the allocation order of the elbow
ancillas, and all of them are allocated at once.

Once #1078 is merged, import the helpers from there, move the pruning into its ``_unary_iterate`` and delete this
file.
"""

from collections.abc import Callable

import numpy as np

from qrisp.core import cx, mcx, x
from qrisp.environments import custom_inversion, invert
from qrisp.jasp import check_for_tracing_mode
from qrisp.qtypes import QuantumBool


def _and(a, b, anc) -> None:
    """Compute ``anc = a AND b`` into a fresh ``|0>`` qubit with a Gidney elbow (4 T)."""
    mcx([a, b], anc, method="gidney")


def _and_dg(a, b, anc) -> None:
    """Uncompute a Gidney elbow.

    Jasp mode: an X-basis measurement plus a classically controlled CZ (0 T). Static mode: the
    unitary inverse.
    """
    with invert():
        mcx([a, b], anc, method="gidney")


def _has_entry(occupied: np.ndarray | None, lo: int, hi: int) -> bool:
    """Whether some address in ``lo .. hi - 1`` has a table entry (always true without pruning)."""
    if occupied is None:
        return hi > lo
    k = np.searchsorted(occupied, lo)
    return bool(k < len(occupied) and occupied[k] < hi)


def _unary_iterate(  # noqa: PLR0913, PLR0917
    ctrl, index_bits, level: int, offset: int, length: int, leaf: Callable, occupied: np.ndarray | None = None
) -> None:
    """Unary iteration over index values ``offset .. offset + length - 1`` (Babbush et al., arXiv:1805.03662).

    Branches on ``index_bits[level]``, then on the lower bits. ``leaf(i, q)`` receives a qubit ``q``
    that is ``|1>`` exactly when ``ctrl`` is set and the index equals ``i``. ``ctrl=None`` means
    uncontrolled: the top index bit itself then serves as the first control. Every AND is a Gidney
    elbow computed from ``|0>``; moving between siblings costs a single CNOT. If ``occupied`` (sorted)
    is given, only subtrees containing one of its values are visited.
    """
    if not _has_entry(occupied, offset, offset + length):
        return
    if level < 0:
        leaf(offset, ctrl)
        return
    half = 1 << level
    bit = index_bits[level]
    left = _has_entry(occupied, offset, offset + min(length, half))
    right = length > half and _has_entry(occupied, offset + half, offset + length)
    if ctrl is None:
        if left:
            x(bit)
            _unary_iterate(bit, index_bits, level - 1, offset, min(length, half), leaf, occupied)
            x(bit)
        if right:
            _unary_iterate(bit, index_bits, level - 1, offset + half, length - half, leaf, occupied)
        return
    anc = QuantumBool()
    if left:
        x(bit)
        _and(ctrl, bit, anc[0])  # anc = ctrl AND NOT bit
        x(bit)
        _unary_iterate(anc[0], index_bits, level - 1, offset, min(length, half), leaf, occupied)
        if right:
            cx(ctrl, anc[0])  # anc = ctrl AND bit, no T
            _unary_iterate(anc[0], index_bits, level - 1, offset + half, length - half, leaf, occupied)
            _and_dg(ctrl, bit, anc[0])
        else:
            x(bit)
            _and_dg(ctrl, bit, anc[0])
            x(bit)
    else:  # Only the right subtree has entries.
        _and(ctrl, bit, anc[0])  # anc = ctrl AND bit
        _unary_iterate(anc[0], index_bits, level - 1, offset + half, length - half, leaf, occupied)
        _and_dg(ctrl, bit, anc[0])
    anc.delete()


def _unary_lookup(address: list, targets: list, addresses: np.ndarray, words: np.ndarray, ctrl=None) -> None:
    r"""Apply ``|x>|y> -> |x>|y ^ f(x)>`` for the sparse table ``f(addresses[k]) = words[k]``, conditioned on ``ctrl``.

    ``address`` and ``targets`` are qubit lists (little endian), ``addresses`` must be distinct, and
    ``words`` are bit masks over ``targets``. Addresses without an entry map to 0. Pruned unary
    iteration: at most $s\log_2 L$ elbows (4 T gates each) for $s$ entries among $L=2^{\text{len(address)}}$ addresses.
    """
    word_of = {int(a): int(v) for a, v in zip(addresses, words) if v}
    if not word_of:
        return
    occupied = np.array(sorted(word_of), dtype=np.int64)

    def lookup(address, targets, ctrl) -> None:
        def leaf(i, qubit) -> None:
            word = word_of[i]
            for b, target in enumerate(targets):
                if (word >> b) & 1:
                    if qubit is None:
                        x(target)
                    else:
                        cx(qubit, target)

        _unary_iterate(ctrl, address, len(address) - 1, 0, 1 << len(address), leaf, occupied)

    if not check_for_tracing_mode():
        lookup(address, targets, ctrl)
        return

    @custom_inversion
    def self_inverse_lookup(address, targets, ctrl, inv=False) -> None:  # noqa: ARG001
        lookup(address, targets, ctrl)

    self_inverse_lookup(list(address), list(targets), ctrl)

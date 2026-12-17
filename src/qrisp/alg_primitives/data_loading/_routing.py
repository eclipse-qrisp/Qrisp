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

"""Swap networks: an in-place, fault-tolerant demultiplexer over ``2**k`` registers.

Every controlled swap (Fredkin gate) is one Toffoli between two CNOTs. With ``relative_phase=True``
that Toffoli is a relative-phase Toffoli (``mcx(method="gray_pt")``): 4 T instead of 7, but it is
only a Toffoli up to a diagonal phase. The phase cancels exactly when the network is later undone by
its inverse, *provided* everything applied in between commutes with that phase, i.e. acts on the
swapped qubits only through computational-basis controls or diagonal gates. Callers may only set the
flag for such a pair (e.g. swap, phase lookup, unswap; or swap, copy out, unswap). A network that is
not undone (the load of :func:`~.select_swap_qrom`, or a workspace that is erased by measuring it
without un-swapping) must use exact Toffolis.
"""

from qrisp.core import cx, mcx
from qrisp.environments import invert


def _cswap(ctrl, a, b, relative_phase: bool = False) -> None:
    """Fredkin gate built from a single Toffoli (7 T), or a relative-phase Toffoli (4 T)."""
    cx(b, a)
    if relative_phase:
        mcx([ctrl, a], b, method="gray_pt")
    else:
        mcx([ctrl, a], b)
    cx(b, a)


def swap_network(low_bits, regs, nbits: int, relative_phase: bool = False) -> None:
    """Controlled register swaps that move ``regs[l]`` to ``regs[0]``, with ``l`` the value of ``low_bits``.

    ``len(regs)`` must be ``2**k`` with ``k`` the number of ``low_bits``. Uses ``(2**k - 1) * nbits``
    controlled swaps, each a single Toffoli (see the module docstring for ``relative_phase``).
    """
    k = len(regs).bit_length() - 1
    for t in reversed(range(k)):
        s = 1 << t
        for j in range(s):
            for m in range(nbits):
                _cswap(low_bits[t], regs[j][m], regs[j + s][m], relative_phase)


def swap_network_dg(low_bits, regs, nbits: int, relative_phase: bool = False) -> None:
    """Inverse of :func:`swap_network` with the same ``relative_phase`` setting.

    With relative-phase Toffolis the inverse is built with ``invert()``, so it undoes the phase of
    the forward network exactly.
    """
    if relative_phase:
        with invert():
            swap_network(low_bits, regs, nbits, relative_phase=True)
        return
    k = len(regs).bit_length() - 1
    for t in range(k):
        s = 1 << t
        for j in reversed(range(s)):
            for m in reversed(range(nbits)):
                _cswap(low_bits[t], regs[j][m], regs[j + s][m])


def _swapped_contents(block, low: int, k: int) -> list:
    """Classical replay of :func:`swap_network`: the contents of each register for low address bits ``low``."""
    regs = list(block)
    for t in reversed(range(k)):
        s = 1 << t
        if (low >> t) & 1:
            for j in range(s):
                regs[j], regs[j + s] = regs[j + s], regs[j]
    return regs

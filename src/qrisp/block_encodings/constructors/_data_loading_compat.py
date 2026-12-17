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

"""SELECT and QROM for the 1-sparse block encoding, independent of whether the data-loading module exists.

If :mod:`qrisp.alg_primitives.data_loading` (QROM PR #1078) is installed, :func:`select` and
:func:`qrom_xor` delegate to it: unary iteration with Gidney elbows and a measurement-based
adjoint. Otherwise they fall back to :func:`q_switch <qrisp.q_switch>` with ``method="tree"``,
which is correct but costs more T gates, and the measurement-based adjoint is replaced by the
unitary one. Once #1078 is merged this module can be reduced to the imports.

Tables are passed as unsigned integers that already fit their target, so no sign extension is needed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from qrisp.core.gate_application_functions import x

try:
    from qrisp.alg_primitives.data_loading import qroam as _dl_qroam
    from qrisp.alg_primitives.data_loading import qrom as _dl_qrom
    from qrisp.alg_primitives.data_loading import select as _dl_select

    HAS_DATA_LOADING = True
except ImportError:  # pragma: no cover - depends on the installed Qrisp version
    HAS_DATA_LOADING = False


def select(address, width: int, branch: Callable, n_branches: int, *operands, engine: str = "elbow") -> None:
    """SELECT: apply ``branch(i, *operands)`` controlled on ``address == i`` for ``i < n_branches``.

    ``address`` is a list of qubits (or a Jasp ``DynamicQubitArray``) of exactly ``width`` qubits,
    ``width >= ceil(log2(n_branches))``. ``branch`` receives a Python ``int``, except with
    ``engine="tree"`` in Jasp mode when the data-loading module is installed: then it receives a
    *traced* integer (the tree is a loop, so the program stays compact) and must index its tables
    with ``jax.numpy`` and branch with :func:`q_cond <qrisp.jasp.q_cond>`.
    """
    if HAS_DATA_LOADING:
        _dl_select(address, branch, n_branches, *operands, engine=engine, address_width=width)
        return
    from qrisp.jasp import q_switch

    branches = [lambda *ops, i=i: branch(i, *ops) for i in range(n_branches)]
    branches += [lambda *ops: None] * ((1 << width) - n_branches)
    q_switch(address, branches, *operands, method="tree")


def _write_bits(value: int, target) -> None:
    for b in range(value.bit_length()):
        if (value >> b) & 1:
            x(target[b])


def qrom_xor(  # noqa: PLR0913
    address,
    width: int,
    target,
    table: Sequence[int],
    *,
    mbu: bool = False,
    engine: str = "elbow",
    qroam_k: int | str | None = None,
) -> None:
    r"""XOR the classical ``table[address]`` into ``target`` (unsigned integers).

    With ``mbu=True`` and the data-loading module installed, the *inverse* of this call (inside
    :func:`invert <qrisp.invert>`) is measurement-based uncomputation (Jasp only), which is valid
    only if the target holds exactly ``table[address]`` at that point. Without the module, ``mbu``
    is ignored and the inverse is the unitary reload.

    With ``qroam_k`` (an int, or ``"auto"``) and the data-loading module installed, the table is
    loaded by SelectSwap (:func:`~qrisp.alg_primitives.data_loading.qroam`) with $2^k$ temporary
    registers: about $2\lceil L/2^k\rceil + b(2^k-1)$ Toffolis instead of about $L$, for $b$-bit
    words. Without the module it is ignored.
    """
    table = [int(v) for v in table]
    if not any(table):
        return
    if HAS_DATA_LOADING and qroam_k is not None:
        _dl_qroam(
            address,
            target,
            table,
            k=None if qroam_k == "auto" else int(qroam_k),
            engine=engine,
            uncompute="mbu" if mbu else "unitary",
            address_width=width,
        )
        return
    if HAS_DATA_LOADING:
        _dl_qrom(
            address,
            target,
            table,
            engine=engine,
            uncompute="mbu" if mbu else "unitary",
            address_width=width,
        )
        return
    select(address, width, lambda i, t: _write_bits(table[i], t), len(table), target)

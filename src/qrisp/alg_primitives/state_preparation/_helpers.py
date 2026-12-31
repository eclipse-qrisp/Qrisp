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

"""Shared helpers for native state preparation (Möttönen and Iten)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from qrisp.core.gate_application_functions import gphase

if TYPE_CHECKING:
    from qrisp.circuit import Qubit

# Numerical tolerance for negligible angles and phases.
EPS: float = 1e-12


def emit_gphase(phase: float, qubit: Qubit) -> None:
    """Wrap a concrete global phase to ``(-pi, pi]`` and emit ``gphase`` if non-negligible."""
    gp_w = float(((phase + np.pi) % (2.0 * np.pi)) - np.pi)
    if abs(gp_w) > EPS:
        gphase(gp_w, qubit)


def reduce_controls(
    gate_table: NDArray[Any],
    nonzero_mask: NDArray[np.bool_],
    ctrl_indices: list[int],
) -> tuple[NDArray[Any], list[int]]:
    r"""Propagate don't-cares and drop any control bit along which ``gate_table`` is constant.

    Parameters
    ----------
    gate_table : NDArray[Any]
        Per-control-state gate parameters: either ``UCR`` angles of shape
        ``(2**k,)`` or ``UCGate`` 2x2 unitaries of shape ``(2**k, 2, 2)``.
    nonzero_mask : NDArray[np.bool_]
        Boolean mask of shape ``(2**k,)`` where ``nonzero_mask[j]`` is ``True``
        iff control state :math:`\ket{j}` has nonzero amplitude when this layer
        runs. ``False`` entries are don't-cares filled from siblings to cancel
        redundant controls.
    ctrl_indices : list[int]
        Physical qubit indices in ``qv`` for the ``k`` controls (little-endian).

    """
    table = gate_table.copy()
    valid = nonzero_mask.copy()
    trailing = table.shape[1:]

    # 1. Fill don't-care (zero-amplitude) slots from valid binary-tree siblings.
    m = table.shape[0]
    step = 1
    while step < m and not np.all(valid):
        table_view = table.reshape(-1, 2, step, *trailing)
        valid_view = valid.reshape(-1, 2, step)
        t0, t1 = table_view[:, 0, ...], table_view[:, 1, ...]
        v0, v1 = valid_view[:, 0, :], valid_view[:, 1, :]
        fill_0 = (~v0) & v1
        fill_1 = (~v1) & v0
        t0[fill_0] = t1[fill_0]
        t1[fill_1] = t0[fill_1]
        v0 |= fill_0
        v1 |= fill_1
        step *= 2

    # 2. Drop any control bit along which the two halves are identical.
    kept_ctrls = list(ctrl_indices)
    for b in range(len(kept_ctrls) - 1, -1, -1):
        stride = 1 << b
        view = table.reshape(-1, 2, stride, *trailing)
        if np.allclose(view[:, 0, ...], view[:, 1, ...], atol=EPS, rtol=0.0):
            table = view[:, 0, ...].reshape(-1, *trailing)
            kept_ctrls.pop(b)

    return table, kept_ctrls

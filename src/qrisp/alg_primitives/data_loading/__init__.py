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


"""Data loading: QROM variants that load a classical table into quantum registers.

* :func:`~.select`: SELECT over a classical number of branches (unary iteration or q_switch tree).
* :func:`~.phase_lookup`: a classically tabulated sign ``(-1)^f(x)``.
* :func:`~.qrom`: QROM for 1D or 2D tables, with a measurement-based adjoint.
* :func:`~.qroam`, :func:`~.select_swap_qrom`: SelectSwap QROM with a clean output or an explicit workspace.
* :func:`~.dense_qrom`, :func:`~.dirty_select_swap_qrom`: QROMs on borrowed (dirty) qubits.
"""

from qrisp.alg_primitives.data_loading.dense_qrom import dense_qrom, dirty_select_swap_qrom
from qrisp.alg_primitives.data_loading.qroam import qroam, select_swap_qrom
from qrisp.alg_primitives.data_loading.qrom import phase_lookup, qrom
from qrisp.alg_primitives.data_loading.select import select

__all__ = ["dense_qrom", "dirty_select_swap_qrom", "phase_lookup", "qroam", "qrom", "select", "select_swap_qrom"]

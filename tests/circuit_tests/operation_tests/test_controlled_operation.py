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

"""Tests for ControlledOperation and PTControlledOperation."""

import pytest

from qrisp.circuit import ControlledOperation, PTControlledOperation, QuantumCircuit
from qrisp.permeability import is_qfree


@pytest.mark.parametrize("cls", [ControlledOperation, PTControlledOperation])
def test_inverse_preserves_is_qfree_metadata(cls):
    """Ensure inverse() preserves is_qfree without turning unknown metadata into False."""
    base_qc = QuantumCircuit(1)
    base_qc.x(0)

    # Case 1: wrapper is created before `base` is classified (ctrl.is_qfree is None),
    # then `base` is classified as qfree. `ctrl.inverse()` builds `res` from
    # `base.inverse()` (which has is_qfree=True), so `res.is_qfree` starts as True.
    # inverse() must NOT overwrite it with bool(ctrl.is_qfree) == bool(None) == False.
    base = base_qc.to_gate(name="qfree_x")
    assert base.is_qfree is None

    ctrl = cls(base)
    assert ctrl.is_qfree is None

    assert is_qfree(base) is True  # caches base.is_qfree = True; ctrl.is_qfree stays None
    assert ctrl.is_qfree is None

    inv = ctrl.inverse()
    assert inv.is_qfree is True
    assert is_qfree(inv) is True

    # Case 2: wrapper is classified directly via `is_qfree(ctrl2)` (caching
    # ctrl2.is_qfree = True), while `base2.is_qfree` remains None. `ctrl2.inverse()`
    # must carry `ctrl2.is_qfree = True` onto the returned inverse operation.
    base2 = base_qc.to_gate(name="qfree_x_2")
    ctrl2 = cls(base2)
    assert is_qfree(ctrl2) is True  # caches ctrl2.is_qfree = True; base2.is_qfree stays None
    assert base2.is_qfree is None

    assert ctrl2.inverse().is_qfree is True

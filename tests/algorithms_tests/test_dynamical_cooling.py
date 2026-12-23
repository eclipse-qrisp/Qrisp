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

"""Tests dynamical cooling algorithm."""

import jaxlib

from qrisp import jaspify, QuantumVariable
from qrisp.algorithms.gqsp.dynamical_cooling import dynamical_cooling
from qrisp.block_encodings import BlockEncoding
from qrisp.operators import X, Y


def test_dynamical_cooling():
    """Test that dynamical cooling algorithm runs with a 3-qubit XY Hamiltonian."""
    # Create 3 Qubit XY Hamiltonian
    N = 3
    Jx = [1.0, 1.3]
    Jy = [1.0, 1.3]
    h_i = [0.4, 0.7, 1.1]

    H_op = (
        sum(Jx[i] * X(i) * X(i + 1) for i in range(N - 1))
        + sum(Jy[i] * Y(i) * Y(i + 1) for i in range(N - 1))
        + sum(h_i[i] * X(i) for i in range(N))
    )

    # We need to normalize H such that ||H|| <= 1
    norm_factor = sum(abs(j) for j in Jx) + sum(abs(j) for j in Jy) + sum(abs(hi) for hi in h_i)
    H_op = 1 / norm_factor * H_op
    H = BlockEncoding.from_operator(H_op)

    # Create perturbation operator A
    A_op = sum(X(i) for i in range(N))
    A = BlockEncoding.from_operator(A_op)

    # Prepare QuantumVariable in state |000>
    def operand_prep():
        return QuantumVariable(3)

    # Algorithm parameters
    t = 1.0
    delta = 0.5
    cycles = 1

    @jaspify(terminal_sampling=True)
    def main():
        energies, qv = dynamical_cooling(H, A, operand_prep, cycles, delta, t)
        return energies

    # Run the algorithm
    energies = main()

    assert len(energies) == cycles + 1
    assert all(isinstance(e, jaxlib._jax.ArrayImpl) for e in energies)
    assert all(-1.0 <= e <= 1.0 for e in energies)  # Since H is normalized

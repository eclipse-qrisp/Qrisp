# ********************************************************************************
# * Copyright (c) 2024 the Qrisp authors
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

"""Tests for Quantum Conjugate Gradient Descent (QCGD)."""

import networkx as nx
import numpy as np
import pytest
import sympy as sp
from qrisp.qcgd import QCGD
from qrisp.qite import QITE
from qrisp.vqe.problems.heisenberg import create_heisenberg_init_function

from qrisp import QuantumVariable
from qrisp.jasp import make_jaspr
from qrisp.operators import X, Y, Z

N = 4
G = nx.path_graph(N)
H = sum(X(i) * X(j) + Y(i) * Y(j) + Z(i) * Z(j) for i, j in G.edges())
U_0 = create_heisenberg_init_function(nx.maximal_matching(G))


def exp_H(qv, t):
    """Forward evolution e^{-itH} with 5 commuting Trotter steps."""
    H.trotterization(method="commuting")(qv, t, 5)


def _statevector(algorithm, *params):
    qv = QuantumVariable(N)
    algorithm(qv, U_0, exp_H, *params)
    return qv.qs.statevector("array")


def _assert_same_state(sv_a, sv_b):
    """Same state including the global phase, at single-precision tolerance."""
    same_state_tol = 1e-5
    assert sv_a.shape == sv_b.shape
    assert np.allclose(sv_a, sv_b, atol=1e-6)
    assert abs(np.vdot(sv_a, sv_b) - 1) < same_state_tol


def _unitary(prepare):
    """Matrix of the circuit that ``prepare(qv)`` applies to a fresh N-qubit register."""
    qv = QuantumVariable(N)
    prepare(qv)
    return qv.qs.compile().get_unitary()


def _register_state(qv):
    """Amplitudes of ``qv`` alone, with any ancilla qubits in |0>.

    The full statevector also contains the ancillas used by the multi-controlled
    phase gates, so its length depends on the gate decomposition.
    """
    amplitude = qv.qs.statevector("function")
    return np.array([complex(amplitude({qv: qv.decoder(i)})) for i in range(2**qv.size)])


def _dense_qcgd_state(mu, gamma, k):
    """Reference |psi_k> = U_k|0>, built with numpy directly from the operator formula.

    Uses the same U_0 and Trotterised exp_H circuits as QCGD, so any difference
    comes from how the update itself is assembled.
    """
    E = {m: _unitary(lambda qv, m=m: exp_H(qv, m)) for m in set(mu[:k])}  # e^{-i m H}
    psi = [_unitary(U_0)[:, 0]]  # psi_0 = U_0 |0>

    def rotate(j, t, v):
        """R_j(t) |v> = exp(i t |psi_j><psi_j|) |v> = |v> + (e^{it} - 1) |psi_j><psi_j|v>."""
        return v + (np.exp(1j * t) - 1) * psi[j] * np.vdot(psi[j], v)

    for n in range(k):  # build psi_{n+1} from psi_n
        m = mu[n]
        theta = [np.prod(gamma[j:n]) for j in range(n)]  # theta_j^{(n)} = gamma_{j+1} ... gamma_n
        v = psi[n]
        for j in reversed(range(n)):  # R_0(-theta_0) ... R_{n-1}(-theta_{n-1}), rightmost first
            v = rotate(j, -theta[j], v)
        v = E[m] @ v  # e^{-i mu_n H}
        for j in range(n):  # R_{n-1}(theta_{n-1}) ... R_0(theta_0), rightmost first
            v = rotate(j, theta[j], v)
        v = rotate(n, m, v)  # R_n(mu_n)
        v = E[m].conj().T @ v  # e^{+i mu_n H}
        psi.append(v)
    return psi[k]


def test_qcgd_heisenberg():
    """Two QCGD updates with a grid search over (mu, gamma) approach the ground state."""
    energy_difference_tol = 1e-1

    def initial_state():
        qv = QuantumVariable(N)
        U_0(qv)
        return qv

    E_tar = H.ground_state_energy()
    E_0 = H.expectation_value(initial_state)()

    steps = 2
    mu_values = np.linspace(0.0, 0.5, 6)
    gamma_values = np.linspace(0.0, 0.5, 6)

    mu = sp.Symbol("mu", nonnegative=True)
    gamma = sp.Symbol("gamma", real=True)
    optimal_mu = [mu]
    optimal_gamma = [gamma]
    optimal_energies = [E_0]

    for k in range(1, steps + 1):

        def state_prep():
            qv = QuantumVariable(N)
            QCGD(qv, U_0, exp_H, optimal_mu, optimal_gamma, k)
            return qv

        qc = state_prep().qs.compile()

        if k == 1:
            candidates = [{mu: m} for m in mu_values]
        else:
            candidates = [{mu: m, gamma: g} for m in mu_values for g in gamma_values]

        energies = [
            H.expectation_value(
                state_prep,
                precompiled_qc=qc,
                diagonalization_method="commuting",
            )(subs_dic=params)
            for params in candidates
        ]

        best = int(np.argmin(energies))
        optimal_mu.insert(-1, candidates[best][mu])
        if k > 1:
            optimal_gamma.insert(-1, candidates[best][gamma])
        optimal_energies.append(energies[best])

    assert (
        optimal_energies[-1] <= optimal_energies[1] + 1e-6
    )  # Later updates using memory do not increase the energy up to tolerance
    assert abs(E_tar - optimal_energies[-1]) < energy_difference_tol  # Final energy within 0.1 of the target


def test_qcgd_k0_prepares_initial_state():
    """With k = 0, QCGD only applies U_0."""

    def initial_only(qv, U_0, exp_H):
        U_0(qv)

    _assert_same_state(_statevector(QCGD, [], [], 0), _statevector(initial_only))


def test_qcgd_k1_matches_qite():
    """The first QCGD update with angle mu equals one QITE step with s = mu**2."""
    m = 0.3
    _assert_same_state(
        _statevector(QCGD, [m], [], 1),
        _statevector(QITE, [m**2], 1),
    )


@pytest.mark.parametrize(
    "mu, k",
    [
        ([0.3, 0.2], 2),
        ([0.3, 0.2, 0.25], 3),
    ],
)
def test_qcgd_zero_gamma_matches_qite(mu, k):
    """With all memory angles zero, QCGD reduces exactly to DB-QITE with s_j = mu_j**2.

    This also checks the reflection-based rotations, including their global phase.
    """
    gamma = [0.0] * (k - 1)
    s = [m**2 for m in mu]
    _assert_same_state(
        _statevector(QCGD, mu, gamma, k),
        _statevector(QITE, s, k),
    )


def test_qcgd_zero_mu_is_identity():
    """At mu_k = 0 the update is the identity for any gamma_k."""
    _assert_same_state(
        _statevector(QCGD, [0.3, 0.0], [0.4], 2),
        _statevector(QCGD, [0.3], [], 1),
    )


@pytest.mark.parametrize(
    "mu, gamma, k",
    [
        ([0.3], [], -1),  # negative k
        ([0.3], [0.1], 2),  # too few mu
        ([0.3, 0.2, 0.1], [0.1], 3),  # too few gamma
    ],
)
def test_qcgd_invalid_inputs(mu, gamma, k):
    """Test that QCGD raises ValueError for invalid inputs."""
    with pytest.raises(ValueError):
        qv = QuantumVariable(N)
        QCGD(qv, U_0, exp_H, mu, gamma, k)


def test_qcgd_jasp_not_implemented():
    """QCGD is static-mode only for now and refuses Jasp tracing.

    When Jasp support is added, replace this test with one that checks the
    Jasp result agrees with static mode (see tests/jax_tests/test_jasp_qite.py).
    """

    def main():
        qv = QuantumVariable(N)
        QCGD(qv, U_0, exp_H, [0.3, 0.2], [0.1], 2)
        return qv

    with pytest.raises(NotImplementedError):
        make_jaspr(main)()


@pytest.mark.parametrize(
    "mu, gamma, k",
    [
        ([0.3, 0.2], [0.4], 2),  # one memory rotation
        ([0.3, 0.2, 0.25], [0.4, 0.15], 3),  # two memory rotations, product weight
    ],
)
def test_qcgd_matches_dense_reference(mu, gamma, k):
    """QCGD with nonzero memory angles implements exactly the documented operator."""
    qv = QuantumVariable(N)
    QCGD(qv, U_0, exp_H, mu, gamma, k)
    _assert_same_state(_register_state(qv), _dense_qcgd_state(mu, gamma, k))

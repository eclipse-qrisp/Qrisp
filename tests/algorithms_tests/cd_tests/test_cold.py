# ********************************************************************************
# * Copyright (c) 2026 Contributors to the Eclipse Foundation
# *
# * See the NOTICE file(s) distributed with this work for additional
# * information regarding copyright ownership.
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

"""Tests for the COLD algorithm: pulse basis, objectives and the end-to-end QUBO solutions."""

import time

import numpy as np
import pytest
import sympy as sp

from qrisp import QuantumVariable
from qrisp import h as had_gate
from qrisp import z as z_gate
from qrisp.algorithms.cold import DCQOProblem, create_COLD_instance, solve_QUBO
from qrisp.interface.provider_backends.qiskit_backend import QiskitBackend
from qrisp.misc.exceptions import QrispDeprecationWarning
from qrisp.operators.qubit import QubitOperator, X, Y, Z
from qrisp.operators.qubit.qubit_term import QubitTerm

_PROB_TOL = 1e-6
_COST_TOL = 0.1
_MAX_SECONDS = 5.0
_MAX_G_DERIV = 1e10
_MIN_PULSE_BUILDS = 2


def _assert_is_a_usable_distribution(res, Q):
    """What a COLD run must deliver regardless of how good the control pulse it picked is."""
    assert res, "run returned no measurement results"
    probabilities = [prob for prob, _ in res.values()]
    assert all(p >= 0 for p in probabilities)
    assert abs(sum(probabilities) - 1.0) < _PROB_TOL
    for state, (_, cost) in res.items():
        assert len(state) == Q.shape[0]
        x = np.array([int(b) for b in state])
        assert np.isclose(cost, x @ Q @ x), f"{state}: reported {cost}, expected {x @ Q @ x}"


def test_cold_uniform_magnitude():
    """COLD with uniform AGP coefficients and the magnitude objective returns a usable distribution.

    ``agp_coeff_magnitude`` is a proxy: it never evaluates the circuit, it only minimises the size
    of the AGP coefficients. On this QUBO that surface is nearly flat -- the weighted magnitude
    moves by about 7% across the whole control range -- so the pulse it selects carries no
    guarantee of being a good one, and asserting that it finds the optimum only pins down which
    arbitrary point the optimiser happened to stop at. Optimality is asserted against
    ``objective="exp_value"`` in test_cold_uniform_cost/test_cold_nonuniform_cost instead.
    """
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])

    problem_args = {"method": "COLD", "uniform": True}
    run_args = {"N_steps": 50, "T": 10, "N_opt": 1, "objective": "agp_coeff_magnitude", "CRAB": False}

    res = solve_QUBO(Q, problem_args=problem_args, run_args=run_args)

    _assert_is_a_usable_distribution(res, Q)


def test_cold_nonuniform_magnitude():
    """COLD with non-uniform AGP coefficients and the magnitude objective returns a usable distribution.

    Same proxy caveat as test_cold_uniform_magnitude: this asserts the run is well formed, not
    that it is good.
    """
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])

    problem_args = {"method": "COLD", "uniform": False}
    run_args = {"N_steps": 50, "T": 10, "N_opt": 1, "objective": "agp_coeff_magnitude", "CRAB": False}

    res = solve_QUBO(Q, problem_args=problem_args, run_args=run_args)

    _assert_is_a_usable_distribution(res, Q)


def test_cold_uniform_cost():
    """COLD with uniform AGP coefficients, expectation-value objective, finds the known solution."""
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])

    solution = "1011"

    problem_args = {"method": "COLD", "uniform": True}
    run_args = {"N_steps": 50, "T": 10, "N_opt": 1, "objective": "exp_value", "CRAB": False}

    res = solve_QUBO(Q, problem_args=problem_args, run_args=run_args)

    assert solution in list(res.keys())[0:5]


def test_cold_nonuniform_cost():
    """COLD with non-uniform AGP coefficients, expectation-value objective, finds the known solution."""
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])

    solution = "1011"

    problem_args = {"method": "COLD", "uniform": False}
    run_args = {"N_steps": 50, "T": 10, "N_opt": 1, "objective": "exp_value", "CRAB": False}

    res = solve_QUBO(Q, problem_args=problem_args, run_args=run_args)

    assert solution in list(res.keys())[0:5]


def test_coldcrab_uniform_cost():
    """COLD with CRAB-randomized pulses, uniform AGP, expectation-value objective, finds the known solution."""
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])

    np.random.seed(42)  # Deterministic for reproducible test results
    solution = "1011"

    problem_args = {"method": "COLD", "uniform": True}
    run_args = {"N_steps": 50, "T": 10, "N_opt": 1, "objective": "exp_value", "CRAB": True}

    res = solve_QUBO(Q, problem_args=problem_args, run_args=run_args)

    assert solution in list(res.keys())[0:5]


def test_coldcrab_uniform_magnitude():
    """COLD with CRAB-randomized pulses, uniform AGP, magnitude objective, finds the known solution."""
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])

    solution = "1011"

    problem_args = {"method": "COLD", "uniform": True}
    run_args = {"N_steps": 50, "T": 10, "N_opt": 1, "objective": "agp_coeff_magnitude", "CRAB": True}

    res = solve_QUBO(Q, problem_args=problem_args, run_args=run_args)

    assert solution in list(res.keys())[0:5]


def test_cold_expvalue_method_backend():
    """COLD's expectation-value objective runs against an explicit measurement backend, not only the default path."""
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])
    problem_args = {"method": "COLD", "uniform": True}  # , "agp_type": "local"}
    backend = QiskitBackend()
    run_args = {
        "N_steps": 4,
        "T": 1.0,
        "objective": "exp_value",
        "N_opt": 1,
        "rtol": 0.1,
        "exp_value_backend": backend,
    }
    res = solve_QUBO(Q, problem_args=problem_args, run_args=run_args)
    assert isinstance(res, dict)
    assert len(res) > 0


def test_cold_precision_deprecated():
    """``precision`` still works as ``atol`` but warns, and cannot be combined with ``atol`` or ``rtol``."""
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])
    problem_args = {"method": "COLD", "uniform": True}
    run_args = {"N_steps": 4, "T": 1.0, "objective": "exp_value", "N_opt": 1, "exp_value_backend": QiskitBackend()}

    with pytest.warns(QrispDeprecationWarning, match="precision is deprecated"):
        res = solve_QUBO(Q, problem_args=problem_args, run_args={**run_args, "precision": 0.1})
    assert isinstance(res, dict)
    assert len(res) > 0

    with pytest.raises(ValueError, match="Specify only one"):
        solve_QUBO(Q, problem_args=problem_args, run_args={**run_args, "precision": 0.1, "rtol": 0.1})
    with pytest.raises(ValueError, match="Specify only one"):
        solve_QUBO(Q, problem_args=problem_args, run_args={**run_args, "atol": 0.1, "rtol": 0.1})


def test_cold_full_example():
    """End-to-end COLD run built directly via DCQOProblem (not solve_QUBO's factory helpers)."""
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array(
        [
            [-1.1, 0.6, 0.4, 0.0, 0.0, 0.0],
            [0.6, -0.9, 0.5, 0.0, 0.0, 0.0],
            [0.4, 0.5, -1.0, -0.6, 0.0, 0.0],
            [0.0, 0.0, -0.6, -0.5, 0.6, 0.0],
            [0.0, 0.0, 0.0, 0.6, -0.3, 0.5],
            [0.0, 0.0, 0.0, 0.0, 0.5, -0.4],
        ]
    )

    N = Q.shape[0]
    h = -0.5 * np.sum(Q, axis=1)
    J = 0.5 * Q

    H_init = 1 * sum([X(i) for i in range(N)])

    H_prob = sum([sum([J[i][j] * Z(i) * Z(j) for j in range(i)]) for i in range(N)]) + sum(
        [h[i] * Z(i) for i in range(N)]
    )

    H_control = sum([Z(i) for i in range(N)])

    A_lam = [Y(i) for i in range(N)]  # non-uniform

    def alpha(lam, f, f_deriv):
        """AGP coefficient(s) at scheduling value ``lam``."""
        nom = [h[i] + f + (1 - lam) * f_deriv for i in range(N)]

        denom = [
            2 * ((lam * h[i] + f) ** 2 + (1 - lam) ** 2 + lam**2 * sum([J[i][j] for j in range(N) if j != i]))
            for i in range(N)
        ]

        alph = [nom[i] / denom[i] for i in range(N)]

        return alph

    def lam():
        """Symbolic scheduling function lambda(t)."""
        t, T = sp.symbols("t T", real=True)
        lam_expr = t / T
        return lam_expr

    cold_problem = DCQOProblem(Q, H_init, H_prob, A_lam, alpha, lam, H_control)

    qarg = QuantumVariable(N)
    result = cold_problem.run(qarg, N_steps=4, T=8, method="COLD", N_opt=1, bounds=(-3, 3))

    assert isinstance(result, dict)
    assert len(result) > 0


def test_cold_expvalue_fast_path_matches_hprob():
    """The exp_value fast path derives its cost table from H_prob's diagonal terms."""
    np.random.seed(42)  # Deterministic for reproducible test results
    # The exp_value fast path's cost table must be derived from H_prob's own diagonal
    # terms, not hand-rolled from Q (a past regression did, computing a different
    # function). N_steps/maxiter stay minimal: only the objective's correctness matters.
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])
    N = Q.shape[0]
    h = -0.5 * np.sum(Q, axis=1)
    J = 0.5 * Q

    H_init = 1 * sum([X(i) for i in range(N)])
    H_prob = sum([sum([J[i][j] * Z(i) * Z(j) for j in range(i)]) for i in range(N)]) + sum(
        [h[i] * Z(i) for i in range(N)]
    )
    H_control = sum([Z(i) for i in range(N)])
    A_lam = sum([Y(i) for i in range(N)])

    def alpha(lam, f, f_deriv):
        """AGP coefficient(s) at scheduling value ``lam``."""
        A = lam * h + f
        B = 1 - lam
        C = h + f_deriv
        nom = np.sum(A + 4 * B * C)
        denom = 2 * (np.sum(A**2) + N * (B**2)) + 4 * (lam**2) * np.sum(np.tril(J, -1).sum(axis=1))
        return [nom / denom] * N

    def lam():
        """Symbolic scheduling function lambda(t)."""
        t, T = sp.symbols("t T", real=True)
        return t / T

    def qarg_prep(q):
        """Prepare the default uniform superposition state on ``q``."""
        had_gate(q)
        z_gate(q)
        return q

    problem = DCQOProblem(Q, H_init, H_prob, A_lam, alpha, lam, H_control=H_control, qarg_prep=qarg_prep)

    qarg1 = QuantumVariable(N)
    qc = problem.compile_U_cold(qarg1, N_opt=1, N_steps=2, T=4, CRAB=False)

    qarg2 = QuantumVariable(N)
    opt_params, cost = problem.optimization_routine(
        qarg2,
        N_opt=1,
        N_steps=2,
        T=4,
        qc=qc,
        CRAB=False,
        optimizer="Nelder-Mead",
        options={"maxiter": 1, "maxfev": 1},
        objective="exp_value",
        bounds=(-2, 2),
    )

    subs_dic = {sp.Symbol("par_0"): float(opt_params[0])}
    qarg3 = QuantumVariable(N)
    ground_truth = H_prob.expectation_value(qarg3, compile=False, precompiled_qc=qc, atol=0.01)(subs_dic=subs_dic)

    assert abs(cost - ground_truth) < _COST_TOL


def test_cold_expvalue_fast_path_handles_projectors():
    """The fast path accounts for Z, P0 and P1 factors individually."""
    np.random.seed(42)  # Deterministic for reproducible test results
    # The fast path's per-term eigenvalue must account for each factor's actual type
    # (Z, P0, P1), not treat every factor as Z -- a P0/P1 term evaluated as Z gives a
    # different (wrong) value at every basis state.
    N = 3
    H_prob = 2.0 * Z(0) * Z(1) + 3.0 * QubitOperator({QubitTerm({1: "P0"}): 1.0})
    H_prob += 1.5 * QubitOperator({QubitTerm({2: "P1"}): 1.0})
    H_init = sum([X(i) for i in range(N)])
    A_lam = sum([Y(i) for i in range(N)])
    H_control = sum([Z(i) for i in range(N)])

    def alpha(lam, f, f_deriv):
        """AGP coefficient(s) at scheduling value ``lam``."""
        return [0.0] * N

    def lam():
        """Symbolic scheduling function lambda(t)."""
        t, T = sp.symbols("t T", real=True)
        return t / T

    def qarg_prep(q):
        """Prepare the default uniform superposition state on ``q``."""
        had_gate(q)
        z_gate(q)
        return q

    problem = DCQOProblem(np.eye(N), H_init, H_prob, A_lam, alpha, lam, H_control=H_control, qarg_prep=qarg_prep)

    qarg1 = QuantumVariable(N)
    qc = problem.compile_U_cold(qarg1, N_opt=1, N_steps=2, T=4, CRAB=False)

    qarg2 = QuantumVariable(N)
    opt_params, cost = problem.optimization_routine(
        qarg2,
        N_opt=1,
        N_steps=2,
        T=4,
        qc=qc,
        CRAB=False,
        optimizer="Nelder-Mead",
        options={"maxiter": 1, "maxfev": 1},
        objective="exp_value",
        bounds=(-2, 2),
    )

    subs_dic = {sp.Symbol("par_0"): float(opt_params[0])}
    qarg3 = QuantumVariable(N)
    ground_truth = H_prob.expectation_value(qarg3, compile=False, precompiled_qc=qc, atol=0.01)(subs_dic=subs_dic)

    assert abs(cost - ground_truth) < _COST_TOL


def test_cold_expvalue_falls_back_for_nondiagonal_hprob():
    """A non-diagonal H_prob disables the fast path and uses the measurement fallback."""
    np.random.seed(42)  # Deterministic for reproducible test results
    # H_prob with a non-diagonal factor (X here) has no well-defined per-basis-state
    # eigenvalue, so the fast path must disable itself and fall back to
    # expectation_value() instead of silently treating X as Z.
    N = 3
    H_prob = 2.0 * Z(0) * Z(1) + 1.5 * X(1)
    H_init = sum([X(i) for i in range(N)])
    A_lam = sum([Y(i) for i in range(N)])
    H_control = sum([Z(i) for i in range(N)])

    def alpha(lam, f, f_deriv):
        """AGP coefficient(s) at scheduling value ``lam``."""
        return [0.0] * N

    def lam():
        """Symbolic scheduling function lambda(t)."""
        t, T = sp.symbols("t T", real=True)
        return t / T

    def qarg_prep(q):
        """Prepare the default uniform superposition state on ``q``."""
        had_gate(q)
        z_gate(q)
        return q

    problem = DCQOProblem(np.eye(N), H_init, H_prob, A_lam, alpha, lam, H_control=H_control, qarg_prep=qarg_prep)

    qarg1 = QuantumVariable(N)
    qc = problem.compile_U_cold(qarg1, N_opt=1, N_steps=2, T=4, CRAB=False)

    qarg2 = QuantumVariable(N)
    opt_params, cost = problem.optimization_routine(
        qarg2,
        N_opt=1,
        N_steps=2,
        T=4,
        qc=qc,
        CRAB=False,
        optimizer="Nelder-Mead",
        options={"maxiter": 1, "maxfev": 1},
        objective="exp_value",
        bounds=(-2, 2),
    )

    subs_dic = {sp.Symbol("par_0"): float(opt_params[0])}
    qarg3 = QuantumVariable(N)
    ground_truth = H_prob.expectation_value(qarg3, compile=False, precompiled_qc=qc, atol=0.01)(subs_dic=subs_dic)

    assert abs(cost - ground_truth) < _COST_TOL


def test_cold_no_exponential_precompute_for_non_expvalue_objective():
    """Non-exp_value objectives must not build the 2**n_qubits cost table."""
    np.random.seed(42)  # Deterministic for reproducible test results
    # A past regression built the exp_value fast path's 2**n_qubits cost table
    # unconditionally. A wall-clock ceiling at n_qubits=24 catches that regression
    # without ever materializing such a table itself.
    N = 24
    Q = np.eye(N)
    h = -0.5 * np.sum(Q, axis=1)

    H_init = 1 * sum([X(i) for i in range(N)])
    H_prob = sum([h[i] * Z(i) for i in range(N)])
    H_control = sum([Z(i) for i in range(N)])
    A_lam = sum([Y(i) for i in range(N)])

    def alpha(lam, f, f_deriv):
        """AGP coefficient(s) at scheduling value ``lam``."""
        return [0.0] * N

    def lam():
        """Symbolic scheduling function lambda(t)."""
        t, T = sp.symbols("t T", real=True)
        return t / T

    problem = DCQOProblem(Q, H_init, H_prob, A_lam, alpha, lam, H_control=H_control)
    problem._precompute_timegrid(N_steps=5, T=8, method="COLD")

    qarg = QuantumVariable(N)

    t0 = time.perf_counter()
    problem.optimization_routine(
        qarg,
        N_opt=1,
        N_steps=5,
        T=8,
        qc=None,
        CRAB=False,
        optimizer="Nelder-Mead",
        options={"maxiter": 3},
        objective="agp_coeff_magnitude",
        bounds=(-2, 2),
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < _MAX_SECONDS


def test_cold_g_deriv_stays_finite_for_smooth_schedule():
    """g_deriv stays finite where the schedule derivative vanishes."""

    # This schedule's derivative vanishes at the domain endpoints; a past regression's
    # time grid sampled g_deriv = 1/lamdot exactly there, blowing up to ~1e32. 1e10
    # separates that signature from g_deriv's expected, benign N_steps**3 growth.
    def lam():
        """Symbolic scheduling function lambda(t)."""
        t, T = sp.symbols("t T", real=True)
        return sp.sin(sp.pi / 2 * sp.sin(sp.pi * t / (2 * T)) ** 2) ** 2

    N = 2
    Q = np.eye(N)
    h = -0.5 * np.sum(Q, axis=1)
    H_init = sum([X(i) for i in range(N)])
    H_prob = sum([h[i] * Z(i) for i in range(N)])
    A_lam = sum([Y(i) for i in range(N)])
    H_control = sum([Z(i) for i in range(N)])

    def alpha(lam, f, f_deriv):
        """AGP coefficient(s) at scheduling value ``lam``."""
        return [0.0] * N

    problem = DCQOProblem(Q, H_init, H_prob, A_lam, alpha, lam, H_control=H_control)
    problem._precompute_timegrid(N_steps=50, T=10, method="COLD")

    assert np.all(np.isfinite(problem.g_deriv))
    assert np.max(np.abs(problem.g_deriv)) < _MAX_G_DERIV


@pytest.mark.parametrize("n_opt", [None, 0, -1, 1.5, True, "1"])
def test_cold_rejects_invalid_n_opt(n_opt):
    """COLD rejects invalid N_opt values with a clear error."""
    # method="COLD" needs N_opt >= 1; invalid values used to fail deep in range()/scipy
    # with confusing errors instead of explaining the constraint (issue #877).
    # Non-integer numerics and bools must be rejected too, not silently misused.
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])
    problem_args = {"method": "COLD", "uniform": True}
    run_args = {"N_steps": 10, "T": 5, "CRAB": False, "objective": "exp_value", "bounds": (-2, 2), "N_opt": n_opt}

    with pytest.raises(ValueError, match="N_opt must be a positive integer"):
        solve_QUBO(Q, problem_args, run_args)


def _small_crab_problem(N=3):
    """Smallest COLD instance that still runs the full ``run`` pipeline (AGP coefficients are irrelevant here)."""
    Q = np.eye(N)
    h = -0.5 * np.sum(Q, axis=1)
    H_init = sum([X(i) for i in range(N)])
    H_prob = sum([h[i] * Z(i) for i in range(N)])
    A_lam = sum([Y(i) for i in range(N)])
    H_control = sum([Z(i) for i in range(N)])

    def alpha(lam, f, f_deriv):
        """AGP coefficient(s) at scheduling value ``lam``."""
        return [0.0] * N

    def lam():
        """Symbolic scheduling function lambda(t)."""
        t, T = sp.symbols("t T", real=True)
        return t / T

    return N, DCQOProblem(Q, H_init, H_prob, A_lam, alpha, lam, H_control=H_control)


def _record_opt_pulses(monkeypatch):
    """Wrap ``_precompute_opt_pulses`` so a test can see every pulse basis the COLD pipeline actually used."""
    calls = []
    original = DCQOProblem._precompute_opt_pulses

    def recording(self, N_steps, T, t_list, N_opt, CRAB=False):  # noqa: PLR0913, PLR0917 -- mirrors the wrapped signature
        """Wrap ``_precompute_opt_pulses`` and record each call's CRAB flag and pulse matrices."""
        sin_matrix, cos_matrix = original(self, N_steps, T, t_list, N_opt, CRAB=CRAB)
        calls.append((CRAB, sin_matrix.copy(), cos_matrix.copy()))
        return sin_matrix, cos_matrix

    monkeypatch.setattr(DCQOProblem, "_precompute_opt_pulses", recording)
    return calls


@pytest.mark.parametrize("objective", ["exp_value", "agp_coeff_magnitude"])
def test_cold_crab_final_circuit_uses_the_optimized_basis(monkeypatch, objective):
    """The parameters are optimized for one random CRAB basis, so the final circuit must apply that same basis.

    A past regression redrew the random frequencies on every call and built the final circuit without
    them (CRAB=False), so the optimized parameters were applied to a different pulse than the one
    they were optimized for.
    """
    calls = _record_opt_pulses(monkeypatch)
    np.random.seed(42)  # Deterministic for reproducible test results
    N, problem = _small_crab_problem()

    problem.run(
        QuantumVariable(N),
        N_steps=4,
        T=2,
        method="COLD",
        N_opt=2,
        CRAB=True,
        objective=objective,
        bounds=(-2, 2),
        options={"maxiter": 2},
        mes_kwargs={"shots": 100},
    )

    assert len(calls) >= _MIN_PULSE_BUILDS, "expected the optimization and the final circuit to both build pulses"
    assert all(crab for crab, _, _ in calls), "every pulse build in a CRAB run must use the CRAB basis"
    _, sin_ref, cos_ref = calls[0]
    for _, sin_matrix, cos_matrix in calls[1:]:
        np.testing.assert_allclose(sin_matrix, sin_ref)
        np.testing.assert_allclose(cos_matrix, cos_ref)


def test_cold_crab_draws_a_new_basis_for_each_run(monkeypatch):
    """Reusing one instance for two CRAB runs must explore two different random bases, not repeat the first."""
    calls = _record_opt_pulses(monkeypatch)
    N, problem = _small_crab_problem()

    first_pulse_of_run = []
    for seed in (1, 2):
        calls.clear()
        np.random.seed(seed)  # Deterministic for reproducible test results
        problem.run(
            QuantumVariable(N),
            N_steps=4,
            T=2,
            method="COLD",
            N_opt=2,
            CRAB=True,
            objective="agp_coeff_magnitude",
            bounds=(-2, 2),
            options={"maxiter": 2},
            mes_kwargs={"shots": 100},
        )
        first_pulse_of_run.append(calls[0][1])

    assert not np.allclose(first_pulse_of_run[0], first_pulse_of_run[1])


def test_cold_without_crab_is_deterministic_basis():
    """Without CRAB the basis is the plain 2*pi*k sine basis and never touches the random number generator."""
    N, problem = _small_crab_problem()
    N_steps, T = 8, 2.0
    problem._precompute_timegrid(N_steps, T, "COLD")
    t_list = (np.arange(N_steps) + 0.5) * (T / N_steps)

    sin_matrix, cos_matrix = problem._precompute_opt_pulses(N_steps, T, t_list, 2, CRAB=False)

    for k in (1, 2):
        np.testing.assert_allclose(sin_matrix[:, k - 1], np.sin(2 * np.pi * k * t_list / T))
        # d/dlam sin(2*pi*k*g(lam)) = 2*pi*k*cos(2*pi*k*g(lam)) * g'(lam), with g = t/T
        np.testing.assert_allclose(
            cos_matrix[:, k - 1], 2 * np.pi * k * np.cos(2 * np.pi * k * t_list / T) * problem.g_deriv
        )


@pytest.mark.filterwarnings("ignore:Initial guess is not within the specified bounds")
@pytest.mark.parametrize("uniform", [True, False])
def test_cold_magnitude_objective_is_minimized(uniform):
    """The optimizer reaches the minimum of the ``agp_coeff_magnitude`` objective it is given.

    The objective is only a proxy for solution quality (see test_cold_uniform_magnitude), so what
    can be asserted is that the optimization routine does its own job: the value it returns is the
    objective at the returned parameters, and no point on a dense scan of the bounds beats it.
    """
    np.random.seed(42)  # Deterministic for reproducible test results
    Q = np.array([[-1.2, 0.40, 0.0, 0.0], [0.40, 0.30, 0.20, 0.0], [0.0, 0.20, -1.1, 0.30], [0.0, 0.0, 0.30, -0.80]])
    N_steps, T, bounds = 20, 10, (-2, 2)

    problem = DCQOProblem(*create_COLD_instance(Q, uniform))
    problem._crab_r = None
    problem._precompute_timegrid(N_steps, T, "COLD")

    def optimize(bounds):
        """Run the optimization routine for the magnitude objective within ``bounds``."""
        return problem.optimization_routine(
            QuantumVariable(Q.shape[0]),
            1,
            N_steps,
            T,
            None,
            False,
            "Powell",
            {},
            objective="agp_coeff_magnitude",
            bounds=bounds,
        )

    params, cost = optimize(bounds)
    # Pinning the bounds to a single point evaluates the objective there
    scan = [optimize((p, p))[1] for p in np.linspace(*bounds, 41)]

    assert np.isclose(cost, optimize((params[0], params[0]))[1])
    assert cost <= min(scan) * (1 + 1e-3)

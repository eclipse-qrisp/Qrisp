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

"""Implements Quantum Conjugate Gradient Descent (QCGD) via the group commutator formula."""

from collections.abc import Callable, Sequence
from math import prod

import numpy as np
import sympy as sp

from qrisp import QuantumArray, QuantumVariable, conjugate, gphase
from qrisp.alg_primitives.reflection import reflection
from qrisp.algorithms.qite import QITE
from qrisp.jasp import check_for_tracing_mode


def _check_qcgd_inputs(mu, gamma, k):
    """Raise ValueError if k, mu or gamma are inconsistent."""
    if k < 0:
        raise ValueError(f"k must be nonnegative, got {k}.")
    if len(mu) < k:
        raise ValueError(f"QCGD with k={k} requires at least {k} entries in mu, got {len(mu)}.")
    required_gamma = max(0, k - 1)
    if len(gamma) < required_gamma:
        raise ValueError(f"QCGD with k={k} requires at least {required_gamma} entries in gamma, got {len(gamma)}.")


def QCGD(  # noqa: PLR0913, PLR0917
    qarg: QuantumVariable | QuantumArray,
    U_0: Callable,
    exp_H: Callable,
    mu: Sequence[float | sp.Symbol],
    gamma: Sequence[float | sp.Symbol],
    k: int,
) -> None:
    r"""Perform `quantum conjugate gradient descent`_ (QCGD) for ground-state preparation.

    .. _quantum conjugate gradient descent: https://arxiv.org/abs/2610.21782

    Given a Hamiltonian :ref:`Operator <Operators>` $H$ and an initial
    state-preparation unitary $U_0$, this function applies $U_k$ to the quantum
    argument. On a register initialized to $\ket{0}$, it prepares
    $\ket{\psi_k} = U_k\ket{0}$.

    Define the rotation about the state after $j$ updates by

    .. math::

        R_j(t) = e^{it\ket{\psi_j}\bra{\psi_j}} = U_j\, e^{it\ket{0}\bra{0}}\, U_j^\dagger .

    The first update is the double-bracket quantum imaginary-time evolution
    (DB-QITE) step

    .. math::

        U_1 = e^{i\mu_0 H}\, R_0(\mu_0)\, e^{-i\mu_0 H}\, U_0 .

    For $k \geq 1$, the group commutator update is

    .. math::

        U_{k+1} = e^{i\mu_k H}\, R_k(\mu_k)\, R_{k-1}(\theta^{(k)}_{k-1}) \cdots R_0(\theta^{(k)}_0)\,
                  e^{-i\mu_k H}\, R_0(-\theta^{(k)}_0) \cdots R_{k-1}(-\theta^{(k)}_{k-1})\, U_k ,

    with memory weights

    .. math::

        \theta^{(k)}_j = \prod_{i=j+1}^{k} \gamma_i , \quad 0 \leq j \leq k-1 .

    For example, the second update is

    .. math::

        U_2 = e^{i\mu_1 H}\, R_1(\mu_1)\, R_0(\gamma_1)\, e^{-i\mu_1 H}\, R_0(-\gamma_1)\, U_1 .

    Setting all $\gamma_k = 0$ removes every memory rotation and recovers DB-QITE.
    At $\mu_k = 0$ the update is the identity for any $\gamma_k$.

    **Conventions**

    * ``exp_H(qarg, t)`` implements $e^{-itH}$, so $e^{-i\mu_k H}$ is
      ``exp_H(qarg, mu[k])``.
    * ``mu[k]`` is $\mu_k$ and ``gamma[k-1]`` is $\gamma_k$. The weight
      $\theta^{(k)}_j$ is therefore ``prod(gamma[j:k])``.
    * $\mu_k$ is the rotation angle exactly as it appears in the formulas above;
      no square root is taken. In terms of the evolution times $s_k$ of
      :func:`~qrisp.qite.QITE`, which applies $\sqrt{s_k}$ internally,
      $\mu_k = \sqrt{s_k}$. In particular, ``QCGD(qarg, U_0, exp_H, [m], [], 1)``
      prepares the same state as ``QITE(qarg, U_0, exp_H, [m**2], 1)``.

    Parameters
    ----------
    qarg : :ref:`QuantumVariable` or :ref:`QuantumArray`
        The quantum argument on which QCGD is performed.
    U_0 : function
        A Python function that takes a QuantumVariable or QuantumArray ``qarg``
        as input, and prepares the initial state.
    exp_H : function
        A Python function that takes a QuantumVariable or QuantumArray ``qarg``
        and time ``t`` as input, and performs forward evolution $e^{-itH}$.
    mu : list[float] or list[sympy.Symbol]
        The circuit angles $\mu_0, \mu_1, \dots$. ``mu[k]`` is used in the
        update that produces $U_{k+1}$. Supply at least ``k`` entries. ``mu[0]``
        must be nonnegative, since the first update is the QITE step with
        evolution time ``mu[0]**2``.
    gamma : list[float] or list[sympy.Symbol]
        The memory angles $\gamma_1, \gamma_2, \dots$. ``gamma[k-1]`` is
        $\gamma_k$, first used in the second update. Supply at least ``k - 1``
        entries. For ``k = 1``, an empty list is sufficient.
    k : int
        Number of QCGD updates to apply.

    Examples
    --------
    We use QCGD to approximate the ground state energy of a Heisenberg chain.
    We start by defining the lattice graph $G$:

    ::

        import networkx as nx

        N = 4
        G = nx.path_graph(N)

    Next, we set up the Heisenberg Hamiltonian and calculate the ground state energy classically:

    ::

        from qrisp.operators import X, Y, Z

        H = sum(
            X(i) * X(j) + Y(i) * Y(j) + Z(i) * Z(j)
            for i, j in G.edges()
        )

        E_exact = H.ground_state_energy()
        print(f"Exact ground-state energy: {E_exact:.6f}")

    For this open chain, the exact energy is $-3-2\sqrt{3}$, approximately
    $-6.464102$. We initialize the register with singlets on bonds $(0,1)$
    and $(2,3)$, as in the :ref:`Heisenberg VQE example <VQEHeisenberg>`.
    This state has energy $-6$, giving us a second reference point.

    ::

        from qrisp import QuantumVariable
        from qrisp.vqe.problems.heisenberg import create_heisenberg_init_function

        matching = nx.maximal_matching(G)
        U_0 = create_heisenberg_init_function(matching)

        def state_prep():
            qv = QuantumVariable(N)
            U_0(qv)
            return qv

        E_0 = H.expectation_value(state_prep)()
        print(f"Initial energy estimate: {E_0:.6f}")

    For the function ``exp_H`` that performs forward evolution $e^{-itH}$, we use five Trotter steps.

    ::

        def exp_H(qv, t):
            H.trotterization(method='commuting')(qv, t, 5)

    Now perform three QCGD updates. At each update, keep the parameters
    selected in previous iterations fixed. For the first update, search
    over the rotation angle $\mu$ alone. From the second update onward,
    search over both $\mu$ and the memory angle $\gamma$.
    Compile the circuit once per update and bind the trial parameters
    when evaluating the energy.

    ::

        import numpy as np
        import sympy as sp
        from qrisp.qcgd import QCGD

        steps = 3
        mu_values = np.linspace(0.0, 0.5, 6)
        gamma_values = np.linspace(0.0, 0.5, 6)

        mu = sp.Symbol("mu", nonnegative=True)
        gamma = sp.Symbol("gamma", real=True)

        optimal_mu = [mu]
        optimal_gamma = [gamma]
        energies = [E_0]

        for k in range(1,steps+1):

            def state_prep():
                qv = QuantumVariable(N)
                QCGD(qv, U_0, exp_H, optimal_mu, optimal_gamma, k)
                return qv

            qv = state_prep()
            qc = qv.qs.compile()

            # The first update has no memory angle.
            candidates = [{mu: m} for m in mu_values]
            if k > 1:
                candidates = [
                    {mu: m, gamma: g}
                    for m in mu_values
                    for g in gamma_values
                ]

            trial_energies = [
                H.expectation_value(
                    state_prep,
                    precision=0.01,
                    diagonalization_method="commuting",
                    precompiled_qc=qc,
                )(subs_dic=params)
                for params in candidates
            ]

            best = int(np.argmin(trial_energies))
            optimal_mu.insert(-1, candidates[best][mu])
            if k > 1:
                optimal_gamma.insert(-1, candidates[best][gamma])
            energies.append(trial_energies[best])
        print(energies)

    Compare the final energy estimate with the exact ground-state energy
    and report the absolute error.

    ::

        print(f"Final QCGD energy estimate: {energies[-1]:.6f}")
        print(f"Exact ground-state energy:  {E_exact:.6f}")
        print(f"Absolute energy error:      {abs(energies[-1] - E_exact):.6f}")

    Finally, plot the energy after each update. Iteration zero corresponds
    to the initial product of singlets.

    ::

        import matplotlib.pyplot as plt

        plt.plot(range(steps + 1), energies, marker="o", label="QCGD")
        plt.axhline(E_exact, linestyle="--", color="black",
                    label="Exact ground-state energy")
        plt.xlabel("QCGD iteration")
        plt.ylabel("Energy")
        plt.xticks(range(steps + 1))
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

    """
    if check_for_tracing_mode():
        raise NotImplementedError("QCGD does not support Jasp tracing mode yet.")

    _check_qcgd_inputs(mu, gamma, k)

    if k == 0:
        U_0(qarg)
        return

    elif k == 1:
        # QITE takes the square root of its step size internally.
        QITE(qarg, U_0, exp_H, [mu[0] ** 2], 1)

    else:
        mu_ = mu[k - 1]

        # State-preparation unitaries U_i with U_i|0> = |psi_i>, for i = 0, ..., k-1.
        # qrisp.reflection conjugates by the inverse of state_function itself.
        state_functions = [U_0] + [(lambda q, i=i: QCGD(q, U_0, exp_H, mu, gamma, i)) for i in range(1, k)]

        if isinstance(qarg, QuantumArray):
            first_qubit = qarg.flatten()[0][0]
        else:
            first_qubit = qarg[0]

        def rotation(i, t):
            """Apply R_i(t) = exp(i t |psi_i><psi_i|)."""
            reflection(qarg, state_function=state_functions[i], phase=t, method="khattar")
            # qrisp.reflection implements -R_i(t); cancel the -1 so the operator
            # is exact when QCGD is controlled.
            gphase(np.pi, first_qubit)

        QCGD(qarg, U_0, exp_H, mu, gamma, k - 1)

        # Only gamma values up to the current recursion level belong to
        # this update. Recursive calls receive the full parameter lists,
        # so using gamma[i:] would incorrectly include future gammas.
        coefficients = [prod(gamma[i : k - 1]) for i in range(k - 1)]

        # When mu=0, the negative and positive memory rotations are exact
        # inverses and the current-state rotation has angle zero, so the
        # update is the identity for every value of the current gamma.
        if mu_ == 0:
            return

        for i in range(k - 2, -1, -1):
            c = coefficients[i]
            if c != 0:
                rotation(i, -c)

        with conjugate(exp_H)(qarg, mu_):
            for i in range(k - 1):
                c = coefficients[i]
                if c != 0:
                    rotation(i, c)

            rotation(k - 1, mu_)

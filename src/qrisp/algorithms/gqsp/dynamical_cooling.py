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

"""Iteratively applies a perturbation to the Hamiltonian to cool the system down to its ground state."""

from collections.abc import Callable
from functools import partial
import jax
from jax.core import Tracer
import jax.numpy as jnp
import numpy as np

from qrisp import measure, reset, QuantumVariable
from qrisp.block_encodings import BlockEncoding
from qrisp.jasp import q_while_loop, RUS


def dynamical_cooling(
    H: BlockEncoding,
    A: BlockEncoding,
    operand_prep: Callable,
    cycles: int,
    delta: float,
    t: float | Tracer,
    tolerance: float = 0.05,
    degree: int = 10,
    sharpness: float = 30.0,
) -> tuple[jnp.ndarray, QuantumVariable]:
    r"""
    Performs the dynamical cooling algorithm by `Motlagh et al. <https://arxiv.org/abs/2404.05810>`_ on a given Hamiltonian.

    This method combines block encodings, iterative quantum phase estimation, and hybrid jasp compilation.

    The steps of the algorithm are as follows:

    1. Perform **QPE** to estimate the energy of the current state.
    2. **Calculate the coefficients** for a step function that will separate the Hamiltonian's spectrum into low and high energy subspaces based on the estimated energy.
    3. **Apply the step function** to the Hamiltonian to project the state into the low energy subspace.
    4. **Time evolve** the transformed system under the perturbation operator which allows only transitions within the low energy subspace.
    5. Measure the time evolved state and the new energy estimate via **QPE**.
    6. **Repeat** from step 2 until number of cycles is reached.

    For a more detailed discussion of the algorithm please refer to the :doc:`tutorial page </general/tutorial/dynamical_cooling>`.

    Parameters
    ----------
    H : BlockEncoding
        Block encoding of the Hamiltonian to be cooled.
    A : BlockEncoding
        Block encoding of the perturbation operator.
    operand_prep : callable
        Function to prepare the initial quantum state.
    cycles : int
        Number of cooling cycles to perform.
    delta : float
        Scaling factor for the perturbation operator. Between 0 and 1.
    t : float | Tracer
        Time parameter for the evolution operator.
    tolerance : float, optional
        Tolerance for the step function approximation. Default is 0.05.
    degree : int, optional
        Degree of the Chebyshev polynomial approximation. Default is 10.
    sharpness : float, optional
        Sharpness of the step function approximation. Default is 30.0.

    Returns
    -------
    tuple[jnp.ndarray, QuantumVariable]
        A tuple containing the array of energy steps and the final quantum variable after cooling.

    Examples
    --------
    Here we demonstrate how to use the ``dynamical_cooling`` function to cool a 3-qubit XY Hamiltonian.
    These are not the optimal parameters for the algorithm, but they are sufficient to demonstrate the functionality.
    For an in-depth discussion of the algorithm and a more detailed example, check out the :doc:`tutorial page </general/tutorial/dynamical_cooling>`.

    ::

        # Create 3 Qubit XY Hamiltonian
        N = 3
        Jx = [1.0, 1.3]
        Jy = [1.0, 1.3]
        h_i = [0.4, 0.7, 1.1]
        H_op = (
            sum(Jx[i]*X(i)*X(i+1) for i in range(N-1)) +
            sum(Jy[i]*Y(i)*Y(i+1) for i in range(N-1)) +
            sum(h_i[i]*X(i) for i in range(N))
            )
        # We need to normalize H such that ||H|| <= 1
        norm_factor = sum(abs(j) for j in Jx) + sum(abs(j) for j in Jy) + sum(abs(hi) for hi in h_i)
        H_op = 1/norm_factor * H_op
        H = BlockEncoding.from_operator(H_op)

        # Create perturbation operator A
        A_op = sum(X(i) for i in range(N))
        A = BlockEncoding.from_operator(A_op)

        # Prepare QuantumVariable in state `|000>`
        def operand_prep():
            return QuantumVariable(3)

        # Algorithm parameters
        t = 1.0
        delta = 0.5
        cycles = 1

        # Create a jaspified main function to run the dynamical cooling algorithm
        @jaspify(terminal_sampling=True)
        def main():
            energies, qv = dynamical_cooling(H, A, operand_prep, cycles, delta, t)
            return energies

        # Run the algorithm
        energies = main()
        print(energies)
        # [-0.08579731 -0.40524131]
    """

    A = np.sqrt(delta) / 2 * A

    energy_steps, qv = _perform_multistep_cooling(H, A, operand_prep, t, tolerance, degree, sharpness, cycles)

    return energy_steps, qv


@RUS(static_argnames=["degree", "tolerance", "sharpness", "cycles"])
def _perform_multistep_cooling(
    H: BlockEncoding,
    A: BlockEncoding,
    operand_prep: Callable,
    t: float | Tracer,
    tolerance: float,
    degree: int,
    sharpness: float,
    cycles: int,
) -> tuple[bool, jnp.ndarray, QuantumVariable]:
    """
    Performs multiple cooling steps on the Hamiltonian using the provided perturbation operator.

    Parameters
    ----------
    H : BlockEncoding
        Block encoding of the Hamiltonian to be cooled.
    A : BlockEncoding
        Block encoding of the perturbation operator.
    operand_prep : callable
        Function to prepare the initial quantum state.
    t : float | Tracer
        Time parameter for the evolution operator.
    tolerance : float
        Tolerance for the step function approximation.
    degree : int
        Degree of the Chebyshev polynomial approximation.
    sharpness : float
        Sharpness of the step function approximation.
    cycles : int
        Number of cooling cycles to perform.

    Returns
    -------
    tuple[bool, jnp.ndarray, QuantumVariable]
        A tuple containing a boolean indicating success of the BlockEncoding application, an array of energy steps, and the final quantum variable after cooling.
    """

    def cond_fun(val):
        iteration, operand, success, energies, params = val
        return success & (iteration < cycles)

    def body_fun(val):
        iteration, operand, success, energies, params = val

        # Step 1: Perform QPE
        E = qpe_func(operand, precision=9)
        energies = energies.at[iteration].set(E)

        # Step 2: Calculate coefficients for step function
        sign_coeffs = _get_step_coeffs(threshold=E, degree=degree, sharpness=sharpness, tolerance=tolerance)

        # Step 3: Apply step function to the Hamiltonian
        step_BE = H.poly(sign_coeffs, kind="Chebyshev")

        # Step 4: Build time evolution BE
        simulation_BE = step_BE + A
        evol_BE = simulation_BE.sim(t, N=10)

        # Step 5: Apply evolution BE
        ancillas = evol_BE.apply(operand)
        bools = jnp.array([measure(anc) == 0 for anc in ancillas])
        success = jnp.all(bools)

        # Step 6: Reset and delete ancillas
        for anc in ancillas:
            reset(anc)
            anc.delete()

        return iteration + 1, operand, success, energies, params

    # Get QPE func from walk operator of blck encoding
    qpe_func = H.qpe()

    # Initial state prep
    operand = operand_prep()
    iteration = 0

    # Params for cooling iteration
    static_params = [H, A, qpe_func, t, tolerance, degree, sharpness]
    # Start while loop
    val = (iteration, operand, True, jnp.zeros(cycles + 1), static_params)
    iteration, operand, success, energies, _ = q_while_loop(cond_fun, body_fun, val)

    # Perform final QPE
    E = qpe_func(operand, precision=9)

    # Save energy in array
    energies = energies.at[iteration].set(E)

    return success, energies, operand


@partial(jax.jit, static_argnames=["degree", "sharpness", "tolerance"])
def _get_step_coeffs(
    threshold: float,
    degree: int,
    sharpness: float,
    tolerance: float,
) -> jnp.ndarray:
    """
    Gives Chebyshev coefficients for the error function
    using JAX-compatible operations.

    Parameters
    ----------
    threshold : float
        The threshold value for the step function.
    degree : int
        The degree of the Chebyshev polynomial approximation.
    sharpness : float
        The sharpness of the step function approximation.
    tolerance : float
        The tolerance for the step function approximation.

    Returns
    -------
    jnp.ndarray
        The Chebyshev coefficients for the step function approximation.
    """

    def sign_target(x):
        return jax.scipy.special.erf(sharpness * (x - (threshold + tolerance))) * 0.9

    n_nodes = 201
    x_nodes = jnp.cos(jnp.pi * np.arange(n_nodes) / (n_nodes - 1))
    y_nodes = sign_target(x_nodes)

    # Construct Chebyshev Vandermonde matrix using recurrence
    def body_fn(i, val):
        T_prev2 = val[:, i - 2]
        T_prev1 = val[:, i - 1]
        T_curr = 2.0 * x_nodes * T_prev1 - T_prev2
        return val.at[:, i].set(T_curr)

    V = jnp.zeros((n_nodes, degree + 1))
    V = V.at[:, 0].set(jnp.ones_like(x_nodes))
    V = V.at[:, 1].set(x_nodes)
    V = jax.lax.fori_loop(2, degree + 1, body_fn, V)

    coeffs, _, _, _ = jnp.linalg.lstsq(V, y_nodes, rcond=None)
    return coeffs

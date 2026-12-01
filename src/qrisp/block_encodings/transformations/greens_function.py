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

"""Implements the retarded Green's function of a block-encoded Hermitian operator."""

from typing import TYPE_CHECKING

from qrisp.block_encodings.block_encoding_base import BlockEncoding

if TYPE_CHECKING:
    from jax.typing import ArrayLike


def apply_greens_function(  # noqa: D417, PLR0913, PLR0917
    self,
    omega: "ArrayLike",
    Gamma: "ArrayLike",
    E0: "ArrayLike" = 0.0,
    eps: float = 1e-3,
    K: int | None = None,
) -> BlockEncoding:
    r"""Returns a BlockEncoding approximating the retarded Green's function of the operator.

    For a block-encoded **Hermitian** operator $H$, this method returns a BlockEncoding of an approximation of

    .. math ::

        G(\omega) = \left(\omega + E_0 + i\Gamma - H\right)^{-1},

    i.e., the :meth:`resolvent` at $z = \omega + E_0 + i\Gamma$.

    Parameters
    ----------
    omega : ArrayLike
        The frequency $\omega$. It may be a traced value (e.g., in a Jasp sweep) only if ``K`` is given.
    Gamma : ArrayLike
        The broadening $\Gamma \geq 0$. $\Gamma = 0$ is allowed if the pole lies outside the spectral interval,
        $|\omega + E_0| > \lambda$.
    E0 : ArrayLike
        The reference energy $E_0$, e.g., a ground-state energy. The default is 0.
    eps : float
        The target relative truncation error used when ``K`` is not given. The default is ``1e-3``.
    K : int, optional
        The truncation degree $K \geq 1$, which fixes the circuit length. The default is the smallest degree
        meeting ``eps``, see :func:`greens_function_degree <qrisp.gqsp.greens_function_degree>`.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding instance representing an approximation of $G(\omega)$ with normalization factor
        $\alpha \approx 1/\Gamma$ if $|\omega + E_0| \leq \lambda$.

    Notes
    -----
    - **Complexity**: For $|\omega + E_0| \leq \lambda$, the degree is $K \approx (\lambda/\Gamma)\ln(1/\epsilon)$,
      using $2K$ controlled calls of the qubitization walk operator ($4K$ controlled calls of a non-Hermitian
      block-encoding unitary such as one from :meth:`from_lcu`, see :meth:`resolvent`).
    - **Spectral function**: For a state $\ket{\psi}$,

      .. math ::

          A_{\psi}(\omega) = -\frac{1}{\pi}\mathrm{Im}\bra{\psi}G(\omega)\ket{\psi}
          = \frac{\Gamma}{\pi}\alpha^2 P_{\text{success}},

      where $P_{\text{success}}$ is the probability that all ancillas are measured in $\ket{0}$.
      The real part $\mathrm{Re}\bra{\psi}G(\omega)\ket{\psi}$ can be measured with :meth:`expectation_value`.
    - **Advanced Green's function**: Negative ``Gamma`` is rejected. Use :meth:`resolvent` with
      $z = \omega + E_0 - i\Gamma$ instead.

    Examples
    --------
    Compute the spectral function $A_{\psi}(\omega)$ of a Hamiltonian $H$ for the state $\ket{\psi}=\ket{0}$.

    ::

        # For higher precision, restart the kernel and adjust simulator precision
        # import os
        # os.environ["QRISP_SIMULATOR_FLOAT_THRESH"] = "1e-12"
        # os.environ["QRISP_SIMULATOR_CUTOFF_RATIO"] = "1e-10"

        import numpy as np
        from qrisp import QuantumFloat, terminal_sampling
        from qrisp.block_encodings import BlockEncoding
        from qrisp.operators import X, Z

        H = Z(0) * Z(1) + 0.5 * X(0) + 0.5 * X(1)
        BH = BlockEncoding.from_operator(H)
        Gamma = 0.2

        @terminal_sampling
        def ancillas(BG):
            operand = QuantumFloat(2)
            return BG.apply(operand)

        def spectral_function(omega):
            BG = BH.greens_function(omega, Gamma, eps=1e-3)
            res_dict = ancillas(BG)
            p_success = sum(p for k, p in res_dict.items() if all(v == 0 for v in k))
            return Gamma / np.pi * BG.alpha**2 * p_success

        omegas = np.linspace(-1.5, 1.5, 7)
        quantum = [spectral_function(omega) for omega in omegas]

    Finally, compare the quantum simulation result with the classical solution:

    ::

        H_mat = H.to_array()
        psi = np.array([1, 0, 0, 0])
        classical = [-np.imag(psi @ np.linalg.solve((omega + 1j * Gamma) * np.eye(4) - H_mat, psi)) / np.pi
                     for omega in omegas]

        print("QUANTUM SIMULATION\n", np.round(quantum, 5), "\nCLASSICAL SOLUTION\n", np.round(classical, 5))
        # QUANTUM SIMULATION
        # [0.10676 0.03453 0.02655 0.04624 0.14202 0.92428 0.68457]
        # CLASSICAL SOLUTION
        # [0.10667 0.03454 0.02656 0.04621 0.14204 0.92499 0.684  ]

    """
    from qrisp.algorithms.gqsp.greens_function import greens_function

    return greens_function(self, omega, Gamma, E0=E0, eps=eps, K=K)

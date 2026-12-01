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

"""Implements the resolvent (z - A)^{-1} of a block-encoded Hermitian operator."""

from typing import TYPE_CHECKING

from qrisp.block_encodings.block_encoding_base import BlockEncoding

if TYPE_CHECKING:
    from jax.typing import ArrayLike


def apply_resolvent(self, z: "ArrayLike", eps: float = 1e-3, K: int | None = None) -> BlockEncoding:  # noqa: D417
    r"""Returns a BlockEncoding approximating the resolvent $(z - A)^{-1}$ of the operator.

    For a block-encoded **Hermitian** operator $A$ with normalization factor $\lambda$ and a complex scalar
    $z \notin [-\lambda, \lambda]$, this method returns a BlockEncoding of an approximation of

    .. math ::

        R(z) = (z - A)^{-1}.

    The function $1/(z - x)$ is expanded exactly in Chebyshev polynomials on $[-\lambda, \lambda]$
    (the coefficients decay geometrically, no fitting is needed), truncated at degree $K$, and applied
    via Generalized Quantum Signal Processing (GQSP) on the qubitization walk operator of $A$.

    Parameters
    ----------
    z : ArrayLike
        The complex scalar $z$. It must not lie on $[-\lambda, \lambda]$. It may be a traced value
        (e.g., in a Jasp sweep) only if ``K`` is given.
    eps : float
        The target relative truncation error used when ``K`` is not given. The error is relative to
        $\max_{x\in[-\lambda,\lambda]}|1/(z-x)| = 1/\mathrm{dist}(z, [-\lambda, \lambda])$. The default is ``1e-3``.
    K : int, optional
        The truncation degree $K \geq 1$, which fixes the circuit length. The default is the smallest degree
        meeting ``eps``, see :func:`resolvent_degree <qrisp.gqsp.resolvent_degree>`.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding instance representing an approximation of $(z - A)^{-1}$ with normalization factor
        $\alpha \approx 1/\mathrm{dist}(z, [-\lambda, \lambda])$.

    Notes
    -----
    - **Complexity**: $2K$ controlled calls of the qubitization walk operator, i.e., $2K$ controlled calls of a
      Hermitian block-encoding unitary $U$, or $4K$ plus one ancilla for a non-Hermitian $U$ (e.g., from
      :meth:`from_lcu`), which :meth:`qubitization` dilates. For $z = \omega + i\Gamma$ with
      $|\omega| \leq \lambda$, $K \approx (\lambda/\Gamma)\ln(1/\epsilon)$. For a real $z$ at distance $\delta$ outside
      $[-\lambda, \lambda]$, $K \approx \sqrt{\lambda/(2\delta)}\ln(1/\epsilon)$.
    - **Hermiticity**: $A$ must be Hermitian; this is not checked. For a non-Hermitian $A$, the result is the
      resolvent of the Hermitian part $(A + A^{\dagger})/2$.
    - **Spectral functions**: For a state $\ket{\psi}$,
      $\mathrm{Im}\bra{\psi}R(z)\ket{\psi} = -\mathrm{Im}(z)\,\alpha^2 P_{\text{success}}$, where $P_{\text{success}}$
      is the probability that all ancillas are measured in $\ket{0}$. See also :meth:`greens_function`.

    References
    ----------
    - Motlagh & Wiebe (2024) `Generalized Quantum Signal Processing <https://journals.aps.org/prxquantum/pdf/10.1103/PRXQuantum.5.020368>`_.
    - Low & Chuang (2019) `Hamiltonian Simulation by Qubitization <https://quantum-journal.org/papers/q-2019-07-12-163/>`_.

    Examples
    --------
    Define a Hermitian matrix $A$, a vector $\vec{b}$ and a complex scalar $z$.

    ::

        # For higher precision, restart the kernel and adjust simulator precision
        # import os
        # os.environ["QRISP_SIMULATOR_FLOAT_THRESH"] = "1e-12"
        # os.environ["QRISP_SIMULATOR_CUTOFF_RATIO"] = "1e-10"

        import numpy as np

        A = np.array([[0.73255474, 0.14516978, -0.14510851, -0.0391581],
                    [0.14516978, 0.68701415, -0.04929867, -0.00999921],
                    [-0.14510851, -0.04929867, 0.76587818, -0.03420339],
                    [-0.0391581, -0.00999921, -0.03420339, 0.58862043]])

        b = np.array([0, 1, 1, 1])
        z = 0.7 + 0.1j

    Generate a block-encoding of $A$ and use :meth:`resolvent` to prepare a state proportional to $(z - A)^{-1}\ket{b}$.

    ::

        from qrisp import QuantumVariable, prepare, terminal_sampling
        from qrisp.block_encodings import BlockEncoding

        BA = BlockEncoding.from_array(A)
        BR = BA.resolvent(z, eps=1e-3)

        # Prepares operand variable in state |b>
        def prep_b():
            operand = QuantumVariable(2)
            prepare(operand, b)
            return operand

        @terminal_sampling
        def main():
            operand = BR.apply_rus(prep_b)()
            return operand

        res_dict = main()
        amps = np.sqrt([res_dict.get(i, 0) for i in range(len(b))])

    Finally, compare the quantum simulation result with the classical solution:

    ::

        c = np.linalg.solve(z * np.eye(4) - A, b)
        c = np.abs(c) / np.linalg.norm(c)

        print("QUANTUM SIMULATION\n", amps, "\nCLASSICAL SOLUTION\n", c)
        # QUANTUM SIMULATION
        # [0.07025406 0.65510931 0.55740969 0.50516393]
        # CLASSICAL SOLUTION
        # [0.07038298 0.65502189 0.55747992 0.50518185]

    """
    from qrisp.algorithms.gqsp.resolvent import resolvent

    return resolvent(self, z, eps=eps, K=K)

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

"""Block encoding of the retarded Green's function (omega + E0 + i Gamma - H)^{-1} of a Hermitian operator."""

from typing import TYPE_CHECKING

from qrisp.algorithms.gqsp.resolvent import _is_traced, resolvent, resolvent_degree
from qrisp.block_encodings import BlockEncoding
from qrisp.operators import FermionicOperator, QubitOperator

if TYPE_CHECKING:
    from jax.typing import ArrayLike

__all__ = ["greens_function", "greens_function_degree"]


def _check_gamma(Gamma: "ArrayLike") -> None:
    """Raise a ValueError if a concrete broadening is negative."""
    if not _is_traced(Gamma) and Gamma < 0:
        raise ValueError(
            f"Gamma must be non-negative, got {Gamma}. "
            "For the advanced Green's function use resolvent(H, omega + E0 - 1j * Gamma) directly."
        )


def greens_function_degree(  # noqa: PLR0913, PLR0917
    omega: "ArrayLike",
    Gamma: "ArrayLike",
    lam: "ArrayLike",
    E0: "ArrayLike" = 0.0,
    eps: float = 1e-3,
) -> int:
    r"""Returns the smallest truncation degree $K$ for :func:`greens_function` with relative error at most ``eps``.

    Equivalent to ``resolvent_degree(omega + E0 + 1j * Gamma, lam, eps)``, see :func:`resolvent_degree`.

    Parameters
    ----------
    omega : ArrayLike
        The frequency $\omega$.
    Gamma : ArrayLike
        The broadening $\Gamma \geq 0$.
    lam : ArrayLike
        The normalization factor $\lambda$ (``alpha``) of the block-encoded operator.
    E0 : ArrayLike
        The reference energy $E_0$. The default is 0.
    eps : float
        The target relative error, $0 < \epsilon < 1$. The default is ``1e-3``.

    Returns
    -------
    int
        The degree $K \geq 1$. For $|\omega + E_0| \leq \lambda$, $K \approx (\lambda/\Gamma)\ln(1/\epsilon)$.

    Raises
    ------
    ValueError
        If ``Gamma`` is negative, if ``eps`` is not in $(0, 1)$, if the inputs are traced,
        or if the pole lies on $[-\lambda, \lambda]$ ($\Gamma = 0$ and $|\omega + E_0| \leq \lambda$).

    Examples
    --------
    >>> from qrisp.gqsp import greens_function_degree
    >>> greens_function_degree(0.3, 0.1, 1.0, eps=1e-3)
    73

    """
    _check_gamma(Gamma)
    return resolvent_degree(omega + E0 + 1j * Gamma, lam, eps)


def greens_function(  # noqa: PLR0913, PLR0917
    H: BlockEncoding | FermionicOperator | QubitOperator,
    omega: "ArrayLike",
    Gamma: "ArrayLike",
    E0: "ArrayLike" = 0.0,
    eps: float = 1e-3,
    K: int | None = None,
) -> BlockEncoding:
    r"""Returns a BlockEncoding of the retarded Green's function of a Hermitian operator.

    For a block-encoded Hermitian operator $H$, this function returns a BlockEncoding of an approximation of

    .. math ::

        G(\omega) = \left(\omega + E_0 + i\Gamma - H\right)^{-1} = \left(\omega - (H - E_0) + i\Gamma\right)^{-1},

    i.e., the resolvent $R(z)$ at $z = \omega + E_0 + i\Gamma$, see :func:`resolvent`.

    Parameters
    ----------
    H : BlockEncoding | FermionicOperator | QubitOperator
        The Hermitian operator $H$.
    omega : ArrayLike
        The frequency $\omega$. It may be a traced value only if ``K`` is given.
    Gamma : ArrayLike
        The broadening $\Gamma \geq 0$. $\Gamma = 0$ is allowed if the pole lies outside the spectral interval,
        $|\omega + E_0| > \lambda$.
    E0 : ArrayLike
        The reference energy $E_0$, e.g., a ground-state energy. The default is 0.
    eps : float
        The target relative truncation error used when ``K`` is not given, see :func:`greens_function_degree`.
        The default is ``1e-3``.
    K : int, optional
        The truncation degree $K \geq 1$. It must be given if any of ``omega``, ``Gamma``, ``E0`` are traced values.

    Returns
    -------
    BlockEncoding
        A BlockEncoding of $G(\omega)$ with normalization factor $\alpha \approx 1/\Gamma$
        if $|\omega + E_0| \leq \lambda$.

    Raises
    ------
    ValueError
        If a concrete ``Gamma`` is negative, or for the reasons listed in :func:`resolvent`.

    Notes
    -----
    - **Spectral function**: For a state $\ket{\psi}$,

      .. math ::

          A_{\psi}(\omega) = -\frac{1}{\pi}\mathrm{Im}\bra{\psi}G(\omega)\ket{\psi}
          = \frac{\Gamma}{\pi}\|G(\omega)\ket{\psi}\|^2
          =\frac{\Gamma}{\pi}\alpha^2 P_{\text{success}},

      where $P_{\text{success}}$ is the probability that all ancillas of the block encoding are measured in $\ket{0}$.
      The real part $\mathrm{Re}\bra{\psi}G(\omega)\ket{\psi}$ can be measured with
      :meth:`expectation_value <qrisp.block_encodings.BlockEncoding.expectation_value>` (Hadamard test).

    Examples
    --------
    See :meth:`BlockEncoding.greens_function <qrisp.block_encodings.BlockEncoding.greens_function>`.

    """
    _check_gamma(Gamma)
    return resolvent(H, omega + E0 + 1j * Gamma, eps=eps, K=K)

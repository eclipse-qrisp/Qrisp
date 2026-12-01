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

"""Block encoding of the resolvent (z - A)^{-1} of a Hermitian operator via an exact Chebyshev series and GQSP."""

import cmath
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from qrisp.algorithms.gqsp.gqsp import GQSP
from qrisp.algorithms.gqsp.gqsp_angles import gqsp_angles
from qrisp.block_encodings import BlockEncoding
from qrisp.operators import FermionicOperator, QubitOperator
from qrisp.qtypes import QuantumBool

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import ArrayLike

__all__ = ["resolvent", "resolvent_degree"]


def _is_traced(*values: "ArrayLike") -> bool:
    """Return True if any of the values is an abstract JAX tracer."""
    return any(isinstance(v, jax.core.Tracer) for v in values)


def _r_and_s(x: "ArrayLike") -> tuple["Array", "Array"]:
    r"""Return $r = x - s$ with $|r| \leq 1$ and the matching branch $s$ of $\sqrt{x^2-1}$.

    Since $r (x + s) = 1$, flipping the sign of $s$ maps $r$ to $1/r$. The branch with $|r| < 1$ is the one
    for which the Chebyshev series of $1/(x - t)$ converges on $[-1, 1]$. It is the branch with
    $|x + s| \geq |x - s|$, i.e. $\mathrm{Re}(\bar{x} s) \geq 0$. The small root is computed as $r = 1/(x + s)$
    rather than $x - s$ to avoid cancellation for $|x| \gg 1$.
    """
    x = jnp.asarray(x, dtype=jnp.complex128)
    s = jnp.sqrt((x - 1.0) * (x + 1.0))
    s = jnp.where(jnp.real(jnp.conj(x) * s) < 0.0, -s, s)
    r = 1.0 / (x + s)
    return r, s


def _distance_to_interval(x: "ArrayLike") -> "Array":
    r"""Distance of the complex point $x$ from the real interval $[-1, 1]$."""
    x = jnp.asarray(x, dtype=jnp.complex128)
    return jnp.abs(x - jnp.clip(jnp.real(x), -1.0, 1.0))


def _chebyshev_coeffs(x: "ArrayLike", K: int) -> "Array":
    r"""Chebyshev coefficients $c_0, \dotsc, c_K$ of $f(t) = d/(x - t)$ with $d = \mathrm{dist}(x, [-1, 1])$.

    Uses the exact expansion

    .. math ::

        \frac{1}{x-t} = \frac{1}{s}\left(1 + 2\sum_{k \geq 1} r^k T_k(t)\right),

    so that $c_0 = d/s$ and $c_k = 2 d r^k / s$. The factor $d$ normalizes $\max_{t \in [-1, 1]} |f(t)| = 1$.
    """
    r, s = _r_and_s(x)
    d = _distance_to_interval(x)
    c = 2.0 * d / s * r ** jnp.arange(K + 1)
    return c.at[0].set(c[0] / 2.0)


def _concrete_r_s_d(z: "ArrayLike", lam: "ArrayLike") -> tuple[complex, complex, float]:
    r"""Plain-Python $r$, $s$ and $d$ for $x = z/\lambda$, raising a ValueError if the pole lies on $[-1, 1]$.

    This duplicates :func:`_r_and_s` and :func:`_distance_to_interval` on purpose. Under Jasp, every ``jnp``
    operation is staged, even on constants, so a concrete $z$ would become a tracer. The degree must be a
    Python int and the pole check must raise during tracing, so both use plain Python arithmetic.
    """
    x = complex(z) / float(lam)
    s = cmath.sqrt((x - 1.0) * (x + 1.0))
    if (x.conjugate() * s).real < 0.0:
        s = -s
    r = 1.0 / (x + s)  # small root without cancellation, |r| <= 1
    d = abs(x - min(max(x.real, -1.0), 1.0))
    # The second condition also guards log|r| = 0 below for poles extremely close to the interval.
    if d == 0.0 or abs(r) >= 1.0 - 1e-15:
        raise ValueError(f"The pole z = {z} lies on the spectral interval [-alpha, alpha] with alpha = {lam}.")
    return r, s, d


def resolvent_degree(z: "ArrayLike", lam: "ArrayLike", eps: float = 1e-3) -> int:
    r"""Returns the smallest truncation degree $K$ for :func:`resolvent` with relative error at most ``eps``.

    With $x = z/\lambda$, $s = \sqrt{x^2-1}$, $r = x - s$ ($|r| < 1$) and $d = \mathrm{dist}(x, [-1, 1])$,
    the Chebyshev coefficients of the normalized resolvent $d/(x - t)$ decay exactly like $|r|^k$,
    and the truncation error is bounded by their tail:

    .. math ::

        \max_{|t| \leq 1} \left| \frac{d}{x - t} - \sum_{k=0}^{K} c_k T_k(t) \right|
        \leq \frac{2d}{|s|} \frac{|r|^{K+1}}{1 - |r|} \leq \epsilon.

    Since $\max_{|t| \leq 1} |d/(x - t)| = 1$, $\epsilon$ bounds the error relative to the largest
    value of the resolvent on $[-\lambda, \lambda]$.

    Parameters
    ----------
    z : ArrayLike
        The complex scalar $z$ (the pole of the resolvent).
    lam : ArrayLike
        The normalization factor $\lambda$ (``alpha``) of the block-encoded operator.
    eps : float
        The target relative error, $0 < \epsilon < 1$. The default is ``1e-3``.

    Returns
    -------
    int
        The degree $K \geq 1$. The resulting BlockEncoding uses $K$ controlled walk operators and $K$ controlled
        inverse walk operators.

    Raises
    ------
    ValueError
        If ``eps`` is not in $(0, 1)$, if the inputs are traced, or if $z$ lies on $[-\lambda, \lambda]$.

    Notes
    -----
    - **Scaling**: For $z = \omega + i\Gamma$ with $|\omega| \leq \lambda$, $K \approx (\lambda/\Gamma)\ln(1/\epsilon)$.
      For a real $z$ at distance $\delta$ outside $[-\lambda, \lambda]$,
      $K \approx \sqrt{\lambda/(2\delta)}\ln(1/\epsilon)$.
    - The degree fixes the circuit length and must be a concrete integer. Inside a Jasp-traced function with traced $z$,
      compute $K$ beforehand and pass it to :func:`resolvent` explicitly.

    Examples
    --------
    >>> from qrisp.gqsp import resolvent_degree
    >>> resolvent_degree(0.3 + 0.1j, 1.0, eps=1e-3)
    73

    """
    if not 0.0 < eps < 1.0:
        raise ValueError(f"eps must lie in (0, 1), got {eps}.")
    if _is_traced(z, lam):
        raise ValueError("The degree K cannot be computed from traced values. Pass K explicitly.")
    r, s, d = _concrete_r_s_d(z, lam)
    prefactor = 2.0 * d / (abs(s) * (1.0 - abs(r)))
    if prefactor <= eps:
        return 1
    return max(math.ceil(math.log(eps / prefactor) / math.log(abs(r))) - 1, 1)


def _from_operator_without_identity(H: FermionicOperator | QubitOperator) -> tuple[BlockEncoding, float]:
    r"""Block-encode $H - c_0 I$, where $c_0$ is the identity component of $H$; returns the BlockEncoding and $c_0$.

    The identity component only increases the normalization $\lambda$, and the degree of the resolvent grows
    with $\lambda$. It is therefore removed and folded into the pole, $(z - H)^{-1} = ((z - c_0) - (H - c_0 I))^{-1}$.
    """
    if isinstance(H, FermionicOperator):
        H = H.to_qubit_operator()
    BE_full = BlockEncoding.from_operator(H)

    terms = H.to_pauli().terms_dict
    c0 = complex(sum(coeff for term, coeff in terms.items() if not term.factor_dict))
    reduced = {term: coeff for term, coeff in terms.items() if term.factor_dict}
    if c0 == 0 or not reduced:
        return BE_full, 0.0

    BE_reduced = BlockEncoding.from_operator(QubitOperator(reduced))
    if BE_reduced.alpha >= BE_full.alpha:
        return BE_full, 0.0
    return BE_reduced, c0.real


def resolvent(
    H: BlockEncoding | FermionicOperator | QubitOperator,
    z: "ArrayLike",
    eps: float = 1e-3,
    K: int | None = None,
) -> BlockEncoding:
    r"""Returns a BlockEncoding of the resolvent $(z - A)^{-1}$ of a Hermitian operator $A$.

    For a block-encoded Hermitian operator $A$ with normalization factor $\lambda$ and a complex scalar
    $z \notin [-\lambda, \lambda]$, this function returns a BlockEncoding of an approximation of

    .. math ::

        R(z) = (z - A)^{-1}.

    With $x = z/\lambda$, the normalized function $f(t) = d/(x - t)$, $d = \mathrm{dist}(x, [-1, 1])$,
    is expanded exactly in Chebyshev polynomials,

    .. math ::

        f(t) = \sum_{k=0}^{\infty} c_k T_k(t), \qquad
        c_0 = \frac{d}{s}, \quad c_k = \frac{2d}{s} r^k, \quad s = \sqrt{x^2-1}, \quad r = x - s, \quad |r| < 1,

    truncated at degree $K$, and implemented as the symmetric Laurent polynomial
    $\sum_{k=-K}^{K} \tilde c_k W^k$ ($\tilde c_0 = c_0$, $\tilde c_{\pm k} = c_k/2$) in the qubitization walk
    operator $W$ via Generalized Quantum Signal Processing (GQSP).
    On the unit circle this polynomial equals $f(\cos\theta)$, so its maximum is close to 1 and the
    normalization is nearly optimal.

    Parameters
    ----------
    H : BlockEncoding | FermionicOperator | QubitOperator
        The Hermitian operator $A$. Operators are converted with
        :meth:`BlockEncoding.from_operator <qrisp.block_encodings.BlockEncoding.from_operator>`
        after removing their identity component $c_0 I$, which is folded into $z - c_0$ and lowers $\lambda$.
    z : ArrayLike
        The complex scalar $z$. It must not lie on $[-\lambda, \lambda]$.
        It may be a traced value only if ``K`` is given.
    eps : float
        The target relative truncation error used when ``K`` is not given, see :func:`resolvent_degree`.
        The default is ``1e-3``.
    K : int, optional
        The truncation degree $K \geq 1$. The default is ``resolvent_degree(z, alpha, eps)``.
        It must be given if $z$ or $\lambda$ are traced values.

    Returns
    -------
    BlockEncoding
        A BlockEncoding of $R(z)$ with normalization factor $\alpha \approx 1/\mathrm{dist}(z, [-\lambda, \lambda])$.

    Raises
    ------
    ValueError
        If ``K`` is smaller than 1 or traced, if ``K`` is missing for traced inputs, or if a concrete $z$ lies on
        $[-\lambda, \lambda]$.

    Notes
    -----
    - **Hermiticity**: $A$ must be Hermitian; this is not checked. If the block-encoding unitary is not Hermitian,
      :meth:`qubitization <qrisp.block_encodings.BlockEncoding.qubitization>` encodes $(A + A^{\dagger})/2$, so a
      non-Hermitian $A$ yields the resolvent of its Hermitian part.
    - **Cost**: $K$ controlled walk operators, $K$ controlled inverse walk operators and $2K + 1$ single-qubit
      rotation pairs on one additional ancilla. For a Hermitian block-encoding unitary $U$ this is $2K$ controlled
      calls of $U$. For a non-Hermitian $U$ (e.g., every :meth:`from_lcu <qrisp.block_encodings.BlockEncoding.from_lcu>`
      encoding), :meth:`qubitization <qrisp.block_encodings.BlockEncoding.qubitization>` dilates $U$, which costs
      $4K$ controlled calls of $U$ and one more ancilla. For $z = \omega + i\Gamma$ with $|\omega| \leq \lambda$,
      $K \approx (\lambda/\Gamma)\ln(1/\epsilon)$. For a real $z$ at distance $\delta$ outside $[-\lambda, \lambda]$,
      $K \approx \sqrt{\lambda/(2\delta)}\ln(1/\epsilon)$.
    - **Classical preprocessing**: The GQSP angles are computed for the Laurent polynomial of degree $2K$,
      so the angle finding costs about as much as for an ordinary polynomial of degree $2K$.
    - **Spectral functions**: For a state $\ket{\psi}$,

      .. math ::

          \mathrm{Im}\bra{\psi}R(z)\ket{\psi} = -\mathrm{Im}(z)\,\|R(z)\ket{\psi}\|^2
          = -\mathrm{Im}(z)\,\alpha^2 P_{\text{success}},

      where $P_{\text{success}}$ is the probability that all ancillas are measured in $\ket{0}$.

    References
    ----------
    - Motlagh & Wiebe (2024) `Generalized Quantum Signal Processing <https://journals.aps.org/prxquantum/pdf/10.1103/PRXQuantum.5.020368>`_.
    - Low & Chuang (2019) `Hamiltonian Simulation by Qubitization <https://quantum-journal.org/papers/q-2019-07-12-163/>`_.

    Examples
    --------
    See :meth:`BlockEncoding.resolvent <qrisp.block_encodings.BlockEncoding.resolvent>`.

    """
    if isinstance(H, (QubitOperator, FermionicOperator)):
        H, c0 = _from_operator_without_identity(H)
        z = z - c0

    lam = H.alpha
    if K is None:
        K = resolvent_degree(z, lam, eps)
    if _is_traced(K):
        raise ValueError("K sets the circuit length and must be a concrete integer.")
    K = int(K)
    if K < 1:
        raise ValueError(f"K must be at least 1, got {K}.")

    if not _is_traced(z, lam):
        _concrete_r_s_d(z, lam)  # Pole check; raises a ValueError for z on [-lam, lam].

    # The circuit coefficients stay in jnp, since z may be traced.
    x = jnp.asarray(z, dtype=jnp.complex128) / lam
    d = _distance_to_interval(x)
    c = _chebyshev_coeffs(x, K)
    # Symmetric Laurent polynomial in W, lowest power W^{-K} first: c~_0 = c_0, c~_{+-k} = c_k / 2.
    laurent = jnp.concatenate((c[1:][::-1] / 2.0, c[:1], c[1:] / 2.0))

    BE_walk = H.qubitization()
    angles, scale = gqsp_angles(laurent)
    # The encoded block is f(A / lam) / scale = (lam * d / scale) * R(z).
    new_alpha = scale / (lam * d)

    def new_unitary(*args):
        GQSP(args[0], *args[1:], unitary=BE_walk.unitary, angles=angles, k=K)

    new_anc_templates = [QuantumBool().template()] + BE_walk._anc_templates
    return BlockEncoding(
        new_alpha,
        new_anc_templates,
        new_unitary,
        num_ops=BE_walk.num_ops,
        is_hermitian=False,
    )

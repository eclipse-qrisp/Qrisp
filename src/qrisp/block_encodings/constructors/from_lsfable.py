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

"""Builds an approximate BlockEncoding of a sparse matrix with LS-FABLE (Kuklinski & Rempfer, 2024)."""

import warnings
from typing import Optional

import numpy as np
from scipy.linalg import hadamard
from scipy.sparse import issparse

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array import MatrixType
from qrisp.block_encodings.constructors.from_fable import (
    _fable_block_encoding,
    _is_real,
    _ucr_program,
)
from qrisp.core.gate_application_functions import ry

_MAX_RELATIVE_ERROR = 1e-2


def build_from_lsfable(
    cls: type[BlockEncoding],
    A: MatrixType,
    threshold: float = 0.0,
    scale: Optional[float] = None,
) -> BlockEncoding:
    r"""Constructs an approximate BlockEncoding of a sparse real matrix using LS-FABLE (Lazy S-FABLE).

    LS-FABLE (`Kuklinski & Rempfer, 2024 <https://arxiv.org/abs/2401.04234>`_) uses the
    :meth:`S-FABLE <from_sfable>` circuit, but linearizes the oracle angles,
    $\arccos(x)\approx\pi/2 - x$, for the (small) entries $x$ of $\hat A/\gamma$,
    $\hat A = H^{\otimes n}AH^{\otimes n}$. The Walsh-domain rotation angles of the oracle are
    then given directly by the entries of $A$:

    .. math::

        \hat\theta_{p + Nq} = \pi\,\delta_{p+Nq,0} - \frac{2 a_{pq}}{N\gamma}.

    Hence, the circuit has at most $\mathrm{nnz}(A)+1$ rotations, read directly off $A$. The circuit
    exactly block-encodes

    .. math::

        \gamma\, H^{\otimes n}\sin\!\left(\hat A/\gamma\right)H^{\otimes n}
        \approx A,

    (with $\sin$ applied entrywise) with subnormalization $\alpha = N\gamma$. Since
    $|\sin(x)-x|\leq|x|^3/6$, the approximation is accurate if the entries of $\hat A/\gamma$ are
    small. By default, $\gamma$ is chosen automatically as the smallest value that guarantees a
    relative error of at most 1% (in the Frobenius norm).

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : ndarray | csr_array | csr_matrix
        Real 2-D array of shape ``(N, N)`` for a power of two ``N >= 2``.
    threshold : float
        Compression threshold on the Walsh-domain angles $|\hat\theta|$. The default is 0
        (one rotation per nonzero entry of $A$, plus one).
    scale : float, optional
        Scale $\gamma>0$. Larger values reduce the approximation error and the success probability.
        By default, $\gamma = \sqrt{\|\hat A^{\circ 3}\|_F / (0.06\,\|\hat A\|_F)}$ (with
        $\hat A^{\circ 3}$ the entrywise cube), which bounds the relative error
        $\|\gamma\sin(\hat A/\gamma)-\hat A\|_F/\|A\|_F$ by 1%. A given ``scale`` is used as is,
        with a warning if the relative error exceeds 1%. The paper uses $\gamma = 1$.

    Returns
    -------
    BlockEncoding
        An approximate BlockEncoding of $A$ with subnormalization $\alpha = N\gamma$.

    Raises
    ------
    ValueError
        If ``A`` is not square, its size is not a power of two, it is zero or complex, or ``scale`` is not positive.

    Notes
    -----
    - **Classical cost**: $\hat A$ is computed classically, $O(N^3)$, only to choose or check the scale.

    Examples
    --------
    Block-encode a sparse matrix with one rotation per nonzero entry.

    ::

        import numpy as np
        from qrisp import *
        from qrisp.block_encodings import BlockEncoding

        N = 8
        A = np.zeros((N, N))
        A[0, 3], A[2, 5], A[4, 1], A[6, 6], A[7, 2] = 0.5, -0.8, 0.3, 0.9, -0.4

        BE = BlockEncoding.from_lsfable(A)
        print(BE.resources(QuantumFloat(3))["gate counts"]["ry"])
        # 6

    The scale was chosen automatically. The encoded matrix is $\gamma H\sin(HAH/\gamma)H$,
    which is close to $A$:

    ::

        from scipy.linalg import hadamard

        gamma = BE.alpha / N
        print(gamma)
        # 1.1827898047299055

        H = hadamard(N) / np.sqrt(N)
        A_enc = gamma * H @ np.sin(H @ A @ H / gamma) @ H
        print(np.linalg.norm(A_enc - A) / np.linalg.norm(A))
        # 0.009960517873363668

    """
    N = A.shape[0]
    if A.shape != (N, N):
        raise ValueError(f"Array must be square (N, N), but got {A.shape}.")
    if N <= 1 or N & (N - 1):
        raise ValueError(f"Size N={N} must be a power of two greater than or equal to 2.")
    n = N.bit_length() - 1
    A = A.toarray() if issparse(A) else np.asarray(A)
    if not np.any(A):
        raise ValueError("The matrix to be block-encoded is zero.")
    if not _is_real(A):
        raise ValueError("LS-FABLE is only defined for real matrices.")
    A = np.real(A)

    # The relative error of the encoded matrix is that of sin(x) ~ x on the entries of A_hat / gamma,
    # since H is orthogonal. |sin(x) - x| <= |x|^3 / 6 gives the smallest scale with error <= 1%.
    H = hadamard(N) / np.sqrt(N)
    A_hat = H @ A @ H
    auto_scale = np.sqrt(np.linalg.norm(A_hat**3) / (6 * _MAX_RELATIVE_ERROR * np.linalg.norm(A_hat)))
    if scale is None:
        scale = float(auto_scale)
    elif scale <= 0:
        raise ValueError(f"scale must be positive, but got {scale}.")
    else:
        error = np.linalg.norm(scale * np.sin(A_hat / scale) - A_hat) / np.linalg.norm(A_hat)
        if error > _MAX_RELATIVE_ERROR:
            warnings.warn(
                f"LS-FABLE encodes A with a relative error of {error:.1%} at scale={scale}. "
                f"scale={auto_scale:.4g} (the default) guarantees at most 1%, at the cost of a larger subnormalization."
            )

    # Walsh-domain angles: -2 a_pq / (N gamma) at mask p + N*q, plus the constant pi at mask 0
    walsh_angles = -2 * A.flatten(order="F") / (N * scale)
    walsh_angles[0] += np.pi

    oracle = [(ry, _ucr_program(walsh_angles, threshold))]
    return _fable_block_encoding(cls, N * scale, n, oracle, hadamard_system=True)

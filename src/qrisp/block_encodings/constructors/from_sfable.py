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

"""Builds a BlockEncoding of a sparse matrix with S-FABLE (Kuklinski & Rempfer, 2024)."""

from typing import Optional

import numpy as np
from scipy.linalg import hadamard
from scipy.sparse import issparse

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array import MatrixType
from qrisp.block_encodings.constructors.from_fable import (
    _fable,
)


def build_from_sfable(
    cls: type[BlockEncoding],
    A: MatrixType,
    threshold: float = 0.0,
    scale: Optional[float] = None,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding of a sparse matrix using S-FABLE (Sparse FABLE).

    S-FABLE (`Kuklinski & Rempfer, 2024 <https://arxiv.org/abs/2401.04234>`_) block-encodes the
    Hadamard-conjugated matrix $\hat A = H^{\otimes n} A H^{\otimes n}$ with
    :meth:`FABLE <from_fable>` and undoes the transformation by $n$ additional Hadamard gates on
    each side of the system register:

    .. math::

        U^s_A = (H^{\otimes n}_s)\, U_{\hat A}\, (H^{\otimes n}_s).

    If $A$ is sparse, $\hat A$ is sparse in the Walsh-Hadamard domain in which FABLE compresses,
    so most rotations of the FABLE oracle of $\hat A$ can be removed with a small ``threshold``.
    Empirically, an unstructured sparse matrix with $O(N)$ nonzero entries needs $O(N)$
    rotations and $O(N\log N)$ CNOT gates. S-FABLE loses this advantage for structured matrices
    (e.g. many equal entries or symmetries), where :meth:`from_fable` usually compresses better.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : ndarray | csr_array | csr_matrix
        2-D array of shape ``(N, N)`` for a power of two ``N >= 2``.
    threshold : float
        Compression threshold $\delta\geq 0$ on the Walsh-domain rotation angles of the FABLE
        oracle of $\hat A$. The default is 0 (exact block-encoding).
    scale : float, optional
        Scale $\gamma\geq\max_{ij}|\hat a_{ij}|$. The default is $\max_{ij}|\hat a_{ij}|$ (as in the paper).

    Returns
    -------
    BlockEncoding
        A BlockEncoding of $A$ with subnormalization $\alpha = N\gamma$.

    Raises
    ------
    ValueError
        If ``A`` is not square, its size is not a power of two, it is zero, or ``scale`` is too small.

    Notes
    -----
    - **Normalization**: $\alpha = N\gamma$, by default $\alpha = N\max_{ij}|(H A H)_{ij}|$.
    - **Ancillas**: $n+1$ qubits, as for FABLE.
    - The paper considers real matrices; complex matrices are supported through the $R_z$ layer of FABLE.

    Examples
    --------
    Block-encode a random sparse $16\times 16$ matrix with $2N$ nonzero entries and compare the
    number of rotations with FABLE at the same threshold.

    ::

        import numpy as np
        from qrisp import *
        from qrisp.block_encodings import BlockEncoding

        rng = np.random.default_rng(1)
        N = 16
        A = np.zeros((N, N))
        A.flat[rng.choice(N * N, 2 * N, replace=False)] = rng.uniform(-1, 1, 2 * N)

        BE_s = BlockEncoding.from_sfable(A, threshold=1e-2)
        BE_f = BlockEncoding.from_fable(A, threshold=1e-2)

        print(BE_s.resources(QuantumFloat(4))["gate counts"]["ry"])
        # 47
        print(BE_f.resources(QuantumFloat(4))["gate counts"]["ry"])
        # 203

    With fewer rotations, S-FABLE is also more accurate here: the spectral-norm errors
    $\|A-\alpha\tilde A\|_2$ of the encoded matrices are about $0.092$ (S-FABLE) and $0.135$ (FABLE).

    """
    N = A.shape[0]
    if A.shape != (N, N):
        raise ValueError(f"Array must be square (N, N), but got {A.shape}.")
    if N <= 1 or N & (N - 1):
        raise ValueError(f"Size N={N} must be a power of two greater than or equal to 2.")
    n = N.bit_length() - 1
    A = A.toarray() if issparse(A) else np.asarray(A)
    H = hadamard(2**n) / np.sqrt(2**n)
    return _fable(cls, H @ A @ H, threshold, scale, hadamard_system=True)

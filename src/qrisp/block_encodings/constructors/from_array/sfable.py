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

"""Builds a BlockEncoding of a sparse matrix with S-FABLE (Kuklinski & Rempfer, 2024)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array.fable import _fable_core, _fwht, _is_sparse, _validate_threshold

if TYPE_CHECKING:
    import numpy.typing as npt
    from scipy.sparse import sparray, spmatrix


def build_from_sfable(
    cls: type[BlockEncoding],
    A: npt.ArrayLike | sparray | spmatrix,
    *,
    threshold: float = 0.0,
    scale: float | None = None,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding of a sparse matrix using S-FABLE (Sparse FABLE).

    S-FABLE (`Kuklinski & Rempfer, 2024 <https://arxiv.org/abs/2401.04234>`_) is a variant of
    :ref:`FABLE <BlockEncoding.from_array-fable>` tailored for **unstructured sparse** matrices
    (real or complex). It is exact by default
    (``threshold=0``); with a small ``threshold > 0``, unstructured sparse matrices with $O(N)$
    nonzero entries typically compress down to $O(N)$ rotations instead of $O(N^2)$.

    For dense or structured matrices (such as banded or symmetric matrices), Hadamard
    conjugation can destroy the structure that FABLE exploits — prefer
    :ref:`"fable" <BlockEncoding.from_array-fable>` in those cases. For more compact approximate
    encodings on sparse real matrices, see :ref:`"lsfable" <BlockEncoding.from_array-lsfable>`.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : array_like | scipy.sparse array or matrix
        2-D array of shape ``(N, N)`` for a power of two ``N >= 2``.
    threshold : float, optional
        Approximation threshold $\delta\geq 0$ trading accuracy for lower resource cost (larger
        values prune more rotation angles). Default is ``0.0`` (exact block-encoding).
    scale : float, optional
        Scaling factor $\gamma\geq\max_{ij}|\hat a_{ij}|$ controlling the subnormalization
        $\alpha = N\gamma$. Defaults to $\max_{ij}|\hat a_{ij}|$, which maximizes the success
        probability.

    Returns
    -------
    BlockEncoding
        A BlockEncoding of $A$ with subnormalization $\alpha = N\gamma$.

    Raises
    ------
    ValueError
        If ``A`` is not a 2-D square matrix of power-of-two size ``N >= 2``, if it is zero or
        contains non-finite entries, if ``threshold`` is not finite and non-negative, or if
        ``scale`` is not finite or smaller than $\max_{ij}|\hat a_{ij}|$.

    Notes
    -----
    - **Algorithm details:** S-FABLE applies FABLE to the Hadamard-conjugated matrix
      $\hat A = H^{\otimes n} A H^{\otimes n}$ and undoes the transformation with $n$ Hadamard
      gates on each side of the system variable:

      .. math::

          U^s_A = (H^{\otimes n}_s)\, U_{\hat A}\, (H^{\otimes n}_s).

      Sparsity in $A$ maps to sparsity in the Walsh-Hadamard domain where FABLE compresses,
      yielding empirically $O(N)$ rotations and $O(N\log N)$ CNOT gates for unstructured matrices
      with $O(N)$ nonzero entries.
    - **Resources:** $n+1$ ancilla qubits; complex matrices are supported via FABLE's $R_z$ layer
      (the paper considers real matrices).
    - **Normalization:** $\alpha = N\gamma$, defaulting to $N\max_{ij}|(H A H)_{ij}|$.

    Examples
    --------
    **Unstructured sparse matrices.** Block-encode a random sparse $16\times 16$ matrix with $2N$
    nonzero entries, given as a SciPy sparse matrix, and compare the number of rotations with
    FABLE at the same threshold.

    >>> import numpy as np
    >>> from scipy.sparse import csr_array
    >>> from qrisp import QuantumFloat
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> rng = np.random.default_rng(1)
    >>> N = 16
    >>> A = np.zeros((N, N))
    >>> A.flat[rng.choice(N * N, 2 * N, replace=False)] = rng.uniform(-1, 1, 2 * N)
    >>> A = csr_array(A)
    >>>
    >>> BE_s = BlockEncoding.from_array(A, method="sfable", threshold=1e-2)
    >>> BE_f = BlockEncoding.from_array(A, method="fable", threshold=1e-2)
    >>> print(BE_s.resources(QuantumFloat(4))["gate counts"]["ry"])
    47
    >>> print(BE_f.resources(QuantumFloat(4))["gate counts"]["ry"])
    203

    With fewer rotations, S-FABLE is also more accurate here: the spectral-norm errors
    $\|A-\alpha\tilde A\|_2$ of the encoded matrices are about $0.092$ (S-FABLE) and $0.135$ (FABLE).

    **Structured matrices.** For the tridiagonal 1-D Laplacian, the Hadamard transform destroys
    the structure that FABLE exploits: FABLE needs fewer rotations and has the smaller
    subnormalization.

    >>> L = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    >>> for method in ["fable", "sfable"]:
    ...     BE_L = BlockEncoding.from_array(L, method=method)
    ...     print(method, BE_L.resources(QuantumFloat(4))["gate counts"]["ry"], BE_L.alpha)
    fable 128 32.0
    sfable 256 62.0

    """
    # Precondition: A is a normalized, finite, non-zero, square power-of-two (N >= 2)
    # ndarray or coo_matrix validated by build_from_array.
    _validate_threshold(threshold)
    A_dense = A.toarray() if _is_sparse(A) else np.asarray(A)
    N = A_dense.shape[0]
    A_hat = _fwht(A_dense.flatten(order="F")).reshape((N, N), order="F") / N
    return _fable_core(cls, A_hat, threshold, scale, hadamard_system=True)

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

"""Builds an approximate BlockEncoding of a sparse matrix with LS-FABLE (Kuklinski & Rempfer, 2024)."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array.fable import (
    _fwht,
    _is_real,
    _is_sparse,
    _make_block_encoding,
    _ucr_program_sparse,
    _validate_threshold,
)
from qrisp.core.gate_application_functions import ry

if TYPE_CHECKING:
    import numpy.typing as npt
    from scipy.sparse import coo_matrix, sparray, spmatrix

_MAX_RELATIVE_ERROR = 1e-2


def build_from_lsfable(
    cls: type[BlockEncoding],
    A: npt.ArrayLike | sparray | spmatrix,
    *,
    threshold: float = 0.0,
    scale: float | None = None,
) -> BlockEncoding:
    r"""Constructs an approximate BlockEncoding of a sparse real matrix using LS-FABLE (Lazy S-FABLE).

    LS-FABLE (`Kuklinski & Rempfer, 2024 <https://arxiv.org/abs/2401.04234>`_) builds a compact
    **approximate** block-encoding of a **sparse real** matrix whose cost scales with the
    number of nonzero entries (at most $\mathrm{nnz}(A) + 1$ rotations).

    Choose ``"lsfable"`` when you want the lowest resource cost and can tolerate a small
    approximation error (bounded to 1% by default via automatic ``scale`` selection). For exact
    or complex encodings, use :ref:`"sfable" <BlockEncoding.from_array-sfable>` or
    :ref:`"fable" <BlockEncoding.from_array-fable>`.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : array_like | scipy.sparse array or matrix
        Real 2-D array of shape ``(N, N)`` for a power of two ``N >= 2``.
    threshold : float, optional
        Compression threshold $\delta\geq 0$. Drops rotation angles with magnitude
        $\leq\delta$. Default is ``0.0`` (one rotation per nonzero entry of $A$, plus one if
        $a_{00} = 0$).
    scale : float, optional
        Scaling factor $\gamma > 0$ trading off accuracy against success probability (larger
        values reduce approximation error at the cost of a larger subnormalization
        $\alpha = N\gamma$). By default, chosen automatically to keep the relative error below
        1%. For sparse inputs with an explicit ``scale``, classical preprocessing stays in
        $O(\mathrm{nnz}(A)\log\mathrm{nnz}(A))$ without forming the dense Hadamard transform.
        For dense inputs with an explicit ``scale``, a warning is emitted if the relative error
        exceeds 1%.

    Returns
    -------
    BlockEncoding
        An approximate BlockEncoding of $A$ with subnormalization $\alpha = N\gamma$.

    Raises
    ------
    ValueError
        If ``A`` is not a 2-D square matrix of power-of-two size ``N >= 2``, if it is zero,
        complex, or contains non-finite entries, if ``threshold`` is not finite and non-negative,
        or if ``scale`` is not finite and positive.

    Notes
    -----
    - **Algorithm details:** LS-FABLE reuses the S-FABLE algorithm but linearizes the oracle
      angles $\arccos(x)\approx\pi/2 - x$ for the entries $x$ of $\hat A/\gamma$,
      $\hat A = H^{\otimes n} A H^{\otimes n}$. The Walsh-domain rotation angles are then read
      directly off $A$:

      .. math::

          \hat\theta_{p + Nq} = \pi\,\delta_{p+Nq,0} - \frac{2 a_{pq}}{N\gamma}.

      The algorithm exactly block-encodes
      $\gamma\, H^{\otimes n}\sin(\hat A/\gamma)H^{\otimes n}\approx A$ (entrywise $\sin$)
      with subnormalization $\alpha = N\gamma$. Since $|\sin(x)-x|\leq|x|^3/6$, the default
      scale $\gamma = \sqrt{\|\hat A^{\circ 3}\|_F / (0.06\,\|\hat A\|_F)}$ (where
      $\hat A^{\circ 3}$ is the entrywise cube) bounds the relative Frobenius error
      $\|\gamma\sin(\hat A/\gamma)-\hat A\|_F/\|A\|_F$ by 1%. The paper uses $\gamma = 1$.
    - **Classical cost:** $O(\mathrm{nnz}(A)\log\mathrm{nnz}(A))$ time and $O(\mathrm{nnz}(A))$
      memory when ``A`` is sparse and ``scale`` is provided; otherwise $\hat A$ is computed via
      FWHT to choose or verify ``scale``.
    - **Resources:** $n+1$ ancilla qubits; at most $\mathrm{nnz}(A) + 1$ $R_y$ rotations.

    Examples
    --------
    **One rotation per nonzero entry.** Block-encode a sparse $8\times 8$ matrix with 5 nonzero
    entries. The encoding uses 6 rotations, and the scale is chosen automatically.

    >>> import numpy as np
    >>> from qrisp import QuantumFloat
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> N = 8
    >>> A = np.zeros((N, N))
    >>> A[0, 3], A[2, 5], A[4, 1], A[6, 6], A[7, 2] = 0.5, -0.8, 0.3, 0.9, -0.4
    >>>
    >>> BE = BlockEncoding.from_array(A, method="lsfable")
    >>> print(BE.resources(QuantumFloat(3))["gate counts"]["ry"])
    6

    The encoded matrix is $\gamma H\sin(HAH/\gamma)H$ with $\gamma=\alpha/N$, which agrees with $A$
    up to a relative error of 1%:

    >>> from scipy.linalg import hadamard
    >>>
    >>> gamma = BE.alpha / N
    >>> print(gamma)  # doctest: +SKIP
    1.182789804729906
    >>> H = hadamard(N) / np.sqrt(N)
    >>> A_enc = gamma * H @ np.sin(H @ A @ H / gamma) @ H
    >>> rel_err = float(np.linalg.norm(A_enc - A) / np.linalg.norm(A))
    >>> print(rel_err)  # doctest: +SKIP
    0.009960517873363557
    >>> rel_err <= 0.01
    True

    **Large sparse matrices.** For a SciPy sparse matrix and an explicit ``scale``, $\hat A$ is
    never computed: the classical preprocessing takes $O(\mathrm{nnz}\log\mathrm{nnz})$ time and
    the encoding uses $\mathrm{nnz}(A)+1$ rotations. In this mode, the approximation error is not
    checked.

    >>> from scipy.sparse import random as sparse_random
    >>>
    >>> A_sp = sparse_random(256, 256, density=2 / 256, format="csr", random_state=0)
    >>> BE_sp = BlockEncoding.from_array(A_sp, method="lsfable", scale=1.0)
    >>> print(A_sp.nnz, BE_sp.resources(QuantumFloat(8))["gate counts"]["ry"], BE_sp.alpha)
    512 513 256.0

    **Automatic scale.** For structured matrices, the entries of $\hat A$ are large. With the
    paper's choice $\gamma = 1$, LS-FABLE is then inaccurate and a warning is emitted. The
    automatic scale keeps the error at 1%, at the cost of a larger subnormalization:

    >>> L = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    >>> BE_1 = BlockEncoding.from_array(L, method="lsfable", scale=1.0)  # doctest: +SKIP
    >>> # UserWarning: LS-FABLE encodes A with a relative error of 91.4% at scale=1.0.
    >>> # scale=12.88 (the default) guarantees at most 1%, at the cost of a larger subnormalization.
    >>> round(BlockEncoding.from_array(L, method="lsfable").alpha, 2)
    103.03

    """
    # Precondition: A is a normalized, finite, non-zero, square power-of-two (N >= 2)
    # ndarray or coo_matrix validated by build_from_array.
    _validate_threshold(threshold)
    A_norm = cast("npt.NDArray[Any] | coo_matrix", A)
    assert A_norm.shape is not None
    N = int(A_norm.shape[0])
    n = N.bit_length() - 1
    rows, cols, data = _real_entries(A_norm)

    if scale is None:
        A_dense = A_norm.toarray() if _is_sparse(A_norm) else np.asarray(A_norm)
        A_hat = _fwht(np.real(A_dense).flatten(order="F")).reshape((N, N), order="F") / N
        scale = _auto_scale(A_hat)
    else:
        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"scale must be finite and positive, but got {scale}.")
        if not _is_sparse(A_norm):
            A_hat = _fwht(np.real(np.asarray(A_norm)).flatten(order="F")).reshape((N, N), order="F") / N
            error = float(np.linalg.norm(scale * np.sin(A_hat / scale) - A_hat) / np.linalg.norm(A_hat))
            if error > _MAX_RELATIVE_ERROR:
                warnings.warn(
                    f"LS-FABLE encodes A with a relative error of {error:.1%} at scale={scale}. "
                    f"scale={_auto_scale(A_hat):.4g} (the default) guarantees at most 1%, "
                    "at the cost of a larger subnormalization.",
                    stacklevel=3,
                )

    # Walsh-domain angles: -2 a_pq / (N gamma) at mask p + N*q, plus the constant pi at mask 0
    masks = rows + N * cols
    angles = -2.0 * data / (N * scale)
    zero_idx = np.flatnonzero(masks == 0)
    if zero_idx.size:
        angles[zero_idx[0]] += np.pi
    else:
        masks, angles = np.append(masks, 0), np.append(angles, np.pi)

    oracle = [(ry, _ucr_program_sparse(masks, angles, threshold, n))]
    return _make_block_encoding(cls, N * scale, n, oracle, hadamard_system=True)


def _real_entries(A):
    """Return ``(rows, cols, values)`` of the nonzero entries of the real matrix ``A`` (dense or sparse)."""
    if _is_sparse(A):
        A = A.tocoo()
        A.sum_duplicates()
        A.eliminate_zeros()
        rows, cols, data = A.row, A.col, A.data
    else:
        rows, cols = np.nonzero(A)
        data = A[rows, cols]
    if len(data) == 0:
        raise ValueError("The matrix to be block-encoded is zero.")
    if not _is_real(data):
        raise ValueError("LS-FABLE is only defined for real matrices.")
    return rows.astype(np.int64), cols.astype(np.int64), np.real(data).astype(np.float64)


def _auto_scale(A_hat: np.ndarray) -> float:
    r"""Smallest scale with relative error at most 1%: $\sqrt{\|\hat A^{\circ 3}\|_F / (6\varepsilon\|\hat A\|_F)}$."""
    return float(np.sqrt(np.linalg.norm(A_hat**3) / (6 * _MAX_RELATIVE_ERROR * np.linalg.norm(A_hat))))

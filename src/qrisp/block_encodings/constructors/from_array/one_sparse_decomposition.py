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

r"""Classical preprocessing for the 1-sparse block encoding (Lapworth, Smalley, Sünderhauf, arXiv:2610.27915).

Everything in this module is plain NumPy/SciPy and runs before any circuit is built: the decomposition
$A=\sum_k A_k$ into 1-sparse matrices (Sec. 2.5), reduced-precision digitisation (Sec. 4.6, Eq. 16),
binning, and Reverse Cuthill-McKee bandwidth reduction (Sec. 3.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
from scipy.sparse import coo_array, csr_array, issparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

DecompositionMethod = Literal["max", "row", "rowmax"]
Rounding = Literal["floor", "nearest"]

_MATRIX_NDIM = 2


@dataclass(frozen=True)
class OneSparseDecomposition:
    r"""A decomposition $A=\sum_{k=0}^{S-1}A_k$ of a square matrix into 1-sparse matrices.

    Each $A_k$ has at most one nonzero entry per row and per column. Its entries are stored
    normalised by $\beta_k=\|A_k\|_{\max}$, so every stored value satisfies $|a|\leq 1$ and the
    largest one in each matrix has $|a|=1$. The subnormalisation of the block encoding built from
    it is $\alpha=\sum_k\beta_k$ (Eq. 7 of arXiv:2610.27915).

    Instances are created by :func:`decompose_one_sparse`.

    Attributes
    ----------
    N : int
        Padded dimension, a power of two.
    n : int
        Number of system qubits, $N=2^n$.
    beta : numpy.ndarray
        The max-norms $\beta_k=\|A_k\|_{\max}$, shape ``(S,)``.
    entries : tuple
        Tuples ``(k, i, j, a)``: entry $(i,j)$ of $A_k$ equals $\beta_k a$ with $|a|\leq 1$.

    """

    N: int
    n: int
    beta: np.ndarray
    entries: tuple

    @property
    def S(self) -> int:
        """Number of 1-sparse matrices."""
        return len(self.beta)

    @property
    def s(self) -> int:
        r"""Width $\lceil\log_2 S\rceil$ of the register that selects the 1-sparse matrix."""
        return _addr_width(self.S)

    @property
    def alpha(self) -> float:
        r"""Subnormalisation $\alpha=\sum_k\|A_k\|_{\max}$."""
        return float(np.sum(self.beta))

    @cached_property
    def is_complex(self) -> bool:
        """Whether any entry has a nonzero imaginary part."""
        return any(np.imag(a) != 0 for *_, a in self.entries)

    @cached_property
    def offsets(self) -> tuple[int, ...]:
        r"""Sorted distinct diagonal offsets $d=i-j$ of all entries."""
        return tuple(sorted({i - j for _, i, j, _ in self.entries}))

    @cached_property
    def unique_values(self) -> tuple:
        """Sorted distinct normalised values $a$; their number is $U$ in the paper's rotation count $2S+U$."""
        return tuple(sorted({a for *_, a in self.entries}, key=lambda v: (np.real(v), np.imag(v))))

    @property
    def nnz(self) -> int:
        """Number of stored nonzero entries $Z$."""
        return len(self.entries)

    def layer(self, k: int) -> list[tuple[int, int, complex]]:
        r"""Entries ``(i, j, value)`` of $A_k$, with the scale $\beta_k$ applied."""
        return [(i, j, self.beta[k] * a) for kk, i, j, a in self.entries if kk == k]

    def to_sparse(self) -> csr_array:
        r"""The matrix $\sum_k A_k$ that is encoded, as an $N\times N$ sparse array.

        After digitisation, binning or truncation this differs from the input matrix.
        """
        if not self.entries:
            return csr_array((self.N, self.N))
        k, i, j, a = (np.array(c) for c in zip(*self.entries))
        vals = self.beta[k.astype(int)] * a
        return coo_array((vals, (i.astype(int), j.astype(int))), shape=(self.N, self.N)).tocsr()


def _addr_width(length: int) -> int:
    """Qubits needed to address ``length`` items (0 for a single item)."""
    return max(0, int(length) - 1).bit_length()


def digitise_values(values, bits: int, rounding: Rounding = "nearest") -> np.ndarray:
    r"""Reduce the precision of values $|a|\leq 1$ to ``bits`` binary digits.

    Rounds to multiples of $1/D$ with $D=2^{\text{bits}}$. ``rounding="floor"`` is Eq. 16 of
    arXiv:2610.27915, $a\mapsto\lfloor aD\rfloor/D$. The default ``"nearest"`` rounds to the
    nearest multiple instead: it halves the worst-case error and, unlike the floor, does not shift
    all values downwards. That shift can move a small eigenvalue of a nearly singular matrix
    through zero and flip the sign of a linear-system solution. Real and imaginary parts are
    digitised separately.

    Parameters
    ----------
    values : array_like
        Real or complex values.
    bits : int
        Number of binary digits $d$ after the binary point.
    rounding : {"nearest", "floor"}
        Default is ``"nearest"`` (unbiased). Pass ``"floor"`` to reproduce Eq. 16 of the paper.

    Returns
    -------
    numpy.ndarray
        The digitised values.

    """
    if rounding not in ("floor", "nearest"):
        raise ValueError(f"rounding must be 'floor' or 'nearest', got {rounding!r}")
    if int(bits) < 0:
        raise ValueError(f"bits must be non-negative, got {bits!r}")
    scale = float(1 << int(bits))
    op = np.floor if rounding == "floor" else np.round
    arr = np.asarray(values)
    if np.iscomplexobj(arr):
        return op(arr.real * scale) / scale + 1j * (op(arr.imag * scale) / scale)
    return op(arr * scale) / scale


def bin_values(values, width: float) -> np.ndarray:
    r"""Merge nearby values into non-overlapping relative bins (the binning of Sec. 4.6, Ref. [18]).

    Positive and negative values are treated separately. Starting from the smallest magnitude $m$,
    every value with magnitude up to $m(1+w)/(1-w)$ joins the bin, and all values of a bin are
    replaced by their mean. ``width`` $=w$ is the relative half-width of a bin (the paper's
    smoothing factor $s_f$, e.g. $w=0.0025$ for $\pm 0.25\%$). Real and imaginary parts are
    binned separately.

    Parameters
    ----------
    values : array_like
        Real or complex values.
    width : float
        Relative half-width $w\in[0,1)$.

    Returns
    -------
    numpy.ndarray
        The binned values.

    """
    arr = np.asarray(values)
    if np.iscomplexobj(arr):
        return bin_values(arr.real, width) + 1j * bin_values(arr.imag, width)
    if not 0.0 <= width < 1.0:
        raise ValueError(f"width must be in [0, 1), got {width!r}")
    out = np.array(arr, dtype=float, copy=True)
    ratio = (1.0 + width) / (1.0 - width)
    for sign in (1.0, -1.0):
        idx = np.flatnonzero(sign * out > 0)
        idx = idx[np.argsort(sign * out[idx], kind="stable")]
        mags = sign * out[idx]
        t = 0
        while t < len(idx):
            hi = mags[t] * ratio * (1.0 + 1e-15)
            u = int(np.searchsorted(mags, hi, side="right"))
            u = max(u, t + 1)
            out[idx[t:u]] = sign * mags[t:u].mean()
            t = u
    return out


def rcm_reorder(A):
    r"""Reverse Cuthill-McKee reordering to reduce the bandwidth of a matrix (Sec. 3.4).

    Returns the symmetrically permuted matrix $PAP^T$ and the permutation. RCM is applied to the
    pattern of $|A|+|A|^T$, so non-symmetric matrices are supported (the paper uses $(A+A^T)/2$;
    taking absolute values first avoids losing pattern entries where $a_{ij}=-a_{ji}$). A smaller
    bandwidth shrinks the offset register of the ``"offset"`` addressing and the list of offsets
    of the ``"offset_list"`` addressing; the subnormalisation $\alpha$ does not change.

    To solve $Ax=b$ with the reordered matrix, solve $(PAP^T)y=Pb$, i.e. ``A_perm @ y = b[perm]``,
    and recover ``x[perm] = y``.

    Parameters
    ----------
    A : array_like or scipy sparse matrix
        Square matrix.

    Returns
    -------
    A_perm : same type as ``A``
        The reordered matrix ``A[perm][:, perm]``.
    perm : numpy.ndarray
        The permutation.

    """
    sparse_in = issparse(A)
    A_csr = csr_array(A)
    if A_csr.ndim != _MATRIX_NDIM or A_csr.shape[0] != A_csr.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {A_csr.shape}")
    pattern = abs(A_csr)
    pattern = csr_array(pattern + pattern.T)
    perm = reverse_cuthill_mckee(pattern, symmetric_mode=True)
    if sparse_in:
        return A.tocsr()[perm][:, perm], perm
    arr = np.asarray(A)
    return arr[np.ix_(perm, perm)], perm


def _greedy_layers(rows: np.ndarray, cols: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Assign each entry to the first 1-sparse matrix whose row and column are still free.

    Visiting entries in ``order`` and putting each into the lowest-index matrix that admits it
    produces exactly the matrices of the paper's sequential search (fill matrix 0 in one sweep,
    then matrix 1 from the remaining entries, ...): by induction, the entries placed before a
    given entry into matrix k are the same in both procedures. Bitmasks of the matrices that
    already use a row or column make every step O(1).
    """
    row_used: dict[int, int] = {}
    col_used: dict[int, int] = {}
    layer = np.empty(len(order), dtype=np.int64)
    for t in order:
        r, c = int(rows[t]), int(cols[t])
        used = row_used.get(r, 0) | col_used.get(c, 0)
        k = (~used & (used + 1)).bit_length() - 1
        bit = 1 << k
        row_used[r] = row_used.get(r, 0) | bit
        col_used[c] = col_used.get(c, 0) | bit
        layer[t] = k
    return layer


def decompose_one_sparse(  # noqa: PLR0912, PLR0913, PLR0915
    A,
    method: DecompositionMethod = "max",
    *,
    max_matrices: int | None = None,
    digits: int | None = None,
    rounding: Rounding = "nearest",
    bin_width: float | None = None,
) -> OneSparseDecomposition:
    r"""Decompose a square matrix into a sum of 1-sparse matrices (arXiv:2610.27915, Sec. 2.5).

    A matrix is 1-sparse if it has at most one nonzero entry in every row and every column.
    The decomposition $A=\sum_{k=0}^{S-1}A_k$ determines the subnormalisation
    $\alpha=\sum_k\|A_k\|_{\max}$ of
    :ref:`from_array(method="one_sparse") <BlockEncoding.from_array-one_sparse>`. The entries are
    distributed greedily:

    * ``"max"`` (default, max-search): entries sorted by decreasing $|a_{ij}|$; each 1-sparse
      matrix collects the largest entries that still fit. The matrices come out in decreasing
      max-norm, which hides small entries behind large ones and generally gives the lowest
      $\alpha$.
    * ``"row"`` (row-search): entries in row-major (CSR) order, no sorting.
    * ``"rowmax"`` (rowmax-search): row-major order, each row sorted by decreasing $|a_{ij}|$.

    Parameters
    ----------
    A : array_like or scipy sparse matrix
        Square real or complex matrix. A size that is not a power of two is zero-padded.
    method : {"max", "row", "rowmax"}
        The search heuristic. Default is ``"max"``.
    max_matrices : int, optional
        Keep only the first ``max_matrices`` 1-sparse matrices. With max-search these are the
        ones with the largest entries, so this truncates the smallest entries of $A$.
    digits : int, optional
        Digitise the normalised entries $a=A^{(k)}_{ij}/\beta_k$ to ``digits`` binary digits
        (Eq. 16 up to the rounding, see :func:`digitise_values`). This bounds the number of distinct values, and
        so the rotations of ``rotations="list"``, by $2^{\text{digits}+1}+1$.
    rounding : {"nearest", "floor"}
        Rounding of the digitisation. Default is ``"nearest"`` (unbiased, half the worst-case
        error). ``"floor"`` reproduces Eq. 16 of the paper, but lowers every entry, a systematic
        shift that can move a small eigenvalue of a nearly singular matrix through zero.
    bin_width : float, optional
        Bin the normalised entries with relative half-width ``bin_width`` (see :func:`bin_values`).

    Returns
    -------
    OneSparseDecomposition
        The decomposition. ``decomposition.to_sparse()`` is the matrix that is actually encoded.

    Examples
    --------
    The 1D Laplacian splits into its diagonal and two 1-sparse off-diagonal matrices:

    >>> import numpy as np
    >>> from qrisp.block_encodings import decompose_one_sparse
    >>> A = 2 * np.eye(8) - np.eye(8, k=1) - np.eye(8, k=-1)
    >>> dec = decompose_one_sparse(A)
    >>> dec.S, dec.alpha, dec.offsets
    (3, 4.0, (-1, 0, 1))

    """
    if method not in ("max", "row", "rowmax"):
        raise ValueError(f"Unknown decomposition method {method!r}; use 'max', 'row' or 'rowmax'")
    if max_matrices is not None and int(max_matrices) < 1:
        raise ValueError(f"max_matrices must be a positive integer, got {max_matrices!r}")

    coo = coo_array(A)
    if coo.ndim != _MATRIX_NDIM or coo.shape[0] != coo.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {coo.shape}")
    coo.sum_duplicates()
    coo.eliminate_zeros()
    rows, cols, vals = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data
    if not np.all(np.isfinite(vals)):
        raise ValueError("The matrix contains non-finite entries")
    if len(vals) == 0:
        raise ValueError("The matrix is zero")
    if not np.iscomplexobj(vals):
        vals = vals.astype(np.float64)

    n = max(1, _addr_width(coo.shape[0]))
    N = 1 << n

    mags = np.abs(vals)
    if method == "max":
        order = np.lexsort((cols, rows, -mags))
    elif method == "row":
        order = np.lexsort((cols, rows))
    else:
        order = np.lexsort((cols, -mags, rows))

    layer = _greedy_layers(rows, cols, order)
    S = int(layer.max()) + 1
    if max_matrices is not None and S > int(max_matrices):
        keep = layer < int(max_matrices)
        rows, cols, vals, layer, mags = rows[keep], cols[keep], vals[keep], layer[keep], mags[keep]
        S = int(max_matrices)

    beta = np.zeros(S)
    np.maximum.at(beta, layer, mags)
    a = vals / beta[layer]

    if digits is not None or bin_width is not None:
        if digits is not None:
            a = digitise_values(a, digits, rounding)
        if bin_width is not None:
            a = bin_values(a, bin_width)
        if np.iscomplexobj(a):
            mag = np.abs(a)
            a = np.where(mag > 1.0, a / np.maximum(mag, 1.0), a)
        else:
            a = np.clip(a, -1.0, 1.0)
        nonzero = a != 0
        if not np.any(nonzero):
            raise ValueError("All matrix entries vanished after digitisation/binning")
        rows, cols, layer, a = rows[nonzero], cols[nonzero], layer[nonzero], a[nonzero]
        # Drop matrices that became empty and re-tighten beta_k (binning can lower the maximum).
        old_beta = beta
        kept_layers, layer = np.unique(layer, return_inverse=True)
        beta_scaled = np.zeros(len(kept_layers))
        np.maximum.at(beta_scaled, layer, np.abs(a))
        beta = old_beta[kept_layers] * beta_scaled
        a = a / beta_scaled[layer]
        S = len(beta)

    if not np.iscomplexobj(a) or not np.any(np.imag(a)):
        a = np.real(a).astype(np.float64)
        entries = tuple((int(k), int(i), int(j), float(v)) for k, i, j, v in zip(layer, rows, cols, a))
    else:
        entries = tuple((int(k), int(i), int(j), complex(v)) for k, i, j, v in zip(layer, rows, cols, a))
    order = sorted(range(len(entries)), key=lambda t: (entries[t][0], entries[t][2]))
    entries = tuple(entries[t] for t in order)
    return OneSparseDecomposition(N=N, n=n, beta=np.asarray(beta, dtype=np.float64), entries=entries)

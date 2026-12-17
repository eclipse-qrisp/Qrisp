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

"""Builds a BlockEncoding of a matrix with FABLE (Camps & Van Beeumen, 2022)."""

from typing import Optional

import jax.numpy as jnp
import numpy as np
from scipy.linalg import hadamard
from scipy.sparse import issparse

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array.pauli import MatrixType
from qrisp.core import QuantumVariable
from qrisp.core.gate_application_functions import cx, h, ry, rz, swap
from qrisp.environments import conjugate, control
from qrisp.jasp import jrange, qache
from qrisp.qtypes import QuantumBool


def build_from_fable(
    cls: type[BlockEncoding],
    A: MatrixType,
    *,
    threshold: float = 0.0,
    scale: Optional[float] = None,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding of a matrix using FABLE (Fast Approximate BLock-Encoding).

    FABLE (`Camps & Van Beeumen, 2022 <https://arxiv.org/abs/2205.00081>`_) block-encodes an
    arbitrary (real or complex) $N\times N$ matrix $A$, $N=2^n$, with $n+1$ ancilla qubits:
    a flag qubit $a$ and a row register $r$. The circuit is

    .. math::

        U_A = (H^{\otimes n}_r)\,\mathrm{SWAP}_{r,s}\,O_A\,(H^{\otimes n}_r),
        \qquad
        O_A\ket{0}_a\ket{i}_r\ket{j}_s = \left(\frac{a_{ij}}{\gamma}\ket{0}
        + \sqrt{1-\frac{|a_{ij}|^2}{\gamma^2}}\ket{1}\right)\ket{i}_r\ket{j}_s,

    where $\gamma$ is the ``scale``. The oracle $O_A$ is a uniformly controlled $R_y$ rotation
    with angles $2\arccos(a_{ij}/\gamma)$, followed (for complex data) by a uniformly
    controlled $R_z$ rotation with angles $-2\arg(a_{ij})$. Each is implemented by $N^2$
    single-qubit rotations and $N^2$ CNOT gates (Gray-code construction).

    Compression: the rotation angles of the circuit are the Walsh-Hadamard transform
    $\hat\theta$ of the oracle angles. All rotations with $|\hat\theta_k|\leq\delta$
    (``threshold``) are removed, and the CNOT gates between the remaining rotations are merged.
    This yields an approximate block-encoding.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : ndarray | csr_array | csr_matrix
        2-D array of shape ``(N, N)`` for a power of two ``N >= 2``.
    threshold : float, optional
        Compression threshold $\delta\geq 0$ on the Walsh-domain full rotation angles.
        The default is 0 (exact block-encoding; use a small value such as ``1e-12`` to prune
        floating-point zeros on structured matrices).
    scale : float, optional
        Scale $\gamma$ with $\gamma\geq\max_{ij}|a_{ij}|$. The default is $\max_{ij}|a_{ij}|$,
        which maximizes the success probability.

    Returns
    -------
    BlockEncoding
        A BlockEncoding of $A$ with subnormalization $\alpha = N\gamma$.

    Raises
    ------
    ValueError
        If ``A`` is not square, its size is not a power of two, it is zero or contains non-finite
        entries, ``threshold`` is negative, or ``scale`` is invalid.

    Notes
    -----
    - **Normalization**: $\alpha = N\gamma$. For ``threshold`` $=\delta>0$ and real data, the
      encoded matrix $\alpha\tilde A$ satisfies $\|A - \alpha\tilde A\|_2\leq\frac{1}{2}\gamma N^3\delta$
      up to third order in $\delta$ (Theorem 2 in the paper, adjusted for full rotation angles).
      In practice the error is typically orders of magnitude smaller.
    - **Ancillas**: $n+1$ qubits. **Gates**: at most $N^2$ $R_y$ ($+N^2$ $R_z$ for complex data)
      rotations and as many CNOT gates, $2n$ Hadamard gates and $n$ SWAP gates.

    Examples
    --------
    **Applying the block-encoding.** Block-encode a real $4\times 4$ matrix and apply it to
    $\ket{0}$. After post-selection, the operand holds the normalized first column of $A$.

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> A = np.array([[0.2, -0.5, 0.0, 0.3],
    ...               [0.4,  0.1, 0.6, 0.0],
    ...               [0.0, -0.3, 0.2, 0.5],
    ...               [0.7,  0.0, 0.1, -0.2]])
    >>> BE = BlockEncoding.from_array(A, method="fable")
    >>> print(BE.alpha)  # N * max|a_ij| = 4 * 0.7
    2.8
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return BE.apply_rus(lambda: QuantumFloat(2))()
    >>>
    >>> res = main()
    >>> print(res)  # doctest: +SKIP
    {3.0: 0.7101449091797282, 1.0: 0.2318840726562175, 0.0: 0.05797101816405437}
    >>> probs = A[:, 0] ** 2 / np.sum(A[:, 0] ** 2)
    >>> np.allclose([res.get(i, 0.0) for i in range(4)], probs)
    True

    **Compression.** Smooth matrices have few large Walsh-domain angles, so a small ``threshold``
    removes most rotations. For a $16\times 16$ Gaussian kernel matrix (256 rotations without
    compression; 4 angles of this symmetric matrix vanish exactly):

    >>> N = 16
    >>> i, j = np.indices((N, N))
    >>> K = np.exp(-((i - j) / 4) ** 2)
    >>> for threshold in [0, 1e-3, 1e-2, 5e-2]:
    ...     BE_K = BlockEncoding.from_array(K, method="fable", threshold=threshold)
    ...     print(threshold, BE_K.resources(QuantumFloat(4))["gate counts"]["ry"])
    0 252
    0.001 108
    0.01 72
    0.05 32

    **Composition.** FABLE block-encodings support all :ref:`BlockEncoding` operations. For instance,
    ``BE @ BE`` block-encodes $A^2$ (with subnormalization $\alpha^2$):

    >>> BE2 = BE @ BE
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return BE2.apply_rus(lambda: QuantumFloat(2))()
    >>>
    >>> res2 = main()
    >>> print(res2)  # doctest: +SKIP
    {2.0: 0.7578796179682301, 1.0: 0.20630377484084853, 0.0: 0.03581660719092137}
    >>> A2 = A @ A
    >>> probs2 = A2[:, 0] ** 2 / np.sum(A2[:, 0] ** 2)
    >>> np.allclose([res2.get(i, 0.0) for i in range(4)], probs2)
    True

    """
    A, _, _ = _validate(A, threshold)
    A_dense = A.toarray() if issparse(A) else A
    return _fable_core(cls, A_dense, threshold, scale, hadamard_system=False)


# ---------------------------------------------------------------------------
# Shared classical helpers
# ---------------------------------------------------------------------------


def _validate(A: MatrixType, threshold: float):
    """Validate that ``A`` is a finite square power-of-two matrix (N >= 2) and ``threshold >= 0``."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(f"threshold must be finite and >= 0, but got {threshold}.")
    if not issparse(A):
        A = np.asarray(A)
    N = A.shape[0] if A.ndim > 0 else 0
    if A.shape != (N, N):
        raise ValueError(f"Array must be square (N, N), but got shape {A.shape}.")
    if N <= 1 or N & (N - 1):
        raise ValueError(f"Size N={N} must be a power of two greater than or equal to 2.")
    data = A.data if issparse(A) else A
    if not np.all(np.isfinite(data)):
        raise ValueError("The matrix to be block-encoded must contain only finite entries.")
    return A, N, N.bit_length() - 1


def _is_real(A) -> bool:
    """Whether ``A`` is real up to rounding: imaginary parts below ``1e-12 * max|A|`` are treated as zero."""
    if np.isrealobj(A):
        return True
    data = A.data if issparse(A) else A
    return data.size == 0 or float(np.max(np.abs(np.imag(data)))) <= 1e-12 * float(np.max(np.abs(data)))


def _inv_gray(g: np.ndarray) -> np.ndarray:
    """Inverse Gray code: returns ``k`` such that ``k ^ (k >> 1) == g``."""
    k = g.copy()
    shift = 1
    while np.any(shifted := k >> shift):
        k ^= shifted
        shift <<= 1
    return k


def _ucr_program(walsh_angles: np.ndarray, threshold: float):
    r"""Gray-code circuit of a uniformly controlled rotation from dense Walsh-domain angles in O(N^2)."""
    gray = np.arange(len(walsh_angles), dtype=np.int64)
    gray ^= gray >> 1
    keep = np.abs(walsh_angles[gray]) > threshold
    masks, angles = gray[keep], walsh_angles[gray][keep]
    return angles, np.append(masks, 0) ^ np.insert(masks, 0, 0)


def _ucr_program_sparse(masks: np.ndarray, angles: np.ndarray, threshold: float):
    r"""Gray-code circuit of a uniformly controlled rotation from sparse ``(masks, angles)`` in O(nnz log nnz)."""
    keep = np.abs(angles) > threshold
    masks = np.asarray(masks, dtype=np.int64)[keep]
    angles = np.asarray(angles, dtype=np.float64)[keep]
    if len(masks) > 1:
        order = np.argsort(_inv_gray(masks))
        masks, angles = masks[order], angles[order]
    return angles, np.append(masks, 0) ^ np.insert(masks, 0, 0)


# ---------------------------------------------------------------------------
# Shared quantum primitives (static + Jasp)
# ---------------------------------------------------------------------------


def _apply_ucr(rotation, program, controls: list, target) -> None:
    """Apply a uniformly controlled ``rotation`` (``ry`` or ``rz``) in both static and Jasp modes."""
    angles, cnot_masks = program
    if len(angles) == 0:
        return

    angles_j, masks_j = jnp.asarray(angles), jnp.asarray(cnot_masks)
    for t in jrange(len(angles)):
        for b in range(len(controls)):
            with control((masks_j[t] >> b) & 1 == 1):
                cx(controls[b], target)
        rotation(angles_j[t], target)

    final_mask = int(cnot_masks[-1])
    for b in range(len(controls)):
        if (final_mask >> b) & 1:
            cx(controls[b], target)


def _make_block_encoding(cls, alpha: float, n: int, oracle, hadamard_system: bool = False) -> BlockEncoding:
    r"""BlockEncoding with unitary $H_r\,\mathrm{SWAP}_{r,s}\,O_A\,H_r$, optionally conjugated by $H^{\otimes n}_s$."""

    @qache
    def unitary(flag, row, system):
        sys_reg = [system[i] for i in range(n)]
        row_q = [row[i] for i in range(n)]
        controls = row_q + sys_reg
        with conjugate(h)(controls if hadamard_system else row):
            for rotation, program in oracle:
                _apply_ucr(rotation, program, controls, flag[0])
            for i in range(n):
                swap(row_q[i], sys_reg[i])

    return cls(alpha, [QuantumBool().template(), QuantumVariable(n).template()], unitary)


def _fable_core(
    cls, A_dense: np.ndarray, threshold: float, scale: Optional[float], *, hadamard_system: bool
) -> BlockEncoding:
    """Core FABLE/S-FABLE builder assuming ``A_dense`` is already validated as finite (N, N)."""
    N = A_dense.shape[0]
    n = N.bit_length() - 1
    max_abs = float(np.max(np.abs(A_dense)))
    if max_abs == 0:
        raise ValueError("The matrix to be block-encoded is zero.")
    gamma = max_abs if scale is None else float(scale)
    if not np.isfinite(gamma) or max_abs > gamma * (1 + 1e-12):
        raise ValueError(f"scale must be finite and >= the largest entry magnitude {max_abs}, but got {scale}.")

    M = A_dense / gamma
    if _is_real(M):
        oracle = [(ry, 2 * np.arccos(np.clip(np.real(M), -1, 1)))]
    else:
        oracle = [(ry, 2 * np.arccos(np.clip(np.abs(M), 0, 1))), (rz, -2 * np.angle(M))]

    # Walsh-domain angles hat(theta)_{p + N*q} = (H theta H)_{pq} / N^2
    H = hadamard(N, dtype=float)
    oracle = [(rot, _ucr_program((H @ theta @ H).flatten(order="F") / M.size, threshold)) for rot, theta in oracle]
    return _make_block_encoding(cls, N * gamma, n, oracle, hadamard_system=hadamard_system)

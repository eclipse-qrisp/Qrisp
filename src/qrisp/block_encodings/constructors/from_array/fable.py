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

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard

import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix, issparse

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.core import QuantumVariable
from qrisp.core.gate_application_functions import cx, h, ry, rz, swap
from qrisp.environments import conjugate, custom_control, invert
from qrisp.jasp import check_for_tracing_mode, jrange, qache
from qrisp.qtypes import QuantumBool

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import jax
    import numpy.typing as npt
    from scipy.sparse import sparray, spmatrix

    from qrisp.circuit import Qubit

    _FloatArray = npt.NDArray[np.float64] | jax.Array
    _IntArray = npt.NDArray[np.int32] | jax.Array


def build_from_fable(
    cls: type[BlockEncoding],
    A: npt.ArrayLike | sparray | spmatrix,
    *,
    threshold: float = 0.0,
    scale: float | None = None,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding of a matrix using FABLE (Fast Approximate BLock-Encoding).

    FABLE (`Camps & Van Beeumen, 2022 <https://arxiv.org/abs/2205.00081>`_) block-encodes an
    arbitrary real or complex $N\times N$ matrix $A$ ($N=2^n$).
    It is exact by default (``threshold=0``) and best suited for **dense or structured**
    matrices (e.g., smooth kernels, Toeplitz, or symmetric matrices).

    Setting a small ``threshold > 0`` prunes small contributions in the encoding, trading a
    small approximation error for substantially fewer gates on smooth or structured matrices.
    For unstructured sparse matrices, prefer
    :ref:`"sfable" <BlockEncoding.from_array-sfable>` or
    :ref:`"lsfable" <BlockEncoding.from_array-lsfable>`.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : array_like | scipy.sparse array or matrix
        2-D array of shape ``(N, N)`` for a power of two ``N >= 2``.
    threshold : float, optional
        Approximation threshold $\delta\geq 0$ trading accuracy for lower resource cost (larger
        values prune more rotation angles). Default is ``0.0`` (exact block-encoding; use a tiny
        value like ``1e-12`` to prune floating-point zeros on structured matrices).
    scale : float, optional
        Scaling factor $\gamma\geq\max_{ij}|a_{ij}|$ controlling the subnormalization
        $\alpha = N\gamma$. Defaults to $\max_{ij}|a_{ij}|$, which maximizes the success
        probability.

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
    - **Algorithm details:** Using a flag qubit $a$ and an $n$-qubit row variable $r$, the
      algorithm implements

      .. math::

          U_A = (H^{\otimes n}_r)\,\mathrm{SWAP}_{r,s}\,O_A\,(H^{\otimes n}_r),
          \qquad
          O_A\ket{0}_a\ket{i}_r\ket{j}_s = \left(\frac{a_{ij}}{\gamma}\ket{0}
          + \sqrt{1-\frac{|a_{ij}|^2}{\gamma^2}}\ket{1}\right)\ket{i}_r\ket{j}_s.

      For real data, $O_A$ is a uniformly controlled $R_y$ rotation with angles
      $2\arccos(a_{ij}/\gamma)$. For complex data, it applies a uniformly controlled $R_y$
      with angles $2\arccos(|a_{ij}|/\gamma)$ followed by a uniformly controlled $R_z$ with
      angles $-2\arg(a_{ij})$.
    - **Compression:** Rotation angles in the Gray-code decomposition are the Walsh-Hadamard
      transform $\hat\theta$ of the oracle angles. Rotations with $|\hat\theta_k|\leq\delta$
      are dropped and adjacent CNOTs are cancelled by parity. For real data, the encoded matrix
      $\alpha\tilde A$ satisfies $\|A - \alpha\tilde A\|_2\leq\frac{1}{2}\gamma N^3\delta$ up
      to third order in $\delta$ (Theorem 2 of the paper, adjusted for full rotation angles);
      in practice the error is typically orders of magnitude smaller.
    - **Resources:** $n+1$ ancilla qubits; at most $N^2$ $R_y$ rotations ($+N^2$ $R_z$ for complex
      data), as many CNOT gates, $2n$ Hadamard gates, and $n$ SWAP gates.
      When controlled, the oracle $O_A$ uses only single-qubit rotations and CNOTs.
    - **Normalization:** $\alpha = N\gamma$, defaulting to $\alpha = N \max|a_{ij}|$.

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
    removes most rotations. For a $16\times 16$ Gaussian kernel matrix (256 rotations in general;
    128 vanish identically because this matrix is centrosymmetric):

    >>> N = 16
    >>> i, j = np.indices((N, N))
    >>> K = np.exp(-((i - j) / 4) ** 2)
    >>> for threshold in [0, 1e-3, 1e-2, 5e-2]:
    ...     BE_K = BlockEncoding.from_array(K, method="fable", threshold=threshold)
    ...     print(threshold, BE_K.resources(QuantumFloat(4))["gate counts"]["ry"])
    0 128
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
    A_dense = A.toarray() if _is_sparse(A) else np.asarray(A)
    return _fable_core(cls, A_dense, threshold, scale, hadamard_system=False)


# ---------------------------------------------------------------------------
# Shared classical helpers
# ---------------------------------------------------------------------------


def _is_sparse(A: Any) -> TypeGuard[csr_matrix]:
    """Return whether ``A`` is a SciPy sparse matrix (narrowed for static type checkers)."""
    return bool(issparse(A))


def _validate(
    A: npt.ArrayLike | sparray | spmatrix, threshold: float
) -> tuple[npt.NDArray[Any] | csr_matrix, int, int]:
    """Validate that ``A`` is a finite square power-of-two matrix (N >= 2) and ``threshold >= 0``."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(f"threshold must be finite and >= 0, but got {threshold}.")
    if not _is_sparse(A):
        A = np.asarray(A)
    if A.shape is None or len(A.shape) == 0 or A.shape != (A.shape[0], A.shape[0]):
        raise ValueError(f"Array must be square (N, N), but got shape {A.shape}.")
    N = int(A.shape[0])
    if N <= 1 or N & (N - 1):
        raise ValueError(f"Size N={N} must be a power of two greater than or equal to 2.")
    data = A.data if _is_sparse(A) else np.asarray(A)
    if not np.all(np.isfinite(data)):
        raise ValueError("The matrix to be block-encoded must contain only finite entries.")
    return A, N, N.bit_length() - 1


def _is_real(A) -> bool:
    """Whether ``A`` is real up to rounding: imaginary parts below ``1e-12 * max|A|`` are treated as zero."""
    if np.isrealobj(A):
        return True
    data = A.data if _is_sparse(A) else np.asarray(A)
    return data.size == 0 or float(np.max(np.abs(np.imag(data)))) <= 1e-12 * float(np.max(np.abs(data)))


def _fwht(values: np.ndarray) -> np.ndarray:
    """Compute the unnormalized 1-D Fast Walsh-Hadamard Transform in O(m log m)."""
    dtype = np.complex128 if np.iscomplexobj(values) else np.float64
    x = np.asarray(values, dtype=dtype)
    m = x.size
    step = 1
    while step < m:
        x = x.reshape(-1, 2, step)
        u, v = x[:, 0, :], x[:, 1, :]
        x = np.stack([u + v, u - v], axis=1)
        step <<= 1
    return x.reshape(m)


def _expand_cnot_masks(cnot_masks: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Expand an array of ``n``-bit CNOT masks into flat ``(ctrls, offsets)`` arrays."""
    bits = (cnot_masks[:, None] >> np.arange(n)) & 1
    ctrls = np.broadcast_to(np.arange(n, dtype=np.int32), bits.shape)[bits.astype(bool)]
    offsets = np.concatenate(([0], np.cumsum(bits.sum(axis=1)))).astype(np.int32)
    return ctrls, offsets


def _inv_gray(g: np.ndarray) -> np.ndarray:
    """Inverse Gray code: returns ``k`` such that ``k ^ (k >> 1) == g``."""
    k = g.copy()
    shift = 1
    while np.any(shifted := k >> shift):
        k ^= shifted
        shift <<= 1
    return k


class _UCRProgram(NamedTuple):
    """Pre-expanded Gray-code UCR schedule split across ``row`` and ``system`` variables."""

    angles: _FloatArray
    row_ctrls: _IntArray
    row_offsets: _IntArray
    sys_ctrls: _IntArray
    sys_offsets: _IntArray


def _build_ucr_schedule(masks: np.ndarray, angles: np.ndarray, n: int) -> _UCRProgram:
    """Build a :class:`_UCRProgram` from kept Gray masks."""
    if len(angles) == 0:
        empty = np.empty(0, dtype=np.int32)
        zero = np.zeros(1, dtype=np.int32)
        return _UCRProgram(np.empty(0, dtype=np.float64), empty, zero, empty, zero)
    cnot_masks = np.append(masks, 0) ^ np.insert(masks, 0, 0)
    row_ctrls, row_offsets = _expand_cnot_masks(cnot_masks & ((1 << n) - 1), n)
    sys_ctrls, sys_offsets = _expand_cnot_masks(cnot_masks >> n, n)
    return _UCRProgram(angles, row_ctrls, row_offsets, sys_ctrls, sys_offsets)


def _ucr_program(walsh_angles: np.ndarray, threshold: float, n: int) -> _UCRProgram:
    r"""Gray-code schedule for a uniformly controlled rotation from dense Walsh-domain angles in O(N^2)."""
    gray = np.arange(len(walsh_angles), dtype=np.int64)
    gray ^= gray >> 1
    keep = np.abs(walsh_angles[gray]) > threshold
    return _build_ucr_schedule(gray[keep], walsh_angles[gray][keep], n)


def _ucr_program_sparse(masks: np.ndarray, angles: np.ndarray, threshold: float, n: int) -> _UCRProgram:
    r"""Gray-code schedule for a uniformly controlled rotation from sparse ``(masks, angles)`` in O(nnz log nnz)."""
    keep = np.abs(angles) > threshold
    masks = np.asarray(masks, dtype=np.int64)[keep]
    angles = np.asarray(angles, dtype=np.float64)[keep]
    if len(masks) > 1:
        order = np.argsort(_inv_gray(masks))
        masks, angles = masks[order], angles[order]
    return _build_ucr_schedule(masks, angles, n)


# ---------------------------------------------------------------------------
# Shared quantum primitives (static + Jasp)
# ---------------------------------------------------------------------------


@custom_control
def _ucr_kernel(  # noqa: PLR0913, PLR0917
    rotation: Callable[[Any, Qubit], Any],
    program: _UCRProgram,
    row: QuantumVariable,
    system: QuantumVariable,
    target: Qubit,
    ctrl: Qubit | None = None,
) -> None:
    """Apply a closed-parity UCR over ``(row, system)`` using only rotations and CNOTs when controlled."""
    r = int(program.angles.shape[0])

    def _cx_segment(i: Any) -> None:
        # CNOTs within a segment share the target and commute, so order is irrelevant
        # (and each segment is self-inverse, which invert(_forward) relies on).
        rs = program.row_offsets[i]
        for j in jrange(program.row_offsets[i + 1] - rs):
            cx(row[program.row_ctrls[rs + j]], target)
        ss = program.sys_offsets[i]
        for j in jrange(program.sys_offsets[i + 1] - ss):
            cx(system[program.sys_ctrls[ss + j]], target)

    def _forward(scale: float) -> None:
        for i in jrange(r):
            _cx_segment(i)
            rotation(scale * program.angles[i], target)

    if ctrl is None:
        _forward(1.0)
        _cx_segment(r)  # closing segment restores the CNOT parity
        return

    # Controlled path: F(0.5) -> cx(ctrl, target) -> F†(0.5) -> cx(ctrl, target).
    _forward(0.5)
    cx(ctrl, target)
    with invert():
        _forward(0.5)
    cx(ctrl, target)


def _apply_ucr_program(
    rotation: Callable[[Any, Qubit], Any],
    program: _UCRProgram,
    row: QuantumVariable,
    system: QuantumVariable,
    target: Qubit,
) -> None:
    """Apply a uniformly controlled ``rotation`` (``ry`` or ``rz``) program in both static and Jasp modes."""
    if int(program.angles.shape[0]) == 0:
        return

    # Keep index tables as NumPy arrays outside tracing to avoid per-iteration JAX dispatch overhead.
    xp = jnp if check_for_tracing_mode() else np
    xp_program = _UCRProgram(*(xp.asarray(arr) for arr in program))
    _ucr_kernel(rotation, xp_program, row, system, target)


def _make_block_encoding(
    cls,
    alpha: float,
    n: int,
    oracle: Sequence[tuple[Callable[[Any, Qubit], Any], _UCRProgram]],
    hadamard_system: bool = False,
) -> BlockEncoding:
    r"""BlockEncoding with unitary $H_r\,\mathrm{SWAP}_{r,s}\,O_A\,H_r$, optionally conjugated by $H^{\otimes n}_s$."""

    @qache
    def unitary(flag, row, system):
        h_targets = [row[i] for i in range(n)] + [system[i] for i in range(n)] if hadamard_system else row
        with conjugate(h)(h_targets):
            for rotation, program in oracle:
                _apply_ucr_program(rotation, program, row, system, flag[0])
            for i in jrange(n):
                swap(row[i], system[i])

    return cls(alpha, [QuantumBool().template(), QuantumVariable(n).template()], unitary)


def _fable_core(
    cls, A_dense: np.ndarray, threshold: float, scale: float | None, *, hadamard_system: bool
) -> BlockEncoding:
    """Core FABLE/S-FABLE builder assuming ``A_dense`` is already validated as finite (N, N)."""
    N = A_dense.shape[0]
    n = N.bit_length() - 1
    # Promote low-precision matrices (e.g. float16) before computing norm/trig angles.
    A_dense = np.asarray(A_dense, dtype=np.complex128 if np.iscomplexobj(A_dense) else np.float64)
    max_abs = float(np.max(np.abs(A_dense)))
    if max_abs == 0:
        raise ValueError("The matrix to be block-encoded is zero.")
    gamma = max_abs if scale is None else float(scale)
    if not np.isfinite(gamma) or max_abs > gamma * (1 + 1e-12):
        raise ValueError(f"scale must be finite and >= the largest entry magnitude {max_abs}, but got {scale}.")

    M = A_dense / gamma
    if _is_real(M):
        angle_layers = [(ry, 2 * np.arccos(np.clip(np.real(M), -1, 1)))]
    else:
        angle_layers = [(ry, 2 * np.arccos(np.clip(np.abs(M), 0, 1))), (rz, -2 * np.angle(M))]

    # Walsh-domain angles hat(theta)_{p + N*q} = (H theta H)_{pq} / N^2 via 1-D FWHT in O(N^2 log N).
    oracle = [
        (rot, _ucr_program(_fwht(theta.flatten(order="F")) / M.size, threshold, n)) for rot, theta in angle_layers
    ]
    return _make_block_encoding(cls, N * gamma, n, oracle, hadamard_system=hadamard_system)

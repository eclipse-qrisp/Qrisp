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
from qrisp.block_encodings.constructors.from_array import MatrixType
from qrisp.core import QuantumVariable
from qrisp.core.gate_application_functions import cx, h, ry, rz, swap
from qrisp.environments import conjugate, control
from qrisp.jasp import jrange, qache
from qrisp.qtypes import QuantumBool


def build_from_fable(
    cls: type[BlockEncoding],
    A: MatrixType,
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
    threshold : float
        Compression threshold $\delta\geq 0$ on the Walsh-domain rotation angles.
        The default is 0 (exact block-encoding, only vanishing rotations are removed).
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
        If ``A`` is not square, its size is not a power of two, it is zero, or ``scale`` is too small.

    Notes
    -----
    - **Normalization**: $\alpha = N\gamma$. For ``threshold`` $=\delta>0$ and real data, the
      encoded matrix $\alpha\tilde A$ satisfies $\|A - \alpha\tilde A\|_2\leq\gamma N^3\delta$
      up to third order in $\delta$ (Theorem 2 in the paper). In practice the error is
      typically orders of magnitude smaller.
    - **Ancillas**: $n+1$ qubits. **Gates**: at most $N^2$ $R_y$ ($+N^2$ $R_z$ for complex data)
      rotations and as many CNOT gates, $2n$ Hadamard gates and $n$ SWAP gates.

    Examples
    --------
    Block-encode a random real $4\times 4$ matrix and apply it to $\ket{0}$.

    ::

        import numpy as np
        from qrisp import *
        from qrisp.block_encodings import BlockEncoding

        A = np.array([[0.2, -0.5, 0.0, 0.3],
                      [0.4,  0.1, 0.6, 0.0],
                      [0.0, -0.3, 0.2, 0.5],
                      [0.7,  0.0, 0.1, -0.2]])

        BE = BlockEncoding.from_fable(A)

        @terminal_sampling
        def main():
            return BE.apply_rus(lambda: QuantumFloat(2))()

        print(main())
        # {3.0: 0.7101449091797282, 1.0: 0.2318840726562175, 0.0: 0.05797101816405437}

        # Compare with the classical result: the first column of A, normalized
        print(A[:, 0]**2 / np.sum(A[:, 0]**2))
        # [0.05797101 0.23188406 0.         0.71014493]

    Compression: rotations with small Walsh-domain angles are removed.

    ::

        print(BE.resources(QuantumFloat(2))["gate counts"]["ry"])
        # 16
        BE_c = BlockEncoding.from_fable(A, threshold=0.05)
        print(BE_c.resources(QuantumFloat(2))["gate counts"]["ry"])
        # 14

    """
    return _fable(cls, A, threshold, scale)


def _fable(
    cls, A: MatrixType, threshold: float, scale: Optional[float], hadamard_system: bool = False
) -> BlockEncoding:
    r"""FABLE block-encoding of ``A``; ``hadamard_system`` conjugates it by $H^{\otimes n}$ on the system (S-FABLE)."""
    N = A.shape[0]
    if A.shape != (N, N):
        raise ValueError(f"Array must be square (N, N), but got {A.shape}.")
    if N <= 1 or N & (N - 1):
        raise ValueError(f"Size N={N} must be a power of two greater than or equal to 2.")
    n = N.bit_length() - 1
    A = A.toarray() if issparse(A) else np.asarray(A)
    max_abs = np.max(np.abs(A))
    if max_abs == 0:
        raise ValueError("The matrix to be block-encoded is zero.")
    gamma = max_abs if scale is None else scale
    if max_abs > gamma * (1 + 1e-12):
        raise ValueError(f"scale must be >= the largest entry magnitude {max_abs}, but got {scale}.")
    M = A / gamma

    # Oracle angles theta[i, j] for control value c = i + N*j: R_y(2 arccos m_ij), plus R_z(-2 arg m_ij) if complex
    if not _is_real(M):
        oracle = [(ry, 2 * np.arccos(np.clip(np.abs(M), 0, 1))), (rz, -2 * np.angle(M))]
    else:
        oracle = [(ry, 2 * np.arccos(np.clip(np.real(M), -1, 1)))]

    # Walsh-domain angles hat(theta)_{p + N*q} = (H theta H)_{pq} / N^2 (H: unnormalized Hadamard matrix)
    H = hadamard(A.shape[0])
    oracle = [(rot, _ucr_program((H @ theta @ H).flatten(order="F") / M.size, threshold)) for rot, theta in oracle]
    return _fable_block_encoding(cls, A.shape[0] * gamma, n, oracle, hadamard_system)


def _is_real(A: np.ndarray) -> bool:
    """Whether ``A`` is real up to rounding: imaginary parts below ``1e-12 * max|A|`` are treated as zero."""
    return np.max(np.abs(np.imag(A))) <= 1e-12 * np.max(np.abs(A))


def _ucr_program(walsh_angles: np.ndarray, threshold: float):
    r"""Gray-code circuit of a uniformly controlled rotation, given its Walsh-domain angles.

    A uniformly controlled rotation $R(\theta_c)$ with $\theta_c = \sum_w \hat\theta_w (-1)^{w\cdot c}$
    is a product of rotations $R(\hat\theta_w)$, each conjugated by the CNOTs from the control bits
    set in the mask $w$ (since $XR(\theta)X = R(-\theta)$). In Gray-code order of the masks, only the
    CNOTs on the bits in which consecutive masks differ are needed. Rotations with
    $|\hat\theta_w|\leq$ ``threshold`` are dropped (FABLE compression).

    Returns the rotation angles in application order and ``cnot_masks``: ``cnot_masks[t]`` selects the
    control bits whose CNOTs precede rotation ``t``, the last entry those after the last rotation.
    """
    gray = np.arange(len(walsh_angles))
    gray ^= gray >> 1
    keep = np.abs(walsh_angles[gray]) > threshold
    masks, angles = gray[keep], walsh_angles[gray][keep]
    return angles, np.append(masks, 0) ^ np.insert(masks, 0, 0)


def _apply_ucr(rotation, program, controls: list, target) -> None:
    """Apply a uniformly controlled ``rotation`` (``ry`` or ``rz``) returned by :func:`_ucr_program`.

    ``controls[b]`` is the qubit of control bit ``b``.
    """
    angles, cnot_masks = program
    if len(angles) > 0:
        angles_j, masks_j = jnp.asarray(angles), jnp.asarray(cnot_masks)
        for t in jrange(len(angles)):
            for b in range(len(controls)):
                with control((masks_j[t] >> b) & 1 == 1):
                    cx(controls[b], target)
            rotation(angles_j[t], target)
    for b in range(len(controls)):
        if (int(cnot_masks[-1]) >> b) & 1:
            cx(controls[b], target)


def _fable_block_encoding(cls, alpha: float, n: int, oracle, hadamard_system: bool = False) -> BlockEncoding:
    r"""BlockEncoding with unitary $H_r\,\mathrm{SWAP}_{r,s}\,O_A\,H_r$.

    ``oracle`` is the list of ``(rotation, program)`` pairs of the uniformly controlled rotations of $O_A$.
    With ``hadamard_system``, the unitary is conjugated by $H^{\otimes n}$ on the system register
    (S-FABLE and LS-FABLE).
    """

    @qache
    def unitary(flag, row, system):
        system_qubits = [system[i] for i in range(n)]
        controls = [row[i] for i in range(n)] + system_qubits
        if hadamard_system:
            h(system_qubits)
        with conjugate(h)(row):
            for rotation, program in oracle:
                _apply_ucr(rotation, program, controls, flag[0])
            for i in range(n):
                swap(row[i], system_qubits[i])
        if hadamard_system:
            h(system_qubits)

    return cls(alpha, [QuantumBool().template(), QuantumVariable(n).template()], unitary)

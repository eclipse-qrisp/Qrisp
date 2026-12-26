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

"""Builds a BlockEncoding from a dense or sparse 2-D array via Pauli decomposition."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix, issparse

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_operator import build_from_operator
from qrisp.operators import QubitOperator

if TYPE_CHECKING:
    import numpy.typing as npt
    from scipy.sparse import sparray, spmatrix


def build_from_pauli(cls: type[BlockEncoding], A: npt.ArrayLike | sparray | spmatrix) -> BlockEncoding:
    r"""Constructs a BlockEncoding from a 2-D array via Pauli decomposition.

    Decomposes an arbitrary real or complex $N \times N$ matrix $A$ ($N = 2^n$) into a linear
    combination of Pauli strings $A = \sum_i \alpha_i P_i$ and builds an exact LCU
    block-encoding.

    It works well for matrices with relatively few Pauli terms compared to $N^2$ (such as
    structured Hamiltonians, where the term count grows polynomially in $n$). For general
    dense or unstructured sparse matrices where the Pauli expansion has many terms, consider
    :ref:`"fable" <BlockEncoding.from_array-fable>`,
    :ref:`"sfable" <BlockEncoding.from_array-sfable>`, or
    :ref:`"lsfable" <BlockEncoding.from_array-lsfable>`.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : array_like | scipy.sparse array or matrix
        2-D array of shape ``(N, N)`` for a power of two ``N``.

    Returns
    -------
    BlockEncoding
        A BlockEncoding representing the matrix $A$.

    Raises
    ------
    ValueError
        If ``A`` is not a 2-D square matrix.
    ValueError
        If the dimension of ``A`` is not a power of two.

    Notes
    -----
    - Block encoding based on Pauli decomposition $A=\sum_i \alpha_i P_i$ where $\alpha_i \in \mathbb{C}$ are
      coefficients and $P_i$ are Pauli strings. Each coefficient's phase is absorbed into the corresponding
      Pauli unitary so that the LCU uses real non-negative weights $|\alpha_i|$.
    - If $A$ is Hermitian (all Pauli coefficients are real up to numerical precision), the resulting
      :class:`BlockEncoding` has ``is_hermitian=True``; otherwise ``is_hermitian=False``.
    - For non-Hermitian $A$, transformations based on qubitization (such as :meth:`~BlockEncoding.poly` and
      :meth:`~BlockEncoding.sim`) act on the Hermitian part $(A + A^{\dagger})/2$ with an additional ancilla and
      larger normalization $\alpha$; pass ``0.5 * (A + A.conj().T)`` explicitly if only the Hermitian part is needed.
    - **Normalization**: The block-encoding normalization factor is $\alpha = \sum_i |\alpha_i|$.

    Examples
    --------
    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> A = np.array([[0, 1, 0, 1],
    ...               [1, 0, 0, 0],
    ...               [0, 0, 1, 0],
    ...               [1, 0, 0, 0]])
    >>> B = BlockEncoding.from_array(A, method="pauli")
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return B.apply_rus(lambda: QuantumFloat(2))()
    >>>
    >>> res = main()
    >>> print(res)  # doctest: +SKIP
    {1.0: 0.5, 3.0: 0.5}
    >>> sorted(res)
    [1.0, 3.0]
    >>> np.allclose(list(res.values()), 0.5)
    True

    """
    A_norm = A if isinstance(A, csr_matrix) else csr_matrix(A) if issparse(A) else np.asarray(A)
    shape = A_norm.shape
    N = shape[0] if shape is not None and len(shape) > 0 else 0
    # 1. Check if the array is 2D and square
    if shape != (N, N):
        raise ValueError(f"Array must be square (N, N), but got {shape}.")

    # 2. Check if N is a power of two
    if not (N > 0 and (N & (N - 1)) == 0):
        raise ValueError(f"Size N={N} must be a power of two.")

    op = QubitOperator.from_matrix(A_norm, reverse_endianness=True)
    return build_from_operator(cls, op)

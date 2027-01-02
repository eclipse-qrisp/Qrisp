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

"""Builds a BlockEncoding of a shifted identity matrix (non-periodic or periodic) with ones on a chosen diagonal."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from qrisp.alg_primitives.arithmetic.adders.gidney_adder import gidney_adder
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.environments import invert
from qrisp.jasp import check_for_tracing_mode, qache
from qrisp.qtypes import QuantumBool


def build_from_eye(
    cls: type[BlockEncoding],
    diagonal_index: int = 0,
    *,
    periodic: bool = False,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding of a 2-D array with ones on a chosen diagonal and zeros elsewhere.

    For an $n$-qubit operand ($N = 2^n$), ``diagonal_index = k`` encodes the shift operator:

    - **Non-periodic** (``periodic=False``, default): $\ket{j} \mapsto \ket{j - k}$ for
      $0 \le j - k < N$ (and $0$ outside $[0, N - 1]$), matching ``np.eye(N, k=diagonal_index)``.
    - **Periodic / circular** (``periodic=True``): $\ket{j} \mapsto \ket{(j - k) \bmod N}$,
      implementing a unitary circular shift.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    diagonal_index : int, optional
        Index of the diagonal to set to one: ``0`` (the default) refers to the main diagonal,
        a positive value refers to an upper diagonal, and a negative value to a lower diagonal.
    periodic : bool, optional
        Whether the diagonal wraps around at the matrix boundaries. If ``False`` (default),
        entries beyond the matrix boundary are omitted. If ``True``, the diagonal wraps
        around periodically to the opposite side of the matrix.

    Returns
    -------
    BlockEncoding
        A BlockEncoding with normalization $\alpha = 1$ representing the diagonal shift matrix.

    Raises
    ------
    TypeError
        If ``diagonal_index`` is not an integer, or if ``periodic`` is not a ``bool``.
    ValueError
        If ``periodic=False`` and ``diagonal_index`` lies outside the matrix dimensions
        when applied (i.e., ``abs(diagonal_index) >= N`` for an $N \times N$ matrix).

    Examples
    --------
    Construct a shifted identity matrix and apply it to an input state via :ref:`RUS`:

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, prepare, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> A = np.eye(4, k=1)
    >>> print(A)
    [[0. 1. 0. 0.]
     [0. 0. 1. 0.]
     [0. 0. 0. 1.]
     [0. 0. 0. 0.]]
    >>>
    >>> v = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2)
    >>> def operand_prep():
    ...     qf = QuantumFloat(2)
    ...     prepare(qf, v)
    ...     return qf
    >>>
    >>> BE = BlockEncoding.from_eye(diagonal_index=1)
    >>> @terminal_sampling
    ... def main():
    ...     return BE.apply_rus(operand_prep)()
    >>>
    >>> res = main()
    >>> print(res)  # doctest: +SKIP
    {0.0: 1.0}
    >>> w = A @ v
    >>> np.allclose([res.get(k, 0.0) for k in range(A.shape[0])], w**2 / np.sum(w**2))
    True

    Setting ``periodic=True`` wraps the diagonal around at the matrix boundaries:

    >>> from scipy.linalg import circulant
    >>> A_circ = circulant([0.0, 0.0, 0.0, 1.0])
    >>> print(A_circ)
    [[0. 1. 0. 0.]
     [0. 0. 1. 0.]
     [0. 0. 0. 1.]
     [1. 0. 0. 0.]]
    >>>
    >>> BE_circ = BlockEncoding.from_eye(diagonal_index=1, periodic=True)
    >>> @terminal_sampling
    ... def main_circ():
    ...     return BE_circ.apply_rus(operand_prep)()
    >>>
    >>> res_circ = main_circ()
    >>> print(res_circ)  # doctest: +SKIP
    {0.0: 0.5, 3.0: 0.5}
    >>> w_circ = A_circ @ v
    >>> np.allclose([res_circ.get(k, 0.0) for k in range(A_circ.shape[0])], w_circ**2 / np.sum(w_circ**2))
    True

    """
    if isinstance(diagonal_index, (bool, np.bool_)) or not isinstance(diagonal_index, Integral):
        raise TypeError(f"Expected 'diagonal_index' to be an integer, got {type(diagonal_index).__name__}.")
    if not isinstance(periodic, bool):
        raise TypeError(f"Expected 'periodic' to be a bool, got {type(periodic).__name__}.")

    k = int(diagonal_index)
    if k == 0:
        return cls(1, [], lambda operand: None, is_hermitian=True)

    shift = -k
    if periodic:

        @qache
        def unitary_periodic(operand):
            if shift > 0:
                gidney_adder(shift, operand)
            else:
                with invert():
                    gidney_adder(-shift, operand)

        return cls(1, [], unitary_periodic)

    max_abs = abs(k)

    @qache
    def unitary_toeplitz(anc, operand):
        if not check_for_tracing_mode() and (1 << operand.size) <= max_abs:
            raise ValueError(f"Diagonal index {k} is out of bounds for matrix dimension {1 << operand.size}.")
        # Append anc as an extra MSB so one (n + 1)-bit semi-classical addition computes both
        # (operand - k) mod 2^n and the exact overflow/underflow flag in anc.
        ext = operand[:] + anc[:]
        if shift > 0:
            gidney_adder(shift, ext)
        else:
            with invert():
                gidney_adder(-shift, ext)

    return cls(1, [QuantumBool().template()], unitary_toeplitz)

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
    - **Periodic / cyclic** (``periodic=True``): $\ket{j} \mapsto \ket{(j - k) \bmod N}$,
      implementing a unitary cyclic shift with zero persistent ancillas.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    diagonal_index : int, optional
        Index of the diagonal to set to one: ``0`` (the default) refers to the main diagonal,
        a positive value refers to an upper diagonal, and a negative value to a lower diagonal.
    periodic : bool, optional
        If ``False`` (default), out-of-bounds shifts truncate to zero using a single overflow
        ancilla qubit. If ``True``, shifts wrap around modulo $2^n$ with zero ancilla qubits.

    Returns
    -------
    BlockEncoding
        A BlockEncoding with normalization $\alpha = 1$ representing the diagonal shift matrix.

    Raises
    ------
    TypeError
        If ``diagonal_index`` is not an integer (or is a ``bool``), or if ``periodic`` is not a ``bool``.
    ValueError
        If ``periodic=False`` and the block-encoding is applied in static mode to an $n$-qubit
        operand with $2^n < |\text{diagonal\_index}|$.

    Examples
    --------
    >>> import numpy as np
    >>> from qrisp import QuantumFloat, cx, h, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> # diagonal_index = 0: ones on the main diagonal
    >>> BE1 = BlockEncoding.from_eye(diagonal_index=0)
    >>>
    >>> # diagonal_index = -2: ones on the second lower subdiagonal
    >>> # (non-cyclic) shift |x> -> |x+2>
    >>> BE2 = BlockEncoding.from_eye(diagonal_index=-2)
    >>> BE3 = BE1.kron(BE2)
    >>>
    >>> def operand_prep():
    ...     operand1 = QuantumFloat(3)
    ...     operand2 = QuantumFloat(3)
    ...     h(operand1)
    ...     cx(operand1, operand2)
    ...     return operand1, operand2
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     operand1, operand2 = BE3.apply_rus(operand_prep)()
    ...     return operand1, operand2
    >>>
    >>> res = main()
    >>> print(res)  # doctest: +SKIP
    {(0.0, 2.0): 0.16666666666666666, (1.0, 3.0): 0.16666666666666666,
     (2.0, 4.0): 0.16666666666666666, (3.0, 5.0): 0.16666666666666666,
     (4.0, 6.0): 0.16666666666666666, (5.0, 7.0): 0.16666666666666666}
    >>> sorted(res)
    [(0.0, 2.0), (1.0, 3.0), (2.0, 4.0), (3.0, 5.0), (4.0, 6.0), (5.0, 7.0)]
    >>> np.allclose(list(res.values()), 1 / 6)
    True

    With ``periodic=True``, shifts wrap around modulo $2^n$ using zero persistent ancillas:

    >>> BE_cyc = BlockEncoding.from_eye(diagonal_index=1, periodic=True)
    >>> BE_cyc.num_ancs
    0
    >>> @terminal_sampling
    ... def main_cyc():
    ...     return BE_cyc.apply_rus(lambda: QuantumFloat(2))()
    >>>
    >>> main_cyc()
    {3.0: 1.0}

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
        if not check_for_tracing_mode() and (1 << operand.size) < max_abs:
            raise ValueError(
                f"Operand dimension 2^{operand.size} = {1 << operand.size} is smaller than "
                f"diagonal_index magnitude {max_abs}."
            )
        # Append anc as an extra MSB so one (n + 1)-bit semi-classical addition computes both
        # (operand - k) mod 2^n and the exact overflow/underflow flag in anc.
        ext = operand[:] + anc[:]
        if shift > 0:
            gidney_adder(shift, ext)
        else:
            with invert():
                gidney_adder(-shift, ext)

    return cls(1, [QuantumBool().template()], unitary_toeplitz)

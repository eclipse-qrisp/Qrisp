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

"""Dispatches BlockEncoding.from_array to matrix block-encoding methods."""

from collections.abc import Callable
from typing import Any, Literal

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array.fable import build_from_fable
from qrisp.block_encodings.constructors.from_array.lsfable import build_from_lsfable
from qrisp.block_encodings.constructors.from_array.pauli import MatrixType, build_from_pauli
from qrisp.block_encodings.constructors.from_array.sfable import build_from_sfable

ArrayMethod = Literal["auto", "pauli", "fable", "sfable", "lsfable"]

_ARRAY_METHODS: dict[str, Callable[..., BlockEncoding]] = {
    "pauli": build_from_pauli,
    "fable": build_from_fable,
    "sfable": build_from_sfable,
    "lsfable": build_from_lsfable,
}


def _resolve_auto_method(A: MatrixType) -> str:
    """Select the default block-encoding method for ``A`` (currently Pauli decomposition)."""
    return "pauli"


def build_from_array(
    cls: type[BlockEncoding],
    A: MatrixType,
    method: ArrayMethod = "auto",
    **kwargs: Any,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding from a 2-D array.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : ndarray | csr_array | csr_matrix
        2-D array representing the matrix to block-encode. Exact shape, dtype,
        and structural requirements depend on the chosen ``method``.
    method : {"auto", "pauli", "fable", "sfable", "lsfable"}, optional
        The block-encoding method to use. Default is ``"auto"``, which currently
        selects Pauli decomposition (``"pauli"``). Available methods:

        - ``"auto"``: Automatically selects a block-encoding method
          (currently :ref:`"pauli" <BlockEncoding.from_array-pauli>`).
        - :ref:`"pauli" <BlockEncoding.from_array-pauli>`: Pauli decomposition via LCU
          (encodes the Hermitian part $(A + A^{\dagger})/2$).
        - :ref:`"fable" <BlockEncoding.from_array-fable>`: Fast Approximate BLock-Encoding (FABLE).
        - :ref:`"sfable" <BlockEncoding.from_array-sfable>`: Sparse FABLE (S-FABLE).
        - :ref:`"lsfable" <BlockEncoding.from_array-lsfable>`: Lazy Sparse FABLE (LS-FABLE).

    **kwargs
        Additional method-specific keyword arguments forwarded to the selected
        method. Click on a method above for its supported parameters and details.

    Returns
    -------
    BlockEncoding
        A BlockEncoding of ``A`` constructed with the selected method.

    Raises
    ------
    ValueError
        If ``method`` is not recognized, or if ``A`` or any method-specific
        option is invalid for the selected method.
    TypeError
        If an unsupported keyword argument is passed for the selected method.

    Examples
    --------
    Construct a block-encoding using the default method (Pauli decomposition):

    ::

        import numpy as np
        from qrisp.block_encodings import BlockEncoding

        A = np.array([[0, 1, 0, 1],
                      [1, 0, 0, 0],
                      [0, 0, 1, 0],
                      [1, 0, 0, 0]])
        B = BlockEncoding.from_array(A)

    Construct a block-encoding of a general (possibly non-Hermitian) matrix using
    FABLE with optional Walsh-domain compression:

    ::

        B_fable = BlockEncoding.from_array(A, method="fable", threshold=1e-2)

    """
    selected = _resolve_auto_method(A) if method == "auto" else method
    builder = _ARRAY_METHODS.get(selected)
    if builder is None:
        valid = ", ".join(repr(m) for m in ("auto", *_ARRAY_METHODS))
        raise ValueError(f"Unknown block-encoding method {method!r}. Expected one of: {valid}.")
    return builder(cls, A, **kwargs)

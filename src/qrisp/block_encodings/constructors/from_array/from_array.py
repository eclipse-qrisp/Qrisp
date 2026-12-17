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

import inspect
from collections.abc import Callable
from typing import Any, Literal

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array.dictionary import build_from_dictionary
from qrisp.block_encodings.constructors.from_array.pauli import MatrixType, build_from_pauli

ArrayMethod = Literal["auto", "pauli", "dictionary"]

_ARRAY_METHODS: dict[str, Callable[..., BlockEncoding]] = {
    "pauli": build_from_pauli,
    "dictionary": build_from_dictionary,
}


def _resolve_auto_method(A: MatrixType) -> str:
    """Select the default block-encoding method for ``A`` (currently Pauli decomposition)."""
    return "pauli"


def _validate_method_kwargs(
    method: str,
    builder: Callable[..., BlockEncoding],
    kwargs: dict[str, Any],
) -> None:
    """Validate that ``kwargs`` are accepted by ``builder`` and raise a user-facing TypeError otherwise."""
    if not kwargs:
        return
    params = list(inspect.signature(builder).parameters.values())
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return
    # Skip leading (cls, A) positional arguments and inspect method-specific options.
    allowed = {
        p.name
        for p in params[2:]
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    unexpected = sorted(set(kwargs) - allowed)
    if unexpected:
        bad = ", ".join(repr(k) for k in unexpected)
        supported = ", ".join(repr(k) for k in sorted(allowed)) if allowed else "none"
        raise TypeError(
            f"BlockEncoding.from_array(..., method={method!r}) got unexpected keyword argument(s): "
            f"{bad}. Supported method-specific options: {supported}."
        )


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
    method : {"auto", "pauli", "dictionary"}, optional
        The block-encoding method to use. Default is ``"auto"``, which currently
        selects Pauli decomposition (``"pauli"``). Available methods:

        - ``"auto"``: Automatically selects a block-encoding method
          (currently :ref:`"pauli" <BlockEncoding.from_array-pauli>`).
        - :ref:`"pauli" <BlockEncoding.from_array-pauli>`: Pauli decomposition via LCU
          (supports Hermitian and non-Hermitian matrices).
        - :ref:`"dictionary" <BlockEncoding.from_array-dictionary>`: Dictionary-based
          block-encoding for sparse matrices with repeated values.

    **kwargs
        Additional method-specific keyword arguments forwarded to the selected
        method. Click on a method above or in the table below for its supported
        parameters and details.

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

    Notes
    -----
    Comparison of available methods for an $N \times N$ matrix $A$ ($n = \lceil \log_2 N \rceil$):

    .. list-table::
       :header-rows: 1
       :widths: 14 30 20 14 22

       * - Method
         - Supported Matrices
         - Normalization $\alpha$
         - Ancillas
         - Key Parameters
       * - :ref:`"pauli" <BlockEncoding.from_array-pauli>`
         - Arbitrary real or complex, $N = 2^n$ (dense or sparse)
         - $\sum_i |\alpha_i|$ (Pauli $\ell_1$-norm)
         - $\lceil \log_2 M \rceil$
         - —
       * - :ref:`"dictionary" <BlockEncoding.from_array-dictionary>`
         - Sparse real or complex, any $N \ge 2$ (few distinct values)
         - $\sum_{l=0}^{s_0-1} |A_l|$
         - $m + n + 1$
         - ``lookup``, ``decimals``, ``hermitian``

    Here $M$ denotes the number of nonzero Pauli terms in the decomposition of
    $A$, $s_0$ the number of dictionary data items, and $m = \lceil \log_2 s_0 \rceil$.

    Examples
    --------
    Construct a block-encoding using the default method (Pauli decomposition):

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> A = np.array([[0, 1, 0, 1],
    ...               [1, 0, 0, 0],
    ...               [0, 0, 1, 0],
    ...               [1, 0, 0, 0]])
    >>> B = BlockEncoding.from_array(A)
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

    Construct a dictionary-based block-encoding of a sparse matrix:

    >>> B_dict = BlockEncoding.from_array(A, method="dictionary")
    >>> B_dict.alpha
    2.0

    """
    selected = _resolve_auto_method(A) if method == "auto" else method
    builder = _ARRAY_METHODS.get(selected)
    if builder is None:
        valid = ", ".join(repr(m) for m in ("auto", *_ARRAY_METHODS))
        raise ValueError(f"Unknown block-encoding method {method!r}. Expected one of: {valid}.")
    _validate_method_kwargs(selected, builder, kwargs)
    return builder(cls, A, **kwargs)


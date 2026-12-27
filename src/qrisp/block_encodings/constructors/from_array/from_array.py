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

"""Dispatches BlockEncoding.from_array to matrix block-encoding methods."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.sparse import coo_matrix, issparse

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array.fable import build_from_fable
from qrisp.block_encodings.constructors.from_array.lsfable import build_from_lsfable
from qrisp.block_encodings.constructors.from_array.pauli import build_from_pauli
from qrisp.block_encodings.constructors.from_array.sfable import build_from_sfable

if TYPE_CHECKING:
    import numpy.typing as npt
    from scipy.sparse import sparray, spmatrix

ArrayMethod = Literal["pauli", "fable", "sfable", "lsfable"]

_ARRAY_METHODS: dict[str, Callable[..., BlockEncoding]] = {
    "pauli": build_from_pauli,
    "fable": build_from_fable,
    "sfable": build_from_sfable,
    "lsfable": build_from_lsfable,
}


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


def _normalize_and_validate(A: npt.ArrayLike | sparray | spmatrix) -> npt.NDArray[Any] | coo_matrix:
    """Normalize input to an ``ndarray`` or ``coo_matrix`` and validate shared matrix preconditions."""
    if issparse(A):
        shape = getattr(A, "shape", None)
        if shape is None or len(shape) == 0 or shape != (shape[0], shape[0]):
            raise ValueError(f"Array must be square (N, N), but got shape {shape}.")
        A_norm: npt.NDArray[Any] | coo_matrix = coo_matrix(A, copy=True)
        A_norm.sum_duplicates()
        data = A_norm.data
    else:
        A_norm = np.asarray(A)
        shape = A_norm.shape
        if len(shape) == 0 or shape != (shape[0], shape[0]):
            raise ValueError(f"Array must be square (N, N), but got shape {shape}.")
        data = A_norm

    N = int(shape[0])
    # Require power-of-two size instead of zero-padding so future support for native
    # arbitrary-shape (incl. non-square) block encodings won't be a breaking change.
    if N <= 1 or N & (N - 1):
        raise ValueError(f"Size N={N} must be a power of two greater than or equal to 2.")
    if not np.all(np.isfinite(data)):
        raise ValueError("The matrix to be block-encoded must contain only finite entries.")
    if data.size == 0 or np.all(data == 0):
        raise ValueError("The matrix to be block-encoded is zero.")
    return A_norm


def build_from_array(
    cls: type[BlockEncoding],
    A: npt.ArrayLike | sparray | spmatrix,
    method: ArrayMethod = "pauli",
    **kwargs: Any,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding from a 2-D array.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : array_like | scipy.sparse array or matrix
        2-D square matrix of shape ``(N, N)`` with power-of-two ``N >= 2``, finite entries,
        and at least one nonzero entry. Additional dtype or structural requirements depend
        on the chosen ``method``.
    method : {"pauli", "fable", "sfable", "lsfable"}, optional
        The block-encoding method to use. Default is ``"pauli"``. Available methods:

        - :ref:`"pauli" <BlockEncoding.from_array-pauli>`: LCU via Pauli decomposition.
        - :ref:`"fable" <BlockEncoding.from_array-fable>`: Fast Approximate BLock-Encoding (FABLE).
        - :ref:`"sfable" <BlockEncoding.from_array-sfable>`: Sparse FABLE (S-FABLE).
        - :ref:`"lsfable" <BlockEncoding.from_array-lsfable>`: Lazy Sparse FABLE (LS-FABLE).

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
        If ``method`` is not recognized, if ``A`` is not a 2-D square matrix of
        power-of-two size ``N >= 2``, if ``A`` is zero or contains non-finite
        entries, or if any method-specific constraint or option is invalid
        (see the documentation of the selected method).
    TypeError
        If an unsupported keyword argument is passed for the selected method.

    Notes
    -----
    Comparison of available methods for an $N \times N$ matrix $A$ ($N = 2^n$):

    .. list-table::
       :header-rows: 1
       :widths: 12 30 22 14 22

       * - Method
         - Supported Matrices
         - Normalization $\alpha$
         - Ancillas
         - Key Parameters
       * - :ref:`"pauli" <BlockEncoding.from_array-pauli>`
         - Arbitrary real or complex (dense or sparse)
         - $\sum_i |\alpha_i|$ (Pauli $\ell_1$-norm)
         - $\lceil \log_2 M \rceil$
         - —
       * - :ref:`"fable" <BlockEncoding.from_array-fable>`
         - Arbitrary real or complex (dense or structured)
         - $N\gamma$ (default $\max_{ij} |a_{ij}|$)
         - $n + 1$
         - ``threshold``, ``scale``
       * - :ref:`"sfable" <BlockEncoding.from_array-sfable>`
         - Unstructured sparse, real or complex
         - $N\gamma$ (default $\max_{ij} |\hat{a}_{ij}|$)
         - $n + 1$
         - ``threshold``, ``scale``
       * - :ref:`"lsfable" <BlockEncoding.from_array-lsfable>`
         - Unstructured sparse, real (approximate)
         - $N\gamma$ (auto-scaled to $\leq 1\%$ error)
         - $n + 1$
         - ``threshold``, ``scale``

    Here $M$ denotes the number of nonzero Pauli terms in the decomposition of
    $A$, and $\hat{A} = H^{\otimes n} A H^{\otimes n}$.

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

    Construct a block-encoding of a matrix using FABLE with optional
    Walsh-domain compression:

    >>> B_fable = BlockEncoding.from_array(A, method="fable", threshold=1e-2)
    >>> B_fable.alpha
    4.0

    """
    builder = _ARRAY_METHODS.get(method)
    if builder is None:
        valid = ", ".join(repr(m) for m in _ARRAY_METHODS)
        raise ValueError(f"Unknown block-encoding method {method!r}. Expected one of: {valid}.")
    _validate_method_kwargs(method, builder, kwargs)
    return builder(cls, _normalize_and_validate(A), **kwargs)

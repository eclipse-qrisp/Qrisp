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

"""Implements arithmetic operators and factories for block encodings."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import numpy as np
from jax.typing import ArrayLike

from qrisp.block_encodings.block_encoding_base import BlockEncoding, _LCUTerm, _ProductMethod
from qrisp.block_encodings.block_encoding_linear_combination import LinearCombinationBlockEncoding
from qrisp.block_encodings.block_encoding_product import ProductBlockEncoding
from qrisp.typing import NDArrayLike, ScalarLike


# Attached as methods on BlockEncoding in block_encoding.py; noqa: D417 omits self/cls from docstrings.
def build_linear_combination(  # noqa: D417
    cls,
    block_encodings: Sequence[BlockEncoding],
    coefficients: Sequence[ScalarLike | jax.Array] | NDArrayLike | None = None,
) -> BlockEncoding:
    r"""Returns a BlockEncoding of a linear combination of operators.

    This method implements the linear combination $\sum_i\alpha_iA_i$ via the LCU
    (Linear Combination of Unitaries) framework, where $A_i$ are
    the operators encoded by the respective instances, and $\alpha_i$ are scalar,
    potentially complex coefficients.

    Hermiticity is only retained for real coefficients: a complex coefficient makes
    the combination non-Hermitian even when every $A_i$ is Hermitian.

    Equivalently, block-encoded operators can also be combined via ``+``, ``-`` and scalar multiplication.

    Parameters
    ----------
    block_encodings : Sequence[BlockEncoding]
        Block-encodings of operators acting on the same operands.
    coefficients : Sequence[ScalarLike | jax.Array] | NDArrayLike, optional
        Coefficients multiplying the encoded operators. Defaults to one
        for every block-encoding.

    Returns
    -------
    BlockEncoding
        A block-encoding of the linear combination.

    Raises
    ------
    ValueError
        If no block-encodings are supplied, the coefficients are not a
        one-dimensional sequence of scalars, the coefficient count does
        not match, or operand counts differ.
    TypeError
        If an item is not a BlockEncoding.

    Examples
    --------
    Combine two block-encodings with coefficients ``[2.0, -1.0]``:

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Z
    >>>
    >>> BE1 = BlockEncoding.from_operator(X(0) * X(1))
    >>> BE2 = BlockEncoding.from_operator(Z(0) + Z(1))
    >>> BE = BlockEncoding.linear_combination([BE1, BE2], coefficients=[2.0, -1.0])
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return BE.apply_rus(lambda: QuantumFloat(2))()
    >>>
    >>> res = main()
    >>> print(res)  # doctest: +SKIP
    {0.0: 0.5, 3.0: 0.5}
    >>> sorted(res)
    [0.0, 3.0]
    >>> np.allclose(list(res.values()), 0.5)
    True

    """
    if coefficients is None:
        coefficients = [1] * len(block_encodings)
    elif not hasattr(coefficients, "__len__") or getattr(coefficients, "ndim", 1) != 1:
        raise ValueError("Expected the coefficients to be a one-dimensional sequence.")
    elif len(coefficients) != len(block_encodings):
        raise ValueError("The number of coefficients must match the number of block-encodings.")

    return cls._from_lcu_terms(list(zip(coefficients, block_encodings)))


def build_from_lcu_terms(cls, terms: Sequence[_LCUTerm]) -> BlockEncoding:
    """Build a linear-combination block encoding from weighted terms."""
    combination = LinearCombinationBlockEncoding(terms)
    if len(combination.terms) == 1:
        coefficient, block_encoding = combination.terms[0]
        if isinstance(coefficient, (int, float, complex, np.number)) and coefficient == 1:
            return block_encoding
    return combination


def build_product(  # noqa: D417
    cls,
    block_encodings: Sequence[BlockEncoding],
    *,
    method: _ProductMethod = "qubit_efficient",
) -> BlockEncoding:
    r"""Returns a BlockEncoding of the product of operators.

    This method implements the operator product $A_0 A_1 \cdots A_{k-1}$,
    where $A_i$ are the operators encoded by the respective instances.
    Equivalently, block-encoded operators can also be multiplied via ``@``.

    Parameters
    ----------
    block_encodings : Sequence[BlockEncoding]
        Block-encodings of operators in mathematical order, acting on the same
        operands.
    method : {"qubit_efficient", "separate"}, optional
        Unitary implementation method. ``"qubit_efficient"`` (default)
        lets factors share an ancilla workspace when it saves qubits;
        ``"separate"`` keeps distinct ancillas per factor (no extra gate
        overhead). *Experimental*: may be replaced by compiler-driven
        selection in a future release.

    Returns
    -------
    BlockEncoding
        A block-encoding of the operator product.

    Raises
    ------
    ValueError
        If no block-encodings are supplied, ``method`` is unknown, or operand
        counts differ.
    TypeError
        If an item is not a BlockEncoding.

    Examples
    --------
    Form the product of three block-encodings:

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>>
    >>> BE1 = BlockEncoding.from_operator(X(0) + Z(1))
    >>> BE2 = BlockEncoding.from_operator(Y(0) + Z(1))
    >>> BE3 = BlockEncoding.from_operator(Z(0))
    >>> BE = BlockEncoding.product([BE1, BE2, BE3])
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return BE.apply_rus(lambda: QuantumFloat(2))()
    >>>
    >>> res = main()
    >>> print(res)  # doctest: +SKIP
    {0.0: 0.5, 1.0: 0.5}
    >>> sorted(res)
    [0.0, 1.0]
    >>> np.allclose(list(res.values()), 0.5)
    True

    """
    product = ProductBlockEncoding(block_encodings, method=method)
    if len(product.factors) == 1:
        return product.factors[0]
    return product


def apply_add(self, other: BlockEncoding) -> BlockEncoding:  # noqa: D417
    r"""Returns a BlockEncoding of the sum of two operators.

    This method implements the addition $A + B$ via the LCU
    (Linear Combination of Unitaries) framework, where $A$ and $B$ are
    the operators encoded by the respective instances.

    Parameters
    ----------
    other : BlockEncoding
        The BlockEncoding instance to be added.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding instance representing the operator sum.

    Notes
    -----
    - Can only be used when both BlockEncodings have the same operand structure.
    - The ``+`` operator should be used sparingly, primarily to combine a few block encodings.
      For larger-scale polynomial transformations,
      Quantum Signal Processing (QSP) is the superior method.

    Examples
    --------
    Define two block-encodings and add them.

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>>
    >>> H1 = X(0) * X(1) + 0.2 * Y(0) * Y(1)
    >>> H2 = Z(0) * Z(1) + X(2)
    >>> H3 = H1 + H2
    >>>
    >>> BE1 = BlockEncoding.from_operator(H1)
    >>> BE2 = BlockEncoding.from_operator(H2)
    >>> BE3 = BlockEncoding.from_operator(H3)
    >>> BE_add = BE1 + BE2
    >>>
    >>> def operand_prep():
    ...     qv = QuantumFloat(3)
    ...     return qv
    >>>
    >>> @terminal_sampling
    ... def main(BE):
    ...     qv = BE.apply_rus(operand_prep)()
    ...     return qv
    >>>
    >>> res_be3 = main(BE3)
    >>> res_be_add = main(BE_add)
    >>> print("Result from BE of H1 + H2: ", res_be3)  # doctest: +SKIP
    Result from BE of H1 + H2:  {0: 0.37878788804466035, 4: 0.37878788804466035, 3: 0.24242422391067933}
    >>> print("Result from BE1 + BE2: ", res_be_add)  # doctest: +SKIP
    Result from BE1 + BE2:  {0: 0.37878789933341894, 4: 0.37878789933341894, 3: 0.24242420133316217}
    >>> sorted(res_be3) == sorted(res_be_add)
    True
    >>> np.allclose([res_be3[k] for k in sorted(res_be3)], [res_be_add[k] for k in sorted(res_be_add)])
    True

    """
    if not isinstance(other, BlockEncoding):
        return NotImplemented
    if getattr(other, "_lifts_static_operands", False) and not getattr(self, "_lifts_static_operands", False):
        return NotImplemented

    return type(self)._from_lcu_terms(self._get_lcu_terms() + other._get_lcu_terms())


def apply_sub(self, other: BlockEncoding) -> BlockEncoding:  # noqa: D417
    r"""Returns a BlockEncoding of the difference between two operators.

    This method implements the subtraction $A - B$ via the LCU
    (Linear Combination of Unitaries) framework, where $A$ and $B$ are
    the operators encoded by the respective instances.

    Parameters
    ----------
    other : BlockEncoding
        The BlockEncoding instance to be subtracted.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding representing the operator difference.

    Notes
    -----
    - Can only be used when both BlockEncodings have the same operand structure.
    - The ``-`` operator should be used sparingly, primarily to combine a few block encodings.
      For larger-scale polynomial transformations,
      Quantum Signal Processing (QSP) is the superior method.

    Examples
    --------
    Define two block-encodings and subtract them.

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>>
    >>> H1 = X(0) * X(1) + 0.2 * Y(0) * Y(1)
    >>> H2 = Z(0) * Z(1) + X(2)
    >>> H3 = H1 - H2
    >>>
    >>> BE1 = BlockEncoding.from_operator(H1)
    >>> BE2 = BlockEncoding.from_operator(H2)
    >>> BE3 = BlockEncoding.from_operator(H3)
    >>> BE_sub = BE1 - BE2
    >>>
    >>> def operand_prep():
    ...     qv = QuantumFloat(3)
    ...     return qv
    >>>
    >>> @terminal_sampling
    ... def main(BE):
    ...     qv = BE.apply_rus(operand_prep)()
    ...     return qv
    >>>
    >>> res_be3 = main(BE3)
    >>> res_be_sub = main(BE_sub)
    >>> print("Result from BE of H1 - H2: ", res_be3)  # doctest: +SKIP
    Result from BE of H1 - H2:  {0: 0.37878788804466035, 4: 0.37878788804466035, 3: 0.24242422391067933}
    >>> print("Result from BE1 - BE2: ", res_be_sub)  # doctest: +SKIP
    Result from BE1 - BE2:  {0: 0.37878789933341894, 4: 0.37878789933341894, 3: 0.24242420133316217}
    >>> sorted(res_be3) == sorted(res_be_sub)
    True
    >>> np.allclose([res_be3[k] for k in sorted(res_be3)], [res_be_sub[k] for k in sorted(res_be_sub)])
    True

    """
    if not isinstance(other, BlockEncoding):
        return NotImplemented
    if getattr(other, "_lifts_static_operands", False) and not getattr(self, "_lifts_static_operands", False):
        return NotImplemented

    other_terms = tuple((-coefficient, block_encoding) for coefficient, block_encoding in other._get_lcu_terms())
    return type(self)._from_lcu_terms(self._get_lcu_terms() + other_terms)


def apply_mul(self, other: "ArrayLike") -> BlockEncoding:  # noqa: D417
    r"""Returns a BlockEncoding of the scaled operator.

    This method implements the scalar multiplication $c \cdot A$, where $A$
    is the operator encoded by this instance and $c$ is the
    provided scalar.

    Parameters
    ----------
    other : ArrayLike
        The scalar scaling factor (coefficient) to apply. Can be a Python float,
        a JAX/NumPy scalar, or a 0-dimensional array.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding instance representing the scaled operator.

    Notes
    -----
    - Multiplying by a scalar $c$ encodes $cA$, multiplies the normalization by $|c|$,
      and applies the argument of $c$ as a phase.

    Examples
    --------
    Define two block-encodings and implement their scaled sum as a new block encoding.

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>>
    >>> # Commuting operators H1 and H2
    >>> H1 = X(0) * X(1) + 0.2 * Y(0) * Y(1)
    >>> H2 = Z(0) * Z(1) + X(2)
    >>> H3 = 2 * H1 + H2
    >>>
    >>> BE1 = BlockEncoding.from_operator(H1)
    >>> BE2 = BlockEncoding.from_operator(H2)
    >>> BE3 = BlockEncoding.from_operator(H3)
    >>> BE_mul = 2 * BE1 + BE2
    >>> BE_mul_r = BE1 * 2 + BE2
    >>>
    >>> def operand_prep():
    ...     qv = QuantumFloat(3)
    ...     return qv
    >>>
    >>> @terminal_sampling
    ... def main(BE):
    ...     qv = BE.apply_rus(operand_prep)()
    ...     return qv
    >>>
    >>> res_be3 = main(BE3)
    >>> res_be_mul = main(BE_mul)
    >>> res_be_mul_r = main(BE_mul_r)
    >>> print("Result from BE of 2 * H1 + H2: ", res_be3)  # doctest: +SKIP
    Result from BE of 2 * H1 + H2:  {3.0: 0.5614033770142979, 0.0: 0.21929831149285103, 4.0: 0.21929831149285103}
    >>> print("Result from 2 * BE1 + BE2: ", res_be_mul)  # doctest: +SKIP
    Result from 2 * BE1 + BE2:  {3.0: 0.5614033770142979, 0.0: 0.21929831149285103, 4.0: 0.21929831149285103}
    >>> print("Result from BE1 * 2 + BE2: ", res_be_mul_r)  # doctest: +SKIP
    Result from BE1 * 2 + BE2:  {3.0: 0.5614033770142979, 0.0: 0.21929831149285103, 4.0: 0.21929831149285103}
    >>> sorted(res_be3) == sorted(res_be_mul) == sorted(res_be_mul_r)
    True
    >>> np.allclose([res_be3[k] for k in sorted(res_be3)], [res_be_mul[k] for k in sorted(res_be_mul)])
    True
    >>> np.allclose([res_be3[k] for k in sorted(res_be3)], [res_be_mul_r[k] for k in sorted(res_be_mul_r)])
    True

    """
    if isinstance(other, ArrayLike):
        terms = [(other * coefficient, block_encoding) for coefficient, block_encoding in self._get_lcu_terms()]
        return type(self)._from_lcu_terms(terms)

    return NotImplemented


def apply_matmul(self, other: BlockEncoding) -> BlockEncoding:  # noqa: D417
    r"""Returns a BlockEncoding of the product of two operators.

    This method implements the operator product $A \cdot B$,
    where $A$ and $B$ are the operators encoded by the respective instances.

    Parameters
    ----------
    other : BlockEncoding
        The BlockEncoding instance to be multiplied.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding representing the operator product.

    Notes
    -----
    - Can only be used when both BlockEncodings have the same operand structure.
    - The ``@`` operator should be used sparingly, primarily to combine a few block encodings.
      For larger-scale polynomial transformations,
      Quantum Signal Processing (QSP) is the superior method.
    - The product of two Hermitian operators A and B is Hermitian if and only if they commute, i.e., AB = BA.

    Examples
    --------
    Define two block-encodings and multiply them.

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>>
    >>> # Commuting operators H1 and H2
    >>> H1 = X(0) * X(1) + 0.2 * Y(0) * Y(1)
    >>> H2 = Z(0) * Z(1) + X(2)
    >>> H3 = H1 * H2
    >>>
    >>> BE1 = BlockEncoding.from_operator(H1)
    >>> BE2 = BlockEncoding.from_operator(H2)
    >>> BE3 = BlockEncoding.from_operator(H3)
    >>> BE_mul = BE1 @ BE2
    >>>
    >>> def operand_prep():
    ...     qv = QuantumFloat(3)
    ...     return qv
    >>>
    >>> @terminal_sampling
    ... def main(BE):
    ...     qv = BE.apply_rus(operand_prep)()
    ...     return qv
    >>>
    >>> res_be3 = main(BE3)
    >>> res_be_mul = main(BE_mul)
    >>> print("Result from BE of H1 * H2: ", res_be3)  # doctest: +SKIP
    Result from BE of H1 * H2:  {3.0: 0.5, 7.0: 0.5}
    >>> print("Result from BE1 @ BE2: ", res_be_mul)  # doctest: +SKIP
    Result from BE1 @ BE2:  {3.0: 0.5, 7.0: 0.5}
    >>> sorted(res_be3) == sorted(res_be_mul)
    True
    >>> np.allclose([res_be3[k] for k in sorted(res_be3)], [res_be_mul[k] for k in sorted(res_be_mul)])
    True

    """
    if not isinstance(other, BlockEncoding):
        return NotImplemented
    return ProductBlockEncoding((self, other))


def apply_kron(self, other: BlockEncoding) -> BlockEncoding:  # noqa: D417
    r"""Returns a BlockEncoding of the Kronecker product (tensor product) of two operators.

    This method implements the operator $A \otimes B$, where $A$ and $B$ are
    the operators encoded by the respective instances. Following the
    construction in Chapter 10.2 in `Dalzell et al. <https://arxiv.org/abs/2310.03011>`_,
    the resulting BlockEncoding is formed by the tensor product of the underlying unitaries, $U_A \otimes U_B$.

    Parameters
    ----------
    other : BlockEncoding
        The BlockEncoding instance to be tensored.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding representing the tensor product $A \otimes B$.

    Notes
    -----
    - **Normalization**: The normalization factors ($\alpha$) are combined multiplicatively.
    - The ``kron`` operator maps the operands of self to the first set of operands and the
      operands of other to the remaining operands in a single unified unitary.
    - The ``kron`` operator should be used sparingly, primarily to combine a few block encodings.
    - A more qubit-efficient implementation of the Kronecker product can be found in
      `this paper <https://arxiv.org/pdf/2509.15779>`_ and will be implemented in future updates.

    Examples
    --------
    **Example 1:**

    Define two block-encodings and perform their Kronecker product.

    >>> import numpy as np
    >>> from qrisp import QuantumVariable, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>>
    >>> H1 = X(0) * X(1) + 0.2 * Y(0) * Y(1)
    >>> H2 = Z(0) * Z(1) + X(2)
    >>> BE1 = BlockEncoding.from_operator(H1)
    >>> BE2 = BlockEncoding.from_operator(H2)
    >>> BE_composed = BE1.kron(BE2)
    >>>
    >>> n1 = H1.find_minimal_qubit_amount()
    >>> n2 = H2.find_minimal_qubit_amount()
    >>>
    >>> def operand_prep():
    ...     qv1 = QuantumVariable(n1)
    ...     qv2 = QuantumVariable(n2)
    ...     return qv1, qv2
    >>>
    >>> @terminal_sampling
    ... def main(BE):
    ...     return BE.apply_rus(operand_prep)()
    >>>
    >>> result = main(BE_composed)
    >>> print("Result from BE1.kron(BE2): ", result)  # doctest: +SKIP
    >>> len(result) == 2 and np.allclose(list(result.values()), 0.5)
    True

    **Example 2:**

    Perform multiple Kronecker products of block-encodings in sequence.

    >>> import numpy as np
    >>> from qrisp import QuantumVariable, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>>
    >>> H1 = X(0) * X(1)
    >>> H2 = Z(0) * Z(1)
    >>> H3 = Y(0) * Y(1)
    >>> BE1 = BlockEncoding.from_operator(H1)
    >>> BE2 = BlockEncoding.from_operator(H2)
    >>> BE3 = BlockEncoding.from_operator(H3)
    >>>
    >>> # Compose BE1 with the composition of BE2 and BE3
    >>> BE_composed = BE1.kron(BE2.kron(BE3))
    >>> n1 = H1.find_minimal_qubit_amount()
    >>> n2 = H2.find_minimal_qubit_amount()
    >>> n3 = H3.find_minimal_qubit_amount()
    >>>
    >>> def operand_prep():
    ...     qv1 = QuantumVariable(n1)
    ...     qv2 = QuantumVariable(n2)
    ...     qv3 = QuantumVariable(n3)
    ...     return qv1, qv2, qv3
    >>>
    >>> @terminal_sampling
    ... def main(BE):
    ...     return BE.apply_rus(operand_prep)()
    >>>
    >>> result = main(BE_composed)
    >>> print("Result from BE1.kron(BE2.kron(BE3)): ", result)  # doctest: +SKIP
    >>> len(result) == 1 and np.allclose(list(result.values()), 1.0)
    True

    """
    m = len(self._anc_templates)
    n = len(other._anc_templates)

    def new_unitary(*args):
        self_ancs = args[:m]
        other_ancs = args[m : m + n]
        operands = args[m + n :]

        self.unitary(*self_ancs, *operands[: self.num_ops])
        other.unitary(*other_ancs, *operands[self.num_ops :])

    new_anc_templates = self._anc_templates + other._anc_templates
    new_alpha = self.alpha * other.alpha
    return BlockEncoding(
        new_alpha,
        new_anc_templates,
        new_unitary,
        num_ops=self.num_ops + other.num_ops,
        is_hermitian=self.is_hermitian and other.is_hermitian,
    )


def apply_neg(self) -> BlockEncoding:
    r"""Returns a BlockEncoding of the negated operator.

    This method implements the transformation $A \to -A$ by scaling the
    encoded operator by $-1$.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding instance representing the operator $-A$.

    Examples
    --------
    Define a block-encoding and negate it.

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>>
    >>> H1 = X(0) * X(1) - 0.2 * Y(0) * Y(1)
    >>> H2 = 0.2 * Y(0) * Y(1) - X(0) * X(1)
    >>> BE1 = BlockEncoding.from_operator(H1)
    >>> BE2 = BlockEncoding.from_operator(H2)
    >>> BE3 = -BE1
    >>>
    >>> def operand_prep():
    ...     qv = QuantumFloat(3)
    ...     return qv
    >>>
    >>> @terminal_sampling
    ... def main(BE):
    ...     qv = BE.apply_rus(operand_prep)()
    ...     return qv
    >>>
    >>> res_be2 = main(BE2)
    >>> res_be_neg = main(BE3)
    >>> print("Result from BE of H2 = - H1: ", res_be2)  # doctest: +SKIP
    Result from BE of H2 = - H1:  {3.0: 1.0}
    >>> print("Result from - BE1: ", res_be_neg)  # doctest: +SKIP
    Result from - BE1:  {3.0: 1.0}
    >>> sorted(res_be2) == sorted(res_be_neg)
    True
    >>> np.allclose([res_be2[k] for k in sorted(res_be2)], [res_be_neg[k] for k in sorted(res_be_neg)])
    True

    """
    terms = tuple((-coefficient, block_encoding) for coefficient, block_encoding in self._get_lcu_terms())
    return type(self)._from_lcu_terms(terms)

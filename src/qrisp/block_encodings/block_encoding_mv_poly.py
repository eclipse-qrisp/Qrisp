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

r"""Horner-factored multivariate polynomials of block-encoded operators.

A non-commuting polynomial in operators :math:`A_0, \dots, A_{m-1}` is a sum of words,
:math:`P = \sum_w c_w A_{w_1} A_{w_2} \cdots A_{w_k}`. Compiling every word separately (one LCU branch per word)
queries each operator once per occurrence. Factoring common prefixes and suffixes (non-commuting Horner) reduces
the number of queries, for example :math:`A + AB + AB^2 = A(I + B + B^2)` calls :math:`A` once and :math:`B` twice
instead of three times each, and univariate factors are handed to :meth:`BlockEncoding.poly` (GQET).

The polynomial is given either as a callable on symbolic operators (``lambda A, B: A + A @ B``) or as a
dictionary of words, ``{(0,): 1.0, (0, 1): 1.0}``.
"""

from __future__ import annotations

import numbers
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from qrisp.block_encodings.block_encoding_base import BlockEncoding

_TOL = 1e-14  # coefficients below this are treated as zero

Word = tuple[int, ...]


# ---------------------------------------------------------------------------------------------------
# symbolic proxy
# ---------------------------------------------------------------------------------------------------
class _SymExpr:
    """Symbolic non-commuting polynomial: a dictionary from words (operator index tuples) to coefficients."""

    # Make NumPy scalars defer to our reflected operators (np.float64(2) * A -> A.__rmul__).
    __array_ufunc__ = None

    def __init__(self, terms: dict[Word, complex]) -> None:
        self.terms: dict[Word, complex] = {tuple(w): complex(c) for w, c in terms.items() if abs(c) > _TOL}

    @classmethod
    def var(cls, idx: int) -> _SymExpr:
        return cls({(idx,): 1.0})

    @classmethod
    def scalar(cls, val: complex) -> _SymExpr:
        return cls({(): complex(val)})

    @staticmethod
    def _wrap(other) -> _SymExpr:
        if isinstance(other, _SymExpr):
            return other
        if isinstance(other, numbers.Number):
            return _SymExpr.scalar(other)
        raise TypeError(f"Unsupported operand of type {type(other).__name__} in a block-encoding polynomial.")

    def __pos__(self) -> _SymExpr:
        return self

    def __neg__(self) -> _SymExpr:
        return _SymExpr({w: -c for w, c in self.terms.items()})

    def __add__(self, other) -> _SymExpr:
        out = defaultdict(complex, self.terms)
        for w, c in self._wrap(other).terms.items():
            out[w] += c
        return _SymExpr(out)

    __radd__ = __add__

    def __sub__(self, other) -> _SymExpr:
        return self + (-self._wrap(other))

    def __rsub__(self, other) -> _SymExpr:
        return self._wrap(other) + (-self)

    def __mul__(self, scalar) -> _SymExpr:
        if isinstance(scalar, _SymExpr):
            raise TypeError("Use '@' for operator products and '*' only for scalars.")
        if not isinstance(scalar, numbers.Number):
            raise TypeError(f"Cannot multiply a block-encoding polynomial by {type(scalar).__name__}.")
        return _SymExpr({w: c * scalar for w, c in self.terms.items()})

    __rmul__ = __mul__

    def __truediv__(self, scalar) -> _SymExpr:
        if isinstance(scalar, _SymExpr):
            raise TypeError("Division by an operator is not supported.")
        return self * (1.0 / scalar)

    def __matmul__(self, other) -> _SymExpr:
        if not isinstance(other, _SymExpr):
            raise TypeError("'@' requires an operator on both sides; use '*' for scalars.")
        out = defaultdict(complex)
        for w1, c1 in self.terms.items():
            for w2, c2 in other.terms.items():
                out[w1 + w2] += c1 * c2
        return _SymExpr(out)

    def __pow__(self, power: int) -> _SymExpr:
        if not isinstance(power, numbers.Integral) or power < 0:
            raise ValueError("Only non-negative integer powers are supported.")
        result, base, n = _SymExpr.scalar(1.0), self, int(power)
        while n:
            if n & 1:
                result = result @ base
            n >>= 1
            if n:
                base = base @ base
        return result

    def __repr__(self) -> str:
        return f"_SymExpr({self.terms!r})"


# ---------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------
def _real_if_close(c: complex) -> float | complex:
    """Keep real coefficients real, so that hermiticity is retained where possible."""
    return float(c.real) if abs(c.imag) <= _TOL else complex(c)


def _identity(num_ops: int) -> BlockEncoding:
    """Block encoding of the identity on ``num_ops`` operands, without ancillas."""
    from qrisp.block_encodings.block_encoding_base import BlockEncoding  # noqa: PLC0415

    return BlockEncoding(1.0, [], lambda *operands: None, num_ops=num_ops, is_hermitian=True)


def _scaled(be: BlockEncoding, c: complex) -> BlockEncoding:
    return be if abs(c - 1) <= _TOL else _real_if_close(c) * be


def _combine(bes: list[BlockEncoding], coeffs: list[complex]) -> BlockEncoding:
    """Linear combination via #1041's ``BlockEncoding.linear_combination`` (one PREP/SELECT/PREP)."""
    from qrisp.block_encodings.block_encoding_base import BlockEncoding  # noqa: PLC0415

    return BlockEncoding.linear_combination(bes, [_real_if_close(c) for c in coeffs])


def _word(operators: list[BlockEncoding], word: Word) -> BlockEncoding:
    """The product A_{w_1} A_{w_2} ... as a chain of ``@``."""
    be = operators[word[0]]
    for idx in word[1:]:
        be = be @ operators[idx]
    return be


def _univariate_horner(op: BlockEncoding, coeffs: np.ndarray, num_ops: int) -> BlockEncoding:
    r"""Horner evaluation :math:`c_0 I + A(c_1 I + A(\cdots))` with exactly ``deg`` queries to ``op``.

    Used when ``op`` is not known to be Hermitian, where GQET does not apply. Its normalization grows like
    :math:`\sum_k |c_k| \alpha^k`, which can be much larger than GQET's.
    """
    deg = max(k for k, c in enumerate(coeffs) if abs(c) > _TOL)
    acc = _scaled(op, coeffs[deg])
    for k in range(deg - 1, -1, -1):
        if abs(coeffs[k]) > _TOL:
            acc = _combine([_identity(num_ops), acc], [coeffs[k], 1.0])
        if k:
            acc = op @ acc
    return acc


# ---------------------------------------------------------------------------------------------------
# recursive factoring
# ---------------------------------------------------------------------------------------------------
def _univariate(op: BlockEncoding, terms: dict[Word, complex], num_ops: int) -> BlockEncoding:
    """A polynomial in one operator: one LCU (degree 1), GQET via ``poly`` (Hermitian), or a Horner chain."""
    deg = max(len(w) for w in terms)
    coeffs = np.zeros(deg + 1, dtype=complex)
    for w, c in terms.items():
        coeffs[len(w)] += c
    if deg == 1:  # c_0 I + c_1 A: one LCU, cheaper than GQET
        return _combine([_identity(num_ops), op], list(coeffs))
    if op.is_hermitian:
        # At #1041, is_hermitian means "the block-encoding unitary is Hermitian", which implies that the encoded
        # operator is Hermitian, as GQET requires. Otherwise use the Horner chain (same query count).
        p = coeffs.real if np.all(np.abs(coeffs.imag) <= _TOL) else coeffs
        return op.poly(p, kind="Polynomial")
    return _univariate_horner(op, coeffs, num_ops)


def _compile(operators: list[BlockEncoding], terms: dict[Word, complex]) -> BlockEncoding:
    """Greedy non-commuting Horner factoring of ``terms`` into a block encoding."""
    num_ops = operators[0].num_ops
    if len(terms) == 1:  # a single word (the empty word is the identity)
        ((w, c),) = terms.items()
        return _scaled(_word(operators, w) if w else _identity(num_ops), c)

    used = {i for w in terms for i in w}
    if len(used) == 1:  # univariate in one operator
        return _univariate(operators[used.pop()], terms, num_ops)

    # Factor the most frequent first (left) or last (right) letter, if it occurs in at least two words.
    nonempty = [w for w in terms if w]
    left, n_left = Counter(w[0] for w in nonempty).most_common(1)[0]
    right, n_right = Counter(w[-1] for w in nonempty).most_common(1)[0]
    if max(n_left, n_right) >= 2:  # noqa: PLR2004
        if n_left >= n_right:
            inner = {w[1:]: c for w, c in terms.items() if w and w[0] == left}
            branch = operators[left] @ _compile(operators, inner)
            rest = {w: c for w, c in terms.items() if not (w and w[0] == left)}
        else:
            inner = {w[:-1]: c for w, c in terms.items() if w and w[-1] == right}
            branch = _compile(operators, inner) @ operators[right]
            rest = {w: c for w, c in terms.items() if not (w and w[-1] == right)}
        if not rest:
            return branch
        return _combine([branch, _compile(operators, rest)], [1.0, 1.0])

    # No shared letter: one LCU branch per word.
    return _combine([_identity(num_ops) if not w else _word(operators, w) for w in terms], list(terms.values()))


def _normalize(expr, m: int) -> dict[Word, complex]:
    if callable(expr):
        sym = expr(*[_SymExpr.var(i) for i in range(m)])
        terms = sym.terms if isinstance(sym, _SymExpr) else _SymExpr.scalar(sym).terms
    elif isinstance(expr, dict):
        terms = _SymExpr({tuple(int(i) for i in w): c for w, c in expr.items()}).terms
        for w in expr:
            if any(not isinstance(i, numbers.Integral) for i in w):
                raise TypeError(f"Word {w} must contain integer operator indices.")
    else:
        raise TypeError("expr must be a callable or a dictionary mapping words (index tuples) to coefficients.")
    for w in terms:
        if any(i < 0 or i >= m for i in w):
            raise IndexError(f"Word {w} uses an operator index outside [0, {m - 1}].")
    if not terms:
        raise ValueError("The zero polynomial has no block encoding.")
    return terms


def build_mv_poly(  # noqa: D417
    cls,
    operators: list[BlockEncoding],
    expr: Callable | dict[Word, complex],
    *,
    method: Literal["factored", "lcu"] = "factored",
) -> BlockEncoding:
    r"""Returns a BlockEncoding of a non-commuting multivariate polynomial of block-encoded operators.

    For operators :math:`A_0, \dots, A_{m-1}` (encoded by ``operators``) and a polynomial
    :math:`P = \sum_w c_w A_{w_1} \cdots A_{w_k}` over words :math:`w`, this method returns a BlockEncoding of
    :math:`P`. With ``method="factored"`` (default), common first and last factors are pulled out recursively
    (non-commuting Horner scheme), univariate factors of Hermitian operators are compiled with
    :meth:`poly` (GQET), and the remaining sums are combined by :meth:`linear_combination`. This queries each
    operator fewer times than compiling every word separately (``method="lcu"``).

    Parameters
    ----------
    operators : list[BlockEncoding]
        The block-encoded operators :math:`A_0, \dots, A_{m-1}`, acting on the same number of operands.
    expr : callable or dict
        Either a callable taking :math:`m` symbolic operators and returning the polynomial, written with ``+``,
        ``-``, ``@`` (operator product), ``*`` and ``/`` (by scalars), and ``**`` (non-negative integer powers);
        scalars stand for multiples of the identity. Or a dictionary mapping words (tuples of operator indices,
        left to right as in the product) to coefficients; the empty word ``()`` is the identity.
    method : {"factored", "lcu"}, optional
        ``"factored"`` (default) applies the Horner factoring; ``"lcu"`` compiles every word as a product and
        combines all words in one linear combination (for comparison).

    Returns
    -------
    BlockEncoding
        A block encoding of :math:`P`.

    Raises
    ------
    ValueError
        If ``operators`` is empty, the operand counts differ, or the polynomial is zero.
    TypeError
        If ``expr`` is neither a callable nor a dictionary, or uses unsupported operations.
    IndexError
        If a word refers to an operator that does not exist.

    Notes
    -----
    - The factoring is greedy (most frequent first or last letter); it is not guaranteed to be optimal.
    - :meth:`poly` is used only for operators with ``is_hermitian=True``. Other univariate factors are compiled
      by a Horner chain of ``@`` and :meth:`linear_combination`, with the same number of queries but a larger
      normalization.

    Examples
    --------
    Compile :math:`A + AB + AB^2 = A(I + B + B^2)` for non-commuting :math:`A = Z` and :math:`B = X` and
    compare with the word-by-word compilation:

    ::

        from qrisp import QuantumFloat, terminal_sampling
        from qrisp.block_encodings import BlockEncoding
        from qrisp.operators import X, Z

        A = BlockEncoding.from_operator(Z(0))
        B = BlockEncoding.from_operator(X(0))

        P = BlockEncoding.mv_poly([A, B], lambda A, B: A + A @ B + A @ B @ B)
        P_lcu = BlockEncoding.mv_poly([A, B], lambda A, B: A + A @ B + A @ B @ B, method="lcu")

        @terminal_sampling
        def main(BE):
            return BE.apply_rus(lambda: QuantumFloat(1))()

        print(main(P))
        print(main(P_lcu))
        # {0.0: 0.8, 1.0: 0.2}
        # {0.0: 0.8, 1.0: 0.2}

    Both follow from :math:`P|0\rangle = 2|0\rangle - |1\rangle`.

    The same polynomial as a dictionary of words:

    ::

        P = BlockEncoding.mv_poly([A, B], {(0,): 1.0, (0, 1): 1.0, (0, 1, 1): 1.0})

    """
    if not operators:
        raise ValueError("operators must be a non-empty list of block encodings.")
    operators = list(operators)
    num_ops = operators[0].num_ops
    if any(op.num_ops != num_ops for op in operators):
        raise ValueError("All block encodings must act on the same number of operands.")
    if method not in {"factored", "lcu"}:
        raise ValueError(f"Unknown method {method!r}; use 'factored' or 'lcu'.")
    terms = _normalize(expr, len(operators))
    if method == "lcu":
        if len(terms) == 1:
            ((w, c),) = terms.items()
            return _scaled(_identity(num_ops) if not w else _word(operators, w), c)
        return _combine([_identity(num_ops) if not w else _word(operators, w) for w in terms], list(terms.values()))
    return _compile(operators, terms)

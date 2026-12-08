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

"""Tests for BlockEncoding.mv_poly (Horner-factored non-commuting multivariate polynomials)."""

import numpy as np
import pytest

from qrisp import QuantumFloat, merge, rx, y, z
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings.block_encoding_mv_poly import _SymExpr
from qrisp.jasp import count_ops
from qrisp.operators import X, Z

ATOL = 1e-6
I2 = np.eye(2)
Zm = np.diag([1.0, -1.0])
Xm = np.array([[0.0, 1.0], [1.0, 0.0]])

BA = BlockEncoding.from_operator(Z(0))
BB = BlockEncoding.from_operator(X(0))


def _block(be, n_op=1):
    """Return alpha * <anc = 0, o| U |anc = 0, b> for all operand basis states (static mode)."""
    d = 2**n_op
    out = np.zeros((d, d), complex)
    for b in range(d):
        op = QuantumFloat(n_op)
        if b:
            op[:] = b
        ancs = be.create_ancillas()
        merge(op, *ancs)  # an encoding may not touch the operand; keep everything in one session
        be.unitary(*ancs, op)
        amp = op.qs.statevector("function")
        others = [qv for qv in op.qs.qv_list if qv is not op]  # ancillas and #1041 workspace views
        for o in range(d):
            vals = {op: o}
            vals.update({qv: qv.decoder(0) for qv in others})
            out[o, b] = amp(vals)
    return be.alpha * out


# ---------------------------------------------------------------------------------------------------
# exactness against NumPy (non-commuting words)
# ---------------------------------------------------------------------------------------------------

CASES = [
    (lambda A, B: A + A @ B + A @ B @ B, Zm + Zm @ Xm + Zm @ Xm @ Xm),
    (lambda A, B: 0.5 + A @ B - 0.3 * (B @ A) + A @ B @ B, 0.5 * I2 + Zm @ Xm - 0.3 * Xm @ Zm + Zm @ Xm @ Xm),
    (lambda A, B: B @ A + A @ A @ B @ A - 2 * A, Xm @ Zm + Zm @ Zm @ Xm @ Zm - 2 * Zm),
    (lambda A, B: (A + B) ** 2 - B @ A, (Zm + Xm) @ (Zm + Xm) - Xm @ Zm),
    (lambda A, B: 1j * A @ B + B, 1j * Zm @ Xm + Xm),
    (lambda A, B: 0.7 * B + 0.2 * B @ B @ B, 0.7 * Xm + 0.2 * Xm @ Xm @ Xm),  # univariate: poly (GQET)
]


@pytest.mark.parametrize("method", ["factored", "lcu"])
@pytest.mark.parametrize(("expr", "target"), CASES)
def test_mv_poly_matches_numpy(expr, target, method):
    """Both compilations encode the polynomial exactly, word order included."""
    P = BlockEncoding.mv_poly([BA, BB], expr, method=method)
    assert np.allclose(_block(P), target, atol=ATOL)


def test_word_dictionary_input():
    """A dictionary of words gives the same encoding as the callable."""
    words = {(0,): 1.0, (0, 1): 1.0, (0, 1, 1): 1.0, (): -0.25}
    P = BlockEncoding.mv_poly([BA, BB], words)
    assert np.allclose(_block(P), Zm + Zm @ Xm + Zm @ Xm @ Xm - 0.25 * I2, atol=ATOL)


def test_operators_with_normalization():
    """Operators with alpha != 1 are used as the operators they encode, not their normalized blocks."""
    BH = BlockEncoding.from_operator(0.6 * Z(0) + 0.8 * X(0))  # alpha = 1.4
    BS = 2 * BlockEncoding.from_operator(X(0))  # alpha = 2
    H, S = 0.6 * Zm + 0.8 * Xm, 2 * Xm
    P = BlockEncoding.mv_poly([BH, BS], lambda H, S: H @ S + H @ S @ S + S)
    assert np.allclose(_block(P), H @ S + H @ S @ S + S, atol=ATOL)


# ---------------------------------------------------------------------------------------------------
# non-Hermitian guard
# ---------------------------------------------------------------------------------------------------


def _rx_block_encoding(theta):
    """A unitary that is its own block encoding (no ancilla) and is not Hermitian."""

    def unitary(op):
        rx(theta, op)

    return BlockEncoding(1.0, [], unitary, is_hermitian=False)


def test_non_hermitian_operator_never_reaches_poly(monkeypatch):
    """A univariate factor of a non-Hermitian operator uses the Horner chain, not GQET, and stays exact."""
    theta = 0.7
    BR = _rx_block_encoding(theta)
    R = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    original = BlockEncoding.poly

    def guarded(self, *args, **kwargs):
        if self is BR:
            raise AssertionError("poly (GQET) was called on a non-Hermitian operator")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BlockEncoding, "poly", guarded)
    P = BlockEncoding.mv_poly([BA, BR], lambda A, R: A @ (1.0 + R + R**2))
    assert np.allclose(_block(P), Zm @ (I2 + R + R @ R), atol=ATOL)


# ---------------------------------------------------------------------------------------------------
# query counts
# ---------------------------------------------------------------------------------------------------


def _marked(gate, hermitian):
    """An ancilla-free block encoding whose unitary is a single, recognizable gate."""

    def unitary(op):
        gate(op)

    return BlockEncoding(1.0, [], unitary, is_hermitian=hermitian)


def _calls(be, marker):
    """Number of ``marker`` gates, plain or singly controlled (``c`` + marker), in one application of ``be``."""

    def main():
        be.unitary(*be.create_ancillas(), QuantumFloat(1))

    counts = count_ops(meas_behavior="0")(main)()
    return counts.get(marker, 0) + counts.get("c" + marker, 0)


def test_factoring_reduces_queries():
    """A + A@B + A@B@B = A (I + B + B^2): A is called once and B twice, instead of three times each."""
    A = _marked(z, hermitian=False)  # marker "z"; no other z or cz gates occur in these circuits
    B = _marked(y, hermitian=True)  # marker "y"
    expr = lambda A, B: A + A @ B + A @ B @ B  # noqa: E731
    factored = BlockEncoding.mv_poly([A, B], expr)
    lcu = BlockEncoding.mv_poly([A, B], expr, method="lcu")
    assert (_calls(factored, "z"), _calls(factored, "y")) == (1, 2)
    assert (_calls(lcu, "z"), _calls(lcu, "y")) == (3, 3)


# ---------------------------------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------------------------------


def test_symbolic_algebra():
    """Words keep their order, scalars (including NumPy scalars) multiply, and powers expand."""
    A, B = _SymExpr.var(0), _SymExpr.var(1)
    assert (A @ B - B @ A).terms == {(0, 1): 1, (1, 0): -1}
    assert (np.float64(2.0) * A).terms == {(0,): 2}
    assert ((A + 1) ** 2).terms == {(0, 0): 1, (0,): 2, (): 1}
    assert (A - A).terms == {}
    with pytest.raises(TypeError, match="'@'"):
        A * B  # noqa: B018


@pytest.mark.parametrize(
    ("operators", "expr", "error", "match"),
    [
        ([], lambda: 1.0, ValueError, "non-empty"),
        ([BA, BlockEncoding(1.0, [], lambda a, b: None, num_ops=2)], lambda A, B: A, ValueError, "same number"),
        ([BA, BB], {(0, 2): 1.0}, IndexError, "outside"),
        ([BA, BB], lambda A, B: A - A, ValueError, "zero polynomial"),
        ([BA, BB], "A + B", TypeError, "callable or a dictionary"),
        ([BA, BB], {(0, 1.5): 1.0}, TypeError, "integer"),
    ],
)
def test_invalid_input(operators, expr, error, match):
    """Malformed operator lists and polynomials raise informative errors."""
    with pytest.raises(error, match=match):
        BlockEncoding.mv_poly(operators, expr)


def test_unknown_method():
    """Only 'factored' and 'lcu' are accepted."""
    with pytest.raises(ValueError, match="Unknown method"):
        BlockEncoding.mv_poly([BA, BB], lambda A, B: A @ B, method="horner")

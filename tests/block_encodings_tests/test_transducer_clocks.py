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

"""Tests for the rank-one transducer clocks (flat and smoothed) and their use in the lift."""

import math

import numpy as np
import pytest
from test_transducer_time_dependent import _chain_lift_reference, _drive_oracle_matrices, _joint_block, rotating_drive

from qrisp.block_encodings._backends._clocks import (
    boxcar_weights,
    clock_weights,
    flat_alpha,
    flat_clock,
    select_block_count,
    smoothed_clock,
    uniform_clock,
)
from qrisp.block_encodings._backends._unitary_transducer import _UnitaryTransducer

ATOL = 1e-6
X_EIG = 1 / math.sqrt(2)
CAYLEY_SCALAR = (1 - 1j * X_EIG) / (1 + 1j * X_EIG)
TOL = 1e-12
MIN_BLOCKS = 2
SMOOTHED_MAX_N = 64
SMOOTHED_ERR = 1e-6


def _scalar_cayley_coefficients(N):
    """Return the Taylor coefficients of z (z - ix)/(1 + ixz) at x = 1/sqrt(2)."""
    G = np.zeros(N, complex)
    if N > 1:
        G[1] = -1j * X_EIG
    n = np.arange(2, N)
    G[2:] = (-1j * X_EIG) ** (n - 2) * (1 - X_EIG**2)
    return G


def _scalar_error(clock):
    """Return |sum_n c_n G_n - F(1)| for the scalar Cayley transfer function."""
    c = clock_weights(*clock)
    return abs(np.dot(c, _scalar_cayley_coefficients(len(c))) - CAYLEY_SCALAR)


@pytest.mark.parametrize("K", [2, 3, 4, 8])
def test_flat_clock_plateau_and_normalization(K):
    """Lemma 3.5: c_n = 1 on [0, D], 0 <= c_n <= 1, and sec(pi/(2K+1)) <= alpha_K <= sec(pi/(2K))."""
    D = 5
    g, h, alpha = flat_clock(K, D)
    c = clock_weights(g, h, alpha)
    assert len(g) == K * D
    assert np.allclose(c[: D + 1], 1)
    assert c.min() >= -TOL and c.max() <= 1 + TOL
    assert 1 / math.cos(math.pi / (2 * K + 1)) - TOL <= alpha <= 1 / math.cos(math.pi / (2 * K)) + TOL


def test_select_block_count():
    """The selected K is the smallest one with alpha_K <= 1 + delta."""
    for delta in (1.0, 0.25, 0.1, 0.01):
        K = select_block_count(delta)
        assert flat_alpha(K) <= 1 + delta
        assert K == MIN_BLOCKS or flat_alpha(K - 1) > 1 + delta


def test_boxcar_weights_is_a_distribution():
    """The folded boxcar is a probability distribution on [0, folds (width - 1)]."""
    width, folds = 4, 3
    p = boxcar_weights(width, folds)
    assert len(p) == folds * (width - 1) + 1
    assert np.isclose(p.sum(), 1) and p.min() >= 0


def test_smoothed_clock_plateau_and_normalization():
    """Averaging output-shifted flat clocks keeps c_n = 1 on [ell, u] and alpha <= alpha_K."""
    K, ell, u = 2, 3, 10
    g, h, alpha = smoothed_clock(K, ell, u, width=4, folds=3)
    c = clock_weights(g, h, alpha)
    assert np.isclose(np.linalg.norm(g), 1) and np.isclose(np.linalg.norm(h), 1)
    assert np.allclose(c[ell : u + 1], 1)
    assert c.min() >= -TOL and c.max() <= 1 + TOL
    assert alpha <= flat_alpha(K) + TOL


def test_smoothed_clock_converges_exponentially():
    """On the scalar Cayley transfer function the smoothed clock beats the uniform one by orders of magnitude."""
    uniform_err = _scalar_error(uniform_clock(256))
    smoothed = smoothed_clock(2, 0, 10, width=4, folds=4)
    assert len(smoothed[0]) < SMOOTHED_MAX_N
    assert _scalar_error(smoothed) < SMOOTHED_ERR < uniform_err
    errors = [
        _scalar_error(smoothed_clock(2, 0, u, width=w, folds=q)) for w, q, u in [(2, 2, 6), (3, 3, 8), (4, 4, 10)]
    ]
    assert errors[0] > 10 * errors[1] > 100 * errors[2]


def test_smoothed_clock_in_the_lift_exact():
    """The lift with a smoothed clock on a non-power-of-two horizon encodes sum_n c_n G_n / alpha."""
    omega, T, J = 1.5, 1.0, 4
    clock = smoothed_clock(2, 0, 4, width=2, folds=1)
    N = len(clock[0])
    assert N & (N - 1) != 0  # exercises zero-padding and the output-clock rotation
    be = _UnitaryTransducer.time_ordered(rotating_drive(omega, T, J)).to_block_encoding(clock=clock)
    ref = _chain_lift_reference(_drive_oracle_matrices(omega, T, J), 2, T / J, clock_weights(*clock))
    assert np.isclose(be.alpha, clock[2])
    assert np.allclose(_joint_block(be, [1]), ref, atol=ATOL)


@pytest.mark.parametrize(
    ("func", "args"),
    [(flat_clock, (1, 4)), (flat_clock, (2, 0)), (select_block_count, (0,)), (smoothed_clock, (2, 5, 3, 2, 2))],
)
def test_clock_validation(func, args):
    """Invalid block counts, plateau widths, deltas and plateau bounds raise."""
    with pytest.raises(ValueError):
        func(*args)

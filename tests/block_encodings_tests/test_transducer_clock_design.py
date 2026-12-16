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

"""Tests for the uniform clock design of the time-ordered chain (private prototype, M2-0 for H(t))."""

import numpy as np
import pytest
from test_transducer_time_dependent import _chain_lift_reference, _joint_block, rotating_drive

from qrisp.block_encodings._backends._clocks import (
    _family_coefficients,
    _instance,
    _unit,
    analytic_clock,
    chain_coefficients,
    clock_weights,
    smoothed_clock,
    static_attenuation_error,
    time_ordered_clock,
    worst_error,
)
from qrisp.block_encodings._backends._unitary_transducer import _UnitaryTransducer

EPS = 1e-3
EPS_TIGHT = 1e-6
ALPHA_COHERENT_MAX = 2
BANK_HORIZON_LIMIT = 1024
OLD_H0_CLOCK = (2, 0, 7, 5, 1)  # the smoothed clock chosen in H0 for alpha T = 1, eps = 1e-3 (N = 26)


@pytest.fixture(scope="module")
def sampling_clock():
    """The selected clock for alpha T = 1, J = 32, eps = 1e-3, sampling (computed once)."""
    return time_ordered_clock(1.0, 32, EPS)


def test_vectorized_lift_matches_dense_lift_with_ancilla():
    """The recurrence-based lift equals the dense classical lift, including attenuation ancillas."""
    J = 8
    orc, _, w = _instance(lambda j: 0.3 * j, lambda j: 0.5 + 0.3 * np.sin(j), J, 1.0 / J)
    clock = smoothed_clock(2, 0, 3, 2, 1)
    c = clock_weights(*clock)
    fast = np.tensordot(c, chain_coefficients(orc, w, len(c)), axes=1)
    assert np.allclose(fast, _chain_lift_reference(list(orc), 2, w, c), atol=1e-12)
    O1, _, _ = _instance(lambda j: 0.3 * j, _unit, J, 1.0 / J)
    assert np.allclose(
        np.tensordot(c, chain_coefficients(O1, w, len(c)), axes=1), _chain_lift_reference(list(O1), 2, w, c), atol=1e-12
    )


def test_old_h0_clock_misses_time_varying_norm_oracles(sampling_clock):
    """Regression: the H0 clock (N = 26) misses eps on attenuated, time-varying-norm oracles; the new one does not."""
    _, validation = _family_coefficients(1.0, 32, 64)
    assert worst_error(clock_weights(*smoothed_clock(*OLD_H0_CLOCK)), validation) > EPS
    (g, h, alpha), info = sampling_clock
    assert worst_error(clock_weights(g, h, alpha), validation) <= EPS
    assert info["N"] < 26 // 2


def test_rank_one_clock_selected_at_moderate_precision(sampling_clock):
    """At eps = 1e-3 the validated L-BFGS clock wins, with unit clock vectors and normalization 1.2."""
    (g, h, alpha), info = sampling_clock
    assert info["kind"] == "rank1" and alpha == pytest.approx(1.2)
    assert np.isclose(np.linalg.norm(g), 1) and np.isclose(np.linalg.norm(h), 1)


def test_fallback_to_shifted_clock_at_high_precision():
    """At eps = 1e-6 the selector uses the positive shifted clock (L-BFGS is not attempted below 3e-5)."""
    (g, h, alpha), info = time_ordered_clock(1.0, 32, EPS_TIGHT)
    assert info["kind"] == "shifted" and info["validation_err"] <= EPS_TIGHT
    assert (g >= 0).all() and (h >= 0).all()


def test_coherent_clock_has_normalization_at_most_two():
    """Coherent selection keeps alpha <= 2 (one amplification step)."""
    (_, _, alpha), info = time_ordered_clock(1.0, 32, EPS, coherent=True)
    assert alpha <= ALPHA_COHERENT_MAX and info["validation_err"] <= EPS


def test_selection_is_deterministic(sampling_clock):
    """Repeated selection (cleared caches) returns the same clock."""
    _family_coefficients.cache_clear()
    (g2, h2, a2), info2 = time_ordered_clock(1.0, 32, EPS)
    (g1, h1, a1), info1 = sampling_clock
    assert info1["N"] == info2["N"] and a1 == a2
    assert np.allclose(g1, g2) and np.allclose(h1, h2)


@pytest.mark.parametrize("signed", [False, True])
def test_selected_and_signed_clocks_in_the_circuit_match_the_classical_lift(signed):
    """A selected clock (and a sign-flipped variant) drives the chain circuit as the classical lift predicts."""
    omega, T, J = 1.5, 1.0, 4
    (g, h, alpha), info = time_ordered_clock(T, J, EPS)
    assert info["kind"] == "rank1"
    if signed:  # any unit rank-one pair is a valid clock: exercise negative amplitudes in prepare
        g, h = g * np.where(np.arange(len(g)) % 3 == 1, -1, 1), h * np.where(np.arange(len(h)) % 2 == 0, -1, 1)
    be = _UnitaryTransducer.time_ordered(rotating_drive(omega, T, J)).to_block_encoding(clock=(g, h, alpha))
    orc, _, w = _instance(lambda j: omega * (j + 0.5) * T / J, _unit, J, T / J)
    ref = _chain_lift_reference(list(orc), 2, w, clock_weights(g, h, alpha))
    assert np.allclose(_joint_block(be, [1]), ref, atol=1e-6)


def test_chain_coefficients_stable_at_large_alpha_T_and_c_zero():
    """Lfilter recurrence stays finite and exact at large alpha*T and at w = 2 (c = 0)."""
    orc_big, _, w_big = _instance(lambda j: 0.2 * j, _unit, 64, 50.0 / 64)
    G_big = chain_coefficients(orc_big, w_big, 16)
    assert np.all(np.isfinite(G_big))

    orc_c0, _, w_c0 = _instance(lambda j: 0.3 * j, _unit, 4, 2.0)
    G_c0 = chain_coefficients(orc_c0, w_c0, 6)
    assert np.all(np.isfinite(G_c0))
    c = np.ones(6) / 6
    assert np.allclose(np.tensordot(c, G_c0, axes=1), _chain_lift_reference(list(orc_c0), 2, w_c0, c), atol=1e-12)


@pytest.mark.parametrize(("alpha_T", "J", "eps"), [(0.0, 4, 1e-3), (-1.0, 4, 1e-3), (1.0, 1, 1e-3), (1.0, 4, 0.0)])
def test_time_ordered_clock_validation(alpha_T, J, eps):
    """Invalid alpha_T, J, or eps raise ValueError."""
    with pytest.raises(ValueError):
        time_ordered_clock(alpha_T, J, eps)


def test_analytic_clock_scales_beyond_bank_limit_and_validates():
    """Analytic clock has no N <= 1024 ceiling and meets eps on the validation family."""
    (g_big, h_big, a_big), info_big = time_ordered_clock(400.0, 512, 1e-4)
    assert info_big["kind"] == "analytic"
    assert info_big["N"] > BANK_HORIZON_LIMIT
    assert a_big <= ALPHA_COHERENT_MAX
    assert np.isclose(np.linalg.norm(g_big), 1.0) and np.isclose(np.linalg.norm(h_big), 1.0)
    assert (g_big >= 0).all() and (h_big >= 0).all()

    clock, info = time_ordered_clock(1.0, 32, EPS, strategy="analytic")
    assert info["kind"] == "analytic"
    assert info["validation_err"] <= EPS
    _, validation = _family_coefficients(1.0, 32, info["N"])
    assert worst_error(clock_weights(*clock), validation) <= EPS

    with pytest.raises(ValueError, match="strategy"):
        time_ordered_clock(1.0, 32, EPS, strategy="invalid")
    with pytest.raises(ValueError):
        analytic_clock(0.0, 1e-3)


@pytest.mark.parametrize(("alpha_T", "J"), [(1.0, 32), (2.0, 64), (4.0, 128)])
@pytest.mark.parametrize(("coherent", "eps"), [(False, 5e-4), (True, 4.5e-4)])
def test_clock_passes_static_attenuation_sweep(alpha_T, J, coherent, eps):
    """Regression: selected clocks meet eps across attenuated spectra r = ||H||/alpha in [-1, 1]."""
    clock, info = time_ordered_clock(alpha_T, J, eps, coherent=coherent)
    err = static_attenuation_error(clock_weights(*clock), alpha_T, J)
    assert err <= eps
    assert info["validation_err"] <= eps

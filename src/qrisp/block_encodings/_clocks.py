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

r"""Rank-one clocks for the transducer lift (private prototype).

A rank-one clock is a pair of unit vectors :math:`g` (input) and :math:`h` (output) on :math:`N` clock slots with
a normalization :math:`\alpha`. Unrolling a transducer between them encodes :math:`\sum_n c_n G_n / \alpha`
with clock weights :math:`c_n = \alpha \sum_i h_{i+n} g_i` (Low, arXiv:2610.01125, eqs. 1.9-1.10). The error
relative to :math:`G = \sum_n G_n` comes from clock-weight changes, :math:`G^\dagger(G - \tilde G_N) =
(1 - c_0) I + \sum_n (c_n - c_{n+1}) K_n` (eq. 3.14b), so flat plateaus with smooth edges converge fastest.

* :func:`uniform_clock`: :math:`c_n = 1 - n/N`, :math:`\alpha = 1`.
* :func:`flat_clock`: Lemma 3.5, :math:`c_n = 1` on :math:`[0, D]` over :math:`KD` slots,
  :math:`\alpha_K = 1/\min_s \|(1-s) I_K + s S_K\| = 1 + \pi^2/(8K^2) + O(K^{-3})`.
* :func:`smoothed_clock`: positive averages of output-shifted flat clocks (Lemma 3.6 style), which keep the
  clock rank-one, do not increase the normalization, and smooth the edges; the plateau covers
  :math:`[\ell, u]`.

All functions are classical (NumPy) and return ``(g, h, alpha)`` for
:meth:`_Transducer.to_block_encoding(clock=...) <qrisp.block_encodings._transducer._Transducer.to_block_encoding>`.
"""

from __future__ import annotations

import math

import numpy as np

_MIN_BLOCKS = 2


def uniform_clock(N: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the uniform clock on ``N`` slots: :math:`c_n = 1 - n/N`, normalization one."""
    if N < 1:
        raise ValueError(f"N must be positive, but got {N}.")
    v = np.full(N, 1 / math.sqrt(N))
    return v, v.copy(), 1.0


def clock_weights(g: np.ndarray, h: np.ndarray, alpha: float) -> np.ndarray:
    r"""Return the clock weights :math:`c_n = \alpha \sum_i h_{i+n} g_i` for :math:`0 \le n < N`."""
    N = len(g)
    return alpha * np.correlate(h, g, mode="full")[N - 1 :]


def _flat_vectors(K: int) -> tuple[np.ndarray, np.ndarray, float]:
    r"""Top singular pair of :math:`(1 - s_*) I_K + s_* S_K` at :math:`s_* = (K+1)/(2K+1)` (Lemma 3.5)."""
    s = (K + 1) / (2 * K + 1)
    U, sv, Vt = np.linalg.svd((1 - s) * np.eye(K) + s * np.eye(K, k=-1))
    u, v = np.abs(U[:, 0]), np.abs(Vt[0])  # positive sine sequences
    return u, v, 1.0 / float(sv[0])


def flat_alpha(K: int) -> float:
    r"""Return the optimal flat-clock normalization :math:`\alpha_K` for ``K`` blocks (Lemma 3.5)."""
    if K < _MIN_BLOCKS:
        raise ValueError(f"The block count must be at least {_MIN_BLOCKS}, but got {K}.")
    return _flat_vectors(K)[2]


def select_block_count(delta: float) -> int:
    r"""Return the smallest block count :math:`K \ge 2` with :math:`\alpha_K \le 1 + \delta`."""
    if not delta > 0:
        raise ValueError(f"delta must be positive, but got {delta}.")
    K = _MIN_BLOCKS
    while flat_alpha(K) > 1 + delta:
        K += 1
    return K


def flat_clock(K: int, D: int) -> tuple[np.ndarray, np.ndarray, float]:
    r"""Return the optimal rank-one flat clock of Lemma 3.5.

    The clock lives on :math:`KD` slots, has weights :math:`c_n = 1` for :math:`0 \le n \le D` and
    :math:`0 \le c_n \le 1` otherwise, and the least possible normalization :math:`\alpha_K` for that plateau.

    Parameters
    ----------
    K : int
        Number of blocks, at least 2. Larger ``K`` lowers :math:`\alpha_K` and lengthens the clock.
    D : int
        Plateau width, at least 1.

    Returns
    -------
    tuple(ndarray, ndarray, float)
        ``(g, h, alpha_K)``.

    """
    if K < _MIN_BLOCKS or D < 1:
        raise ValueError(f"Require K >= {_MIN_BLOCKS} and D >= 1, but got K = {K}, D = {D}.")
    u, v, alpha = _flat_vectors(K)
    return np.repeat(v, D) / math.sqrt(D), np.repeat(u, D) / math.sqrt(D), alpha


def boxcar_weights(width: int, folds: int) -> np.ndarray:
    """Return the distribution of a sum of ``folds`` independent uniform integers on ``[0, width)``."""
    if width < 1 or folds < 0:
        raise ValueError(f"Require width >= 1 and folds >= 0, but got {width}, {folds}.")
    p = np.array([1.0])
    for _ in range(folds):
        p = np.convolve(p, np.full(width, 1 / width))
    return p


def smoothed_clock(K: int, ell: int, u: int, width: int, folds: int) -> tuple[np.ndarray, np.ndarray, float]:  # noqa: PLR0913, PLR0917
    r"""Return a rank-one clock with plateau :math:`c_n = 1` on :math:`[\ell, u]` and smoothed edges.

    The output clock of a flat clock with plateau width :math:`D = u - \ell + d`, :math:`d` the support of
    the smoothing distribution, is averaged over shifts :math:`\ell - d + v` with the weights of a
    ``folds``-fold boxcar of ``width``. Averaging keeps the clock rank-one and cannot increase its nuclear
    norm, so :math:`\alpha \le \alpha_K`; each fold smooths the clock-weight edges by one order.

    Parameters
    ----------
    K : int
        Flat-clock block count, at least 2.
    ell, u : int
        Plateau start and end, ``0 <= ell <= u``.
    width : int
        Boxcar width (>= 1).
    folds : int
        Number of boxcar convolutions (>= 0; 0 gives a shifted flat clock).

    Returns
    -------
    tuple(ndarray, ndarray, float)
        ``(g, h, alpha)`` on :math:`N = KD + \max(\ell, d)` slots.

    """
    if not 0 <= ell <= u:
        raise ValueError(f"Require 0 <= ell <= u, but got ell = {ell}, u = {u}.")
    p = boxcar_weights(width, folds)
    d = len(p) - 1
    D = max(1, u - ell + d)
    g_flat, h_flat, alpha_K = flat_clock(K, D)
    offset = ell - d  # shift of the first averaged copy; may be negative
    lead = max(0, -offset)  # shifting g and h together leaves c_n unchanged
    N = K * D + max(ell, d)
    g = np.zeros(N)
    g[lead : lead + K * D] = g_flat
    h_raw = np.zeros(N)
    for v, pv in enumerate(p):
        start = lead + offset + v
        h_raw[start : start + K * D] += pv * h_flat
    norm = float(np.linalg.norm(h_raw))
    return g, h_raw / norm, alpha_K * norm

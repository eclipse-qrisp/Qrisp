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

"""Rank-one clock constructors and time-ordered clock selection (Low, arXiv:2610.01125).

Provides two layers:

1. **Primitive rank-one clocks**: :func:`uniform_clock`, :func:`flat_clock`,
   :func:`smoothed_clock`, and :func:`analytic_clock` (closed-form smoothed flat
   clocks parameterized by catalyst weight ``W`` and precision ``eps`` with no
   horizon ceiling).
2. **Validated time-ordered clock selection** (:func:`time_ordered_clock`):
   combines the validated shifted/L-BFGS search (for compact horizons when
   ``N <= 1024``) with :func:`analytic_clock` fallback for arbitrarily large
   ``alpha * T`` or tight ``eps``.
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

_MIN_BLOCKS = 2
_Z = np.diag([1.0, -1.0])
_X = np.array([[0.0, 1.0], [1.0, 0.0]])
_ALPHA_SAMPLING = 1.2
_ALPHA_COHERENT = 1.95  # any alpha in (1, 2] costs one OAA step
_LBFGS_MIN_EPS = 3e-5
_NMAX_START = 64
_NMAX_LIMIT = 1024
_BREAK = 0.618  # off-grid breakpoint for jump/kink validation drives
_CLOCK_STRATEGIES = ("auto", "analytic", "shifted")


# ---------------------------------------------------------------------------------------------------
# Primitive rank-one clocks
# ---------------------------------------------------------------------------------------------------


def uniform_clock(N: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the uniform clock on ``N`` slots (weights ``1 - n / N``, alpha = 1)."""
    if N < 1:
        raise ValueError(f"N must be positive, but got {N}.")
    v = np.full(N, 1 / math.sqrt(N))
    return v, v.copy(), 1.0


def clock_weights(g: np.ndarray, h: np.ndarray, alpha: float) -> np.ndarray:
    """Return clock weights ``c_n = alpha * sum_i h_{i+n} g_i`` for ``0 <= n < N``."""
    N = len(g)
    return alpha * np.correlate(h, g, mode="full")[N - 1 :]


@functools.lru_cache(maxsize=256)
def _flat_vectors(K: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Top singular pair of ``(1 - s_*) I_K + s_* S_K`` at ``s_* = (K + 1) / (2K + 1)``."""
    s = (K + 1) / (2 * K + 1)
    U, sv, Vt = np.linalg.svd((1 - s) * np.eye(K) + s * np.eye(K, k=-1))
    return np.abs(U[:, 0]), np.abs(Vt[0]), 1.0 / float(sv[0])


def flat_alpha(K: int) -> float:
    """Return the optimal flat-clock normalization ``alpha_K`` for ``K`` blocks."""
    if K < _MIN_BLOCKS:
        raise ValueError(f"The block count must be at least {_MIN_BLOCKS}, but got {K}.")
    return _flat_vectors(K)[2]


def select_block_count(delta: float) -> int:
    """Return the smallest block count ``K >= 2`` with ``alpha_K <= 1 + delta``."""
    if not delta > 0:
        raise ValueError(f"delta must be positive, but got {delta}.")
    # Analytic lower bound from sec(pi / (2K + 1)) <= alpha_K.
    k0 = math.floor(math.pi / (2 * math.acos(1 / (1 + delta))) - 0.5)
    K = max(_MIN_BLOCKS, k0)
    while flat_alpha(K) > 1 + delta:
        K += 1
    return K


def flat_clock(K: int, D: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the optimal rank-one flat clock ``(g, h, alpha_K)`` on ``K * D`` slots (plateau ``[0, D]``)."""
    if K < _MIN_BLOCKS or D < 1:
        raise ValueError(f"Require K >= {_MIN_BLOCKS} and D >= 1, but got K = {K}, D = {D}.")
    u, v, alpha = _flat_vectors(K)
    return np.repeat(v, D) / math.sqrt(D), np.repeat(u, D) / math.sqrt(D), alpha


@functools.lru_cache(maxsize=256)
def boxcar_weights(width: int, folds: int) -> np.ndarray:
    """Return the distribution of a sum of ``folds`` uniform integers on ``[0, width)``."""
    if width < 1 or folds < 0:
        raise ValueError(f"Require width >= 1 and folds >= 0, but got {width}, {folds}.")
    p = np.array([1.0])
    kernel = np.full(width, 1 / width)
    for _ in range(folds):
        p = np.convolve(p, kernel)
    return p


def smoothed_clock(K: int, ell: int, u: int, width: int, folds: int) -> tuple[np.ndarray, np.ndarray, float]:  # noqa: PLR0913, PLR0917
    """Return a rank-one clock ``(g, h, alpha)`` with plateau ``[ell, u]`` and boxcar-smoothed edges."""
    if not 0 <= ell <= u:
        raise ValueError(f"Require 0 <= ell <= u, but got ell = {ell}, u = {u}.")
    p = boxcar_weights(width, folds)
    d = len(p) - 1
    D = max(1, u - ell + d)
    g_flat, h_flat, alpha_K = flat_clock(K, D)
    offset = ell - d
    lead = max(0, -offset)
    N = K * D + max(ell, d)
    g = np.zeros(N)
    g[lead : lead + K * D] = g_flat
    h_raw = np.zeros(N)
    h_conv = np.convolve(h_flat, p)
    start = lead + offset
    h_raw[start : start + len(h_conv)] = h_conv
    norm = float(np.linalg.norm(h_raw))
    return g, h_raw / norm, alpha_K * norm


# ---------------------------------------------------------------------------------------------------
# Closed-form analytic clocks parameterized by catalyst weight W and precision eps
# ---------------------------------------------------------------------------------------------------


def analytic_clock(
    catalyst_weight: float,
    eps: float,
    *,
    coherent: bool = False,
) -> tuple[tuple[np.ndarray, np.ndarray, float], dict[str, Any]]:
    """Return a closed-form positive smoothed clock ``((g, h, alpha), info)`` with no horizon ceiling.

    Uses ``K = 2`` blocks (normalization ``alpha <= flat_alpha(2) < 1.25 <= 2``, valid for both
    sampling and one-step OAA) with plateau ``[0, u]`` sized to ``O(W + log(1/eps) / log(e + log(1/eps)/W))``
    and boxcar smoothing proportional to ``log(1/eps)``.
    """
    W = float(catalyst_weight)
    eps_val = float(eps)
    if not (math.isfinite(W) and W > 0):
        raise ValueError(f"catalyst_weight must be finite and positive, but got {catalyst_weight!r}.")
    if not (math.isfinite(eps_val) and eps_val > 0):
        raise ValueError(f"eps must be finite and positive, but got {eps!r}.")

    log_inv_eps = math.log(max(2.0 / eps_val, math.e))
    tail = log_inv_eps / math.log(math.e + log_inv_eps / max(W, 1.0))
    K = 2
    u = max(4, math.ceil(3.2 * W + 4.0 * tail + 4.0))
    width = 3
    folds = max(2, math.ceil(0.85 * log_inv_eps))
    clock = smoothed_clock(K, 0, u, width, folds)
    info = {
        "kind": "analytic",
        "N": len(clock[0]),
        "alpha": float(clock[2]),
        "params": (K, 0, u, width, folds),
        "coherent": coherent,
        "validation_err": None,
    }
    return clock, info


# ---------------------------------------------------------------------------------------------------
# Classical chain transfer coefficients and validated time-ordered clock selection
# ---------------------------------------------------------------------------------------------------


def _spectral_norm_2x2(M: np.ndarray) -> np.ndarray:
    """Closed-form spectral norm for a batch of 2x2 complex matrices of shape ``(..., 2, 2)``."""
    frob_sq = np.sum(M.real**2 + M.imag**2, axis=(-2, -1))
    det = M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    disc = np.maximum(0.0, frob_sq**2 - 4.0 * (det.real**2 + det.imag**2))
    return np.sqrt(0.5 * (frob_sq + np.sqrt(disc)))


def chain_coefficients(oracles: np.ndarray, w: float, nmax: int) -> np.ndarray:
    """Return transfer coefficients ``G_n`` (``n < nmax``) of the time-ordered chain on a 1-qubit operand."""
    J, dp, _ = oracles.shape
    d = 2
    c = (1 - w / 2) / (1 + w / 2)
    s = math.sqrt(2 * w) / (1 + w / 2)
    cj = c ** np.arange(J + 1)

    def apply_s(pub0, x):
        x0, x1 = x[:, :d], x[:, d:]
        # P_{j+1} = c P_j - i s x0_j with P_0 = pub0, computed stably via IIR filter (no c^{-j} overflow).
        P_from_x = lfilter([1.0], [1.0, -c], -1j * s * x0, axis=0)
        P = np.empty((J + 1, d, d), complex)
        P[0] = pub0
        P[1:] = cj[1:, None, None] * pub0[None] + P_from_x
        out = np.concatenate([s * P[:J] + 1j * c * x0, 1j * x1], axis=1)
        return P[J], out

    G = np.zeros((nmax, d, d), complex)
    G[0], port = apply_s(np.eye(d, dtype=complex), np.zeros((J, dp, d), complex))
    for n in range(1, nmax):
        G[n], port = apply_s(np.zeros((d, d), complex), np.einsum("jab,jbc->jac", oracles, port))
    return G


def cayley_product(blocks: np.ndarray, w: float) -> np.ndarray:
    """Return the time-ordered Cayley product ``U_C`` of blocks ``H_j / alpha`` (index 0 applied first)."""
    U = np.eye(2, dtype=complex)
    eye = np.eye(2)
    for H in blocks:
        U = (eye - 0.5j * w * H) @ np.linalg.inv(eye + 0.5j * w * H) @ U
    return U


def _unit(_j: int) -> float:
    return 1.0


def _instance(theta, norm, J: int, w: float):
    """Build oracles and blocks for ``H(t_j)/alpha = r_j (cos(theta_j) Z + sin(theta_j) X)``."""
    blocks, oracles = [], []
    for j in range(J):
        th, r = theta(j), norm(j)
        H = math.cos(th) * _Z + math.sin(th) * _X
        blocks.append(r * H)
        if norm is _unit:
            oracles.append(H)
        else:
            phi = 2 * math.acos(r)
            a = np.array([[math.cos(phi / 2), math.sin(phi / 2)], [math.sin(phi / 2), -math.cos(phi / 2)]])
            oracles.append(np.kron(a, H))
    return np.array(oracles), np.array(blocks), w


@functools.lru_cache(maxsize=16)
def _static_attenuation_coefficients(alpha_T: float, J: int, nmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Transfer coefficients ``G_n(r)`` and exact ``U_C(r)`` for static attenuated ``r * H``, ``r in [-1, 1]``."""
    pos = np.linspace(0.02, 1.0, 50)
    rs = np.concatenate([-pos, [0.0], pos])
    w = alpha_T / J
    cc = (1 - w / 2) / (1 + w / 2)
    ss = math.sqrt(2 * w) / (1 + w / 2)
    cj = cc ** np.arange(J + 1)
    sr = np.sqrt(np.maximum(0.0, 1.0 - rs**2))

    def apply_s(pub0, x0, x1):
        P_from_x = lfilter([1.0], [1.0, -cc], -1j * ss * x0, axis=0)
        P = np.empty((J + 1, len(rs)), complex)
        P[0] = pub0
        P[1:] = cj[1:, None] * pub0[None, :] + P_from_x
        return P[J], ss * P[:J] + 1j * cc * x0, 1j * x1

    G = np.zeros((nmax, len(rs)), complex)
    G[0], out0, out1 = apply_s(
        np.ones(len(rs), complex), np.zeros((J, len(rs)), complex), np.zeros((J, len(rs)), complex)
    )
    for n in range(1, nmax):
        nx0 = rs[None, :] * out0 + sr[None, :] * out1
        nx1 = sr[None, :] * out0 - rs[None, :] * out1
        G[n], out0, out1 = apply_s(np.zeros(len(rs), complex), nx0, nx1)

    U_C = ((1.0 - 0.5j * w * rs) / (1.0 + 0.5j * w * rs)) ** J
    return G, U_C


def static_attenuation_error(c: np.ndarray, alpha_T: float, J: int) -> float:
    """Return the worst error over static attenuated oracles ``r * H`` with ``r in [-1, 1]``."""
    G, U_C = _static_attenuation_coefficients(alpha_T, J, len(c))
    return float(np.max(np.abs(c @ G - U_C)))


@functools.lru_cache(maxsize=16)
def _families(alpha_T: float, J: int):
    """Deterministic design and disjoint validation families of HAM-T oracles."""
    w = alpha_T / J
    design = [
        _instance(lambda j, o=o, p=p: o * (j / J) + p, _unit, J, w)
        for o, p in itertools.product((0.25, 1.0, 2.5, 6.0, 24.0), (0.0, 2.3))
    ]
    design += [
        _instance(lambda j, o=o: o * (j / J), lambda j, a=a: 0.95 - a * 0.5 * (1 + math.sin(5 * j / J)), J, w)
        for o, a in ((1.0, 0.4), (4.0, 0.8))
    ]
    design += [_instance(lambda _j: 0.0, lambda _j, r=r: r, J, w) for r in (0.2, 0.55, 0.85)]
    rng = np.random.default_rng(7)
    edges, xi = np.sort(rng.uniform(0, 1, 31)), 0.6 * rng.choice([-1.0, 1.0], 32)
    validation = [
        _instance(lambda j: 2.0 * (j / J) + 1.2 * (j / J >= _BREAK), _unit, J, w),
        _instance(lambda j: 8.0 * abs(j / J - _BREAK), _unit, J, w),
        _instance(lambda j: 2.0 * (j / J) + xi[np.searchsorted(edges, j / J, side="right")], _unit, J, w),
    ]
    validation += [
        _instance(lambda j, o=o: o * (j / J), lambda j, a=a: 0.95 - a * 0.5 * (1 + math.sin(3 * j / J)), J, w)
        for o, a in ((1.0, 0.3), (2.5, 0.6), (0.5, 0.9))
    ]
    return design, validation


@functools.lru_cache(maxsize=16)
def _family_coefficients(alpha_T: float, J: int, nmax: int):
    design, validation = _families(alpha_T, J)

    def coeffs(family):
        return [(chain_coefficients(orc, w, nmax), cayley_product(blk, w)) for orc, blk, w in family]

    return coeffs(design), coeffs(validation)


def worst_error(c: np.ndarray, instances) -> float:
    """Return the largest spectral error ``||sum_n c_n G_n - U_C||_2`` over ``instances``."""
    return max(float(np.linalg.norm(np.tensordot(c, G[: len(c)], axes=1) - U, 2)) for G, U in instances)


_BANK_DENSE_DP = 48
_BANK_MAX_DP = 199


@functools.lru_cache(maxsize=8)
def _shifted_bank(nmax: int):
    """Shifted smoothed clocks with ``K * D <= nmax``, sorted by ``K * D``."""
    bank = []
    for K in (2, 3):
        max_D = nmax // K
        for width in range(2, 11):
            for folds in range(1, 8):
                d = folds * (width - 1)
                if d > max_D:
                    break
                max_Dp = min(_BANK_MAX_DP, max_D - d)
                dp_vals = range(min(_BANK_DENSE_DP, max_Dp + 1))
                if max_Dp >= _BANK_DENSE_DP:
                    dp_vals = itertools.chain(dp_vals, range(_BANK_DENSE_DP, max_Dp + 1, 4))
                for Dp in dp_vals:
                    D = Dp + d
                    l0 = K * D + d
                    g, h, a = smoothed_clock(K, l0, l0 + Dp, width, folds)
                    bank.append((K * D, K, Dp, width, folds, d, D, l0, float(a), clock_weights(g, h, a)))
    bank.sort(key=lambda entry: entry[0])
    return bank


def _shifted_candidates(instances, eps: float, nmax: int):
    """Return ``(N, alpha, params)`` of all translated smoothed clocks reaching ``eps`` on ``instances``."""
    bank = _shifted_bank(nmax)
    max_c_len = 0
    for kd, *_rest, c in bank:
        if kd > nmax:
            break
        max_c_len = max(max_c_len, len(c))
    if max_c_len == 0:
        return []

    fft_len = 1 << (nmax + max_c_len - 2).bit_length()
    flat_fft = [(np.fft.fft(G[:nmax].reshape(nmax, 4), n=fft_len, axis=0), U) for G, U in instances]

    found = []
    for kd, K, Dp, width, folds, d, D, l0, a, c in bank:
        if kd > nmax:
            break
        lmax = nmax - kd
        ls = np.arange(lmax + 1)
        idx = ls - l0 + len(c) - 1
        ok = (idx >= 0) & (idx < nmax + len(c) - 1)
        c_fft = np.fft.fft(c[::-1], n=fft_len)[:, None]

        worst = np.zeros(len(ls))
        for Gf_fft, U in flat_fft:
            corr = np.fft.ifft(Gf_fft * c_fft, axis=0)
            E = np.zeros((len(ls), 4), complex)
            E[ok] = corr[idx[ok]]
            worst = np.maximum(worst, _spectral_norm_2x2(E.reshape(len(ls), 2, 2) - U[None]))
            if worst.min() > eps:
                break
        else:
            found += [
                (kd + max(int(s), d), a, (K, int(s), int(s) + Dp, width, folds))
                for s in ls[worst <= eps]
                if kd + max(int(s), d) <= nmax
            ]
    return found


def _cost(N: int, alpha: float, coherent: bool) -> float:
    return float(N) if coherent else alpha**2 * N


def uniform_shifted_clock(alpha_T: float, J: int, eps: float, coherent: bool = False):
    """Return the lowest-cost validated shifted smoothed clock ``((g, h, alpha), info)``, or ``None``."""
    nmax = _NMAX_START
    while nmax <= _NMAX_LIMIT:
        design, validation = _family_coefficients(alpha_T, J, nmax)
        candidates = sorted(
            _shifted_candidates(design, eps / 2, nmax), key=lambda x: (_cost(x[0], x[1], coherent), x[0])
        )
        for N, a, params in candidates:
            clock = smoothed_clock(*params)
            cw = clock_weights(*clock)
            err = max(worst_error(cw, validation), static_attenuation_error(cw, alpha_T, J))
            if err <= eps:
                return clock, {"kind": "shifted", "N": N, "alpha": a, "params": params, "validation_err": err}
        nmax *= 2
    return None


def optimize_rank1_clock(  # noqa: PLR0913
    rows: np.ndarray,
    targets: np.ndarray,
    alpha: float,
    init: tuple,
    *,
    stages: tuple = (15.0, 60.0, 250.0),
    maxiter: int = 300,
):
    """Minimize ``max_m |sum_n c_n(g, h) R_{m,n} - t_m|`` over unit real ``g, h`` via L-BFGS."""
    rows = np.asarray(rows, complex)
    targets = np.asarray(targets, complex)
    N = rows.shape[1]
    g0, h0 = (np.asarray(v, float) / np.linalg.norm(v) for v in init)
    x = np.concatenate([g0, h0])

    def max_err(v):
        g, h = v[:N] / np.linalg.norm(v[:N]), v[N:] / np.linalg.norm(v[N:])
        return float(np.max(np.abs(rows @ clock_weights(g, h, alpha) - targets)))

    for scale in stages:
        beta = scale / max(max_err(x), 1e-12)

        def loss(v, beta=beta):
            gn, hn = float(np.linalg.norm(v[:N])), float(np.linalg.norm(v[N:]))
            g, h = v[:N] / gn, v[N:] / hn
            res = rows @ clock_weights(g, h, alpha) - targets
            errs = np.sqrt(res.real**2 + res.imag**2 + 1e-30)
            emax = float(errs.max())
            ex = np.exp(beta * (errs - emax))
            total = float(ex.sum())
            wts = np.real(((ex / total) / errs * np.conj(res)) @ rows)
            grad_h = alpha * np.convolve(wts, g)[:N]
            grad_g = alpha * np.correlate(h, wts, mode="full")[N - 1 :]
            grad = np.concatenate([(grad_g - g @ grad_g * g) / gn, (grad_h - h @ grad_h * h) / hn])
            return emax + math.log(total) / beta, grad

        x = minimize(loss, x, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-12}).x
    g, h = x[:N] / np.linalg.norm(x[:N]), x[N:] / np.linalg.norm(x[N:])
    return g, h, max_err(x)


def _design_rows(instances, N: int):
    """Build scalar optimizer rows scaled so entrywise error bounds the 2x2 spectral norm."""
    rows, tgts = [], []
    for G, U in instances:
        for a, b in itertools.product(range(2), range(2)):
            rows.append(4 * G[:N, a, b])
            tgts.append(4 * U[a, b])
    return np.array(rows), np.array(tgts)


def _shifted_warm_start(N: int):
    """Return a deterministic positive smoothed clock of exact length ``N``."""
    for d in range(1, N):
        for width, folds in itertools.product(range(2, 9), range(1, 6)):
            if folds * (width - 1) != d:
                continue
            for ell in range(N):
                Dp = (N - max(ell, d)) // 2 - d
                if Dp >= 0 and 2 * (Dp + d) + max(ell, d) == N:
                    g, h, _ = smoothed_clock(2, ell, ell + Dp, width, folds)
                    return g, h
    v = np.ones(N) / math.sqrt(N)
    return v, v.copy()


def rank1_clock(alpha_T: float, J: int, eps: float, alpha: float, n_hi: int):
    """Return the shortest validated L-BFGS clock with ``N < n_hi``, or ``None``."""
    design, validation = _family_coefficients(alpha_T, J, max(n_hi, 8))
    best = None

    def attempt(N):
        rows, tgts = _design_rows(design, N)
        g, h, derr = optimize_rank1_clock(rows, tgts, alpha, _shifted_warm_start(N))
        if derr > eps / 2:
            return None
        cw = clock_weights(g, h, alpha)
        err = max(worst_error(cw, validation), static_attenuation_error(cw, alpha_T, J))
        return ((g, h, alpha), {"kind": "rank1", "N": N, "alpha": alpha, "validation_err": err}) if err <= eps else None

    lo, hi = 1, n_hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        res = attempt(mid)
        if res is not None:
            best, hi = res, mid
        else:
            lo = mid
    return best


def _validated_analytic_clock(
    alpha_T: float, J: int, eps: float, *, coherent: bool = False
) -> tuple[tuple[np.ndarray, np.ndarray, float], dict[str, Any]]:
    """Return an ``analytic_clock`` verified against the static attenuation sweep over ``r in [-1, 1]``."""
    scale = 1.0
    while True:
        clock, info = analytic_clock(alpha_T * scale, eps / scale, coherent=coherent)
        err = static_attenuation_error(clock_weights(*clock), alpha_T, J)
        if err <= eps:
            info["validation_err"] = err
            return clock, info
        if scale >= 16.0:  # noqa: PLR2004
            raise RuntimeError(
                f"Could not construct a validated clock meeting eps = {eps:.3g} "
                f"(best static-attenuation error {err:.3g})."
            )
        scale *= 1.5
def time_ordered_clock(
    alpha_T: float,
    J: int,
    eps: float,
    coherent: bool = False,
    *,
    strategy: str = "auto",
):
    """Select a rank-one clock ``((g, h, alpha), info)`` for the time-ordered chain.

    Parameters
    ----------
    alpha_T : float
        Dimensionless evolution budget ``alpha * T``.
    J : int
        Number of discrete time steps (``J >= 2``).
    eps : float
        Target clock approximation error.
    coherent : bool, optional
        If ``True``, prefer clocks with ``alpha <= 2`` suitable for 1-step OAA.
    strategy : {"auto", "analytic", "shifted"}, optional
        - ``"auto"`` (default): tries the compact validated shifted / L-BFGS clock when
          within ``N <= 1024`` and falls back seamlessly to :func:`analytic_clock`
          for arbitrarily large ``alpha_T`` or tight ``eps``.
        - ``"analytic"``: closed-form positive smoothed clock (no empirical fitting,
          zero bank precomputation, no horizon ceiling).
        - ``"shifted"``: positive shifted smoothed clock (falling back to analytic if
          ``N > 1024``).

    """
    if strategy not in _CLOCK_STRATEGIES:
        raise ValueError(f"Unknown clock strategy {strategy!r}; use one of {_CLOCK_STRATEGIES}.")
    if isinstance(alpha_T, (bool, complex, np.complexfloating)) or not isinstance(alpha_T, (int, float, np.number)):
        raise ValueError(f"alpha_T must be finite and positive, but got {alpha_T!r}.")
    alpha_T_f = float(alpha_T)
    if not (math.isfinite(alpha_T_f) and alpha_T_f > 0):
        raise ValueError(f"alpha_T must be finite and positive, but got {alpha_T!r}.")
    if not (isinstance(J, int) and not isinstance(J, bool) and J >= _MIN_BLOCKS):
        raise ValueError(f"J must be a Python int >= {_MIN_BLOCKS}, but got {J!r}.")
    if isinstance(eps, (bool, complex, np.complexfloating)) or not isinstance(eps, (int, float, np.number)):
        raise ValueError(f"eps must be finite and positive, but got {eps!r}.")
    eps_f = float(eps)
    if not (math.isfinite(eps_f) and eps_f > 0):
        raise ValueError(f"eps must be finite and positive, but got {eps!r}.")

    if strategy == "analytic" or alpha_T_f > _NMAX_LIMIT / 4:
        return _validated_analytic_clock(alpha_T_f, J, eps_f, coherent=coherent)

    shifted = uniform_shifted_clock(alpha_T_f, J, eps_f, coherent)
    if shifted is None:
        return _validated_analytic_clock(alpha_T_f, J, eps_f, coherent=coherent)

    clock, info = shifted
    if strategy == "auto" and eps_f >= _LBFGS_MIN_EPS:
        target = _ALPHA_COHERENT if coherent else _ALPHA_SAMPLING
        res = rank1_clock(alpha_T_f, J, eps_f, target, info["N"])
        if res is not None and _cost(res[1]["N"], target, coherent) < _cost(info["N"], info["alpha"], coherent):
            return res
    return clock, info

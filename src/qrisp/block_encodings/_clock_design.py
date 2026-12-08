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

r"""Uniform clock design for the time-ordered chain (private prototype, milestone M2-0 for :math:`H(t)`).

A clock is chosen classically from the chain's transfer coefficients :math:`G_n` (Low, arXiv:2610.01125,
Sec. 2-3). To be valid for *every* HAM-T with the given :math:`(\alpha T, J)`, it is designed on a deterministic
family of time-indexed oracles and accepted only after a check on a second, disjoint family:

* **design family:** rotating drives :math:`H(t) = \cos(\omega t + \varphi) Z + \sin(\omega t + \varphi) X`
  over several :math:`\omega T`, and oracles with an attenuation ancilla (block norm varying in time);
* **validation family:** a jump, a kink and a telegraph-noise drive, and attenuated oracles with other norm
  profiles.

Two clock constructions:

* :func:`uniform_shifted_clock`: the smoothed clock of :mod:`qrisp.block_encodings._clocks` with its plateau
  translated to the group delay (Low, Thm 3.8, eq. 3.74a). Positive weights, so :math:`\alpha \le \alpha_K`.
  Reliable at every precision.
* :func:`optimize_rank1_clock`: a signed rank-one clock :math:`(g, h)` optimized directly with L-BFGS at a fixed
  normalization. Much shorter horizons at :math:`\varepsilon \ge 10^{-4}`, but it can overfit, so
  :func:`time_ordered_clock` only accepts it after validation and falls back to the shifted clock otherwise.
"""

from __future__ import annotations

import functools
import itertools
import math

import numpy as np
from scipy.optimize import minimize
from scipy.signal import fftconvolve

from qrisp.block_encodings._clocks import boxcar_weights, clock_weights, smoothed_clock

_Z = np.diag([1.0, -1.0])
_X = np.array([[0.0, 1.0], [1.0, 0.0]])
_ALPHA_SAMPLING = 1.2
_ALPHA_COHERENT = 1.95  # anything in (1, 2] costs one amplification step (x3)
_LBFGS_MIN_EPS = 3e-5  # below this L-BFGS rarely validates (M2-0); the validation gate guards correctness
_NMAX_START = 64
_NMAX_LIMIT = 1024
_BREAK = 0.618  # breakpoint of the jump and kink validation drives (off the dyadic grid)


# ---------------------------------------------------------------------------------------------------
# classical lift of the chain (vectorized: the taps form a linear recurrence)
# ---------------------------------------------------------------------------------------------------
def chain_coefficients(oracles: np.ndarray, w: float, nmax: int) -> np.ndarray:
    r"""Return :math:`G_n`, :math:`n < N_{\max}`, of the time-ordered chain on a 1-qubit operand.

    ``oracles`` has shape ``(J, 2a, 2a)``: per time step, a self-inverse unitary on (ancilla, operand) with the
    zero-ancilla states first. Tap :math:`j` couples the public state with the zero-ancilla component of label
    :math:`j` by :math:`\begin{pmatrix} c & -is \\ s & ic \end{pmatrix}` and multiplies the other ancilla states of
    label :math:`j` by :math:`i` (Chen et al., eqs. 18, 21), so the public value before tap :math:`j` is
    :math:`P_j = c^j (P_0 - is \sum_{k<j} c^{-(k+1)} x_k)`.
    """
    J, dp, _ = oracles.shape
    d = 2
    c, s = (1 - w / 2) / (1 + w / 2), math.sqrt(2 * w) / (1 + w / 2)
    cj = c ** np.arange(J + 1)
    inv = c ** (-(np.arange(J) + 1.0))

    def apply_s(pub0, x):
        x0, x1 = x[:, :d], x[:, d:]
        csum = np.concatenate([np.zeros((1, d, d), complex), np.cumsum(inv[:, None, None] * x0, axis=0)])
        P = cj[:, None, None] * (pub0[None] - 1j * s * csum)
        out = np.concatenate([s * P[:J] + 1j * c * x0, 1j * x1], axis=1)
        return P[J], out

    G = np.zeros((nmax, d, d), complex)
    G[0], port = apply_s(np.eye(d, dtype=complex), np.zeros((J, dp, d), complex))
    for n in range(1, nmax):
        G[n], port = apply_s(np.zeros((d, d), complex), np.einsum("jab,jbc->jac", oracles, port))
    return G


def cayley_product(blocks: np.ndarray, w: float) -> np.ndarray:
    r"""The time-ordered Cayley product :math:`U_C` of the blocks :math:`H_j/\alpha` (first applied first)."""
    U = np.eye(2, dtype=complex)
    for H in blocks:
        U = (np.eye(2) - 0.5j * w * H) @ np.linalg.inv(np.eye(2) + 0.5j * w * H) @ U
    return U


def _instance(theta, norm, J, w):
    """Oracles and blocks for H(t_j)/alpha = r_j (cos theta_j Z + sin theta_j X); an attenuation qubit if r_j < 1."""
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


def _unit(j):
    return 1.0


@functools.lru_cache(maxsize=16)
def _families(alpha_T: float, J: int):
    """Deterministic design and validation families of HAM-T oracles (time grid t_j = j / J in units of T)."""
    w = alpha_T / J
    t = lambda j: j / J  # noqa: E731
    design = [
        _instance(lambda j, o=o, p=p: o * t(j) + p, _unit, J, w)
        for o, p in itertools.product((0.25, 1.0, 2.5, 6.0, 24.0), (0.0, 2.3))
    ]
    design += [
        _instance(lambda j, o=o: o * t(j), lambda j, a=a: 0.95 - a * 0.5 * (1 + math.sin(5 * t(j))), J, w)
        for o, a in ((1.0, 0.4), (4.0, 0.8))
    ]
    rng = np.random.default_rng(7)
    edges, xi = np.sort(rng.uniform(0, 1, 31)), 0.6 * rng.choice([-1.0, 1.0], 32)
    validation = [
        _instance(lambda j: 2.0 * t(j) + 1.2 * (t(j) >= _BREAK), _unit, J, w),
        _instance(lambda j: 8.0 * abs(t(j) - _BREAK), _unit, J, w),
        _instance(lambda j: 2.0 * t(j) + xi[np.searchsorted(edges, t(j), side="right")], _unit, J, w),
    ]
    validation += [
        _instance(lambda j, o=o: o * t(j), lambda j, a=a: 0.95 - a * 0.5 * (1 + math.sin(3 * t(j))), J, w)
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
    r"""Largest :math:`\|\sum_n c_n G_n - U_C\|` over a family."""
    return max(float(np.linalg.norm(np.tensordot(c, G[: len(c)], axes=1) - U, 2)) for G, U in instances)


# ---------------------------------------------------------------------------------------------------
# uniform shifted clock (positive weights)
# ---------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _shifted_bank():
    bank = []
    for K, width, folds, Dp in itertools.product((2, 3), range(2, 11), range(1, 8), [*range(48), *range(48, 200, 4)]):
        d = len(boxcar_weights(width, folds)) - 1
        D = Dp + d
        l0 = K * D + d
        g, h, a = smoothed_clock(K, l0, l0 + Dp, width, folds)
        bank.append((K, Dp, width, folds, d, D, l0, float(a), clock_weights(g, h, a)))
    return bank


def _shifted_candidates(instances, eps: float, nmax: int):
    """(N, alpha, params) of every translated smoothed clock reaching eps on all instances (FFT over shifts)."""
    flat = [(G[:nmax].reshape(nmax, -1), U) for G, U in instances]
    found = []
    for K, Dp, width, folds, d, D, l0, a, c in _shifted_bank():
        lmax = nmax - K * D
        if lmax < 0:
            continue
        ls = np.arange(lmax + 1)
        idx = ls - l0 + len(c) - 1
        worst = np.zeros(len(ls))
        for Gf, U in flat:
            corr = np.stack([fftconvolve(Gf[:, e], c[::-1]) for e in range(Gf.shape[1])], axis=1)
            E = np.zeros((len(ls), Gf.shape[1]), complex)
            ok = (idx >= 0) & (idx < len(corr))
            E[ok] = corr[idx[ok]]
            worst = np.maximum(worst, np.linalg.norm(E.reshape(len(ls), 2, 2) - U[None], ord=2, axis=(1, 2)))
            if worst.min() > eps:
                break
        found += [
            (K * D + max(int(s), d), a, (K, int(s), int(s) + Dp, width, folds))
            for s in ls[worst <= eps]
            if K * D + max(int(s), d) <= nmax  # with l < d the clock is K D + d long
        ]
    return found


def _cost(N: int, alpha: float, coherent: bool) -> float:
    return float(N) if coherent else alpha**2 * N


def uniform_shifted_clock(alpha_T: float, J: int, eps: float, coherent: bool = False):
    """Best translated smoothed clock designed at eps/2 on the design family and verified at eps on validation.

    Returns ``((g, h, alpha), info)`` or raises if no clock within the horizon limit qualifies.
    """
    nmax = _NMAX_START
    while nmax <= _NMAX_LIMIT:
        design, validation = _family_coefficients(alpha_T, J, nmax)
        for N, a, params in sorted(
            _shifted_candidates(design, eps / 2, nmax), key=lambda x: (_cost(x[0], x[1], coherent), x[0])
        ):
            clock = smoothed_clock(*params)
            err = worst_error(clock_weights(*clock), validation)
            if err <= eps:
                return clock, {"kind": "shifted", "N": N, "alpha": a, "params": params, "validation_err": err}
        nmax *= 2
    raise ValueError(f"No shifted clock reaches eps = {eps} within N <= {_NMAX_LIMIT}.")


# ---------------------------------------------------------------------------------------------------
# signed rank-one clock (L-BFGS)
# ---------------------------------------------------------------------------------------------------
def optimize_rank1_clock(  # noqa: PLR0913
    rows: np.ndarray,
    targets: np.ndarray,
    alpha: float,
    init: tuple,
    *,
    stages: tuple = (15.0, 60.0, 250.0),
    maxiter: int = 300,
):
    r"""Minimize :math:`\max_m |\sum_n c_n(g, h) R_{m,n} - t_m|` over unit real :math:`g, h` at fixed ``alpha``.

    LogSumExp continuation with exact gradients of the cross-correlation :math:`c_n = \alpha\sum_i h_{i+n} g_i`.
    Deterministic given ``init``. Returns ``(g, h, max_error)``.
    """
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
    """Scalar rows for the optimizer: every matrix entry, scaled so entry error eps/8 bounds the 2x2 norm by eps/2."""
    rows, tgts = [], []
    for G, U in instances:
        for a, b in itertools.product(range(2), range(2)):
            rows.append(4 * G[:N, a, b])
            tgts.append(4 * U[a, b])
    return np.array(rows), np.array(tgts)


def _shifted_warm_start(N: int):
    """A deterministic positive clock of length exactly N (shifted smoothed, smallest valid parameters)."""
    for d in range(1, N):
        for width, folds in itertools.product(range(2, 9), range(1, 6)):
            if len(boxcar_weights(width, folds)) - 1 != d:
                continue
            for ell in range(N):
                Dp = (N - max(ell, d)) // 2 - d
                if Dp >= 0 and 2 * (Dp + d) + max(ell, d) == N:
                    g, h, _ = smoothed_clock(2, ell, ell + Dp, width, folds)
                    return g, h
    v = np.ones(N) / math.sqrt(N)
    return v, v.copy()


def rank1_clock(alpha_T: float, J: int, eps: float, alpha: float, n_hi: int):
    """Shortest verified L-BFGS clock with N < n_hi (bisection), or None."""
    design, validation = _family_coefficients(alpha_T, J, max(n_hi, 8))
    best = None

    def attempt(N):
        rows, tgts = _design_rows(design, N)
        g, h, derr = optimize_rank1_clock(rows, tgts, alpha, _shifted_warm_start(N))
        if derr > eps / 2:
            return None
        err = worst_error(clock_weights(g, h, alpha), validation)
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


def time_ordered_clock(alpha_T: float, J: int, eps: float, coherent: bool = False):
    r"""Choose a validated rank-one clock for the time-ordered chain with :math:`w = \alpha T / J`.

    The uniform shifted clock is always computed. At ``eps >= 3e-5`` an L-BFGS clock at normalization 1.2
    (sampling) or 1.95 (coherent) is tried below the shifted clock's horizon and kept only if it passes the
    validation family and has a lower effective cost (:math:`\alpha^2 N` for sampling, :math:`N` coherent).

    Returns
    -------
    tuple
        ``((g, h, alpha), info)``, ready for ``to_block_encoding(clock=...)``.

    """
    clock, info = uniform_shifted_clock(alpha_T, J, eps, coherent)
    if eps >= _LBFGS_MIN_EPS:
        target = _ALPHA_COHERENT if coherent else _ALPHA_SAMPLING
        res = rank1_clock(alpha_T, J, eps, target, info["N"])
        if res is not None and _cost(res[1]["N"], target, coherent) < _cost(info["N"], info["alpha"], coherent):
            return res
    return clock, info

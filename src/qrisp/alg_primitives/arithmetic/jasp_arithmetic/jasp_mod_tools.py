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

"""Modular-arithmetic helpers shared across Python ints, traced JAX scalars, and BigInteger."""

# All functions are JAX-friendly under tracing and avoid Python-side int() casts
# and non-traceable conditionals where they could occur during tracing.
#
# Notes
# -----
# - For BigInteger inputs, operations stay in BigInteger space.
# - For Python ints, standard integer arithmetic is used.
# - best_montgomery_shift implements the paper's choice using N when available,
#   and falls back to ceil(log2(n)) when N is not provided.

from typing import cast

import jax.numpy as jnp
import numpy as np
from jax import Array, jit, lax

from qrisp import check_for_tracing_mode

from .jasp_bigintiger import (
    DTYPE,
    BigInteger,
    bi_modinv,
    bi_montgomery_decode,
    bi_montgomery_encode,
)

# Number of bits of a BigInteger limb
_LIMB_BITS = jnp.iinfo(DTYPE).bits
_ALL_ONES_64 = 2**64 - 1


def _low_64_bits(value: int | BigInteger | Array) -> Array:
    """Return ``value`` modulo ``2**64`` as an unsigned 64-bit integer.

    Parameters
    ----------
    value : int, BigInteger or Array
        A non-negative integer.

    Returns
    -------
    Array
        The low 64 bits, of dtype ``uint64``.

    """
    if isinstance(value, BigInteger):
        digits = value.digits.astype(jnp.uint64)
        low = digits[0]
        if digits.shape[0] > 1:
            low = low | (digits[1] << jnp.uint64(_LIMB_BITS))
        return low
    if isinstance(value, (int, np.integer)):
        return jnp.asarray(int(value) & _ALL_ONES_64, dtype=jnp.uint64)
    return jnp.asarray(value).astype(jnp.uint64)


def _jax_mod(value: int | Array, modulus: int | Array) -> Array:
    """Compute ``value % modulus`` for a JAX integer of any signedness, for 0 < modulus < 2**63.

    An unsigned value is reduced in unsigned arithmetic, a signed one in int64.

    Parameters
    ----------
    value : int or jnp scalar
        The integer to reduce.
    modulus : int or jnp scalar
        Modulus.

    Returns
    -------
    jnp scalar
        ``value % modulus``, of dtype ``uint64``.

    """
    value = jnp.asarray(value)
    # Casting an unsigned value of 2**63 or more to int64 would make it negative
    if jnp.issubdtype(value.dtype, jnp.unsignedinteger):
        return value.astype(jnp.uint64) % jnp.asarray(modulus).astype(jnp.uint64)
    return (value.astype(jnp.int64) % jnp.asarray(modulus, dtype=jnp.int64)).astype(jnp.uint64)


@jit
def _jax_mulmod(a: int | Array, b: int | Array, modulus: int | Array) -> Array:
    """Compute ``a * b % modulus`` for JAX integers without overflow, for 0 < modulus < 2**63.

    The product is built bit by bit (double and add) in unsigned 64-bit
    arithmetic, where every intermediate value stays below 2 * modulus < 2**64.
    Computing ``a * b`` directly would overflow int64 as soon as the modulus
    exceeds 2**31.5.

    Parameters
    ----------
    a : int or jnp scalar
        First factor.
    b : int or jnp scalar
        Second factor.
    modulus : int or jnp scalar
        Modulus.

    Returns
    -------
    jnp scalar
        ``a * b % modulus`` with the dtype of the modulus.

    """
    dtype = jnp.asarray(modulus).dtype
    n = jnp.asarray(modulus, dtype=jnp.int64).astype(jnp.uint64)
    a = _jax_mod(a, modulus)
    b = _jax_mod(b, modulus)

    def body_fun(i: Array, acc: Array) -> Array:
        # Bits of b from the most significant one (b < modulus < 2**63 has 63 bits)
        bit = (b >> (jnp.uint64(62) - i.astype(jnp.uint64))) & jnp.uint64(1)
        acc = (acc * jnp.uint64(2)) % n
        return jnp.where(bit == jnp.uint64(1), (acc + a) % n, acc)

    return lax.fori_loop(0, 63, body_fun, jnp.zeros_like(a)).astype(dtype)


def _mulmod(a: int | Array, b: int | Array, modulus: int | Array) -> int | Array:
    """Compute ``a * b % modulus`` exactly, also for JAX integers whose product would overflow int64.

    Parameters
    ----------
    a : int or jnp scalar
        First factor.
    b : int or jnp scalar
        Second factor.
    modulus : int or jnp scalar
        Modulus.

    Returns
    -------
    int or jnp scalar
        ``a * b % modulus``, as a JAX scalar if any input is a JAX array.

    """
    if isinstance(a, Array) or isinstance(b, Array) or isinstance(modulus, Array):
        return _jax_mulmod(a, b, modulus)
    if all(isinstance(v, (int, np.integer)) for v in (a, b, modulus)):
        return (int(a) * int(b)) % int(modulus)
    return ((a % modulus) * (b % modulus)) % modulus


@jit
def pow2_mod_N(m: int | Array, N: int | Array) -> Array:
    """Compute ``2 ** m % N`` for traced scalar inputs.

    Uses square-and-multiply inside ``lax.while_loop`` so the computation
    remains valid under JAX tracing. The modular products are computed with
    ``_jax_mulmod``, so moduli up to ``2 ** 63`` do not overflow.

    Parameters
    ----------
    m : int or jnp scalar
        Non-negative exponent, typically traced under JAX.
    N : int or jnp scalar
        Positive modulus below ``2 ** 63``.

    Returns
    -------
    jnp scalar
        ``2 ** m % N`` with the modulus dtype.

    """
    m = jnp.asarray(m, dtype=jnp.int64)
    N = jnp.asarray(N)
    base = jnp.asarray(2, dtype=N.dtype)

    # State tuple: (result, base, exponent, modulus)
    init_state = (jnp.asarray(1, dtype=N.dtype) % N, base % N, m, N)

    def cond_fun(state: tuple[Array, Array, Array, Array]) -> Array:
        _, _, exp, _ = state
        return exp > 0

    def body_fun(state: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        res, b, exp, mod = state

        # If exp is odd, update result: res = (res * b) % mod
        # jax.lax.select acts like an if-else statement without breaking traceability
        is_odd = exp % 2 == 1
        res = lax.select(is_odd, _jax_mulmod(res, b, mod), res)

        # Square the base and halve the exponent
        b = _jax_mulmod(b, b, mod)
        exp = exp // 2

        return (res, b, exp, mod)

    result, _, _, _ = lax.while_loop(cond_fun, body_fun, init_state)
    return result


def bi_pow2mod(exp: int | Array, mod_bi: BigInteger) -> BigInteger:
    """Compute ``2 ** exp % mod_bi`` as a BigInteger.

    Uses square-and-multiply in double-width BigInteger space so that
    intermediate products cannot overflow.  Both *exp* and *mod_bi* may
    contain traced JAX values.

    Parameters
    ----------
    exp : int or jnp scalar
        Non-negative exponent (may be a JAX tracer).
    mod_bi : BigInteger
        Modulus (same fixed width as the desired result).

    Returns
    -------
    BigInteger
        ``2 ** exp % mod_bi`` with the same limb count as *mod_bi*.

    """
    k = mod_bi.digits.shape[0]
    # Double width to avoid wraparound in intermediate products
    mod_w = mod_bi.get_larger()
    init_result = BigInteger.create(1, 2 * k)
    init_base = BigInteger.create(2, 2 * k)

    def cond_fn(state):
        _, _, e = state
        return e > 0

    def body_fn(state):
        result, base, e = state
        odd = (e & jnp.int64(1)) == jnp.int64(1)
        new_result = (result * base) % mod_w
        # Select without lax.cond to keep the pytree flat
        result = BigInteger(jnp.where(odd, new_result.digits, result.digits))
        base = (base * base) % mod_w
        e = e >> jnp.int64(1)
        return result, base, e

    result, _, _ = lax.while_loop(cond_fn, body_fn, (init_result, init_base, jnp.int64(exp)))
    # Truncate back — result < mod_bi < 2^(32k)
    return BigInteger(result.digits[:k])


def pow2mod(exp: int | Array, modulus: int | BigInteger | Array) -> int | Array | BigInteger:
    """Compute ``2 ** exp % modulus`` across static ints, traced ints, and BigInteger.

    Dispatches to ``bi_pow2mod`` for BigInteger moduli, ``pow2_mod_N`` for
    traced scalar moduli, and Python ``pow`` in static scalar mode.

    Parameters
    ----------
    exp : int or jnp scalar
        Non-negative exponent.
    modulus : int or BigInteger
        Modulus.

    Returns
    -------
    int, jnp scalar, or BigInteger
        ``2 ** exp % modulus`` in the representation matching ``modulus``.

    Examples
    --------
    >>> pow2mod(10, 97)
    54
    >>> pow(2, 10, 97)
    54

    """
    if isinstance(modulus, BigInteger):
        return bi_pow2mod(exp, modulus)
    if check_for_tracing_mode():
        return pow2_mod_N(exp, modulus)
    return pow(2, int(exp), int(modulus))


def pow2mod_signed(exp: int | Array, modulus: int | BigInteger | Array) -> int | Array | BigInteger:
    """Compute ``2 ** exp % modulus`` for any integer exponent, including negative ones.

    Negative exponents are resolved through the modular inverse of ``2 ** |exp|``,
    so ``modulus`` must be odd. Unlike ``pow2mod``, this is correct for negative
    traced exponents.

    Parameters
    ----------
    exp : int or jnp scalar
        Exponent (any sign).
    modulus : int or BigInteger
        Odd modulus.

    Returns
    -------
    int, jnp scalar, or BigInteger
        ``2 ** exp % modulus`` in the representation matching ``modulus``.

    Examples
    --------
    >>> pow2mod_signed(-2, 13)
    10
    >>> pow2mod_signed(3, 13)
    8

    """
    if check_for_tracing_mode():
        exp = jnp.int64(exp)
        power = pow2mod(jnp.abs(exp), modulus)
        return lax.cond(exp < 0, lambda p: modinv(p, modulus), lambda p: p, power)

    exp = int(exp)
    power = pow2mod(abs(exp), modulus)
    return modinv(power, modulus) if exp < 0 else power


def _bigint_width(*values: int | BigInteger | Array) -> int:
    """Return the limb width shared by every BigInteger among values.

    Parameters
    ----------
    *values : int, BigInteger or Array
        Operands, at least one of which is a BigInteger.

    Returns
    -------
    int
        The number of limbs of the BigInteger operands.

    Raises
    ------
    ValueError
        If two or more BigInteger operands have different limb widths.

    """
    widths = {v.digits.shape[0] for v in values if isinstance(v, BigInteger)}
    if len(widths) > 1:
        raise ValueError(f"Mixed BigInteger limb widths are not supported: {sorted(widths)}")
    return next(iter(widths))


def _as_common_bigints(*values: int | BigInteger | Array) -> tuple[BigInteger, ...]:
    """Convert values to BigIntegers with the limb width of the BigInteger among them.

    Parameters
    ----------
    *values : int, BigInteger or Array
        Operands, at least one of which is a BigInteger.

    Returns
    -------
    tuple[BigInteger, ...]
        The operands as BigIntegers of the same limb width, in the same order.

    """
    width = _bigint_width(*values)
    return tuple(BigInteger.coerce(v, width) for v in values)


def montgomery_encoder(
    x: int | BigInteger | Array, R: int | BigInteger | Array, N: int | BigInteger | Array
) -> int | BigInteger | Array:
    """Montgomery-encode x as x*R mod N.

    Parameters
    ----------
    x : int or BigInteger
        Value to encode.
    R : int or BigInteger
        Montgomery radix (e.g., R = 2^m).
    N : int or BigInteger
        Modulus (assumed odd for radix 2).

    Returns
    -------
    int or BigInteger
        The value x in Montgomery form.

    Examples
    --------
    All-classical inputs:

    >>> montgomery_encoder(42, 1024, 97)
    37

    Mixing a ``BigInteger`` operand with plain Python ints also works; the
    others are promoted to match its limb width:

    >>> from qrisp.alg_primitives.arithmetic.jasp_arithmetic.jasp_bigintiger import BigInteger
    >>> montgomery_encoder(BigInteger.create(42, 4), 1024, 97)()
    37

    """
    if isinstance(x, BigInteger) or isinstance(R, BigInteger) or isinstance(N, BigInteger):
        return bi_montgomery_encode(*_as_common_bigints(x, R, N))
    return _mulmod(x, R, N)


def new_montgomery_decoder(
    y: int | BigInteger | Array, m: int | Array, N: int | BigInteger | Array
) -> int | BigInteger | Array:
    """Montgomery-decode y using the shift exponent m instead of an explicit radix.

    The helper supports plain Python ints, traced JAX scalars, and BigInteger
    moduli by routing the power-of-two and modular inverse computations
    through the matching helper implementations.

    Parameters
    ----------
    y : int or BigInteger
        Montgomery-encoded value.
    m : int or jnp scalar
        Montgomery shift. Positive shifts decode with ``(2**m)^{-1} mod N``;
        non-positive shifts decode with ``2**abs(m) mod N``.
    N : int or BigInteger
        Modulus.

    Returns
    -------
    int or BigInteger
        Decoded value in standard representation.

    """
    if check_for_tracing_mode():
        m = jnp.int64(m)
    factor = pow2mod_signed(-m, N)

    return montgomery_encoder(y, factor, N)


def montgomery_decoder(
    y: int | BigInteger | Array, R: int | BigInteger | Array, N: int | BigInteger | Array
) -> int | BigInteger | Array:
    """Montgomery-decode y as y*R^{-1} mod N.

    Parameters
    ----------
    y : int or BigInteger
        Montgomery-encoded value.
    R : int or BigInteger
        Montgomery radix used during encoding.
    N : int or BigInteger
        Modulus.

    Returns
    -------
    int or BigInteger
        Decoded value in standard representation.

    """
    if isinstance(y, BigInteger) or isinstance(R, BigInteger) or isinstance(N, BigInteger):
        return bi_montgomery_decode(*_as_common_bigints(y, R, N))
    # Handle fractional R (from negative Montgomery shifts)
    effective_R = modinv(int(R**-1), N) if isinstance(R, float) and 0 < R < 1 else R
    # Without BigInteger operands, modinv returns an integer
    return _mulmod(y, cast("int | Array", modinv(effective_R, N)), N)


def egcd(a: int, b: int) -> tuple[int | Array, int | Array, int | Array]:
    """Extended Euclidean Algorithm (ints, JAX-friendly).

    Computes (g, x, y) such that a*x + b*y = g = gcd(a, b).

    Parameters
    ----------
    a : int
        First integer.
    b : int
        Second integer.

    Returns
    -------
    tuple
        (g, x, y) with gcd and Bézout coefficients (JAX scalars under tracing).

    """

    def cond_fun(state):
        r, _, _, _, _, _ = state
        return jnp.logical_not(r == 0)

    def body_fun(state):
        r, old_r, s, old_s, t, old_t = state
        q = old_r // r
        return (old_r - q * r, r, old_s - q * s, s, old_t - q * t, t)

    state = (b, a, 0, 1, 1, 0)
    _, old_r, _, old_s, _, old_t = lax.while_loop(cond_fun, body_fun, state)
    return old_r, old_s, old_t


def modinv(a: int | BigInteger | Array, m: int | BigInteger | Array) -> int | BigInteger | Array:
    """Modular inverse t = a^{-1} mod m.

    BigInteger inputs are handled via bi_modinv; ints use a JAX-compatible EEA
    under tracing and a simple loop otherwise.

    Parameters
    ----------
    a : int or BigInteger
        Value to invert (coprime to m).
    m : int or BigInteger
        Modulus.

    Returns
    -------
    int or BigInteger
        Modular inverse in [0, m).

    Examples
    --------
    >>> t = modinv(3, 11)
    >>> t
    4
    >>> (3 * t) % 11
    1

    """
    if isinstance(a, BigInteger) or isinstance(m, BigInteger):
        return bi_modinv(*_as_common_bigints(a, m))

    if check_for_tracing_mode():
        dtype = jnp.asarray(m).dtype
        zero = jnp.asarray(0, dtype=dtype)
        one = jnp.asarray(1, dtype=dtype)
        a = jnp.asarray(a, dtype=dtype)
        m = jnp.asarray(m, dtype=dtype)

        def cf(val):
            _, _, _, nr = val
            return nr != 0

        def bf(val):
            t, nt, r, nr = val
            q = r // nr
            return (nt, t - q * nt, nr, r - q * nr)

        t, _, _, _ = lax.while_loop(cf, bf, (zero, one, m, a))
        return jnp.where(t < zero, t + m, t)

    t, nt, r, nr = 0, 1, m, a
    while nr != 0:
        q = r // nr
        t, nt = nt, t - q * nt
        r, nr = nr, r - q * nr
    return t + m if t < 0 else t


def smallest_power_of_two(n: int | BigInteger | Array) -> int | Array:
    """Compute ceil(log2(n)) in a JAX-safe way.

    Parameters
    ----------
    n : int, BigInteger, or Array
        Positive integer (returns 0 for n <= 1). May be a traced JAX scalar.

    Returns
    -------
    int or jnp.int64
        The value ceil(log2(n)), or 0 for n <= 1.

    Examples
    --------
    >>> smallest_power_of_two(100)
    7
    >>> 2**7 >= 100 > 2**6
    True

    """
    if isinstance(n, BigInteger):
        # bit_size() is floor(log2(n)) + 1, which equals ceil(log2(n)) except
        # at exact powers of two, where it overcounts by one; mirror the int
        # path below (computed on n - 1) to get ceil(log2(n)) exactly, with
        # 0 for n <= 1. jnp.where evaluates (n - one) unconditionally, which
        # wraps to the all-ones value for n == 0, but that branch is always
        # discarded in favor of the literal 0 below.
        width = n.digits.shape[0]
        one = BigInteger.create(1, width)
        return jnp.where(n <= one, jnp.int64(0), (n - one).bit_size())

    if isinstance(n, (int, np.integer)):
        n = int(n)
        return (n - 1).bit_length() if n > 1 else 0

    if check_for_tracing_mode():
        nj = jnp.asarray(n)
        # An unsigned value stays unsigned: in int64, the values from 2**63 on are negative
        dtype = jnp.uint64 if jnp.issubdtype(nj.dtype, jnp.unsignedinteger) else jnp.int64
        nj = nj.astype(dtype)
        # ceil(log2(n)) is the bit length of n - 1, counted exactly: a float log2
        # cannot tell 2**k + 1 from 2**k for large k.
        bit_length = (jnp.iinfo(dtype).bits - lax.clz(nj - 1)).astype(jnp.int64)
        return lax.select(nj <= 1, jnp.zeros_like(bit_length), bit_length)

    if isinstance(n, Array):
        # Concrete (non-traced) JAX scalar, e.g. from indexing a jnp.ndarray
        # outside of tracing.
        n = int(n)
        return (n - 1).bit_length() if n > 1 else 0

    raise TypeError(f"smallest_power_of_two expects int, BigInteger, or traced JAX scalar, got {type(n).__name__}")


def best_montgomery_shift(
    n: int | BigInteger | Array, N: int | BigInteger | Array | None = None, window_size: int = 1
) -> int | Array:
    """Minimal auxiliary exponent m for Montgomery reduction.

    When ``window_size > 1``, ``n`` qubits are grouped into
    ``k = ceil(n / window_size)`` windows (one reduced partial product per
    window), so ``k`` replaces ``n`` in the bound below.

    If N is provided (classical integer, possibly JAX-traced), use the tighter bound
    derived from t < k·(N-1):
        m = ceil( log2( ceil( k·(N-1)/N ) ) )
    Otherwise, fall back to the paper's simpler choice:
        m = ceil(log2(k))

    Parameters
    ----------
    n : int, BigInteger or Array
        Number of qubits of the quantum multiplicand (or number of partial
        products when ``window_size=1``). May be a traced JAX scalar.
    N : int, BigInteger or Array, optional
        Odd modulus, possibly a traced JAX scalar. If None or a BigInteger,
        falls back to ceil(log2(k)).
    window_size : int, optional
        Number of qubits grouped per window (1D windowing). Defaults to 1.

    Returns
    -------
    int or jnp.int64
        Exponent m such that R = 2^m.

    Examples
    --------
    >>> best_montgomery_shift(10, 97)
    4
    >>> best_montgomery_shift(10)
    4
    >>> best_montgomery_shift(10, 97, window_size=3)
    2

    """
    if window_size < 1:
        raise ValueError(f"window_size must be at least 1, got {window_size}.")

    num_terms = (n + window_size - 1) // window_size if window_size > 1 else n

    # Fallback (no modulus or unsupported BigInteger modulus): ceil(log2 num_terms)
    if (N is None) or isinstance(N, BigInteger):
        shift = smallest_power_of_two(num_terms)
    elif check_for_tracing_mode():
        # ceil(k·(N-1)/N) equals k - floor(k/N). Computing k·(N-1) instead would
        # overflow int64 for traced moduli larger than about 2^63 / k.
        kj = jnp.asarray(num_terms)
        shift = smallest_power_of_two(kj - kj // jnp.asarray(N))
    else:
        shift = smallest_power_of_two(num_terms - num_terms // N)

    if window_size > 1:
        # q_montgomery_reduction requires m >= 1 even when window_size >= n (num_terms == 1)
        if check_for_tracing_mode() or isinstance(shift, Array):
            return jnp.maximum(shift, jnp.int64(1))
        return max(shift, 1)

    return shift

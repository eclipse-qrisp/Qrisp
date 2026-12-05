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

"""Implements Jasp-traceable Montgomery reduction and multiplication (Rines & Chuang, 2018)."""

from collections.abc import Callable

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from qrisp.alg_primitives.arithmetic.adders import gidney_adder
from qrisp.core import QuantumArray, cx, swap, x
from qrisp.environments import conjugate, control, custom_control, invert
from qrisp.jasp import DynamicQubitArray, check_for_tracing_mode, jlen, jrange, q_cond, q_switch
from qrisp.qtypes import QuantumBool, QuantumFloat, QuantumModulus

from .jasp_bigintiger import BigInteger, _add_with_carry, _bi_modinv_pow2, _sub_with_borrow
from .jasp_mod_tools import (
    _ALL_ONES_64,
    _LIMB_BITS,
    _jax_mod,
    _low_64_bits,
    best_montgomery_shift,
    modinv,
    montgomery_decoder,
    montgomery_encoder,
    smallest_power_of_two,
)


def q_montgomery_reduction(
    qf: QuantumFloat | DynamicQubitArray, N: int | BigInteger, m: int, inpl_adder: Callable = gidney_adder
) -> None:
    """Perform the Montgomery reduction of a concatenated QuantumFloat in-place.

    Implements the quantum Montgomery reduction from Rines & Chuang (2018),
    https://arxiv.org/abs/1801.01081.

    Layout
    ------
    qf = aux[:] + res[:]
    - aux has m+1 qubits (for u-tilde including the folded sign bit),
    - res has n qubits (holds the reduced result).

    Algorithm
    ---------
    - Estimation (m steps): For each LSB, conditionally subtract floor(N/2) on the
      truncated slice (implicit right-shift).
    - Correction: If negative, add N to the result part; fold the sign bit into
      aux via a single CNOT to produce u-tilde (m+1 bits).

    Parameters
    ----------
    qf : QuantumFloat
        The concatenated QuantumFloat (aux || res).
    N : int or BigInteger
        Modulus (must be odd).
    m : int
        Exponent m of the auxiliary radix R = 2^m.
    inpl_adder : Callable
        In-place adder to use during computation (defaults to gidney_adder).

    """
    if check_for_tracing_mode():
        xrange = jrange
    else:
        xrange = range

    # Estimation stage
    for j in xrange(m):
        with control(qf[j]):
            with invert():
                inpl_adder((N - 1) >> 1, qf[j + 1 :])

    # Correction stage
    with control(qf[-1]):
        inpl_adder(N, qf[m:-1])

    # Move sign bit across the result into the aux MSB (n swaps)
    for i in xrange(jlen(qf) - m - 1):
        swap(qf[-1 - i], qf[-2 - i])

    # Fold sign with LSB of estimate to form u-tilde
    cx(qf[m + 1], qf[m])


# The aux register of the Montgomery multiplication has m + 1 qubits, and only the
# low m + 1 bits of the constants added to it matter. Up to this register size, they
# are computed with 64-bit integers, and from the exact inverse of N beyond it.
_MAX_MACHINE_AUX_BITS = 64


def _inverse_mod_2_64(N: int | BigInteger | Array) -> Array:
    """Return ``N**-1`` modulo ``2**64`` for an odd ``N``, by Newton's iteration on its lowest bits.

    Parameters
    ----------
    N : int, BigInteger or Array
        An odd integer.

    Returns
    -------
    Array
        The inverse, of dtype ``uint64``.

    """
    low = _low_64_bits(N)
    # An odd number is its own inverse modulo 8, and every Newton step doubles the
    # number of correct bits: 3, 6, 12, 24, 48, 96
    inverse = low
    for _ in range(5):
        inverse = inverse * (jnp.uint64(2) - low * inverse)
    return inverse


@jax.jit
def _aux_inverses(N: BigInteger | Array, R: BigInteger | Array, m: Array) -> tuple[Array, BigInteger | Array]:
    """Return the inverses of ``N`` that the constants of the aux register need.

    Parameters
    ----------
    N : BigInteger or Array
        The odd modulus.
    R : BigInteger or Array
        The Montgomery radix ``2**m``, with the width of the factor.
    m : Array
        The Montgomery shift. The aux register has ``m + 1`` qubits.

    Returns
    -------
    tuple
        ``N**-1`` modulo ``2**64``, and for a BigInteger modulus ``N**-1`` modulo
        ``2**(m + 1)`` if the aux register has more than 64 qubits (0 otherwise). The
        second inverse is computed with ``_bi_modinv_pow2`` only in that case.

    """
    inverse_64 = _inverse_mod_2_64(N)
    if not isinstance(N, BigInteger):
        # An integer modulus has at most 63 bits, and its shift at most 63
        return inverse_64, jnp.int64(0)
    zero = BigInteger(jnp.zeros_like(N.digits))
    one = BigInteger.create_static(1, N.digits.shape[0])

    def _pow2_inverse() -> BigInteger:
        mask = (R << 1) - one
        return _bi_modinv_pow2(N) & mask

    inverse = lax.cond(m + 1 > _MAX_MACHINE_AUX_BITS, _pow2_inverse, lambda: zero)
    return inverse_64, inverse


@jax.jit
def _aux_constant(
    partial_product: BigInteger | Array, inverse_64: Array, inverse: BigInteger | Array, num_bits: Array
) -> BigInteger | Array:
    """Return ``partial_product * N**-1`` modulo ``2**num_bits``, the constant added to the aux register.

    The aux register has ``num_bits = m + 1`` qubits, and the adder only reads these
    bits of the constant. Up to 64 of them are computed with 64-bit integers, more
    from the exact inverse.

    Parameters
    ----------
    partial_product : BigInteger or Array
        The reduced partial product ``X * 2**j mod N``.
    inverse_64 : Array
        ``N**-1`` modulo ``2**64``.
    inverse : BigInteger or Array
        ``N**-1`` modulo ``2**num_bits``, used if ``num_bits > 64``.
    num_bits : Array
        The number of qubits of the aux register.

    Returns
    -------
    BigInteger or Array
        The constant, of the type of the partial product.

    """
    bits = jnp.minimum(jnp.asarray(num_bits), _MAX_MACHINE_AUX_BITS).astype(jnp.uint64)
    mask = jnp.uint64(_ALL_ONES_64) >> (jnp.uint64(64) - bits)
    value = (_low_64_bits(partial_product) * inverse_64) & mask
    if not isinstance(partial_product, BigInteger):
        # The bits of the int64 are those of the unsigned value, which the adder reads
        return lax.bitcast_convert_type(value, jnp.int64)

    digits = jnp.zeros_like(partial_product.digits)
    digits = digits.at[0].set((value & jnp.uint64(2**_LIMB_BITS - 1)).astype(digits.dtype))
    if digits.shape[0] > 1:
        digits = digits.at[1].set((value >> jnp.uint64(_LIMB_BITS)).astype(digits.dtype))
    return lax.cond(num_bits <= _MAX_MACHINE_AUX_BITS, lambda: BigInteger(digits), lambda: partial_product * inverse)


@jax.jit
def _partial_product_table(X: BigInteger | Array, N: BigInteger | Array, n: Array) -> Array:
    """Return the table of the reduced partial products ``X * 2**j mod N``, for ``j = 0, ..., n - 1``.

    Every row is the previous one doubled modulo ``N``, which is cheap, instead of
    the long division ``(X << j) % N``. The table has a row for every possible
    ``j`` (the bits of ``X``), and the rows from ``n`` on are not used.

    Parameters
    ----------
    X : BigInteger or Array
        The classical factor.
    N : BigInteger or Array
        The modulus. A JAX integer modulus must be smaller than ``2**63``, so that
        twice a partial product fits into 64 unsigned bits.
    n : Array
        The number of partial products.

    Returns
    -------
    Array
        The limbs of every partial product for a BigInteger ``X``, its values otherwise.

    """
    if isinstance(X, BigInteger):
        modulus = N
        width = X.digits.shape[0]
        table = jnp.zeros((_LIMB_BITS * width, width), dtype=X.digits.dtype)
        first = X % N
    else:
        modulus = _low_64_bits(N)
        table = jnp.zeros(64, dtype=jnp.int64)
        first = _jax_mod(X, modulus)

    def store_and_double(j: Array, carry: tuple) -> tuple:
        """Store the partial product of ``j`` and double it modulo ``N``.

        Parameters
        ----------
        j : Array
            The index of the partial product.
        carry : tuple
            The table and the partial product of ``j``.

        Returns
        -------
        tuple
            The table and the partial product of ``j + 1``.

        """
        table, product = carry
        if isinstance(product, BigInteger):
            # The shift drops the top bit of the product. If it is set, the doubled
            # product exceeds the modulus, and the wrapping subtraction is still exact.
            overflow = (product.digits[-1] >> (_LIMB_BITS - 1)) != 0
            doubled = product << 1
            subtract = overflow | (doubled >= modulus)
            return table.at[j].set(product.digits), BigInteger(
                jnp.where(subtract, (doubled - modulus).digits, doubled.digits)
            )
        doubled = product * jnp.uint64(2)
        return table.at[j].set(product.astype(jnp.int64)), jnp.where(doubled >= modulus, doubled - modulus, doubled)

    table, _ = lax.fori_loop(0, n, store_and_double, (table, first))
    return table


def _mod_add(a: BigInteger | Array, b: BigInteger | Array, modulus: BigInteger | Array) -> BigInteger | Array:
    """Return ``(a + b) mod modulus`` for reduced operands ``a, b < modulus``."""
    if isinstance(a, BigInteger):
        s_digits, carry = _add_with_carry(a.digits, b.digits)
        diff_digits, borrow = _sub_with_borrow(s_digits, modulus.digits)
        need_sub = (carry != jnp.uint32(0)) | (borrow == jnp.uint32(0))
        return BigInteger(jnp.where(need_sub, diff_digits, s_digits))
    s = a + b
    return jnp.where(s >= modulus, s - modulus, s)


@partial(jax.jit, static_argnums=(3,))
def _windowed_partial_product_table(X: BigInteger | Array, N: BigInteger | Array, n: Array, window_size: int) -> Array:
    """Return the table ``(u * X * 2**(k * w)) mod N`` for windows ``k`` and entries ``u in [0, 2**w)``.

    Built using modular additions only (no multiplications or divisions after the
    initial reduction ``X % N``).

    Parameters
    ----------
    X : BigInteger or Array
        The classical factor (already Montgomery-encoded).
    N : BigInteger or Array
        The odd modulus.
    n : Array
        The number of qubits of the quantum multiplicand.
    window_size : int
        Static window width ``w >= 2``.

    Returns
    -------
    Array
        Shape ``(max_windows, 2**w, width)`` for a BigInteger ``X``, or
        ``(max_windows, 2**w)`` otherwise.

    """
    num_entries = 1 << window_size
    half_entry = num_entries >> 1
    num_windows = (n + window_size - 1) // window_size

    if isinstance(X, BigInteger):
        modulus = N
        width = X.digits.shape[0]
        max_windows = -(-(_LIMB_BITS * width) // window_size)
        table = jnp.zeros((max_windows, num_entries, width), dtype=X.digits.dtype)
        first = X % N
        zero_acc: BigInteger | Array = BigInteger(jnp.zeros_like(X.digits))
    else:
        modulus = _low_64_bits(N)
        max_windows = -(-64 // window_size)
        table = jnp.zeros((max_windows, num_entries), dtype=jnp.int64)
        first = _jax_mod(X, modulus)
        zero_acc = jnp.uint64(0)

    def fill_window(k: Array, carry: tuple) -> tuple:
        table, base = carry

        def fill_entry(u: Array, entry_carry: tuple) -> tuple:
            tbl, acc = entry_carry
            acc = _mod_add(acc, base, modulus)
            if isinstance(acc, BigInteger):
                tbl = tbl.at[k, u].set(acc.digits)
            else:
                tbl = tbl.at[k, u].set(acc.astype(jnp.int64))
            return tbl, acc

        table, _ = lax.fori_loop(1, num_entries, fill_entry, (table, zero_acc))
        # Entry 2**(w-1) holds (2**(w-1) * base) mod N, so doubling it gives (2**w * base) mod N.
        half_val: BigInteger | Array = (
            BigInteger(table[k, half_entry])
            if isinstance(base, BigInteger)
            else table[k, half_entry].astype(jnp.uint64)
        )
        next_base = _mod_add(half_val, half_val, modulus)
        return table, next_base

    table, _ = lax.fori_loop(0, num_windows, fill_window, (table, first))
    return table


def _load_classical_constant(val: int | BigInteger | Array, target: QuantumFloat | DynamicQubitArray) -> None:
    """XOR the low ``len(target)`` bits of classical ``val`` into ``target``."""
    if check_for_tracing_mode():
        for b in jrange(jlen(target)):
            bit = jnp.bool_(val.get_bit(b)) if isinstance(val, BigInteger) else jnp.bool_((val >> b) & 1)
            with control(bit):
                x(target[b])
    else:
        int_val = val() if isinstance(val, BigInteger) else int(val)
        for b in range(len(target)):
            if (int_val >> b) & 1:
                x(target[b])


def _montgomery_radix(X: int | BigInteger, m: int) -> int | BigInteger:
    """Build the Montgomery radix R = 2^m, matching X's limb width if X is a BigInteger."""
    if isinstance(X, BigInteger):
        return BigInteger.create(1, X.digits.shape[0]) << m
    return 1 << m


def cq_montgomery_multiply(
    X: int | BigInteger,
    y: QuantumFloat,
    N: int | BigInteger,
    m: int,
    inpl_adder: Callable = gidney_adder,
    x_is_montgomery: bool = False,
    res: QuantumFloat | None = None,
    window_size: int = 1,
) -> QuantumFloat:
    """Montgomery product of a classical X and a QuantumFloat y: X*y*R^{-1} mod N.

    Outline
    -------
    - If needed, Montgomery-encode X using R = 2^m.
    - Accumulate reduced partial products (X*2^j mod N) into wqf = aux || res.
      When ``window_size > 1``, groups ``window_size`` qubits of ``y`` at a time
      and loads the windowed partial product via ``q_switch(..., method="tree")``
      into a temporary register before performing a single uncontrolled addition.
    - Apply q_montgomery_reduction(wqf, N, m).
    - Uncompute aux (size m+1) by subtracting the corresponding Montgomery
      quotient contributions modulo 2^{m+1}.

    Important
    ---------
    In the quantum-classical case (Rines & Chuang, 2018), the quantum input y
    can remain in standard (non-Montgomery) representation, and the output is
    returned in standard representation:
      output = X*y mod N

    Parameters
    ----------
    X : int or BigInteger
        Classical multiplicand. If not already in Montgomery form, set
        x_is_montgomery=False (default), which will encode it.
    y : QuantumFloat
        Quantum multiplicand (n qubits, standard representation).
    N : int or BigInteger
        Odd modulus.
    m : int
        Exponent m of the auxiliary radix R = 2^m.
    inpl_adder : Callable
        In-place adder to use during computation (defaults to gidney_adder).
    x_is_montgomery : bool
        If the classical X is already in Montgomery form. Defaults to False.
    res : QuantumFloat or None
        Optional target result register (n qubits). Allocated if None.
    window_size : int
        Number of qubits of ``y`` grouped per QROM table lookup (1D windowing).
        Defaults to 1 (standard single-qubit controlled additions).

    Returns
    -------
    QuantumFloat
        The Montgomery product X*y mod N in standard representation.

    Examples
    --------
    Computes 5*11 mod 97 = 55:

    >>> from qrisp import QuantumFloat, boolean_simulation, gidney_adder, measure
    >>> from qrisp.alg_primitives.arithmetic.jasp_arithmetic.jasp_mod_tools import best_montgomery_shift
    >>> @boolean_simulation
    ... def cq(X, y, n, N):
    ...     qy = QuantumFloat(n)
    ...     qy[:] = y
    ...     m = best_montgomery_shift(n, N)  # one partial product per qubit of qy
    ...     res = cq_montgomery_multiply(X, qy, N, m, gidney_adder)
    ...     return measure(res)
    >>> cq(5, 11, (11).bit_length(), 97)  # doctest: +SKIP
    55

    """
    if window_size < 1:
        raise ValueError(f"window_size must be at least 1, got {window_size}.")

    # Build R = 2^m with width matching X if BigInteger
    R = _montgomery_radix(X, m)

    # TODO (this is a bug that should be solved): under @boolean_simulation,
    # x_is_montgomery is traced instead of staying a static Python bool, so
    # this branch raises TracerBoolConversionError when called with
    # x_is_montgomery=True (e.g. via cq_montgomery_multiply_inplace).
    if not x_is_montgomery:
        X = montgomery_encoder(X, R, N)

    # N^{-1} modulo 2^{m+1}, for the constants that uncompute the (m + 1)-qubit aux
    # register. Under tracing, the shift m is traced (custom_control traces it), so
    # the size of the aux register is only known at run time, see _aux_constant.
    tracing = check_for_tracing_mode()
    aux_inverses = _aux_inverses(N, R, m) if tracing else (None, modinv(N, R << 1))

    xrange = jrange if tracing else range
    n = jlen(y)
    if res is None:
        res = QuantumModulus(N)
    aux = QuantumFloat(m + 1)
    wqf = aux[:] + res[:]

    if window_size > 1:
        num_windows = (n + window_size - 1) // window_size
        w_table = _windowed_partial_product_table(X, N, n, window_size) if tracing else None

        def window_partial_product(k: int | Array, u: int | Array) -> int | BigInteger | Array:
            if w_table is None:
                return ((u * X) << (k * window_size)) % N
            return BigInteger(w_table[k, u]) if isinstance(X, BigInteger) else w_table[k, u]

        def window_aux_constant(k: int | Array, u: int | Array) -> int | BigInteger | Array:
            inverse_64, inverse = aux_inverses
            if not tracing:
                return window_partial_product(k, u) * inverse
            return _aux_constant(window_partial_product(k, u), inverse_64, inverse, m + 1)

        # Multiplication: accumulate reduced windowed partial products via QROM lookup
        buf = QuantumFloat(jlen(res))
        for k in xrange(num_windows):
            s = k * window_size
            e = jnp.minimum(s + window_size, n) if tracing else min(s + window_size, n)

            def load_prod(u: int | Array, target: QuantumFloat, k: int | Array = k) -> None:
                _load_classical_constant(window_partial_product(k, u), target)

            with conjugate(q_switch)(y[s:e], load_prod, buf, method="tree"):
                inpl_adder(buf, wqf)
        buf.delete()

        # Reduction
        q_montgomery_reduction(wqf, N, m, inpl_adder=inpl_adder)

        # Uncompute aux via windowed QROM lookup
        buf_aux = QuantumFloat(m + 1)
        for k in xrange(num_windows):
            s = k * window_size
            e = jnp.minimum(s + window_size, n) if tracing else min(s + window_size, n)

            def load_aux(u: int | Array, target: QuantumFloat, k: int | Array = k) -> None:
                _load_classical_constant(window_aux_constant(k, u), target)

            with conjugate(q_switch)(y[s:e], load_aux, buf_aux, method="tree"):
                with invert():
                    inpl_adder(buf_aux, aux[:])
        buf_aux.delete()

        aux.delete()
        return res

    # The reduced partial products X*2^j mod N. Under tracing they are computed
    # once, by doubling, into a table indexed by j: the loops below run backwards
    # under invert(), so they cannot carry a running value.
    table = _partial_product_table(X, N, n) if tracing else None

    def partial_product(j: int | Array) -> int | BigInteger | Array:
        """Return the reduced partial product ``X * 2**j mod N``.

        Parameters
        ----------
        j : int or Array
            The index of the partial product.

        Returns
        -------
        int, BigInteger or Array
            The partial product.

        """
        if table is None:
            return (X << j) % N
        return BigInteger(table[j]) if isinstance(X, BigInteger) else table[j]

    def aux_constant(j: int | Array) -> int | BigInteger | Array:
        """Return the constant ``(X * 2**j mod N) * N**-1 mod 2**(m + 1)`` added to the aux register.

        Parameters
        ----------
        j : int or Array
            The index of the partial product.

        Returns
        -------
        int, BigInteger or Array
            The constant. Outside of tracing, its bits from ``m + 1`` on are not
            reduced, since the adder does not read them.

        """
        inverse_64, inverse = aux_inverses
        if not tracing:
            return partial_product(j) * inverse
        return _aux_constant(partial_product(j), inverse_64, inverse, m + 1)

    # Multiplication: sum_j y_j * (X*2^j mod N) into wqf
    for i in xrange(n):
        j = n - i - 1
        with control(y[j]):
            inpl_adder(partial_product(j), wqf)

    # Reduction
    q_montgomery_reduction(wqf, N, m, inpl_adder=inpl_adder)

    # Uncompute aux: add ((X*2^j mod N)*N^{-1} mod 2^{m+1})
    for i in xrange(n):
        j = n - i - 1
        with control(y[j]):
            with invert():
                inpl_adder(aux_constant(j), aux[:])

    aux.delete()
    return res


@custom_control(static_argnames=("window_size",))
def cq_montgomery_multiply_inplace(
    X: int | BigInteger,
    y: QuantumFloat,
    N: int | BigInteger,
    m: int,
    inpl_adder: Callable = gidney_adder,
    x_is_montgomery: bool = False,
    ctrl: QuantumBool | None = None,
    X_inverse: int | BigInteger | Array | None = None,
    *,
    window_size: int = 1,
) -> None:
    """Montgomery product of a classical X and a QuantumFloat y, in-place on y.

    Notes
    -----
    - y remains in standard representation; the output is standard (X*y mod N).

    Parameters
    ----------
    X : int or BigInteger
        Integer factor of the Montgomery product.
    y : QuantumFloat
        Quantum factor of the Montgomery product (overwritten in-place).
    N : int or BigInteger
        Modulus of the Montgomery reduction.
    m : int
        Exponent m of the auxiliary radix R = 2^m.
    inpl_adder : Callable
        In-place adder to use during computation.
    x_is_montgomery : bool
        If the classical input X is already in Montgomery form. Defaults to False.
    ctrl : QuantumBit or None
        Optional external control for the in-place operation.
    X_inverse : int, BigInteger or Array, optional
        The inverse of X modulo N, in standard representation. The uncomputation
        multiplies by it, and computes it with ``modinv`` if it is not given, which
        is the most expensive classical step of the multiplication.
    window_size : int
        Number of qubits of ``y`` grouped per QROM table lookup (1D windowing).
        Defaults to 1.

    """
    if window_size < 1:
        raise ValueError(f"window_size must be at least 1, got {window_size}.")

    with control(X != 1):
        tmp = QuantumFloat(y.size)

        if ctrl is not None:
            x(ctrl)
            with control(ctrl):  # TODO: Add invert=True
                for i in jrange(y.size):
                    swap(tmp[i], y[i])
            x(ctrl)

        cq_montgomery_multiply(X, y, N, m, inpl_adder, x_is_montgomery, tmp, window_size=window_size)

        inverse = X_inverse
        if inverse is None:
            if x_is_montgomery:
                X = montgomery_decoder(X, _montgomery_radix(X, m), N)
            inverse = modinv(X, N)

        if ctrl is not None:
            x(ctrl)
            with control(ctrl):  # TODO: Add invert=True
                for i in jrange(y.size):
                    swap(tmp[i], y[i])
            x(ctrl)

        with invert():
            cq_montgomery_multiply(inverse, tmp, N, m, inpl_adder, False, y, window_size=window_size)

        if ctrl is not None:
            with control(ctrl, invert=False):
                for i in jrange(y.size):
                    swap(tmp[i], y[i])
        else:
            for i in jrange(y.size):
                swap(tmp[i], y[i])

        tmp.delete()


def _qq_mul(ox: QuantumFloat, oy: QuantumFloat, ores: QuantumFloat | DynamicQubitArray, inpl_adder: Callable) -> None:
    """Accumulate ox * oy into ores via repeated controlled in-place addition."""
    xrange = jrange if check_for_tracing_mode() else range
    for i in xrange(jlen(oy)):
        with control(oy[i]):
            inpl_adder(ox[:], ores[i:])


def _qc_mul_inplace(operand: QuantumFloat, cl_int: int | BigInteger, inpl_adder: Callable) -> None:
    """Multiply operand by the classical cl_int in place via repeated controlled in-place addition."""
    xrange = jrange if check_for_tracing_mode() else range
    size = jlen(operand)
    for i in xrange(size - 1):
        with control(operand[size - 2 - i]):
            inpl_adder(cl_int // 2, operand[size - 1 - i :])


def qq_montgomery_multiply(
    x: QuantumFloat, y: QuantumFloat, N: int | BigInteger, m: int, inpl_adder: Callable = gidney_adder
) -> QuantumFloat:
    """Perform the montgomery product of two QuantumFloats. Note that both QuantumFloats must be in montgomery form.

    Parameters
    ----------
    x : QuantumFloat
        First factor of the montgomery product.
    y : QuantumFloat
        Second factor of the montgomery product.
    N : int
        Original modulus of the montgomery reduction.
    m : int
        Exponent $m$ of the auxiliary radix $R=2^m$ (see best_montgomery_shift).
    inpl_adder : Callable
        In-place adder to use during computation

    Returns
    -------
    QuantumFloat
        The mongomery product of the inputs.

    """
    n = jlen(y)
    res = QuantumFloat(n)
    aux = QuantumFloat(m + 1)
    wqf = aux[:] + res[:]

    _qq_mul(x, y, wqf[:-1], inpl_adder)
    q_montgomery_reduction(wqf, N, m, inpl_adder=inpl_adder)
    _qc_mul_inplace(aux, N, inpl_adder)
    with invert():
        _qq_mul(x, y, aux[:], inpl_adder)
    aux.delete()

    return res


def qq_montgomery_multiply_modulus(x: QuantumModulus, y: QuantumModulus) -> QuantumModulus:
    """Perform the montgomery product of two QuantumModuli.

    Compatible with ``montgomery_mod_mul``: inputs can be in any Montgomery
    representation (including standard form where ``m=0``).

    The reduction shift *m* is computed from the modulus size (not from the
    inputs' ``.m`` attributes), and the result's Montgomery shift is set to
    ``x.m + y.m - m``, which matches the non-JASP ``montgomery_mod_mul``
    semantics.  When both inputs are in standard form (``m=0``), the output
    is also in standard form.

    Parameters
    ----------
    x : QuantumModulus
        First factor of the montgomery product.
    y : QuantumModulus
        Second factor of the montgomery product.

    Returns
    -------
    QuantumModulus
        The montgomery product of the inputs.

    Examples
    --------
    Computes 12*7 mod 97 = 84:

    >>> from qrisp import QuantumModulus, gidney_adder, multi_measurement
    >>> a = QuantumModulus(97, inpl_adder=gidney_adder)
    >>> b = QuantumModulus(97, inpl_adder=gidney_adder)
    >>> a[:] = 12
    >>> b[:] = 7
    >>> res = qq_montgomery_multiply_modulus(a, b)
    >>> multi_measurement([a, b, res])  # doctest: +SKIP
    {(12, 7, 84): 1.0}

    """
    from qrisp.qtypes.quantum_modulus import _moduli_neq

    if not check_for_tracing_mode() and _moduli_neq(x.modulus, y.modulus):
        raise ValueError("Tried to multiply two QuantumModulus with differing modulus")

    inpl_adder: Callable = x.inpl_adder
    N = x.modulus

    # Compute the reduction shift m = ceil(log2((N-1)^2)) + 1 - n. This must
    # match the static montgomery_mod_mul (and create_output_qf, which the
    # QuantumArray element-wise path uses to preallocate the output's
    # Montgomery shift); otherwise the result's res.m disagrees with the
    # decoder and the value comes out scaled by a power of two (see #640).
    # When N is a BigInteger with traced digits, both n and m will be
    # JAX tracers.  That is fine: jrange / jlen handle traced loop bounds,
    # QuantumFloat accepts traced sizes, and jdecoder handles a traced
    # Montgomery shift (res.m) via BigInteger arithmetic.
    n = smallest_power_of_two(N)
    m = smallest_power_of_two((N - 1) ** 2) + 1 - n

    res = QuantumModulus(N)
    # The result's Montgomery shift after reduction: (x.m + y.m) - m
    # (the reduction divides by 2^m, subtracting m from the accumulated shift)
    res.m = x.m + y.m - m
    res.inpl_adder = inpl_adder
    aux = QuantumFloat(m + 1)
    wqf = aux[:] + res[:]

    _qq_mul(x, y, wqf[:-1], inpl_adder)
    q_montgomery_reduction(wqf, N, m, inpl_adder=inpl_adder)
    _qc_mul_inplace(aux, N, inpl_adder)
    with invert():
        _qq_mul(x, y, aux[:], inpl_adder)
    aux.delete()

    return res


def cq_montgomery_mat_multiply(A: QuantumArray, B: np.ndarray | Array, out: QuantumArray) -> QuantumArray:
    """Multiply a classical matrix B into a QuantumArray of QuantumModulus entries A, accumulating into out.

    Parameters
    ----------
    A : QuantumArray
        2D array of QuantumModulus entries (quantum matrix).
    B : numpy.ndarray or jax.Array
        2D array of classical entries (classical matrix).
    out : QuantumArray
        2D array of QuantumModulus entries that accumulates A @ B.

    Returns
    -------
    QuantumArray
        The updated ``out`` array.

    """
    if check_for_tracing_mode():
        xrange = jrange
        x_cond = q_cond
    else:
        xrange = range

        def x_cond(pred, true_fun, false_fun):
            if pred:
                true_fun()
            else:
                false_fun()

    n1 = A.shape[0]
    n2 = B.shape[1]

    m = A.shape[1]

    # out = QuantumArray(qtype=A[0,0], shape=(n1, n2))

    for k in xrange(m):
        for j in xrange(n2):
            for i in xrange(n1):

                def true_fun():
                    # One partial product per qubit of A[i, k], whatever the value of B[k, j]
                    shift = best_montgomery_shift(A[i, k].size, A[i, k].modulus)
                    aux = cq_montgomery_multiply(B[k, j], A[i, k], A[i, k].modulus, shift)
                    out[i, j] += aux
                    with invert():
                        cq_montgomery_multiply(B[k, j], A[i, k], A[i, k].modulus, shift, res=aux)
                    aux.delete()

                x_cond(B[k, j] != 0, true_fun, lambda: None)

    return out

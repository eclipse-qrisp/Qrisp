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

"""Implements Gidney's AND-based in-place adder for classical-quantum and quantum-quantum addition."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

# BigInteger is only used in type hints (lazy-evaluated strings thanks to
# from __future__ import annotations) and never at runtime.
# Importing it at module level triggers a circular import:
#
#   gidney_adder -> BigInteger (from jasp_bigintiger)
#     -> jasp_arithmetic/__init__ -> multiplyers/montgomery
#     -> gidney_adder  (circular!)
#
# The TYPE_CHECKING guard keeps the runtime import-free while satisfying
# static type checkers.
if TYPE_CHECKING:  # noqa
    from qrisp.alg_primitives.arithmetic.jasp_arithmetic.jasp_bigintiger import (
        BigInteger,
    )  # noqa
from qrisp.circuit import Qubit
from qrisp.core import QuantumVariable, cx, mcx, x
from qrisp.environments import control, custom_control
from qrisp.jasp import DynamicQubitArray, check_for_tracing_mode, jlen, jrange
from qrisp.qtypes import QuantumBool


def _validate_gidney_adder_inputs(a, b):
    """Validate that ``(a, b)`` is a supported input pair.

    Returns
    -------
    a_is_quantum : bool
        Whether ``a`` is a quantum register.

    Raises
    ------
    ValueError
        If the pair is not classical-quantum or quantum-quantum.

    """
    b_is_quantum = isinstance(b, (QuantumVariable, DynamicQubitArray)) or (
        isinstance(b, list) and len(b) > 0 and all(isinstance(qb, Qubit) for qb in b)
    )
    # Empty list is valid for a (treated as a zero-size quantum register).
    a_is_quantum = isinstance(a, (QuantumVariable, DynamicQubitArray)) or (
        isinstance(a, list) and all(isinstance(qb, Qubit) for qb in a)
    )

    # TODO: outside of tracing, a concrete (non-traced) jax.Array scalar (e.g. from
    # indexing a jnp.ndarray) is rejected here, unlike numpy.integer. Breaks
    # QuantumArray @ jax_numpy_matrix, one level below smallest_power_of_two
    # (which accepts numpy.integer here but not a concrete jax.Array).
    is_valid_classical = isinstance(a, (int, np.integer, str)) or (
        check_for_tracing_mode()
        and (
            hasattr(a, "get_bit")
            or (getattr(a, "ndim", None) == 0 and jnp.issubdtype(getattr(a, "dtype", None), jnp.integer))
        )
    )
    if not (b_is_quantum and (a_is_quantum or is_valid_classical)):
        raise ValueError(
            "gidney_adder expects inputs to be either classical-quantum "
            "(classical a, quantum b) or quantum-quantum (quantum a, quantum b)."
        )
    return a_is_quantum


def _extract_bit(a_int, digit_index):
    """Extract one bit from a classical scalar as a JAX boolean.

    Automatically detects BigInteger values by checking for a ``get_bit`` method.

    Parameters
    ----------
    a_int : int, jnp.ndarray scalar, or BigInteger
        Classical value whose bit is queried.
    digit_index : int
        Zero-based bit index to read (little-endian convention).

    Examples
    --------
    >>> bool(_extract_bit(0b1010, 1))
    True
    >>> bool(_extract_bit(0b1010, 0))
    False

    """
    # BigInteger (and other big-int wrappers) expose get_bit
    if hasattr(a_int, "get_bit"):
        return jnp.bool_(a_int.get_bit(digit_index))
    return jnp.bool_((a_int >> digit_index) & 1)


def _apply_x_bit(target, ctrl=None):
    """Apply X to ``target``, optionally controlled by ``ctrl``.

    Parameters
    ----------
    target : Qubit
        The qubit to flip.
    ctrl : Qubit or None
        Optional control qubit. When provided, a CNOT is applied
        instead of a plain X.

    """
    if ctrl is not None:
        cx(ctrl, target)
    else:
        x(target)


def _gidney_write_anc(ctrl, a, b, anc):
    """Apply ``b ^= ctrl & a`` with Gidney's logical AND on a supplied clean ancilla.

    The logical AND is only exact for a target in ``|0>``.  Computing it into
    the clean ancilla, copying the result onto ``b`` with a CNOT and uncomputing
    the ancilla (T-count 0 with ``gidney_inv``) is exact for any state of ``b``.
    """
    mcx([ctrl, a], anc, method="gidney")
    cx(anc, b)
    mcx([ctrl, a], anc, method="gidney_inv")


def _apply_classical_carry_chain(gidney_anc, b_qbs, n, a_int, ctrl):
    """Apply carry-chain phases for classical input values.

    Implements the Gidney AND-based carry network (arXiv:1709.06648)
    for the case where *a* is known classically.  Bits of ``a_int``
    are extracted inline and used as classical controls.

    Parameters
    ----------
    gidney_anc : QuantumVariable
        Carry ancilla register with ``n - 1`` qubits.
    b_qbs : list
        Target qubits participating in the carry chain.
    n : int
        Effective carry-chain width, including optional carry wires.
    a_int : int, jnp.ndarray scalar, or BigInteger
        Classical input representation used for bit extraction.
    ctrl : Qubit or None
        Optional outer control qubit.

    """
    # Bit-0 carry setup: if a[0] == 1, seed the carry into the first ancilla qubit:
    #   gidney_anc[0] ^= b[0] (or controlled by ctrl).
    a_bit0 = _extract_bit(a_int, 0)
    with control(a_bit0):
        if ctrl is not None:
            mcx([ctrl, b_qbs[0]], gidney_anc[0], method="gidney")
        else:
            cx(b_qbs[0], gidney_anc[0])

    # Forward sweep i = 1 .. n-2.
    # At each position i:
    #   1) Bring the previous carry onto b[i]:  b[i] ^= carry[i-1]
    #   2) If a[i] == 1, toggle the carry input:  carry[i-1] ^= 1
    #   3) Compute the new carry:  carry[i] ^= carry[i-1] & b[i]
    #      (using a Gidney AND gate)
    #   4) Restore a[i] toggle (uncompute step 2)
    #   5) Propagate:  carry[i] ^= carry[i-1]
    for j in jrange(n - 2):
        i = j + 1
        cx(gidney_anc[i - 1], b_qbs[i])
        # _extract_bit is called twice for the same index i — once here and
        # once below for the uncomputation.  This is harmless: in JAX tracing
        # the duplicate is collapsed, and in static mode both calls return the
        # same constant.  The alternative (caching the bit) would add complexity
        # for zero benefit.
        bit_i = _extract_bit(a_int, i)
        with control(bit_i):
            _apply_x_bit(gidney_anc[i - 1], ctrl)
        mcx([gidney_anc[i - 1], b_qbs[i]], gidney_anc[i], method="gidney")
        with control(bit_i):
            _apply_x_bit(gidney_anc[i - 1], ctrl)
        cx(gidney_anc[i - 1], gidney_anc[i])

    # Final carry-out: propagate the last carry from position n-2 to b[n-1] (MSB).
    cx(gidney_anc[n - 2], b_qbs[n - 1])

    # Reverse sweep i = n-2 .. 1.
    # Uncompute the carry ancillas in reverse order while writing the
    # sum bits into b.  Each iteration reverses one step of the forward sweep.
    for j in jrange(n - 2):
        i = n - j - 2
        cx(gidney_anc[i - 1], gidney_anc[i])
        # Duplicate _extract_bit call for the same index i (see forward sweep
        # comment above — the double call is intentional and harmless).
        bit_i = _extract_bit(a_int, i)
        with control(bit_i):
            _apply_x_bit(gidney_anc[i - 1], ctrl)
        mcx([gidney_anc[i - 1], b_qbs[i]], gidney_anc[i], method="gidney_inv")
        with control(bit_i):
            _apply_x_bit(gidney_anc[i - 1], ctrl)

    # Cleanup of bit-0 carry setup.
    with control(a_bit0):
        if ctrl is not None:
            mcx([ctrl, b_qbs[0]], gidney_anc[0], method="gidney_inv")
        else:
            cx(b_qbs[0], gidney_anc[0])


def _apply_quantum_carry_chain(gidney_anc, a_qbs, b_qbs, n, c_in_qb, c_out_qb, ctrl):
    """Apply carry-chain phases for quantum input registers.

    Implements the Gidney AND-based carry network (arXiv:1709.06648)
    for the case where *a* is a quantum register.  Unlike the classical
    path, which uses known bit values for trivial toggle/uncompute,
    the quantum path uses the Gidney AND gate in the forward sweep
    and its measurement-based inverse in the reverse sweep.

    Parameters
    ----------
    gidney_anc : QuantumVariable
        Carry ancilla register with ``n - 1`` qubits, or ``n`` qubits when
        ``ctrl`` is given (the last one is scratch for the MSB write).
    a_qbs : list
        Input-a qubits (including any extension ancillas).
    b_qbs : list
        Target qubits participating in the carry chain.
    n : int
        Effective carry-chain width, including optional carry wires.
    c_in_qb : Qubit or None
        Optional carry-in qubit.
    c_out_qb : Qubit or None
        Optional carry-out qubit.
    ctrl : Qubit or None
        Optional outer control qubit.

    """
    # Bit-0 carry setup (with optional carry-in).
    # The carry-in is folded into the first carry via a conjugation trick:
    #   c_in flips both a[0] and b[0], then a Gidney AND computes
    #   carry[0] = a[0] & b[0], and c_in is XORed onto carry[0].
    # Without carry-in:  carry[0] ^= a[0] & b[0]
    if c_in_qb is not None:
        cx(c_in_qb, b_qbs[0])
        cx(c_in_qb, a_qbs[0])
        mcx([a_qbs[0], b_qbs[0]], gidney_anc[0], method="gidney")
        cx(c_in_qb, gidney_anc[0])
    else:
        mcx([a_qbs[0], b_qbs[0]], gidney_anc[0], method="gidney")

    # Forward sweep i = 1 .. n-2.
    # At each position:
    #   1) Bring previous carry onto b[i] and a[i]
    #   2) Compute carry[i] = (a[i] XOR carry[i-1]) & (b[i] XOR carry[i-1])
    #      via a single Gidney AND on the already-encoded inputs.
    #   3) Propagate: carry[i] ^= carry[i-1] (this completes the full
    #      carry recurrence: carry[i] = a[i]&b[i] ^ carry[i-1]&(a[i]^b[i]))
    for j in jrange(n - 2):
        i = j + 1
        # ctrl is not referenced here — the @custom_control decorator's
        # CustomControlEnvironment auto-prepends the control qubit to every
        # instruction at compile time (see custom_control_environment.py:325).
        # The reverse sweep below does reference ctrl explicitly because those
        # mcx gates need it as a second control, not just an outer guard.
        cx(gidney_anc[i - 1], b_qbs[i])
        cx(gidney_anc[i - 1], a_qbs[i])
        mcx([a_qbs[i], b_qbs[i]], gidney_anc[i], method="gidney")
        cx(gidney_anc[i - 1], gidney_anc[i])

    # MSB carry-out and sum.
    # The carry from position n-2 toggles b_qbs[n-1].
    # With ctrl, every carry qubit 0 .. n-2 is still live here, so the write
    # goes through the spare qubit gidney_anc[n-1] that the caller allocates
    # for the controlled case (Fig. 4a of arXiv:1709.06648: AND into a fresh
    # qubit, CNOT onto the target, measurement-based erase).
    if ctrl is not None:
        if c_out_qb is None:
            # b[n-1] ^= ctrl & (a[n-1] ^ carry).  Fold the carry into a[n-1]
            # so a single 4-T write covers both terms, then restore a[n-1].
            cx(gidney_anc[n - 2], a_qbs[n - 1])
            _gidney_write_anc(ctrl, a_qbs[n - 1], b_qbs[n - 1], gidney_anc[n - 1])
            cx(gidney_anc[n - 2], a_qbs[n - 1])
        else:
            # c_out ^= ctrl & carry.  Going through the spare keeps this exact
            # even if c_out is not |0>, matching the uncontrolled XOR semantics.
            _gidney_write_anc(ctrl, gidney_anc[n - 2], b_qbs[n - 1], gidney_anc[n - 1])
    # When c_out_qb is None:  b_qbs[n-1] is b's MSB
    #   — both the carry and a_qbs[n-1] contribute (full b += a).
    # When c_out_qb is not None:  c_out_qb was appended to b_qbs,
    #   so b_qbs[n-1] is the carry-out target.  a_qbs[n-1] is not
    #   added — it is outside the sum range (overflow position).
    else:
        cx(gidney_anc[n - 2], b_qbs[n - 1])
        if c_out_qb is None:
            cx(a_qbs[n - 1], b_qbs[n - 1])

    # Reverse sweep i = n-2 .. 1.
    # Walk backward, uncomputing carry ancillas.  At each step the
    # contributed sum bits are written into b (and a is restored).
    for j in jrange(n - 2):
        i = n - j - 2
        cx(gidney_anc[i - 1], gidney_anc[i])
        mcx([a_qbs[i], b_qbs[i]], gidney_anc[i], method="gidney_inv")
        if ctrl is not None:
            # gidney_anc[i] was just uncomputed to |0>, so reuse it here
            # instead of allocating a fresh ancilla.
            _gidney_write_anc(ctrl, a_qbs[i], b_qbs[i], gidney_anc[i])
            cx(gidney_anc[i - 1], a_qbs[i])
            cx(gidney_anc[i - 1], b_qbs[i])
        else:
            cx(gidney_anc[i - 1], a_qbs[i])
            cx(a_qbs[i], b_qbs[i])

    # Cleanup of bit-0 carry setup.
    if c_in_qb is not None:
        # Uncompute the carry with the carry-in contribution.
        cx(c_in_qb, gidney_anc[0])
        mcx([a_qbs[0], b_qbs[0]], gidney_anc[0], method="gidney_inv")

        if ctrl is not None:
            # Here a[0] = a0 ^ c_in and b[0] = b0 ^ c_in.  One write of
            # ctrl & a[0] through the freed gidney_anc[0] adds
            # ctrl & (a0 ^ c_in) in a single 4-T AND (c_in is c_0 of the
            # bit-0 block in Fig. 4a), then the c_in flip on b[0] is undone.
            _gidney_write_anc(ctrl, a_qbs[0], b_qbs[0], gidney_anc[0])
            cx(c_in_qb, b_qbs[0])

        # Restore the a[0] input that was flipped during carry-in setup.
        cx(c_in_qb, a_qbs[0])

        if ctrl is None:
            # Final LSB sum: b[0] = b0 ^ c_in becomes b0 ^ c_in ^ a0.
            cx(a_qbs[0], b_qbs[0])
    else:
        mcx([a_qbs[0], b_qbs[0]], gidney_anc[0], method="gidney_inv")
        # Final LSB sum: b[0] ^= ctrl & a[0], through the freed gidney_anc[0].
        if ctrl is not None:
            _gidney_write_anc(ctrl, a_qbs[0], b_qbs[0], gidney_anc[0])
        else:
            cx(a_qbs[0], b_qbs[0])


@custom_control
def gidney_adder(
    a: int | str | BigInteger | QuantumVariable | DynamicQubitArray | list,
    b: QuantumVariable | DynamicQubitArray | list,
    c_in: Qubit | QuantumBool | None = None,
    c_out: Qubit | QuantumBool | None = None,
    ctrl: Qubit | QuantumBool | None = None,
):
    r"""In-place Gidney adder performing ``b += a``.

    Based on `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_.  Works in
    both standard static and dynamic modes.

    Parameters
    ----------
    a : int, str, jnp.ndarray, BigInteger, QuantumVariable, DynamicQubitArray, or list
        The input value ``a``.  When ``a`` is a classical value (int, binary string,
        JAX scalar, or ``BigInteger``), the semi-classical path is taken
        and no quantum encoding of ``a`` is created.  When ``a`` is a
        quantum register or qubit list, the quantum-quantum path is used.
        If a list, must contain only qubit-like objects (elements with a callable
        ``qs`` attribute); the list may be empty for quantum-quantum mode.
        Binary strings are little-endian: ``"10"`` means bit 0 = 1, bit 1 = 0
        (decimal value 1).
    b : QuantumVariable, DynamicQubitArray, or list
        The target register that is updated in-place: :math:`b \leftarrow b + a`.
        If a list, must be a non-empty list of qubit-like objects
        (elements with a callable ``qs`` attribute).
    c_in : QuantumBool, Qubit, or None
        Optional single-qubit carry-in.  When provided, the addition
        becomes :math:`b \leftarrow b + a + c_{\text{in}}`.
    c_out : QuantumBool, Qubit, or None
        Optional single-qubit carry-out.  When provided, this qubit
        receives the overflow carry of the addition.
    ctrl : Qubit or None
        Optional control qubit.  When provided, the entire addition is
        executed only if ``ctrl`` is in state :math:`\ket{1}` (controlled addition).

    Raises
    ------
    ValueError
        If inputs do not match one of the supported combinations:
        classical-quantum (classical ``a``, quantum ``b``) or
        quantum-quantum (quantum ``a``, quantum ``b``).

    Examples
    --------
    >>> from qrisp import QuantumFloat, gidney_adder
    >>> a = QuantumFloat(4)
    >>> b = QuantumFloat(4)
    >>> a[:] = 4
    >>> b[:] = 5
    >>> gidney_adder(a, b)
    >>> print(b)
    {9: 1.0}

    """
    a_is_quantum = _validate_gidney_adder_inputs(a, b)

    # Normalise QuantumBool wrappers to raw qubits for downstream code.
    c_in_qb = c_in[0] if isinstance(c_in, QuantumBool) else c_in
    c_out_qb = c_out[0] if isinstance(c_out, QuantumBool) else c_out

    # Semi-classical path (classical a, quantum b).
    if not a_is_quantum:
        # Binary strings are little-endian; convert to int.
        if isinstance(a, str):
            a = int(a[::-1], 2) if a else 0

        is_concrete_int = isinstance(a, (int, np.integer))

        # Clamp to the target register width (mod 2^len(b)).
        # BigInteger and JAX-scalar paths skip this: bit extraction
        # naturally ignores high bits, so the result is functionally
        # identical.  Skipping the clamp avoids eager evaluation of
        # (1 << jlen(b)) on traced values.
        if is_concrete_int:
            a = int(a) % (1 << jlen(b))

        # In tracing mode promote plain Python ints to JAX arrays so
        # shift/mask operations are traced rather than eagerly evaluated.
        if check_for_tracing_mode() and isinstance(a, int):
            a = jnp.array(a, dtype=jnp.int64)

        # No register-size matching needed here: a is a classical integer,
        # so its effective size is determined by n (the number of b qubits
        # we iterate over via bit extraction).  There is no quantum register
        # to truncate or pad, unlike the fully quantum path below.
        #
        # Build the working register:
        #   - Prepending c_in as an extra LSB handles carry-in without
        #     special-casing the carry chain (a is shifted left by 1 and
        #     the LSB is set to 1 so that the chain "absorbs" c_in).
        #   - Appending c_out as an extra MSB captures overflow.
        b_qbs = b[:]
        if c_in_qb is not None:
            b_qbs = [c_in_qb] + b_qbs
            # Shift a left by 1 and set LSB to 1 so that the carry chain
            # treats c_in as a constant-1 addend at position 0 while the
            # original a bits move up one slot.  This mutated a is used
            # downstream (final XOR loop) — the shift is effectively undone
            # by the adjusted start offset.
            # BigInteger supports both << and + (see jasp_bigintiger.py).
            a = (a << 1) + 1
        if c_out_qb is not None:
            b_qbs = b_qbs + [c_out_qb]

        n = jlen(b_qbs)
        a_int = a

        # Carry chain (only meaningful when n >= 2).
        with control(n > 1):
            gidney_anc = QuantumVariable(n - 1, name="gidney_anc*")
            _apply_classical_carry_chain(
                gidney_anc,
                b_qbs,
                n,
                a_int,
                ctrl,
            )
            gidney_anc.delete()

        # Final sum: XOR the remaining bits of a into b.
        # Bits 0 .. start-1 were already accounted for by the carry chain
        # setup (bit 0 is skipped when c_in was folded in).
        start = 1 if c_in_qb is not None else 0
        for i in jrange(start, n):
            bit_i = _extract_bit(a_int, i)
            with control(bit_i):
                _apply_x_bit(b_qbs[i], ctrl)
        return

    # Quantum path (quantum a, quantum b).
    # Both a and b are quantum registers that must be made the same
    # effective size so the carry chain can operate on matching bit
    # positions.

    # If a is wider than b, truncate it: adding extra high bits to b
    # is impossible since b's register is fixed, and those extra a bits
    # would wrap around modulo 2**len(b) anyway during in-place addition.
    dim_a = jlen(a)
    dim_b = jlen(b)
    effective_size_a = jnp.minimum(dim_a, dim_b)
    a = a[:effective_size_a]

    # If a is narrower than b, pad with |0> ancillas so index arithmetic
    # stays uniform.  These contribute zero to the sum and are deleted
    # at the end (no net effect).
    extension_size = jnp.maximum(0, dim_b - dim_a)
    a_ext = QuantumVariable(extension_size, name="gidney_a_ext*")

    a_qbs = a[:] + a_ext[:]
    b_qbs = b[:]
    if c_out_qb is not None:
        b_qbs = b_qbs + [c_out_qb]

    n = jlen(b_qbs)

    # Carry chain (only meaningful when n >= 2).  With ctrl, one extra qubit
    # is allocated as scratch for the controlled MSB write, since all carry
    # qubits are live at that point (n ancillae in total, as in the paper).
    n_anc = n if ctrl is not None else n - 1
    with control(n > 1):
        gidney_anc = QuantumVariable(n_anc, name="gidney_anc*")
        _apply_quantum_carry_chain(gidney_anc, a_qbs, b_qbs, n, c_in_qb, c_out_qb, ctrl)
        # The carry chain also writes the LSB sum b[0] ^= a[0] (^ c_in).
        gidney_anc.delete()

    # n == 1: no carry chain, so b[0] ^= a[0] (^ c_in) is applied here.
    with control(n <= 1):
        if ctrl is not None:
            # No carry qubits exist, so use a one-qubit scratch ancilla.
            # Folding c_in into a[0] lets one 4-T write cover both terms.
            scratch = QuantumVariable(1, name="gidney_anc*")
            if c_in_qb is not None:
                cx(c_in_qb, a_qbs[0])
            _gidney_write_anc(ctrl, a_qbs[0], b_qbs[0], scratch[0])
            if c_in_qb is not None:
                cx(c_in_qb, a_qbs[0])
            scratch.delete()
        else:
            if c_in_qb is not None:
                cx(c_in_qb, b_qbs[0])
            cx(a_qbs[0], b_qbs[0])

    a_ext.delete()

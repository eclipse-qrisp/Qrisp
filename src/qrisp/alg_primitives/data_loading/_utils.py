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

"""Shared static/Jasp helpers of the data loading primitives.

Conventions used throughout the package:

* The classical table ``data`` is known when the circuit is built (trace time). Its length ``L``
  fixes the number of address bits that are decoded, and its largest entry the output width
  ``b``. Register sizes are tracers in Jasp mode, so every circuit structure is derived from
  ``data`` and never from a register size.
* Index registers are little endian: qubit 0 is the least significant bit.
"""

import operator

import jax.numpy as jnp
import numpy as np

from qrisp.core import h, mcx, measure, x, z
from qrisp.environments import invert
from qrisp.jasp import check_for_tracing_mode, q_cond

ENGINES = ("elbow", "tree")
UNCOMPUTE_MODES = ("mbu", "unitary")


# ----------------------------------------------------------------------------------------
# Modes and sizes
# ----------------------------------------------------------------------------------------


def _tracing() -> bool:
    """Whether the code is being traced into a Jaspr."""
    return check_for_tracing_mode()


def _is_static(value) -> bool:
    """Whether ``value`` is a concrete Python or NumPy scalar (as opposed to a tracer)."""
    return isinstance(value, (bool, int, np.integer, np.bool_))


def _check_engine(engine: str) -> None:
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine {engine!r}. Possible engines are: {', '.join(map(repr, ENGINES))}.")


def _index_bits(n_entries: int) -> int:
    """Number of address bits that distinguish ``n_entries`` entries (0 for a single entry)."""
    return (n_entries - 1).bit_length()


def _bit_width(values) -> int:
    """Number of bits needed for the largest of ``values`` (at least 1)."""
    return max(1, int(max(values)).bit_length())


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


class _AddressWindow:
    """Qubits ``start .. start + size - 1`` of a Jasp qubit array, with a size known at trace time.

    Jasp register sizes are tracers. Wrapping an address in a window of known width (the
    ``address_width`` argument) lets the circuit structure be decided at trace time, so no
    run-time width check has to be traced. It supports exactly what the primitives use: integer
    indexing, slicing and :meth:`array` for :func:`q_switch <qrisp.q_switch>`.
    """

    def __init__(self, qarr, start: int, size: int):
        self.qarr, self.start, self.size = qarr, start, size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.size)
            if step != 1:
                raise IndexError("Address windows only support contiguous slices")
            return _AddressWindow(self.qarr, self.start + start, max(0, stop - start))
        if not 0 <= key < self.size:
            raise IndexError(f"Address qubit {key} is outside the window of {self.size} qubits")
        return self.qarr[self.start + key]

    def array(self):
        """The window as a DynamicQubitArray."""
        return self.qarr[self.start : self.start + self.size]


def _with_width(address, address_width: int | None):
    """Use the low ``address_width`` qubits of ``address`` as the address (unchanged for ``None``)."""
    if address_width is None:
        return address
    address_width = operator.index(address_width)
    size = _static_size(address)
    if size is not None:
        if size < address_width:
            raise ValueError(f"Argument 'address_width' is {address_width}, but the address only has {size} qubits")
        return [address[j] for j in range(address_width)]
    return _AddressWindow(address, 0, address_width)


def _static_size(qarg) -> int | None:
    """Number of qubits of ``qarg`` if it is known at trace time, else ``None``.

    Lists of qubits and address windows always have a known size; a QuantumVariable's size is a
    tracer in Jasp mode.
    """
    if isinstance(qarg, (list, tuple)):
        return len(qarg)
    if isinstance(qarg, _AddressWindow):
        return qarg.size
    if _tracing():
        return None
    return qarg.size


def _check_size(name: str, qarg, minimum: int) -> None:
    """Raise if ``qarg`` has fewer than ``minimum`` qubits (checked where the size is known)."""
    size = _static_size(qarg)
    if size is not None and size < minimum:
        raise ValueError(f"Argument '{name}' must have at least {minimum} qubits, got {size}")


def _index_slice(qarg, start: int, stop: int | None = None):
    """Qubits ``start`` to ``stop`` (to the end for ``None``): a list in static mode, a DynamicQubitArray in Jasp."""
    if _tracing() and not isinstance(qarg, (list, tuple)):
        return qarg[start:stop]
    stop = len(qarg) if stop is None else stop
    return [qarg[j] for j in range(start, stop)]


# ----------------------------------------------------------------------------------------
# Classical tables
# ----------------------------------------------------------------------------------------


def _normalize_data(data, allow_negative: bool = False) -> tuple[tuple[tuple[int, ...], ...], bool]:
    """Validate ``data`` and return it as an ``(L, m)`` tuple of tuples, plus whether it was 2D.

    A 1D table of length ``L`` becomes ``(L, 1)``. Entries must be integers of magnitude below
    any size: they stay Python integers, so tables for large-number arithmetic (e.g. windowed
    modular exponentiation) are fine. Only the tree engine needs them to fit into ``int64`` (see
    :func:`_lookup_table`). Entries must be non-negative unless ``allow_negative`` is set.
    """
    if hasattr(data, "tolist"):
        data = data.tolist()
    rows = list(data)
    if not rows:
        raise ValueError("Argument 'data' must not be empty")
    is_2d = isinstance(rows[0], (list, tuple))
    try:
        if is_2d:
            table = tuple(tuple(operator.index(v) for v in row) for row in rows)
        else:
            table = tuple((operator.index(v),) for v in rows)
    except TypeError as e:
        raise TypeError(
            "Argument 'data' must be a 1D or 2D table of non-negative integers known when the circuit is built"
        ) from e
    widths = {len(row) for row in table}
    if len(widths) != 1 or 0 in widths:
        raise ValueError("Argument 'data' must be rectangular with at least one column")
    flat = [v for row in table for v in row]
    if min(flat) < 0 and not allow_negative:
        raise ValueError("Argument 'data' must only contain non-negative integers")
    return table, is_2d


def _column_widths(table) -> tuple[int, ...]:
    """Output width of every column of an ``(L, m)`` table."""
    return tuple(_bit_width(col) for col in zip(*table))


def _twos_complement_width(value: int) -> int:
    """Minimal number of bits of ``value`` in two's complement, sign bit included."""
    return (value if value >= 0 else -value - 1).bit_length() + 1


def _encode_columns(table, targets) -> tuple[tuple, tuple[int, ...], tuple[bool, ...]]:
    """Encode every column of ``table`` for its target register.

    Returns ``(encoded, widths, extend)``. A column without negative entries is written as is,
    with ``widths[j]`` its bit length. A column with negative entries needs a signed target
    (``target.signed``, e.g. a signed QuantumFloat): it is stored as the minimal two's complement
    pattern of ``widths[j]`` bits, and ``extend[j]`` marks that the sign bit has to be extended
    into the remaining qubits of the target. That extension needs no knowledge of the target
    width, which is a tracer in Jasp mode.
    """
    widths, extend, columns = [], [], []
    for j, (col, tgt) in enumerate(zip(zip(*table), targets)):
        size = _static_size(tgt)
        if min(col) >= 0:
            width = _bit_width(col)
            if getattr(tgt, "signed", False) and size is not None and max(col) >= 2 ** (size - 1):
                raise ValueError(f"Column {j} does not fit the {size}-qubit signed target (largest entry {max(col)})")
            widths.append(width)
            extend.append(False)
            columns.append(col)
            continue
        if not getattr(tgt, "signed", False):
            raise ValueError(
                f"Column {j} contains negative entries, so its target must be signed (a signed QuantumFloat)"
            )
        width = max(_twos_complement_width(v) for v in col)
        if size is not None and width > size:
            raise ValueError(f"Column {j} needs {width} qubits in two's complement, the target has {size}")
        mask = (1 << width) - 1
        widths.append(width)
        extend.append(True)
        columns.append(tuple(v & mask for v in col))
    return tuple(zip(*columns)), tuple(widths), tuple(extend)


def _upper_qubits(target, start: int):
    """Loop over the qubit indices ``start ..`` of ``target`` (a traced loop in Jasp mode)."""
    size = _static_size(target)
    if size is not None:
        return range(start, size)
    from qrisp.jasp import jrange

    return jrange(start, target.size)


def _lookup_table(table: np.ndarray, engine: str):
    """Make ``table`` indexable by the leaf index of the chosen SELECT engine.

    The tree engine passes a traced leaf index in Jasp mode, so it needs a ``jax.numpy`` array.
    The array is staged from scalar literals rather than captured as a constant: a closed-over
    array becomes a jaxpr constant, which the inverse jaspr built by ``custom_inversion`` does not
    receive.
    """
    table = np.asarray(table, dtype=object)  # Python ints of any size, indexable like an array
    if engine == "tree":
        # Checked in both modes, so that a program behaves the same in static and Jasp mode.
        if table.size and max(abs(int(v)) for v in table.ravel()) >= 2**63:
            raise OverflowError(
                "A table entry needs more than 63 bits. engine='tree' stores the table as int64 in Jasp "
                "mode; use engine='elbow', which handles integers of any size."
            )
        if _tracing():
            return jnp.stack([jnp.int64(int(v)) for v in table.ravel()]).reshape(table.shape)
    return table


def _blocks(values, k: int) -> tuple[np.ndarray, int]:
    """Split a 1D table into blocks of ``2**k`` entries (zero padded): an ``(nblocks, 2**k)`` array."""
    K = 1 << k
    nblocks = -(-len(values) // K)
    padded = list(values) + [0] * (nblocks * K - len(values))
    return np.asarray(padded, dtype=object).reshape(nblocks, K), nblocks


# ----------------------------------------------------------------------------------------
# Classical-controlled writes
# ----------------------------------------------------------------------------------------


def _write(value, target, nbits: int) -> None:
    """XOR the classical integer ``value`` into the first ``nbits`` qubits of ``target``.

    Called inside a control context, every ``x`` becomes a CNOT. ``value`` is a Python int, or a
    traced integer inside the Jasp tree engine.
    """
    for j in range(nbits):
        bit = (value >> j) & 1
        if _is_static(bit):
            if bit:
                x(target[j])
        else:
            q_cond(bit == 1, lambda j=j: x(target[j]), lambda: None)


def _write_column(value, target, nbits: int, extend: bool) -> None:
    """XOR ``value`` into ``target``; with ``extend``, also XOR its sign bit into the higher qubits."""
    _write(value, target, nbits)
    if not extend:
        return
    sign = (value >> (nbits - 1)) & 1

    def sign_extend():
        for j in _upper_qubits(target, nbits):
            x(target[j])

    if _is_static(sign):
        if sign:
            sign_extend()
    else:
        q_cond(sign == 1, sign_extend, lambda: None)


def _phase_if(bit, qubit) -> None:
    """Apply ``z`` to ``qubit`` (held in ``|1>``) if the classical ``bit`` is set.

    Inside a control context this is a phase of -1 on the control.
    """
    if _is_static(bit):
        if bit:
            z(qubit)
    else:
        q_cond(bit != 0, lambda: z(qubit), lambda: None)


# ----------------------------------------------------------------------------------------
# Gidney elbows
# ----------------------------------------------------------------------------------------


def _and(a, b, anc) -> None:
    """Compute ``anc = a AND b`` into a fresh ``|0>`` qubit with a Gidney elbow (4 T)."""
    mcx([a, b], anc, method="gidney")


def _and_dg(a, b, anc) -> None:
    """Uncompute a Gidney elbow.

    Jasp mode: an X-basis measurement plus a classically controlled CZ (0 T). Static mode: the
    unitary inverse.
    """
    with invert():
        mcx([a, b], anc, method="gidney")


# ----------------------------------------------------------------------------------------
# Measurement-based uncomputation
# ----------------------------------------------------------------------------------------


def _measure_x_and_reset(regs, widths) -> list[list]:
    """Measure the first ``widths[i]`` qubits of ``regs[i]`` in the X basis and reset them to ``|0>``.

    Jasp only. Returns, per register, the list of traced outcome bits.
    """
    outcomes = []
    for reg, nbits in zip(regs, widths):
        bits = []
        for j in range(nbits):
            h(reg[j])
            r = measure(reg[j])
            q_cond(r, lambda q=reg[j]: x(q), lambda: None)
            bits.append(jnp.int64(r))
        outcomes.append(bits)
    return outcomes


def _measure_x_parity_and_reset(target, start: int):
    """Measure qubits ``start ..`` of ``target`` in the X basis, reset them, and return the parity of the outcomes.

    Jasp only; the number of qubits may be a tracer.
    """
    from qrisp.jasp import q_fori_loop

    def body(j, parity):
        h(target[j])
        r = measure(target[j])
        q_cond(r, lambda: x(target[j]), lambda: None)
        return parity ^ jnp.int64(r)

    size = _static_size(target)
    if size is None:
        return q_fori_loop(start, target.size, body, jnp.int64(0))
    parity = jnp.int64(0)  # a list of qubits cannot be indexed by a traced loop counter
    for j in range(start, size):
        parity = body(j, parity)
    return parity


def _masked_parity(value: int, bits: list):
    """``parity(value & m)`` for a classical int ``value`` and the traced outcome bits of ``m``.

    Built from scalar XORs only, so no array constant ends up in the jaspr.
    """
    p = jnp.int64(0)
    for t, bt in enumerate(bits):
        if (int(value) >> t) & 1:
            p = p ^ bt
    return p

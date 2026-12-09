.. _data_loading:

Data Loading (QROM)
===================

.. currentmodule:: qrisp.alg_primitives.data_loading

This module loads a classical table, known when the circuit is built, into quantum registers:

.. math::

   |x\rangle |t\rangle \;\longmapsto\; |x\rangle |t \oplus \text{data}[x]\rangle,

together with the multiplexed :func:`select` and the sign oracle :func:`phase_lookup` it is built
from. All primitives work in static mode and in Jasp mode, and they are written for fault-tolerant
cost: Toffoli/T count, clean qubits and borrowed (dirty) qubits.

All functions are imported from ``qrisp.alg_primitives.data_loading``; :func:`qrom` and
:func:`qroam` are also available as ``qrisp.qrom`` and ``qrisp.qroam``.

Scope
-----

* **QROM / QROAM (this module).** Compiles a classical table into Clifford+T circuits, without
  assumptions about special memory hardware.
* **Routing quantum data,** :func:`~qrisp.demux`. Moves data that is already stored in quantum registers
  with a controlled-swap tree. :func:`select_swap_qrom` uses the same kind of swap network, but on
  registers it has just loaded from a classical table.
* **General multiplexing,** :func:`~qrisp.q_switch`. Arbitrary switch-case branching on a quantum index.
  :func:`select` offers ``q_switch(method="tree")`` as one engine, next to a lower-T unary
  iteration with Gidney elbows.
* **Hardware QRAM** (e.g. bucket brigade) is out of scope. It assumes dedicated routing hardware
  rather than fault-tolerant gate synthesis (see Jaques and Rattew,
  `arXiv:2305.10310 <https://arxiv.org/abs/2305.10310>`_).

Conventions
-----------

* ``data`` is a table of integers of length $L$, or of shape $(L, m)$ for the multi-target
  :func:`qrom` and :func:`qroam`. $b$ denotes the bit length of the largest entry. Negative
  entries are loaded in two's complement into signed targets such as
  ``QuantumFloat(n, signed=True)``; the sign bit is extended into the remaining target qubits,
  which also works in Jasp mode, where the target width is a tracer. Because of that, Jasp mode
  cannot check that the entries fit: a positive entry that reaches the sign qubit of a signed
  target that is too narrow is read back as negative (static mode raises a ``ValueError``). The
  other primitives take non-negative 1D tables.
* ``address`` is a little-endian register with at least $\lceil \log_2 L \rceil$ qubits. Wider
  registers are allowed: every address $x \geq L$ loads 0 instead of wrapping around.
* ``address_width`` (all primitives) uses only the low ``address_width`` qubits of ``address``.
  In Jasp mode a register's size is a tracer. Without ``address_width``, whether the address has
  surplus high bits (which must load 0) is decided at run time, so both circuit variants are
  traced; with it, that is fixed at trace time and the program is several times smaller.
  ``address_width`` is not validated against the register in Jasp mode: an address with fewer
  qubits than that fails only later, with an ``IndexError`` during simulation or ``to_qc()``.
  Static mode raises a ``ValueError`` instead.
  It also lets a window of a register act as the address, e.g. the top $k$ bits of $x$ in
  piecewise polynomial evaluation:
  ``qroam(x[-k:], [c0, c1, c2], coefficients, address_width=k)``.
* **Measurement-based uncomputation (MBU).** :func:`qrom`, :func:`qroam` and
  :func:`select_swap_qrom` register a custom inverse. Inside ``with invert():`` (or as the second
  half of :func:`~qrisp.conjugate`) it measures the target or workspace in the X basis and removes the
  resulting phase with :func:`phase_lookup`. This only takes effect in Jasp mode; static mode uses
  the unitary inverse. The phase correction is computed from the table, so it is only valid if
  the measured registers still hold exactly the loaded values when they are erased: they held
  $|0\rangle$ before the load, and nothing in between changed their computational-basis contents
  (using them as controls or applying phases is fine). This is the case whenever the inverse
  *uncomputes* them. :func:`qrom` and :func:`qroam` accept ``uncompute="unitary"`` for the other
  cases.
* **Controlled use.** Every primitive implements :func:`~qrisp.custom_control`. Inside a
  :func:`~qrisp.control` environment only the parts that matter are controlled: the SELECT of a QROM
  starts its unary iteration at the control qubit (one extra elbow, 4 T: for a power-of-two $L$ a
  controlled :func:`qrom` costs $4(L-1)$ instead of $4(L-2)$ T gates), and measurement-based inverses keep
  their measurements uncontrolled. Inside a block-encoding walk or a phase estimation, where
  everything is controlled, this is far cheaper than controlling every gate. Controlling every
  gate would also be wrong in Jasp mode: measurement-based uncomputation must not be controlled.
* **Gidney elbows** compute a logical AND with 4 T gates. In Jasp mode their uncomputation is a
  measurement plus a classically controlled CZ, with no T gates. In static mode it is unitary.

Comparison
----------

T counts for a table of $L$ entries of $b$ bits. An elbow costs 4 T; a Toffoli costs 7 T, or 4 T
as a relative-phase Toffoli. Controlled swaps use relative-phase Toffolis wherever their swap
network is undone later (the phase cancels exactly), and exact ones where it is not: the load of
:func:`select_swap_qrom`, which the caller may follow with anything.

The exact counts assume power-of-two table sizes ($L$, and $\lceil L/2^k \rceil$ for the
SelectSwap rows), an address of exactly $\lceil \log_2 L \rceil$ qubits, and no control. For other
sizes the unary iteration costs more, but never more than the full tree of the next power of two,
$4(2^{\lceil \log_2 L \rceil} - 2)$ T. A control adds one elbow (4 T); surplus address bits add one
elbow plus a multi-controlled X over the surplus bits, computed and uncomputed.

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - Primitive
     - T count of a load
     - Qubits
   * - :func:`qrom`, ``engine="elbow"``
     - $4(L-2)$ ($L - 2$ elbows) for a power-of-two $L$
     - about $\log_2 L$ clean ancillas
   * - :func:`qrom`, ``engine="tree"``
     - about 2.5 times the T count of ``"elbow"``
     - about $\log_2 L$ clean ancillas; compact Jasp program
   * - :func:`select_swap_qrom`
     - $4(\lceil L/2^k \rceil - 2) + 7b(2^k-1)$
     - $2^k$ clean registers of $b$ qubits, left entangled with the address
   * - :func:`qroam`
     - $4(\lceil L/2^k \rceil - 2) + 4b(2^k-1)$, plus the erase
     - $2^k b$ clean qubits, released before the erase's phase lookup
   * - :func:`dirty_select_swap_qrom`
     - $8(\lceil L/2^k \rceil - 2) + 16b(2^k-1)$
     - $2^k b$ borrowed qubits
   * - :func:`dense_qrom`
     - $\leq 4\,[L/\lambda + (4b+2)\lambda - 6]$ (Eq. 6 of
       `arXiv:2610.02321 <https://arxiv.org/abs/2610.02321>`_)
     - $\lambda b$ borrowed qubits (or $\lambda \mu$ with packets of $\mu$ bits)
   * - :func:`phase_lookup`
     - $\approx 4\lceil L/2^k \rceil + 8(2^k-1)$
     - $2^k$ clean qubits for the one-hot register

Measured with Jasp :func:`count_ops <qrisp.jasp.count_ops>` and
:func:`num_qubits <qrisp.jasp.num_qubits>` for a random table with $b = 4$. Measurements are taken
as 0, which does not change any count. T counts depend only on the table size; CNOT counts also
on its contents. *Peak allocated* is ``num_qubits(...)["peak_allocations"]``, the most qubits alive
at once, including address and target; for the dirty-qubit methods it includes the borrowed qubits,
which in a real algorithm already exist.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Method ($L = 64$ / $L = 256$)
     - T
     - CNOT
     - Peak allocated
     - Borrowed
   * - ``qrom(engine="tree")``
     - 644 / 2660
     - 777 / 3199
     - 16 / 20
     - 0
   * - ``qrom(engine="elbow")``
     - 248 / 1016
     - 563 / 2313
     - 15 / 19
     - 0
   * - measurement-based erase of ``qrom``
     - 80 / 176
     - 128 / 280
     - 18 / 25
     - 0
   * - ``select_swap_qrom``, $k = 2$ / $k = 3$ (load only)
     - 140 / 316
     - 323 / 969
     - 25 / 44
     - 0
   * - ``qroam`` with the default $k$ (2 / 3), including the erase
     - 208 / 464
     - 449 / 1239
     - 29 / 48
     - 0
   * - ``dirty_select_swap_qrom``, $k = 2$
     - 304 / 688
     - 702 / 2186
     - 29 / 33
     - 16
   * - ``dense_qrom``, $\lambda = 2$
     - 240 / 624
     - 566 / 1648
     - 21 / 25
     - 8
   * - ``dense_qrom``, $\lambda = 4$
     - 320 / 512
     - 722 / 1468
     - 29 / 32
     - 16

Which primitive to use
----------------------

1. **Few clean qubits, nothing to borrow:** :func:`qrom` with the default ``engine="elbow"``.
   Use ``engine="tree"`` only for very large tables where the size of the unrolled Jasp program
   becomes a bottleneck.
2. **Spare clean qubits, minimal T count:** :func:`qroam` for a clean single output; it peaks at
   the SelectSwap load plus the target. Use :func:`select_swap_qrom` when the workspace has to stay
   alive across a compute/uncompute block, so that it is erased only once. ``k_adj="auto"`` picks
   the cheaper erase in both: un-swapping for :func:`qroam` (whose swap networks then use 4-T
   Toffolis), measuring directly for :func:`select_swap_qrom`.
3. **Few clean qubits, but idle qubits elsewhere in the algorithm:** :func:`dense_qrom` or
   :func:`dirty_select_swap_qrom`. Dense encoding needs half the borrowed qubits for the same
   SELECT size and wins clearly for large tables (512 vs 688 T at $L = 256$ with 16 borrowed
   qubits); for small tables they are close. Both restore the borrowed qubits exactly, including
   their entanglement with other registers. For a fixed budget and a very large table, narrower
   dirty rows ($\mu < b$) switch on the sequential packets of :func:`dense_qrom`.
4. **A sign oracle, or a custom measurement-based uncomputation:** :func:`phase_lookup`.

Jasp caveat: ``conjugate`` with an allocating conjugator
---------------------------------------------------------

In Jasp mode, :func:`~qrisp.conjugate` currently does not uncompute qubits that the conjugated function
*allocates itself*: the result equals a program in which those qubits are never uncomputed. When
one of these primitives is used as a conjugator, allocate its target or workspace outside and pass
it in, as in ``with conjugate(qrom)(address, target, data):``. Static mode refuses the allocating
pattern with an error instead.

API reference
-------------

.. autosummary::
   :toctree: generated/

   select
   phase_lookup
   qrom
   qroam
   select_swap_qrom
   dense_qrom
   dirty_select_swap_qrom

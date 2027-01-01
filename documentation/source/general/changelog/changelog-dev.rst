.. _v0.10:

Qrisp 0.10
==========

.. warning::

   🚧🧪 **IN DEVELOPMENT — NOT RELEASED YET** 🧪🚧

   This changelog covers an **in-development** version of Qrisp. It has not
   been released yet, and its contents are subject to change.

Qrisp 0.10 continues to push the boundaries of high-level quantum programming.
This release brings a streamlined contribution experience with automated
changelog enforcement.

New Features
------------

- **Fixed-point amplitude amplification**
  Added :func:`~qrisp.fixed_point_amplitude_amplification` implementing the
  Yoder–Low–Chuang fixed-point amplitude amplification algorithm.
  Given a lower bound ``p_min`` on the initial success
  probability and a failure tolerance ``delta``, it boosts the success
  probability to at least ``1 - delta`` without overshooting
  (`PR #1097 <https://github.com/eclipse-qrisp/Qrisp/pull/1097>`_).

- **Pytree-aware return signatures for** ``sample()`` **and**
  ``expectation_value()``
  The return structure now mirrors the structure of the sampling kernel's
  return value.  For example ``return a, b, c`` from a kernel produces
  ``(array_a, array_b, array_c)`` — a tuple of three 1D arrays — instead of
  a single flat ``(shots, 3)`` array.  Nested tuples, lists, and dicts are
  preserved (e.g. ``[ (a,b), c ]`` → ``[ (array_a, array_b), array_c ]``).
  In ``sample()`` each leaf retains its native dtype (``bool`` stays
  ``bool``, ``int`` stays ``int``) and array-valued leaves naturally stack
  along the leading dimension (``(3,)`` → ``(shots, 3)``).
  ``expectation_value()`` does not preserve leaf dtypes: an expectation
  value is a mean, so every leaf comes back floating point (complex leaves
  stay complex).  User-defined JAX pytree types raise a descriptive
  ``TypeError``.  Kernels may also return a :ref:`QuantumArray`, which is
  measured element-wise and decoded into an array of its own shape, also
  under terminal sampling and ``@backend_sampler``.  QuantumVariables and
  QuantumArrays may sit anywhere inside nested ``tuple``, ``list`` and
  ``dict`` returns.
  (`PR #749 <https://github.com/eclipse-qrisp/Qrisp/pull/749>`_)

  **Breaking change:** Multi-value returns are now tuples of arrays instead
  of a single 2D array.  Code that indexed ``res[:, i]`` must use
  ``res[i]``.  The same applies to ``expectation_value()`` which now returns
  a tuple of scalars for multi-value kernels.  The first parameter of
  ``expectation_value()`` is renamed from ``state_prep`` to
  ``sampling_kernel``, matching ``sample()``, and its undocumented
  ``return_dict`` parameter, which only served
  :func:`~qrisp.jasp.terminal_sampling` internally, is removed.
  (`PR #749 <https://github.com/eclipse-qrisp/Qrisp/pull/749>`_)

* **CUDA-Q interface.** Qrisp programs can now be compiled to and run on
  `CUDA-Q <https://nvidia.github.io/cuda-quantum/>`_, NVIDIA's platform for
  hybrid quantum-classical computing. The interface ships as the separate
  package `qrisp-cudaq <https://github.com/eclipse-qrisp/qrisp-cudaq>`_;
  install it with ``pip install "qrisp[cudaq]"``
  (`PR #943 <https://github.com/eclipse-qrisp/Qrisp/pull/943>`_).

  * :func:`cudaq_kernel <qrisp_cudaq.cudaq_kernel>` turns a Qrisp function into
    a CUDA-Q kernel, executable with ``cudaq.run`` or, with
    ``execution_mode="sample"``, with ``cudaq.sample``.
  * Hybrid control flow lowers natively to Quake, including mid-circuit
    measurement with feed-forward, ``q_while_loop``, ``q_cond`` and
    ``q_switch``.
  * Kernels accept scalar (``int``, ``float``, ``bool``) and array parameters
    via :class:`FixedShapeNDArray <qrisp_cudaq.FixedShapeNDArray>`, and can
    return multiple values.

- **sample() and expectation_value() now accept arbitrary return values**
  Sampling kernels (the functions passed to :func:`~qrisp.jasp.sample` and
  :func:`~qrisp.jasp.expectation_value`) may now return classical values
  from mid-circuit measurements, ``QuantumVariable``\ s, or a mixture of
  both.  Previously only ``QuantumVariable`` returns were supported.
  ``QuantumVariable``\ s in the return are automatically measured and
  decoded; classical values are interleaved in-place.

  Terminal sampling (decorator and Japify with ``terminal_sampling=True``) 
  rejects kernels that return classical values with a descriptive 
  error — use ``terminal_sampling=False`` (the default) for those cases.

- **Backend-based sampling via** ``@backend_sampler``
  The new :func:`~qrisp.jasp.backend_sampler` decorator routes
  :func:`~qrisp.jasp.sample` and :func:`~qrisp.jasp.expectation_value`
  calls through a real quantum backend instead of the Jaspify simulator.
  The quantum circuit is extracted once, executed on the backend for all
  shots, and the classical post-processing (decoding, accumulator updates,
  expectation-value computation) is replayed via the Jaspr's own while-loop
  — compiled through :func:`jax.jit`.

  Key capabilities:

  * Supports any backend implementing the :ref:`Backend Interface <BackendInterface>`.
  * Handles multiple ``sample()`` / ``expectation_value()`` calls in the
    same decorated function, each independently routed.
  * Propagates the backend interception through JAX control-flow
    primitives (``fori_loop``, ``while_loop``, ``cond``, ``scan``,
    nested ``jit`` / ``pjit``).
  * Raises ``RuntimeError`` for kernels containing real-time feedback
    (mid-circuit measurements whose outcomes control subsequent gates).
  * Raises ``RuntimeError`` when quantum operations are used without a
    surrounding ``sample()`` / ``expectation_value()`` call.
  * Raises ``ValueError`` for a non-positive shot count — including a
    dynamic one, which only becomes concrete once the backend runs.

- **FABLE, S-FABLE, and LS-FABLE methods for** ``BlockEncoding.from_array``
  :meth:`~qrisp.block_encodings.BlockEncoding.from_array` now accepts a ``method``
  argument (defaulting to ``"pauli"``) and supports three new methods that work
  with both dense NumPy arrays and SciPy sparse matrices:

  * :ref:`"pauli" <BlockEncoding.from_array-pauli>` (default): suited for
    matrices with relatively few Pauli terms, or when Hermitian structure
    matters.
  * :ref:`"fable" <BlockEncoding.from_array-fable>`
    (`arXiv:2205.00081 <https://arxiv.org/abs/2205.00081>`_): suited for
    **dense or structured** matrices (real or complex). Exact by default; pass
    ``threshold > 0`` to trade a small error for far fewer gates on smooth or
    structured matrices.
  * :ref:`"sfable" <BlockEncoding.from_array-sfable>`
    (`arXiv:2401.04234 <https://arxiv.org/abs/2401.04234>`_): tailored for
    **unstructured sparse** matrices (real or complex) when you want an exact or
    tunably compressed encoding.
  * :ref:`"lsfable" <BlockEncoding.from_array-lsfable>`
    (`arXiv:2401.04234 <https://arxiv.org/abs/2401.04234>`_): tailored for
    **unstructured sparse real** matrices when you want a compact circuit (at
    most :math:`\mathrm{nnz}(A) + 1` rotations) and can tolerate a small
    approximation error (bounded to 1% by default).

  (`PR #1068 <https://github.com/eclipse-qrisp/Qrisp/pull/1068>`_).

Improvements
------------

- **Fewer qubits for block-encoding arithmetic**
  Adding and multiplying multiple :class:`~qrisp.block_encodings.BlockEncoding`
  objects now requires significantly fewer ancilla qubits: instead of
  allocating fresh ancillas for every ``+`` or ``@`` operation, sums and
  products reuse a single shared ancilla workspace across all terms and
  factors. Linear combinations and products can also be built directly from
  lists via :meth:`~qrisp.block_encodings.BlockEncoding.linear_combination`
  and :meth:`~qrisp.block_encodings.BlockEncoding.product` (with
  ``method="separate"`` available if distinct ancillas per factor are
  preferred)
  (`PR #1041 <https://github.com/eclipse-qrisp/Qrisp/pull/1041>`_).

- **Cheaper tracing for** :func:`q_switch <qrisp.q_switch>`
  The ``"tree"`` method resolves conditionals whose predicate is already known at
  trace time instead of tracing both arms and discarding one. The emitted circuit
  is unchanged; the traced program is roughly half the size and compiles about
  twice as fast for larger switches (2807 to 1308 equations and 1.71 s to 0.77 s
  for 16 branches). Predicates that genuinely depend on run-time values, such as a
  ``branch_amount`` that is itself traced, still go through ``q_cond``.

- :class:`~qrisp.interface.QiskitJob` and :class:`~qrisp.interface.AQTJob`
  now skip the live provider query and return the cached status once a job
  is done, cancelled, or errored. The :class:`~qrisp.interface.Job` base
  class docstring for ``status()``/``refresh()`` now consistently describes
  this as an optional optimization implementations may take advantage of,
  rather than a guarantee
  (`PR #806 <https://github.com/eclipse-qrisp/Qrisp/pull/806>`_).

- Updated docstrings for ``sample()``, ``expectation_value()``, and
  ``terminal_sampling()`` to use "sampling kernel" terminology and document
  the new arbitrary-return-value capability.
  
- Sped up ``BigInteger.__lshift__``/``__rshift__`` (~3x faster at 2048-bit
  width), added doctest-verified ``Examples``, and added test coverage
  across the ``BigInteger``/Jasp-Montgomery backend and Shor's
  algorithm/RSA, previously untested
  (`PR #827 <https://github.com/eclipse-qrisp/Qrisp/pull/827>`_).

- Expanded the ``count_ops`` (Jasp resource-estimation) test suite with
  small, exact-value edge-case tests, and improved the docstrings of the
  ``jaspification`` module (``jaspify``, ``simulate_jaspr``, ``stimulate``)
  (`PR #827 <https://github.com/eclipse-qrisp/Qrisp/pull/827>`_).

- Decorators ``qache``, ``custom_inversion``, ``custom_control``,
  ``RUS``, ``auto_uncompute`` now propagate the wrapped function's
  docstring, name, and signature via ``functools.wraps``, removing the need
  for manual docstring-copy workarounds at call sites. Functions decorated
  with ``RUS`` can now also be called with keyword arguments.
  (`PR #803 <https://github.com/eclipse-qrisp/Qrisp/pull/803>`_).

- **Faster COLD/LCD circuit compilation and Hamiltonian construction**
  :meth:`compile_U_cold <qrisp.cold.DCQOProblem.compile_U_cold>` and
  :meth:`~qrisp.cold.DCQOProblem.run` no longer recompute Trotter term
  grouping on every timestep, and Ising-type Hamiltonians (identity,
  single-qubit Pauli, or :math:`Z \otimes Z` terms only — the case for every
  built-in QUBO Hamiltonian) are now Trotterized via a new native-gate fast
  path (``fast_trotterization``), falling back automatically for any other
  operator. Separately, a new ``QubitOperator.sum`` classmethod builds large
  QUBO Hamiltonians (``create_COLD_instance``, ``create_LCD_instance``) in a
  single pass instead of via Python's built-in ``sum()``, which no longer
  costs :math:`\mathcal{O}(N^4)` for a dense :math:`N`-qubit QUBO.

- Improved the simulator's circuit preprocessing: circuit reordering is
  faster, and gate grouping for circuits with 63+ qubits now stays on the
  fast Numba-jitted path (via chunked qubit bitmasks) instead of falling
  back to a slower, non-jitted implementation. All functions and classes
  used for simulator preprocessing are strictly internal and marked with a
  leading underscore.
  (`PR #704 <https://github.com/eclipse-qrisp/Qrisp/pull/704>`_)

- Added type hints across :class:`~qrisp.QuantumFloat`, fixed stale
  docstring examples, and sped up ``significant()``, ``init_from()``, and
  ``encode(..., rounding=True)`` (now O(1))
  (`PR #846 <https://github.com/eclipse-qrisp/Qrisp/pull/846>`_).

- Qrisp now ships a ``py.typed`` marker
  (`PEP 561 <https://peps.python.org/pep-0561/>`_), so type checkers such as
  mypy and pyright use Qrisp's inline type annotations when checking code
  that imports Qrisp, instead of treating the package as untyped
  (`PR #656 <https://github.com/eclipse-qrisp/Qrisp/pull/656>`_).

- The :ref:`num_qubits <num_qubits>` resource estimator no longer limits the
  number of qubit allocations and deallocations. It now keeps four running
  counters instead of recording every event in a fixed-size buffer, so large
  programs with millions of allocations no longer overflow, and the result is
  no longer replayed event by event in Python. The returned dictionary is
  unchanged
  (`PR #917 <https://github.com/eclipse-qrisp/Qrisp/pull/917>`_).
- Refactored quantum_variable.py by adding more typing, explicit attributes and delegating name
  generation to QuantumSession in a central place.
  (`PR #882 <https://github.com/eclipse-qrisp/Qrisp/pull/882>`_).

- Refactored :func:`measure <qrisp.measure>`. It now has an accurate
  docstring, more specific exceptions and dedicated tests
  (`PR #912 <https://github.com/eclipse-qrisp/Qrisp/pull/912>`_).

- **Faster resource estimation of modular multiplications in Jasp**
  The classical constants of the multiplication of a
  :class:`~qrisp.QuantumModulus` by a classical factor are now computed by
  doubling modulo ``N`` and with machine integers, instead of a long division
  per partial product and a ``BigInteger`` inverse modulo a power of two. The
  new :meth:`QuantumModulus.inpl_mult <qrisp.QuantumModulus.inpl_mult>` also
  accepts the inverse of the factor modulo ``N``, the most expensive classical
  step, when it is known in advance, as for the powers of Shor's algorithm. The
  circuit is unchanged. For a controlled multiplication of a 512-bit register,
  ``count_ops`` takes 1.6 s instead of 2.2 s with ``qm *= X``, and 0.04 s with
  ``qm.inpl_mult(X, inverse)``
  (`PR #918 <https://github.com/eclipse-qrisp/Qrisp/pull/918>`_).

- Refactored the remaining methods of :ref:`QuantumVariable <QuantumVariable>`, adding type
  hints and removing the process-wide registry of live variables (``QuantumVariable.live_qvs``),
  along with ``QuantumVariable.__del__``. The ``auto_uncompute`` decorator now recognizes the
  variables a function created by their creation time, and generated fallback names come from a
  counter alone. Name collisions are still resolved per QuantumSession and when sessions are merged
  (`PR #989 <https://github.com/eclipse-qrisp/Qrisp/pull/989>`_).

- Fewer qubits for :func:`reflection <qrisp.reflection>`:
  :func:`reflection <qrisp.reflection>` no longer bundles its operations into a
  single gate. The bundling kept every ancilla of the ``state_function`` allocated
  for the whole reflection, so compiled circuits could not reuse these qubits.
  Circuits built with :func:`amplitude_amplification <qrisp.amplitude_amplification>`,
  :func:`QAE <qrisp.QAE>` or :ref:`IQAE <IQAE>` now need fewer qubits whenever the
  state function uses ancillas. Printed circuits show the individual
  operations instead of a single ``reflection`` gate. Jasp mode is unaffected
  (`PR #947 <https://github.com/eclipse-qrisp/Qrisp/pull/947>`_).

* The simulator shows its progress bar only in terminals and Jupyter notebooks.
  Redirected or captured output, such as log files, CI runs and doctests, no
  longer contains progress bar text
  (`PR #991 <https://github.com/eclipse-qrisp/Qrisp/pull/991>`_).

- **Refactored Qiskit converter**
  The converter behind :meth:`~qrisp.QuantumCircuit.to_qiskit` and
  :meth:`~qrisp.QuantumCircuit.from_qiskit` was restructured into small helpers
  in both directions.

  * Qiskit ``IfElseOp``\ s convert to classically controlled Qrisp operations.
    Loops, switches and other unsupported control flow raise
    ``NotImplementedError`` instead of being silently approximated.
  * Classically controlled Qrisp operations convert to Qiskit ``IfElseOp``\ s
    for any number of control clbits and any control state.
  * The fourth parameter ``gamma`` of Qiskit's ``CUGate`` is no longer
    dropped, and a Qrisp ``U3Gate`` with a global phase keeps it when
    converted to Qiskit. With one control, it is exported as a standard
    ``CUGate``.
  * Importing a Qiskit circuit names each bit after its register with a
    dictionary lookup instead of searching the register, so large registers
    import faster (0.19 s instead of 1.02 s for 4000 qubits).
  * Controlled gates that Qiskit represents as an ``AnnotatedOperation``, such
    as a ``U3Gate`` with symbolic parameters and two or more controls, convert
    to controlled Qrisp operations and no longer raise an error.
  * A symbolic global phase on a Qiskit circuit is kept instead of raising
    an error.
  * Qiskit's ``GlobalPhaseGate`` converts to the circuit's global phase instead
    of raising an ``IndexError``. A circuit with a global phase but no qubits
    raises ``NotImplementedError``. The global phase is placed at the start of
    the Qrisp circuit, so final measurements stay last.
  * The global phase of an uncontrolled Qrisp ``gphase`` or ``U3Gate`` is added
    to the Qiskit circuit's ``global_phase``, so the exported circuit uses only
    standard gates. Previously ``gphase`` lost its phase in a round trip.

  (`PR #1027 <https://github.com/eclipse-qrisp/Qrisp/pull/1027>`_).

* **Faster modular inversion for** ``BigInteger`` **and Jasp Montgomery arithmetic:**
  ``bi_modinv`` and Montgomery multiplication setup are now significantly faster
  for large integers, speeding up Jasp resource estimation such as Shor's order
  finding
  (`PR #1055 <https://github.com/eclipse-qrisp/Qrisp/pull/1055>`_).

Other New Features
------------------

- Added an ``RYYGate`` for Ising-YY couplings to accompany the existing ``RXXGate``
  and ``RZZGate``
  (`PR #797 <https://github.com/eclipse-qrisp/Qrisp/pull/797>`_).
  
- **Dicke state preparation via divide-and-conquer**
  :func:`~qrisp.dicke_state` now accepts a ``method`` keyword argument.  In
  addition to the existing ``"deterministic"`` method
  (`arXiv:1904.07358 <https://arxiv.org/abs/1904.07358>`_), the new
  ``"divide-and-conquer"`` method
  (`arXiv:2112.12435 <https://arxiv.org/abs/2112.12435>`_) prepares the two
  halves of the variable on disjoint qubits, roughly halving the circuit
  depth.  It requires the input to have Hamming weight exactly ``k``, whereas
  ``"deterministic"`` implements the full Dicke state unitary and therefore
  also accepts any input weight ``l <= k``, preparing ``D(n, l)``.  The
  default is ``"deterministic"``, so existing code is unaffected
  (`PR #767 <https://github.com/eclipse-qrisp/Qrisp/pull/767>`_).

- **Added an AI policy note to the issue templates**
  All issue templates now state that the project does not accept
  AI-generated pull requests and that automated agents should not submit PRs
  or post comments. Human contributors may use LLMs as an aid, provided they
  fully understand and take responsibility for the changes implemented
  (`PR #816 <https://github.com/eclipse-qrisp/Qrisp/pull/816>`_).

- **Semiclassical order finding for Shor's algorithm**
  :func:`~qrisp.shor.semiclassical_order_finding` runs the quantum part of
  order finding in Jasp mode with a single control qubit, measured after every
  step of the phase estimation, instead of a phase register of ``2n`` qubits
  followed by the inverse QFT. The outcome has the same distribution, while the
  circuit needs ``2n - 1`` fewer qubits (``3n + 2 ceil(log2 n) + 2`` with the
  default adder) and ``2n`` single-qubit rotations instead of the controlled
  phase gates of the inverse QFT. The resource estimators count the circuit
  without simulating it
  (`PR #932 <https://github.com/eclipse-qrisp/Qrisp/pull/932>`_).

- **Exact Gidney Toffoli as an** ``mcx`` **method**
  :func:`~qrisp.mcx` now offers ``method="gidney_toffoli"``, an exact Toffoli
  gate for two control qubits. Following the construction of
  `Jones <https://arxiv.org/abs/1212.5069>`_, it computes the AND of the
  controls into a fresh ancilla with Gidney's logical AND
  (`arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_), copies it onto the
  target with a CNOT and uncomputes the ancilla with a mid-circuit
  measurement. Unlike ``method="gidney"``, the target can be in any state. It
  needs one ancilla, four T gates and T-depth 2, one ancilla less than
  ``method="jones"`` at the price of one more T layer. It is available in
  static mode, where the measurement is inserted when compiling with
  ``compile_mcm=True``, and in Jasp mode, also for control states that are
  only known at runtime and inside quantum control environments
  (`PR #1090 <https://github.com/eclipse-qrisp/Qrisp/pull/1090>`_).

.. Add other new features above this line

Bug Fixes
---------

* Fixed :meth:`QubitOperator.expectation_value <qrisp.operators.qubit.QubitOperator.expectation_value>`
  in Jasp mode for quantum types whose decoder does not return the measured
  integer, such as a :ref:`QuantumFloat` with a non-zero exponent or a signed
  one. The measured values were decoded before the terms were evaluated on
  their bits, which gave wrong results. The registers are now sampled without
  decoding (`PR #871 <https://github.com/eclipse-qrisp/Qrisp/pull/871>`_).

* :meth:`QubitOperator.expectation_value <qrisp.operators.qubit.QubitOperator.expectation_value>`
  now supports operators on any number of qubits. Operators acting on qubit 63
  or higher raised an ``OverflowError``, and in Jasp mode without terminal
  sampling the results of registers with 54 or more qubits lost bits.
  Measurement outcomes and the masks of the terms are now split into chunks of
  53 qubits. The qubits from index 0 up to the highest qubit index of the
  operator are measured
  (`PR #871 <https://github.com/eclipse-qrisp/Qrisp/pull/871>`_).

* Fixed terminal sampling returning fewer than ``shots`` samples from
  :func:`~qrisp.jasp.sample` when distinct measurement results decode to the
  same value (e.g. under a ``post_processor`` that is not injective). The
  counts of such outcomes are now summed instead of overwritten
  (`PR #749 <https://github.com/eclipse-qrisp/Qrisp/pull/749>`_).

* Fixed :func:`~qrisp.jasp.sample` ignoring its ``post_processor`` when
  called outside of a Jasp-traced function
  (`PR #749 <https://github.com/eclipse-qrisp/Qrisp/pull/749>`_).

* Fixed the lowering of unsigned integers by
  :meth:`Jaspr.to_mlir <qrisp.jasp.Jaspr.to_mlir>` with
  ``lower_stablehlo=True``. An unsigned constant kept its unsigned value behind
  a signless result type, so the module failed verification and MLIR parsers
  rejected it. Since :class:`~qrisp.QuantumModulus` computes with ``uint64``
  in Jasp mode (`PR #918 <https://github.com/eclipse-qrisp/Qrisp/pull/918>`_),
  this broke ``QuantumModulus`` arithmetic in the CUDA-Q interface. Unsigned
  remainders, comparisons and widening conversions were also lowered to their
  signed ``arith`` counterparts, which gives wrong results for values with the
  top bit set (`Issue #1008 <https://github.com/eclipse-qrisp/Qrisp/issues/1008>`_).

* Fixed the handling of the Montgomery shift ``m`` of
  :class:`~qrisp.QuantumModulus` in Jasp mode
  (`Issue #925 <https://github.com/eclipse-qrisp/Qrisp/issues/925>`_).
  ``m`` is now a traced attribute. Previously it was stored as static data that
  :func:`qache <qrisp.jasp.qache>` ignored, which caused three failures:

  * A ``qache``\ d function multiplying two ``QuantumModulus`` raised
    ``UnexpectedTracerError``.
  * A ``qache``\ d function called with differing shifts silently reused
    the trace of the first call and returned wrong results.
  * ``+=`` with differing shifts raised ``TracerIntegerConversionError``.

  Addition and subtraction (``+``, ``-``, ``+=``, ``-=``) now support operands
  with differing shifts in both Jasp and static mode, and no longer raise
  ``ValueError``. The other operand is converted into the target's
  representation, and the result keeps the left operand's shift. A
  :class:`~qrisp.QuantumFloat` operand with exponent ``e`` is treated as having
  shift ``-e``, so its bit weights are taken into account. Signed
  :class:`~qrisp.QuantumFloat` operands now raise ``TypeError``. In Jasp
  mode, encoding a classical value into a ``QuantumModulus`` with a negative
  shift (e.g. after ``c = a * b; c += 1``) no longer raises
  ``ValueError: negative shift count``.
  (`PR #958 <https://github.com/eclipse-qrisp/Qrisp/pull/958>`_).

* Fixed :func:`cuccaro_adder <qrisp.cuccaro_adder>` to support arbitrary
  quantum inputs, in particular ``list[Qubit]`` and ``DynamicQubitArray``
  targets. Previously, a classical addend with a ``list[Qubit]`` target raised
  ``AttributeError: 'list' object has no attribute 'duplicate'``, so
  ``QuantumModulus(..., inpl_adder=cuccaro_adder)`` failed. Classical addends
  larger than the target register are now truncated modulo ``2**len(b)``
  (`PR #848 <https://github.com/eclipse-qrisp/Qrisp/pull/848>`_,
  `issue #839 <https://github.com/eclipse-qrisp/Qrisp/issues/839>`_).

* Fixed the :func:`GQSP angle computation <qrisp.gqsp.gqsp_angles>` for
  polynomials with complex coefficients. Unless
  :math:`|p(e^{i\theta})| = |p(e^{-i\theta})|` for all :math:`\theta`, the angles implemented
  a different polynomial, so :func:`GQSP <qrisp.gqsp.GQSP>`,
  :func:`GQET <qrisp.gqsp.GQET>`, :func:`GQSVT <qrisp.gqsp.GQSVT>` and other
  functions taking user-supplied coefficients applied the wrong transformation,
  and :func:`fourier_series_loader <qrisp.gqsp.fourier_series_loader>` prepared
  inaccurate states for signals such as an off-centre Gaussian. For example,
  $p(z) = (1+iz)/2$ applied to $U = \mathrm{diag}(1, i)$ now correctly suppresses
  the eigenvalue $i$. Real coefficients and
  :func:`hamiltonian_simulation <qrisp.gqsp.hamiltonian_simulation>` were not
  affected (`PR #953 <https://github.com/eclipse-qrisp/Qrisp/pull/953>`_).

* Fixed a bug where inverting a :func:`custom_inversion <qrisp.custom_inversion>`
  function twice in Jasp mode failed with
  ``Automatic loop inversion is only supported for jrange-based loops``
  (`PR #881 <https://github.com/eclipse-qrisp/Qrisp/pull/881>`_,
  `PR #933 <https://github.com/eclipse-qrisp/Qrisp/pull/933>`_).

* Fixed a bug where :func:`custom_inversion <qrisp.custom_inversion>` and
  :func:`custom_control <qrisp.custom_control>` functions in Jasp mode silently
  produced wrong results when their custom variant used captured traced values
  in a different order than the forward function
  (`PR #933 <https://github.com/eclipse-qrisp/Qrisp/pull/933>`_).

* Fixed two issues in :func:`q_switch <qrisp.q_switch>` affecting branch lists of
  odd length. The padding branch the ``"tree"`` method appends now accepts every
  operand, so an odd branch list no longer raises a ``TypeError`` in Jasp mode
  when more than one operand is passed, and the padding is appended to a copy
  rather than to the caller's list.

* Fixed the precision of :meth:`get_unitary <qrisp.QuantumCircuit.get_unitary>`.
  Unitary matrices are now computed in ``complex128`` precision, removing the
  spurious ~1e-7 off-diagonal entries that previously appeared where a
  unitary should vanish exactly (e.g. phase-tolerant controlled gates).
  (`PR #787 <https://github.com/eclipse-qrisp/Qrisp/pull/787>`_).

* Fixed a bug where :func:`dot <qrisp.dot>` failed with a
  ``TypeError: 'QuantumArrayIterator' object is not iterable``
  (`PR #642 <https://github.com/eclipse-qrisp/Qrisp/pull/642>`_).

* Updated Qiskit example in documentation to use ``AerSimulator`` instead of the
  deprecated ``Aer.get_backend()`` API
  (`PR #690 <https://github.com/eclipse-qrisp/Qrisp/pull/690>`_).

* Fixed Cirq ``FutureWarning`` by explicitly setting ``use_repetition_ids=True``
  in ``CircuitOperation`` calls
  (`PR #709 <https://github.com/eclipse-qrisp/Qrisp/pull/709>`_).

* Fixed jasp-mode crashes when tracing a ``while``/``scan`` loop with a
  single carried value, uncovered while removing duplicated interpreter
  code across four execution backends
  (`PR #770 <https://github.com/eclipse-qrisp/Qrisp/pull/770>`_).
  
* Fixed :class:`~qrisp.interface.QiskitBackend` failing with
  ``OverflowError: int too big to convert`` — or, for small classical
  registers, silently returning wrong counts — on providers that report
  measurement results as binary rather than hexadecimal strings, such as
  ``qiskit-iqm``.  Circuits are now submitted through the wrapped backend's
  own ``run()`` method and counts are read via ``Result.get_counts()``,
  instead of going through Qiskit's ``BackendSamplerV2`` primitive, which
  rebuilds counts from the hex-encoded ``memory`` field.
  :class:`~qrisp.interface.QiskitRuntimeBackend` continues to use
  ``SamplerV2``, which IBM Runtime requires.  Passing a real IBM Quantum
  backend to :class:`~qrisp.interface.QiskitBackend` now raises a ``TypeError``
  pointing at :class:`~qrisp.interface.QiskitRuntimeBackend`; IBM *fake*
  backends are unaffected
  (`PR #788 <https://github.com/eclipse-qrisp/Qrisp/pull/788>`_).

* Fixed a bug where :func:`prepare <qrisp.prepare>` with ``method="qswitch"``
  raised a ``ValueError`` when used inside an :func:`invert <qrisp.invert>` or
  :func:`control <qrisp.control>` environment in Jasp mode
  (`PR #769 <https://github.com/eclipse-qrisp/Qrisp/pull/769>`_).

* Fixed the custom assembly format of ``jasp.create_qubits`` in the TableGen
  definition of the Jasp dialect, which still listed the operand types in the
  order ``!jasp.QuantumState, tensor<i64>`` while Qrisp prints them in operand
  order, ``tensor<i64>, !jasp.QuantumState``.  MLIR-based consumers that build
  a parser from ``dialect_definition/JaspOps.td`` could not parse the MLIR
  emitted by :meth:`to_mlir <qrisp.jasp.Jaspr.to_mlir>`
  (`Issue #783 <https://github.com/eclipse-qrisp/Qrisp/issues/783>`_).

* Fixed ``jasp.quantum_gate`` and ``jasp.parity`` being printed in a syntax
  that could not be parsed back: both had a hand-written printer and no
  matching parser, so re-reading a printed module failed with
  ``Operation jasp.quantum_gate does not have a custom format``.  Both now use
  the same declarative assembly format as the remaining operations, which also
  removes the stray whitespace around ``(`` and ``,`` those printers emitted
  and stops attributes from being dropped.

* Removed reduant imports in the top-level ``qrisp`` package.
  (`PR #796 <https://github.com/eclipse-qrisp/Qrisp/pull/796>`_).

* Fixed a bug where :class:`~qrisp.QuantumModulus` constructed with a traced
  (Jasp-dynamic) modulus leaked a stale JAX tracer into subsequent, independent
  ``jaspify``/``make_jaspr`` calls, raising
  ``jax.errors.UnexpectedTracerError`` on the second and later calls. The
  modulus is now threaded through the ``QuantumVariable`` pytree as a proper
  traced attribute instead of being passed into static auxiliary data
  (`PR #802 <https://github.com/eclipse-qrisp/Qrisp/pull/802>`_).

* Updated broken link in TSP tutorial to point to the
  correct archived Qiskit textbook.
  (`PR #804 <https://github.com/eclipse-qrisp/Qrisp/pull/804>`_).
  
* Fixed :func:`dicke_state <qrisp.dicke_state>` for ``k = 0``, which emitted a
  ladder of identity-acting *Split & Cyclic Shift* blocks and traced a
  negative-length loop range under Jasp
  (`PR #767 <https://github.com/eclipse-qrisp/Qrisp/pull/767>`_).

* Fixed several crashes and a correctness bug in the ``BigInteger``/Shor's
  algorithm backend: continued-fraction period recovery, mixed-type
  Montgomery encode/decode, a broken traced ``egcd``, ``QuantumArray``
  matrix multiplication against a classical matrix, and order-finding
  verifying candidates against a mutated value instead of the original
  base (which also masked an exponential-time candidate-combination
  fallback)
  (`PR #827 <https://github.com/eclipse-qrisp/Qrisp/pull/827>`_).

* Fixed ``OverflowError``\ s from ``numpy``'s fixed-width ``gcd``/``lcm`` on
  large integers in Shor's algorithm, a silent wrong-result bug when
  Montgomery-encoding mismatched ``BigInteger`` widths, and a bare
  ``IndexError`` when order-finding exhausts all measurement outcomes
  (`PR #827 <https://github.com/eclipse-qrisp/Qrisp/pull/827>`_).

* Fix a code typo in the Jasp tutorial which printed the wrong variable
  when checking which variables are dynamic.
  (`PR #828 <https://github.com/eclipse-qrisp/Qrisp/pull/828>`_).

* Removed a stray double blank line in ``QubitOperator.simulate``, left behind
  by an import-hoisting cleanup, which broke ``ruff format --check`` on
  ``main`` right after merge.

* Renamed the CD ``agp_type`` option ``"order1"`` (a sum of single-qubit Y
  operators) to ``"local"``, to avoid confusion with the first-order nested
  commutator ansatz ``"nc"``. ``"order1"`` still works but emits a
  ``QrispDeprecationWarning`` and will be removed in version 0.11.
  The ``"order2"`` option listed in the old docstrings never existed; it has been
  removed from the docs, and an unknown ``agp_type`` now raises a ``ValueError``
  instead of a ``KeyError``.
  (`PR #893 <https://github.com/eclipse-qrisp/Qrisp/pull/893>`_).

* Fixed two AGP coefficient shape bugs in ``create_LCD_instance`` with
  ``agp_type="nc"``: the ``uniform`` and non-uniform coefficient builders
  each wrapped their result one list level too deep, handing a whole
  per-qubit array where a single coefficient was expected.
  
* Fixed a bug where :class:`~qrisp.QuantumFloat` add/sub with different
  exponents silently produced a ``jax.Array`` exponent instead of a plain
  ``int`` outside tracing, crashing later negative ``2**exponent`` calls
  (`PR #846 <https://github.com/eclipse-qrisp/Qrisp/pull/846>`_).

* Fixed a bug where the ``catalyst_interpreter`` failed to compile JAXPRs with
  constants, by passing the constants to ``eval_jaxpr``
  (`PR #750 <https://github.com/eclipse-qrisp/Qrisp/pull/750>`_).

* Fixed :meth:`DCQOProblem.run <qrisp.cold.DCQOProblem.run>`'s COLD method
  with ``objective="exp_value"``, which could be dramatically slower and
  converge to worse results than in qrisp 0.8: an unused exponential-size
  cost table was built on every call, the fast statevector path used the
  wrong cost function, and the optimization-pulse ansatz divided by zero for
  scheduling functions with vanishing derivative at the domain endpoints.

* :meth:`DCQOProblem.run <qrisp.cold.DCQOProblem.run>`'s COLD method now
  raises a clear ``ValueError`` for ``N_opt < 1`` or the default ``N_opt=None``,
  instead of failing deep inside ``range()`` or SciPy with confusing,
  inconsistent error messages
  (`#877 <https://github.com/eclipse-qrisp/Qrisp/issues/877>`_).

* Corrected the adiabatic gauge potential (AGP) coefficients used by COLD and
  LCD. Every closed-form expression deviated from the exact minimizer of the
  action :math:`S = \mathrm{Tr}[G_\lambda^2]`, with
  :math:`G_\lambda = \partial_\lambda H + i[A_\lambda, H]` and the AGP
  :math:`A_\lambda`, through a mix of wrong exponents, sums used where sums of
  squares belong, a dropped sign, and a sign convention mismatch between
  ``AGP_params`` and the evolving circuit.
  (`PR #893 <https://github.com/eclipse-qrisp/Qrisp/pull/893>`_).

* Fixed the inverse scheduling function ``g(lam)`` in
  :class:`~qrisp.cold.DCQOProblem`, which stored the dimensionful time ``t``
  rather than the normalised ``t/T`` of Eq. (18) of
  `COLD <https://doi.org/10.1103/PRXQuantum.4.010312>`_, and its derivative as
  ``dt/dlambda`` rather than ``dg/dlambda``. Both feed the chain rule for the
  control-pulse derivative, so it ran at a frequency ``T`` times too high with an
  amplitude ``T`` times too large. The two errors cancel exactly at ``T = 1``,
  at any other ``T`` the AGP drive alternated sign between timesteps.
  (`PR #893 <https://github.com/eclipse-qrisp/Qrisp/pull/893>`_).

* The COLD control pulses now use the basis :math:`\sin(2\pi k\, g(\lambda))`,
  instead of :math:`\sin(\pi k\, g(\lambda))`, and COLD-CRAB randomizes the
  frequencies as :math:`k \to k(1 + r_k)` instead of :math:`k \to k + r_k`.
  Optimized parameters from earlier versions do not carry over.
  (`PR #893 <https://github.com/eclipse-qrisp/Qrisp/pull/893>`_).

* Fixed COLD-CRAB (``CRAB=True``) in :meth:`DCQOProblem.run <qrisp.cold.DCQOProblem.run>`.
  The random frequencies :math:`r_k` were redrawn on every call, and the final circuit
  was built without them.
  (`PR #893 <https://github.com/eclipse-qrisp/Qrisp/pull/893>`_).

* Fixed the ``agp_coeff_magnitude`` objective, which summed the AGP coefficients
  without weighting by ``lamdot``. Since the coefficients diverge as
  ``1/lamdot`` through the control-pulse derivative while the circuit applies
  them as ``dt * lamdot * alpha``, the sum was dominated by the first and last
  timestep and grew as ``N_steps**3``. It also hardcoded ``uniform=True`` when
  scoring, so a non-uniform problem was scored with uniform coefficients. The
  objective still scores a generic second-order AGP template, not the operators
  the circuit applies, and is now documented as experimental.
  (`PR #893 <https://github.com/eclipse-qrisp/Qrisp/pull/893>`_).

* :func:`~qrisp.cold.solve_QUBO` now raises a ``ValueError`` for an unrecognised
  ``method`` instead of failing with an ``UnboundLocalError``, and the
  ``ValueError`` rejecting an unknown ``objective`` no longer prints a literal
  ``{objective}`` from a missing f-string prefix.
  (`PR #893 <https://github.com/eclipse-qrisp/Qrisp/pull/893>`_).

* Corrected the local fields of the QUBO-to-Ising conversion used by COLD and LCD.
  :math:`h_i` was computed as
  :math:`-\frac{1}{2} Q_{ii} - \frac{1}{2} \sum_j Q_{ij}`, but the row sum already
  contains :math:`Q_{ii}`, so the diagonal was counted twice and the problem
  Hamiltonian encoded :math:`x^T Q x + \mathrm{diag}(Q) \cdot x`. Its ground state
  was not the QUBO optimum for roughly a third of random instances. ``h`` is now
  :math:`-\frac{1}{2} \sum_j Q_{ij}` and the full spectrum of ``H_prob`` reproduces
  :math:`x^T Q x` up to a constant. The docstrings of
  :class:`~qrisp.cold.DCQOProblem`, :func:`~qrisp.cold.create_COLD_instance`,
  :func:`~qrisp.cold.create_LCD_instance` and :func:`~qrisp.cold.solve_QUBO` now state
  that ``Q`` must be symmetric, which both identities require.

* Fixed several bugs in the Jasp resource estimators
  :ref:`count_ops <count_ops>`, :ref:`depth <depth>` and :ref:`num_qubits <num_qubits>`:

  - ``count_ops`` and ``num_qubits`` now compute the size of a sliced qubit
    array with Python slicing semantics. Negative bounds were taken literally,
    so for example ``x(qv[:-1])`` counted no gates, and qubits allocated with
    the size of such a slice were miscounted.
  - Fusing a qubit array with a single qubit no longer raises a ``TypeError``
    in ``count_ops`` and ``num_qubits``.
  - ``depth`` now resolves negative qubit indices such as ``qv[-1]`` correctly
    for registers whose size is only known at run time.
  - ``depth`` and ``num_qubits`` now number the measurements consistently
    across loop iterations, branches and subroutine calls, as ``count_ops``
    does. With a random ``meas_behavior``, they reused the same outcome for
    every measurement of a loop, and could follow different branches than
    ``count_ops`` for the same program.

  (`PR #917 <https://github.com/eclipse-qrisp/Qrisp/pull/917>`_).

* Under :func:`~qrisp.jasp.boolean_simulation`, measuring a single qubit
  returned a ``uint64`` instead of a boolean, so ``~measure(qb)``, and
  ``invert=True`` or ``ctrl_state=0`` on measured booleans, gave wrong
  results. Measured qubits are now booleans, as with
  :func:`~qrisp.jasp.jaspify`
  (`PR #912 <https://github.com/eclipse-qrisp/Qrisp/pull/912>`_).

* Outside of Jasp mode, :func:`measure <qrisp.measure>` raised a
  ``ValueError`` for a :class:`~qrisp.QuantumArray` whose elements have
  several qubits. Every qubit of the array now gets its own classical bit
  (`PR #912 <https://github.com/eclipse-qrisp/Qrisp/pull/912>`_).

* The multiplication of a :class:`~qrisp.QuantumModulus` by a classical factor
  (``qm *= X`` and ``qm * X``, and ``QuantumArray @ matrix``) now chooses the
  Montgomery shift from the number of qubits of the register, as the Montgomery
  reduction requires, instead of from the value of the factor. For large factors the shift was about as large
  as the register, so a controlled multiplication of an n-qubit register used
  3 to 4 times more T gates (for n between 32 and 512) and about 5n instead of
  3n qubits. For integer moduli of 32 bits or more, computing the shift also
  overflowed, which gave wrong results. ``best_montgomery_shift`` no longer
  overflows for traced moduli close to 2**63
  (`PR #918 <https://github.com/eclipse-qrisp/Qrisp/pull/918>`_).

* The modular arithmetic helpers behind :class:`~qrisp.QuantumModulus` are
  exact for large integer moduli under tracing. ``pow2_mod_N``,
  ``montgomery_encoder`` and ``montgomery_decoder`` multiplied in int64, which
  overflowed for moduli above 2**31.5, so for example a ``QuantumModulus`` with
  a non-zero Montgomery shift decoded wrong values. ``smallest_power_of_two``
  used a floating-point logarithm, which gave one bit too few from 2**49 on.
  ``qm * X`` now also accepts the same classical factors as ``qm *= X``,
  including JAX integers
  (`PR #918 <https://github.com/eclipse-qrisp/Qrisp/pull/918>`_).

* In Jasp mode, the multiplication of a :class:`~qrisp.QuantumModulus` with an
  integer modulus by a classical factor computed its partial products as
  ``(X << j) % N`` in int64, which overflowed for moduli above about 33 bits and
  gave wrong results. The partial products are now computed by doubling modulo
  ``N``, which is exact for moduli below 2**63
  (`PR #918 <https://github.com/eclipse-qrisp/Qrisp/pull/918>`_).

* The multiplication of a :class:`~qrisp.QuantumModulus` by a classical factor
  reduces a factor with more bits than the modulus modulo it, instead of
  truncating it to the limbs of a BigInteger modulus (or to 64 bits under
  tracing). A BigInteger factor with a different number of limbs than the
  modulus is accepted, also with an integer modulus, and unsigned JAX factors
  are reduced in unsigned arithmetic. A JAX array that is not an integer scalar
  raises a ``TypeError``
  (`PR #918 <https://github.com/eclipse-qrisp/Qrisp/pull/918>`_).

* :ref:`IQPE <IQPE>` applied the powers ``U**(2**t)``, ..., ``U**2`` of the
  unitary instead of ``U**(2**(t - 1))``, ..., ``U``, where ``t`` is the
  precision. It therefore returned twice the phase modulo 1 and lost its most
  significant bit: a phase of 0.75 was estimated as 0.5. It now returns the
  phase, as documented, so code that relied on the previous values (twice the
  phase) needs to be updated
  (`PR #932 <https://github.com/eclipse-qrisp/Qrisp/pull/932>`_).

* :ref:`IQPE <IQPE>` released its control qubit after measuring it, without
  resetting it. Interpreters that reuse released qubits, such as the Catalyst
  interpreter, could therefore start the next step with the qubit in ``|1>`` and
  give a wrong estimate. The control qubit is now reset before it is released
  (`PR #932 <https://github.com/eclipse-qrisp/Qrisp/pull/932>`_).

* Fixed simulation of composite operations in :meth:`~qrisp.QuantumCircuit.statevector_array`
  and :meth:`~qrisp.QuantumCircuit.run`: circuits now transpile composite operations before
  simulation to avoid computing wide unitary matrices, while preserving narrow controlled
  operations (such as Toffoli and MCX gates within the maximum gate group size) so they
  retain their closed-form unitaries for fast simulation. Also fixed a bug in
  :meth:`~qrisp.QuantumCircuit.transpile` when transpiling circuits containing classical bits
  without qubits
  (`PR #975 <https://github.com/eclipse-qrisp/Qrisp/pull/975>`_).

* Fixed a bug in ``resolve_naming_collisions`` where in the "qv_0 is newer" conditional branch,
  ``qv_1.is_fixed_name`` (called ``user_given_name`` earlier) was checked
  when it should have been ``qv_0``'s.
  As a result, merging two sessions could rename a variable with
  an explicitly given (fixed) name. Now a fixed name is never renamed.
  (`PR #882 <https://github.com/eclipse-qrisp/Qrisp/pull/882>`_).

* Fixed a bug where calls of :meth:`~qrisp.QuantumVariable.duplicate` of the form ``duplicate(name="foo*")``
  caused the variable being duplicated to change.
  There, ``self.is_fixed_name`` (called ``user_given_name`` earlier) was set to ``False``, instead of the duplicate's ``is_fixed_name``.
  This is fixed now.
  (`PR #882 <https://github.com/eclipse-qrisp/Qrisp/pull/882>`_).

* Fixed a bug where a :ref:`QuantumVariable <QuantumVariable>` created at the top level of a
  plain Python script (e.g. ``qv = QuantumVariable(2)``) was not named after its Python variable,
  but received a generic name such as ``qv_0`` instead. ``find_calling_line`` picked the wrong
  stack frame whenever the declaring line was the bottom of the call stack. Inside functions,
  pytest or Jupyter the inferred name was already correct; at module level, scripts now get the
  inferred name too, which changes the names shown e.g. in printed circuits.
  (`PR #882 <https://github.com/eclipse-qrisp/Qrisp/pull/882>`_).

* Fixed the name inferred for a :ref:`QuantumVariable <QuantumVariable>` declared with a type
  annotation or through tuple unpacking. ``x: QuantumFloat = QuantumFloat(3)`` was named ``x:``
  and ``a, b = QuantumFloat(2), QuantumFloat(2)`` named its first variable ``a,``; they are now
  named ``x`` and ``a`` respectively.
  (`PR #882 <https://github.com/eclipse-qrisp/Qrisp/pull/882>`_).

* Fixed a bug where deleting a :ref:`QuantumVariable <QuantumVariable>` could remove a different
  variable with the same name, living in another QuantumSession, from ``QuantumVariable.live_qvs``.
  Names are only unique within a single QuantumSession, so variables are now matched by their
  creation time instead. Since the ``auto_uncompute`` decorator uses ``live_qvs`` to find the
  variables a function created, it could previously miss such a variable.
  (`PR #882 <https://github.com/eclipse-qrisp/Qrisp/pull/882>`_).

* Fixed ``reset`` on a single qubit, such as ``reset(qv[0])``, failing to
  compile with :ref:`qjit <qjit>`. Resetting a whole QuantumVariable was not
  affected (`PR #941 <https://github.com/eclipse-qrisp/Qrisp/pull/941>`_).
* Fixed the matrices of several standard gates and their conversions:

  - ``RGate(theta, phi)`` now implements ``RZ(phi) RX(theta) RZ(-phi)``,
    matching the standard R gate. Its PennyLane conversion is now
    ``qml.Rot(pi/2 - phi, theta, phi - pi/2)``.
  - ``SXGate`` and ``SXDGGate`` now carry the global phase ``±pi/4``, so they
    are the exact square roots of ``X`` instead of ``RX(±pi/2)``. This phase is
    also kept when they are controlled. They are now converted to ``qml.SX``
    in PennyLane.
  - ``U1Gate`` now converts to Qiskit's ``RZGate`` instead of ``PhaseGate``,
    since Qrisp's ``U1`` is an RZ rotation.

  (`PR #949 <https://github.com/eclipse-qrisp/Qrisp/pull/949>`_).

* Fixed Qiskit circuits containing ``RYYGate`` failing to convert back to
  Qiskit after :meth:`QuantumCircuit.from_qiskit
  <qrisp.QuantumCircuit.from_qiskit>`, which also broke printing them.
  ``RYYGate`` was not registered for import, so it was imported as a generic
  gate that lost its angle.
  (`PR #1059 <https://github.com/eclipse-qrisp/Qrisp/pull/1059>`_).

* Fixed the controlled :func:`~qrisp.gidney_adder` with a quantum summand,
  ``gidney_adder(a, b, ctrl=c)`` or ``with control(c): gidney_adder(a, b)``,
  giving wrong relative phases for inputs in superposition
  (`PR #1090 <https://github.com/eclipse-qrisp/Qrisp/pull/1090>`_,
  `issue #1087 <https://github.com/eclipse-qrisp/Qrisp/issues/1087>`_,
  bug 2). As ``gidney_adder`` is the default in-place adder in Jasp mode,
  ``with control(c): b += a`` was affected there as well. The adder wrote its
  controlled sum bits onto ``b`` with ``mcx(..., method="gidney")``, a logical
  AND that is only exact for a target starting in :math:`\ket{0}`; it now
  uses ``method="gidney_toffoli"``. Inputs in basis states always gave the
  right result.

* Fixed ``mcx(..., method="jones")`` with ``compile_mcm=True`` applying an
  extra CZ on the two controls, so it was a Toffoli only up to a phase
  (`PR #1090 <https://github.com/eclipse-qrisp/Qrisp/pull/1090>`_,
  `issue #1022 <https://github.com/eclipse-qrisp/Qrisp/issues/1022>`_). The
  Selinger quasi-Toffoli it is built from had its :math:`T` and
  :math:`T^\dagger` gates swapped compared to the paper, so the :math:`S`
  correction on the ancilla doubled the leftover phase instead of removing
  it. Pairs of Jones Toffolis, such as a computation and its uncomputation,
  were not affected because their phases cancel. A single one was, for
  example in the controlled ``ft_swap`` and therefore in the controlled
  ``semi_cl_inpl_mult``. T-count and T-depth are unchanged.

* Fixed the Gidney logical AND, ``mcx(..., method="gidney")``, giving wrong
  relative phases inside a quantum ``control()`` environment in Jasp mode
  (`PR #1090 <https://github.com/eclipse-qrisp/Qrisp/pull/1090>`_,
  `issue #1079 <https://github.com/eclipse-qrisp/Qrisp/issues/1079>`_).
  The generic control also controlled the basis change and the reset around
  the measurement of the uncomputation, so the measurement outcome depended
  on the control qubit. The logical AND now has an explicit controlled
  version: the computation becomes a three-input AND with the control
  (``gidney_CCCX``, T-count 6), and the uncomputation keeps the measurement
  uncontrolled and only turns its classically controlled CZ correction into a
  CCZ (T-count 4, only applied when the measurement gives 1).

Compatibility
-------------

* :func:`~qrisp.dicke_state` now raises a ``ValueError`` for an unrecognized
  ``method``, and for a ``k`` outside ``0 <= k <= len(qv)`` when both are
  plain Python integers (i.e. outside of Jasp tracing).  The latter previously
  produced an incorrect state silently
  (`PR #767 <https://github.com/eclipse-qrisp/Qrisp/pull/767>`_).

* :class:`~qrisp.QuantumFloat` methods now raise specific exception types
  (``TypeError``, ``ValueError``, ``NotImplementedError``) instead of a
  generic ``Exception``. Code using ``except Exception:`` is unaffected
  (`PR #846 <https://github.com/eclipse-qrisp/Qrisp/pull/846>`_).

* In Jasp mode, :func:`measure <qrisp.measure>` now raises a ``TypeError`` for
  unsupported inputs and a ``RuntimeError`` when the quantum state is lost,
  instead of a generic ``Exception``. The messages are unchanged, and code using
  ``except Exception:`` is unaffected
  (`PR #912 <https://github.com/eclipse-qrisp/Qrisp/pull/912>`_).

* :meth:`BlockEncoding.dagger <qrisp.block_encodings.BlockEncoding.dagger>`
  now only guarantees that the returned encoding represents the Hermitian
  conjugate :math:`A^\dagger` with the same normalization, rather than
  inverting the original block-encoding unitary directly. For sums and
  products, ``dagger()`` conjugates each term or reverses and conjugates the
  factors
  (`PR #1041 <https://github.com/eclipse-qrisp/Qrisp/pull/1041>`_).

* For :class:`~qrisp.block_encodings.BlockEncoding` linear combinations and
  products, ``alpha`` is now read-only (assigning to it raises
  ``AttributeError``), and the size, type, and number of ancillas returned by
  ``apply()`` have changed
  (`PR #1041 <https://github.com/eclipse-qrisp/Qrisp/pull/1041>`_).

* :ref:`IQPE <IQPE>` returns the phase instead of twice the phase modulo 1
  (see Bug Fixes). It raises a ``TypeError`` for a precision that is not an
  integer and, unless the precision is traced, a ``ValueError`` for a precision
  above 63, for which the number of calls of the unitary overflowed a 64-bit
  integer
  (`PR #932 <https://github.com/eclipse-qrisp/Qrisp/pull/932>`_).

* Qrisp now supports SymPy 1.14. Multi-``QuantumVariable`` statevectors are
  built with ``TensorProduct``, which SymPy 1.14 requires, and the dependency
  bound is now ``sympy>=1.13,<1.15``
  (`PR #590 <https://github.com/eclipse-qrisp/Qrisp/pull/590>`_).
* ``RGate`` and ``QuantumCircuit.r`` are deprecated in favor of the identical
  ``PRXGate`` and the new ``QuantumCircuit.prx``. Both still work but emit a
  ``QrispDeprecationWarning``. ``RGate(theta, phi)`` now builds a
  ``PRXGate(theta, phi)``, so the resulting operation is named ``"prx"`` instead
  of ``"r"`` and stores its angles as ``alpha`` and ``beta``. ``PRXGate`` can now
  also be imported from ``qrisp.circuit.standard_operations``
  (`PR #949 <https://github.com/eclipse-qrisp/Qrisp/pull/949>`_).

* The QCLA adder (``qcla``, ``cq_qcla`` and ``qq_qcla``) is deprecated and will
  be removed in Qrisp v0.12. Calling any of these still works but emits a
  ``QrispDeprecationWarning``. Removing it is part of the plan to introduce a
  new quantum adder interface that will provide a single, unified way to select
  an in-place adder
  (`PR #1028 <https://github.com/eclipse-qrisp/Qrisp/pull/1028>`_).
  The QCLA deprecation warnings are suppressed in the test suite through a
  ``filterwarnings`` entry in ``pyproject.toml``, so they no longer clutter
  the CI logs.

* :meth:`BlockEncoding.from_array <qrisp.block_encodings.BlockEncoding.from_array>`
  and :meth:`BlockEncoding.from_operator <qrisp.block_encodings.BlockEncoding.from_operator>`
  no longer implicitly hermitize non-Hermitian inputs. They now encode the given
  array or operator directly via
  :meth:`QubitOperator.lcu_decomposition <qrisp.operators.qubit.QubitOperator.lcu_decomposition>`,
  setting ``is_hermitian=False`` for non-Hermitian inputs. Hermitian inputs are
  unaffected. For non-Hermitian inputs, ``.inv()`` now inverts the operator
  itself (rather than its Hermitian part), while qubitization-based
  transformations (``.sim()``, ``.poly()``) still act on the Hermitian part
  $(A + A^{\dagger})/2$ but with a larger normalization $\alpha$, an extra
  ancilla, and lower accuracy at fixed truncation order; pass
  ``0.5 * (A + A.conj().T)`` or ``O.hermitize()`` explicitly if the Hermitian
  part is desired
  (`PR #1047 <https://github.com/eclipse-qrisp/Qrisp/pull/1047>`_).

* :meth:`QubitOperator.unitaries <qrisp.operators.qubit.QubitOperator.unitaries>`
  is deprecated (emits ``QrispDeprecationWarning``) in favor of
  :meth:`QubitOperator.lcu_decomposition <qrisp.operators.qubit.QubitOperator.lcu_decomposition>`,
  which returns ``(coeffs, unitaries, is_hermitian)`` without
  hermitizing. Note the swapped return order compared to ``unitaries()``, which
  returned ``(unitaries, coeffs)``
  (`PR #1047 <https://github.com/eclipse-qrisp/Qrisp/pull/1047>`_).

.. Add compatibility notes above this line

New Tutorials/ Updated Documentation
-------------------------------------

* Updated the :doc:`BigInteger tutorial </general/tutorial/BigInteger>`, which
  compiles the order-finding circuit of Shor's algorithm and counts its gates up
  to 2048 bits. The parallel resource estimation now draws odd moduli with a
  coprime base and uses BigIntegers wide enough for the products before their
  reduction. The 2048-bit counts are therefore correct, and thanks to faster
  ``BigInteger`` and Montgomery arithmetic
  (`PR #827 <https://github.com/eclipse-qrisp/Qrisp/pull/827>`_,
  `PR #918 <https://github.com/eclipse-qrisp/Qrisp/pull/918>`_,
  `PR #1055 <https://github.com/eclipse-qrisp/Qrisp/pull/1055>`_) they take
  minutes instead of hours. The tutorial also counts the peak number of qubits,
  on the first multiplication, which reaches the peak of the whole circuit. The
  operator examples no longer overflow, and the code uses explicit imports
  (`PR #1002 <https://github.com/eclipse-qrisp/Qrisp/pull/1002>`_,
  `PR #1057 <https://github.com/eclipse-qrisp/Qrisp/pull/1057>`_).

* :doc:`CUDA-Q tutorial </general/tutorial/CUDAQ>` - Compiling and running
  Qrisp kernels on NVIDIA's CUDA-Q platform, from a Bell-state example to
  hybrid quantum-classical workflows
  (`PR #943 <https://github.com/eclipse-qrisp/Qrisp/pull/943>`_).

* Fixed outdated or inaccurate docstrings and examples across the Jasp
  module (control flow, sampling, simulators, optimization tools,
  ``BigInteger``, and ``Jaspr`` MLIR/QIR export)
  (`PR #805 <https://github.com/eclipse-qrisp/Qrisp/pull/805>`_).

* Added a :ref:`Community Day <community_day>` page announcing the first
  Eclipse Qrisp Community Day (Berlin, October 29th, 2026) with registration
  link and agenda.

* Fixed the installation verification command in the getting started documentation
  (`PR #935 <https://github.com/eclipse-qrisp/Qrisp/pull/935>`_).

* :doc:`Dynamical Cooling tutorial </general/tutorial/dynamical_cooling>` - A new tutorial
  on using Qrisp to implement the ground state preparation algorithm
  by `Motlagh et al. <https://arxiv.org/abs/2404.05810>`_ with BlockEncodings
  (`PR #987 <https://github.com/eclipse-qrisp/Qrisp/pull/987>`_).

* Added the missing ``convert_to_prx`` pass to the pass table on the
  :doc:`Pass Management </reference/Circuit Manipulation/Pass Management/index>`
  page. The ``visualize`` debugging helper, which does not transform the
  circuit, is now described in a separate "Debugging" section instead of the
  pass tables
  (`PR #1070 <https://github.com/eclipse-qrisp/Qrisp/pull/1070>`_).

* Added a light/dark theme switcher to the documentation and fixed
  light-only colors on the front page for dark mode
  (`PR #1003 <https://github.com/eclipse-qrisp/Qrisp/pull/1003>`_).

.. Add new tutorials above this line

API Changes
-----------

* :meth:`QubitOperator.expectation_value <qrisp.operators.qubit.QubitOperator.expectation_value>`
  takes the targeted standard deviation of the estimate either as an absolute
  tolerance ``atol`` or as a tolerance ``rtol`` relative to the sum of the
  absolute values of the operator's non-identity Pauli coefficients. The
  default changed from an absolute precision of 0.01 to ``rtol=0.01``. The
  number of shots therefore no longer grows with the size of the operator
  and stays below about :math:`10^4`, while the absolute error of operators
  whose coefficients sum to more than 1 grows accordingly. Pass ``atol=0.01``
  to keep the previous accuracy. The same default applies to
  :meth:`VQEProblem.run <qrisp.vqe.VQEProblem.run>` and
  :meth:`VQEProblem.train_function <qrisp.vqe.VQEProblem.train_function>`
  unless ``atol`` or ``rtol`` is passed in ``mes_kwargs``. The same default
  applies to :meth:`DCQOProblem.run <qrisp.cold.DCQOProblem.run>`, which
  takes ``atol`` or ``rtol``. Its ``precision`` argument is deprecated in
  favor of ``atol``, which has the same meaning.

  :meth:`VQEProblem.benchmark <qrisp.vqe.VQEProblem.benchmark>` takes
  ``atol_range`` or ``rtol_range`` instead of ``precision_range``, which is
  deprecated in favor of ``atol_range``. :ref:`VQEBenchmark` stores the
  tolerances in the attributes ``atol`` and ``rtol`` (``None`` for the one
  not used), and its run data has the entries ``atol`` and ``rtol``. The
  attribute ``precision`` and the run data entry ``precision`` are
  deprecated. Both emit a ``QrispDeprecationWarning``.

  ``precision`` is deprecated in favor of ``atol``, which has the same
  meaning, and ``diagonalisation_method`` is deprecated in favor of
  ``diagonalization_method``. Both emit a ``QrispDeprecationWarning``. All
  arguments after ``state_prep`` are now keyword-only. ``state_prep`` must
  return a :ref:`QuantumVariable`; other return values, such as a
  :ref:`QuantumArray`, raise a ``TypeError``. Previously, only a
  ``QuantumArray`` of single-qubit variables happened to work, and only in
  static mode. The ``measurement_data`` argument and the
  ``QubitOperatorMeasurement`` class have been removed, as has the
  ``measurement_data`` argument of ``VQEProblem.optimization_routine``. The
  internal helpers ``get_measurement`` and ``get_jasp_measurement`` are no
  longer importable from ``qrisp.operators``. In Jasp mode, ``backend``,
  ``compile=False``, ``compilation_kwargs``, ``precompiled_qc`` and
  ``subs_dic`` now raise a ``ValueError`` instead of being ignored, because
  they only apply to static execution. Every measurement group now receives at least one shot,
  so operators with groups of very small coefficients, or consisting only of
  an identity term, no longer fail.

  The grouping and shot allocation are now computed once, when
  ``expectation_value`` is called, instead of on every evaluation of the
  returned function. The returned function measures the operator as it was
  at that time and accepts a ``subs_dic`` argument, so a parametrized circuit
  passed as ``precompiled_qc`` can be evaluated for many parameter values with
  a single function. :meth:`VQEProblem.run <qrisp.vqe.VQEProblem.run>` and
  :meth:`DCQOProblem.run <qrisp.cold.DCQOProblem.run>` use this to avoid
  recomputing the grouping in every optimization step. Passing ``subs_dic``
  to ``expectation_value`` itself is deprecated and emits a
  ``QrispDeprecationWarning``; pass it to the returned function instead
  (`PR #871 <https://github.com/eclipse-qrisp/Qrisp/pull/871>`_).

* Removed ``multi_hamiltonian_measurement`` from ``qrisp.operators``. It
  called a method that no longer exists and failed with an ``AttributeError``
  on every call. Use
  :meth:`expectation_value <qrisp.operators.qubit.QubitOperator.expectation_value>`
  for each Hamiltonian instead
  (`PR #871 <https://github.com/eclipse-qrisp/Qrisp/pull/871>`_).

* Removed the deprecated ``qswitch`` function and its module
  ``qrisp.alg_primitives.program_control.switch_case``. Use
  :func:`q_switch <qrisp.q_switch>` instead.

* The PyTket converter has been removed in this release: the
  ``qrisp.interface.converter.pytket_converter`` module and its exports,
  the ``pytket`` optional dependency, and the associated tests and
  documentation are gone. :meth:`~qrisp.QuantumCircuit.to_pytket` is kept
  only as a stub that raises ``NotImplementedError``
  (`PR #662 <https://github.com/eclipse-qrisp/Qrisp/pull/662>`_).

* :class:`~qrisp.interface.IQMBackend` is now a delegation shim that
  re-exports ``IQMBackend`` from ``iqm.qrisp_iqm`` (IQM client).
  The backend implementation and its tests live in the IQM client
  repository.  The Qrisp-side module provides a placeholder with a
  helpful ``ImportError`` when the ``iqm-client[qrisp]`` package is
  not installed.
  (`PR #757 <https://github.com/eclipse-qrisp/Qrisp/pull/757>`_).

* Renamed five internal ``qrisp.shor`` helper functions to be private, and
  removed the unused ``BigInteger.__sub_alt__`` method as none were part of
  the documented public API
  (`PR #827 <https://github.com/eclipse-qrisp/Qrisp/pull/827>`_).

* Renamed the *Split & Cyclic Shift* helper used by
  :func:`~qrisp.dicke_state` from ``split_cycle_shift`` to
  ``_split_cycle_shift``, marking it private.  Its parameters were renamed
  from ``highIndex``/``lowIndex`` to ``n``/``k`` to match the notation of
  `arXiv:1904.07358 <https://arxiv.org/abs/1904.07358>`_.  The unitary
  implemented is unchanged
  (`PR #814 <https://github.com/eclipse-qrisp/Qrisp/pull/814>`_).

* :meth:`DCQOProblem.run <qrisp.cold.DCQOProblem.run>` now defaults to
  ``objective="exp_value"`` instead of ``"agp_coeff_magnitude"``. The latter is an
  experimental proxy that does not run the circuit and can select controls that
  perform worse than no control at all. It remains available as an opt-in for cases
  where the simulation cost of ``exp_value`` is prohibitive.
  The undocumented and never-implemented ``agp_coeff_amplitude`` option has been
  removed from the docstrings.

* :func:`~qrisp.cold.create_COLD_instance` and :func:`~qrisp.cold.solve_QUBO`
  now accept ``agp_type`` for the COLD method, which previously only reached
  LCD, so the nested-commutator ansatz was unreachable from COLD. COLD requires
  ``uniform_AGP_coeffs=True`` for ``agp_type="nc"`` and raises
  ``NotImplementedError`` otherwise: the non-uniform coefficients have no closed
  form and their solver cannot consume the symbolic control pulse COLD compiles
  into the circuit. LCD still supports the combination.

* ``qrisp.algorithms.cold`` no longer exports the QUBO test fixtures
  ``Q3``--``Q10`` and ``solution3``--``solution10``. These were leaked into the
  public namespace by a star import and were consumed only by the test suite;
  they now live alongside it. The helpers of ``AGP_params`` and ``cold_benchmark``
  (e.g. ``solve_alpha``, ``approx_ratio``) are now private (leading underscore).

* Gate-application functions (``cx``, ``cy``, ``cz``, ``h``, ``x``, ``y``,
  ``z``, ``mcx``, ``mcz``, ``mcp``, ``p``, ``cp``, ``rx``, ``ry``, ``rz``,
  ``crz``, ``s``, ``t``, ``s_dg``, ``t_dg``, ``sx``, ``sx_dg``, ``gphase``,
  ``xxyy``, ``rzz``, ``rxx``, ``ryy``, ``u3``, ``barrier``, and ``swap``) no
  longer return the qubits/``QuantumVariable``\ s they were applied to; they
  now consistently return ``None``, reflecting that they act by side effect.
  Code relying on the previous return values (e.g. ``result = h(qv)``) must
  use the original argument instead.

* The ``max_allocations`` argument of :ref:`num_qubits <num_qubits>`,
  ``Jaspr.num_qubits`` and
  :func:`BlockEncoding.resources <qrisp.block_encodings.BlockEncoding.resources>`
  is deprecated and has no effect: passing it emits a
  ``QrispDeprecationWarning``. Programs that exceeded the old limit no longer
  raise ``ValueError``
  (`PR #917 <https://github.com/eclipse-qrisp/Qrisp/pull/917>`_).

* Removed ``jasp_mod_adder``. It was not used anywhere in Qrisp and duplicated
  ``mod_adder``, which also works in Jasp, needs no spare qubit in the target
  register and is cheaper when controlled. Replace
  ``jasp_mod_adder(a, b, N, inpl_adder=adder)`` with ``mod_adder(a, b, adder, N)``
  (`PR #965 <https://github.com/eclipse-qrisp/Qrisp/pull/965>`_).

* Renamed the ``QuantumVariable`` attribute ``user_given_name`` to
  ``is_fixed_name``. Code reading ``qv.user_given_name`` must
  use ``qv.is_fixed_name`` instead
  (`PR #882 <https://github.com/eclipse-qrisp/Qrisp/pull/882>`_).

* ``QuantumVariable.creation_counter`` is now a plain ``int`` instead of a
  one-element NumPy array. Code reading it as
  ``int(QuantumVariable.creation_counter[0])`` must use
  ``QuantumVariable.creation_counter`` instead
  (`PR #882 <https://github.com/eclipse-qrisp/Qrisp/pull/882>`_).

* ``QuantumVariable.live_qvs`` has been removed, and ``QuantumVariable.name_tracker`` is
  now a ``collections.Counter``. Code that looked up QuantumVariables through ``live_qvs``
  must keep its own references, or use the ``qv_list`` of the relevant QuantumSession
  (`PR #989 <https://github.com/eclipse-qrisp/Qrisp/pull/989>`_).

.. Add API changes above this line

Development
-----------

* The test suite no longer uses the deprecated ``RGate`` and
  ``QuantumCircuit.r``: tests now use ``PRXGate`` and ``QuantumCircuit.prx``,
  and only the test of the ``QuantumCircuit.r`` deprecation warning still
  calls ``r``
  (`PR #1104 <https://github.com/eclipse-qrisp/Qrisp/pull/1104>`_).

* Removed the obsolete ``src/qrisp/examples`` directory. These standalone
  scripts were not part of the installed package and duplicated examples that
  are maintained in the documentation
  (`PR #1033 <https://github.com/eclipse-qrisp/Qrisp/pull/1033>`_).
* Removed the ``None`` check from ``QuantumVariable.__setitem__``. It was written as
  ``isinstance(type(value), type(None))``, which is never true, so the early return for
  ``qv[:] = None`` was never executed. It was removed deliberately instead of fixed, because
  ``None`` can be a valid label, e.g. for ``QuantumVariable.custom([None, ...])``, so
  ``qv[:] = None`` keeps being passed on to the encoder
  (`PR #989 <https://github.com/eclipse-qrisp/Qrisp/pull/989>`_).

* Added ``jaspr_to_static_register_jaspr``, which rewrites a Jaspr so that all
  qubits come from a single register of fixed size allocated at program start.
  The CUDA-Q backend in `qrisp-cudaq <https://github.com/eclipse-qrisp/qrisp-cudaq>`_
  builds on it (`PR #937 <https://github.com/eclipse-qrisp/Qrisp/pull/937>`_).

* ``GQSP`` indexes its angle arrays from the end instead of reversing them
  first, so the traced program contains no reversing slice, which the CUDA-Q
  lowering does not support. The emitted circuit is unchanged
  (`PR #938 <https://github.com/eclipse-qrisp/Qrisp/pull/938>`_).

* Refactored the Jasp resource estimators: the slice, fuse and register
  handlers of ``count_ops`` and ``num_qubits``, the measurement sampling and
  the parity handler now have a single implementation shared by the metrics,
  and the metric modules are clean under ruff and pyright. The tests of
  resource estimation with Jasp now live in
  ``tests/jax_tests/resource_estimation_tests``, which includes tests on
  textbook circuits (GHZ, Grover, Toffoli, Bernstein-Vazirani, teleportation,
  repetition code) whose resources are known in closed form
  (`PR #917 <https://github.com/eclipse-qrisp/Qrisp/pull/917>`_).

* Added Dependabot configuration for automated dependency updates
  (grouped by type, with labels applied automatically).

* Added a changelog reminder workflow, the ``make release-notes`` script,
  a developer changelog (``changelog-dev.rst``), a release guide,
  fixed the workflow permissions to allow posting PR comments,
  and skipped the check for Dependabot PRs. The check now compares against the
  pull request's head commit instead of GitHub's synthetic merge commit, which
  also contains the latest ``main`` and therefore made other pull requests'
  changelog entries count as the current pull request's
  (`PR #658 <https://github.com/eclipse-qrisp/Qrisp/pull/658>`_,
  `PR #715 <https://github.com/eclipse-qrisp/Qrisp/pull/715>`_,
  `PR #727 <https://github.com/eclipse-qrisp/Qrisp/pull/727>`_,
  `PR #983 <https://github.com/eclipse-qrisp/Qrisp/pull/983>`_).

* CI workflows now also run for stacked pull requests that target a branch
  other than ``main``, instead of being skipped
  (`PR #1145 <https://github.com/eclipse-qrisp/Qrisp/pull/1145>`_).

* Added pip dependency caching to the CI test workflow
  (`PR #685 <https://github.com/eclipse-qrisp/Qrisp/pull/685>`_).

* Added pytest coverage reporting to the CI test workflow and selective
  coverage reporting for the ``qrisp`` package.
  (`PR #712 <https://github.com/eclipse-qrisp/Qrisp/pull/712>`_,
  `PR #774 <https://github.com/eclipse-qrisp/Qrisp/pull/774>`_).

* Added StepSecurity Harden-Runner to the CI test workflow and pinned 
  GitHub Actions version to a full-length commit SHA.
  (`PR #531 <https://github.com/eclipse-qrisp/Qrisp/pull/531>`_).
  
* Performed a large-scale refactoring of the jasp (JAX-tracing) interpreter
  subsystem, consolidating control-flow, equation-copying, and caching logic
  that had been independently duplicated across the Catalyst,
  classical-simulation, profiling, and post-processing backends into shared
  helper functions
  (`PR #770 <https://github.com/eclipse-qrisp/Qrisp/pull/770>`_).

* Added an ``all`` optional dependency group that installs the base package
  plus every other extra except ``aqt`` (``qiskit``, ``iqm``, ``catalyst``,
  ``xdsl``, ``docs``, and ``dev``) and updated the Development Guide's
  installation instructions to reference it
  (`PR #807 <https://github.com/eclipse-qrisp/Qrisp/pull/807>`_).
  
* Added a ``reviewdog``-based CI workflow that runs ``ruff`` on pull requests
  and surfaces lint findings as annotations on the GitHub Checks tab of
  newly added lines instead of as inline review comments on the PR
  (`PR #639 <https://github.com/eclipse-qrisp/Qrisp/pull/639>`_,
  `PR #812 <https://github.com/eclipse-qrisp/Qrisp/pull/812>`_).

* Converted every source file's Eclipse Public License header from a
  module-level docstring into a ``#``-prefixed comment block, and gave
  every file that lacked one a real one-line module docstring. The header
  had been written as a docstring, which pydocstyle interpreted as the
  module's documentation and flagged for style violations (``D205``,
  ``D212``, ...) on essentially every file; it was never meant to be read
  as documentation. Existing rich module-level documentation was preserved
  verbatim, only reformatted to satisfy ``D205``
  (`PR #820 <https://github.com/eclipse-qrisp/Qrisp/pull/820>`_).
  (`PR #866 <https://github.com/eclipse-qrisp/Qrisp/pull/866>`_).

* Extended the ``ruff`` ignore list in ``pyproject.toml`` with the docstring
  style rules ``D209``, ``D212``, ``D401``, ``D402``, ``D404``, and ``D416``
  (relaxing pydocstyle conventions), plus ``PLC0415`` (function-level imports
  used to avoid circular imports) and ``E402`` (module-level imports placed
  after a module docstring)
  (`PR #811 <https://github.com/eclipse-qrisp/Qrisp/pull/811>`_).

* Added type hints across ``BlockEncoding`` and the ``QubitOperator``/
  ``Hamiltonian`` operator algebra. This exposed two latent bugs:
  ``BlockEncoding``'s constructor methods (``from_lcu``, ``from_operator``,
  etc.) had their ``cls`` parameter typed as an instance rather than
  ``type[BlockEncoding]``, and ``Hamiltonian``'s abstract methods were
  typed as returning ``None``, breaking every subclass override
  (`PR #817 <https://github.com/eclipse-qrisp/Qrisp/pull/817>`_).

* Consolidated the ``ruff`` ``reviewdog.yml`` and ``ruff_checks.yml``
  workflows into a single ``code_style.yml``, with the ``ruff format --check``
  gate now running on both pull requests and pushes to ``main``
  (`PR #836 <https://github.com/eclipse-qrisp/Qrisp/pull/836>`_).

* Added a CI test workflow for macOS and Windows, in addition to the existing Linux workflow.
  The new ``qrisp_test_cross_platform.yml`` workflow runs on Python 3.11, 3.12, and 3.13 on the latest macOS and Windows runners.
  The workflow will run only on branch ``main``.
  (`PR #697 <https://github.com/eclipse-qrisp/Qrisp/pull/697>`_).
* Added ``pytest-rerunfailures`` to the unit-test workflows to retry flaky
  ``AssertionError`` failures
  (`PR #1083 <https://github.com/eclipse-qrisp/Qrisp/pull/1083>`_).
* Minor fixes to the ``pytest-rerunfailures`` usage and the project
  classifiers
  (`PR #1086 <https://github.com/eclipse-qrisp/Qrisp/pull/1086>`_).
* Added a ``docs build`` workflow that builds the Sphinx documentation on pull
  requests and treats any warning as an error. Building it fresh surfaced and
  fixed several issues: numpydoc-unknown docstring sections (``Properties``,
  ``Decompositions``, ``Example``), a duplicate ``Attributes`` section, a
  document listed in two toctrees, the ``pygment_light_style`` theme option
  (renamed to ``pygments_light_style``), and ``stim`` being unavailable in the
  docs environment (now mocked via ``autodoc_mock_imports``)
  (`PR #915 <https://github.com/eclipse-qrisp/Qrisp/pull/915>`_).
* GitHub Actions pinned to commit SHA in CI workflows
  (`PR #829 <https://github.com/eclipse-qrisp/Qrisp/pull/829>`_).
* Added Python 3.13 support to the CI pipeline according to 
  (`Issue #823 <https://github.com/eclipse-qrisp/Qrisp/issues/823>`_)
  (`PR #847 <https://github.com/eclipse-qrisp/Qrisp/pull/847>`_).
* Removed the CodeFactor status badge from the README. It was frequently
  broken due to upstream rate limiting and its AI-review functionality is
  already covered by other tooling
  (`PR #920 <https://github.com/eclipse-qrisp/Qrisp/pull/920>`_).

* Removed the duplicate PyPI badge from the README, keeping a single
  version badge linked to the PyPI project page
  (`PR #921 <https://github.com/eclipse-qrisp/Qrisp/pull/921>`_).

* Added a doctest workflow that runs the docstring examples of ``qrisp.qtypes``
  on pull requests. Further packages are added as their examples are fixed
  (`PR #991 <https://github.com/eclipse-qrisp/Qrisp/pull/991>`_).

* Added a weekly link check workflow that runs Sphinx's ``linkcheck`` builder
  over the documentation, so broken links are reported regularly instead of
  only when someone happens to build the docs
  (`PR #998 <https://github.com/eclipse-qrisp/Qrisp/pull/998>`_).

* Updated the ``pyproject.toml`` license metadata to the
  `PEP 639 <https://peps.python.org/pep-0639/>`_ SPDX format and removed the
  deprecated license classifier
  (`Issue #1044 <https://github.com/eclipse-qrisp/Qrisp/issues/1044>`_,
  `PR #1048 <https://github.com/eclipse-qrisp/Qrisp/pull/1048>`_).

* Added ``AGENTS.md`` to ``.gitignore`` so that developers can keep their own
  agent conventions locally without committing them.

* Extended the doctest workflow to ``qrisp.block_encodings`` and converted its
  docstring examples to be doctest-compatible
  (`PR #1101 <https://github.com/eclipse-qrisp/Qrisp/pull/1101>`_).

* Extended the doctest workflow to ``qrisp.alg_primitives`` (excluding
  ``arithmetic``, ``logic_synthesis``, and ``mcx_algs``) and converted its
  docstring examples to be doctest-compatible
  (`PR #1102 <https://github.com/eclipse-qrisp/Qrisp/pull/1102>`_).

* The ``q_switch`` cutoff tests now check for the expected warning, so it
  doesn't show up in the test output
  (`PR #1119 <https://github.com/eclipse-qrisp/Qrisp/pull/1119>`_).

* Extended the doctest workflow to ``qrisp.jasp``
  and converted its docstring examples to be doctest-compatible
  (`PR #1103 <https://github.com/eclipse-qrisp/Qrisp/pull/1103>`_).

Dependency Upgrades
-------------------

* Bumped myst-parser from 5.0.0 to 5.1.0
  (`PR #729 <https://github.com/eclipse-qrisp/Qrisp/pull/729>`_).

* Bumped ipykernel from 7.2.0 to 7.3.0
  (`PR #734 <https://github.com/eclipse-qrisp/Qrisp/pull/734>`_).

* Bumped pytest from 9.1.0 to 9.1.1
  (`PR #723 <https://github.com/eclipse-qrisp/Qrisp/pull/723>`_).

* Replaced pinned IQM dependencies with ``iqm-client[qrisp]`` in the
  ``iqm`` optional dependency group.
  (`PR #757 <https://github.com/eclipse-qrisp/Qrisp/pull/757>`_).
  
* Bumped ``actions/setup-python`` from 6 to 7
  (`PR #760 <https://github.com/eclipse-qrisp/Qrisp/pull/760>`_).

* Pinned ``ruff`` to ``0.15.18`` in the ``dev-code-style`` dependency group
  and updated the ``reviewdog`` CI workflow to install the version specified
  in ``pyproject.toml``
  (`PR #819 <https://github.com/eclipse-qrisp/Qrisp/pull/819>`_).

* Bumped ``ruff`` from ``0.15.18`` to ``0.16.4``. On ``0.15.x``,
  ``ruff format --check --output-format=rdjson`` silently required
  ``--preview`` mode just to emit structured output at all — an unrelated
  concern from preview *formatting rules*, which the project does not use —
  causing the ``reviewdog`` formatter check to crash. ``0.16.0`` stabilized
  structured output formats for the formatter, fixing this without changing
  which formatting rules apply
  (`PR #820 <https://github.com/eclipse-qrisp/Qrisp/pull/820>`_).

* Removed unused documentation dependencies: ``sphinx-toolbox``,
  ``myst-parser`` and ``sphinx-new-tab-link``, along with the
  ``sphinx.ext.coverage``, ``sphinx.ext.todo`` and
  ``sphinx_toolbox.sidebar_links`` Sphinx extensions
  (`PR #961 <https://github.com/eclipse-qrisp/Qrisp/pull/961>`_).

* Required ``iqm-client[qrisp]>=35.0.0`` in the ``iqm`` and ``dev-testing``
  dependency groups. Older releases do not provide the ``qrisp`` extra, so pip
  could fall back to one of them and install no IQM backend. This happened on
  Python 3.13, where Sphinx 9.2.0 requires ``packaging>=25`` while recent
  ``iqm-client`` releases require ``packaging<25``, and ``pip install
  ".[all]"`` resolved to ``iqm-client`` 15.3
  (`PR #995 <https://github.com/eclipse-qrisp/Qrisp/pull/995>`_).

.. Add dependency upgrades above this line

First Time Contributors 🎉
--------------------------

* `alighazi288 <https://github.com/alighazi288>`_
* `NedislavKolev <https://github.com/NedislavKolev>`_
* `Shanwis <https://github.com/Shanwis>`_
* `micpap25 <https://github.com/micpap25>`_
* `JiriGuthJarkovsky <https://github.com/JiriGuthJarkovsky>`_
* `Joswin-10 <https://github.com/Joswin-10>`_
* `Mittalnew <https://github.com/Mittalnew>`_
* `Ujjawal0711 <https://github.com/Ujjawal0711>`_
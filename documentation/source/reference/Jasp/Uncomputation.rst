.. _jasp_uncomputation:

Automatic Uncomputation in Jasp
===============================

When writing quantum algorithms—such as Grover oracles, arithmetic predicates, or state-preparation subroutines—expressions like ``(qf < 3) | (qf == 7)`` allocate temporary :class:`~qrisp.QuantumVariable`\ s under the hood. Before those temporary qubits can be discarded and recycled, they **must be uncomputed** back to :math:`\lvert 0\rangle`; otherwise, they remain entangled with your working registers, corrupting interference and wasting qubits.

In Qrisp, the :func:`~qrisp.auto_uncompute` decorator automates this cleanup in **both static mode and Jasp mode**—letting you write high-level quantum expressions without manually managing ancilla lifetimes, while still compiling to scalable, real-time QIR and dynamic-size circuits.

Why Use ``@auto_uncompute`` in Jasp?
------------------------------------

Without automatic uncomputation, writing a multi-clause oracle in Jasp requires pre-allocating every intermediate :class:`~qrisp.QuantumBool`, manually nesting :func:`~qrisp.conjugate` + function-injection (``<<``) blocks, and explicitly deleting each temporary:

.. code-block:: python

    # With @auto_uncompute in Jasp
    from qrisp import QuantumFloat, auto_uncompute, z
    from qrisp.grover import grovers_alg
    from qrisp.jasp import terminal_sampling


    @auto_uncompute
    def oracle(qf):
        # Creates 3 temporary QuantumBools (<, ==, |),
        # applies the phase tag, and automatically uncomputes & deletes all 3!
        flag = (qf < 3) | (qf == 7)
        z(flag)


    @terminal_sampling
    def main(n):
        qf = QuantumFloat(n)
        grovers_alg(qf, oracle, iterations=1)
        return qf


    print(main(4))
    # {0.0: 0.25, 1.0: 0.25, 2.0: 0.25, 7.0: 0.25}

Compare this with the manual equivalent without :func:`~qrisp.auto_uncompute`:

.. code-block:: python

    # Manual uncomputation in Jasp (without @auto_uncompute)
    from qrisp import QuantumBool, QuantumFloat, conjugate, z
    from qrisp.grover import grovers_alg
    from qrisp.jasp import terminal_sampling


    def manual_oracle(qf):
        f1 = QuantumBool()
        f2 = QuantumBool()
        flag = QuantumBool()
        with conjugate(f1 << (lambda x: x < 3))(qf):
            with conjugate(f2 << (lambda x: x == 7))(qf):
                with conjugate(flag << (lambda a, b: a | b))(f1, f2):
                    z(flag)
        f1.delete()
        f2.delete()
        flag.delete()

Beyond saving boilerplate, :func:`~qrisp.auto_uncompute` in Jasp provides three concrete advantages:

1. **Scalable & Dynamic-Size Compilation:** A single ``@auto_uncompute`` function compiles to a compact :ref:`Jaspr <jaspr>` representation that works for runtime register sizes (``QuantumFloat(n)`` where ``n`` is a traced integer) without unrolling circuits in Python.
2. **Early Qubit Recycling:** Each temporary is uncomputed and deleted as soon as its last use finishes—not necessarily at the very end of the function—reducing peak qubit usage and protecting against later updates to input registers.
3. **Zero-Overhead Quantum Control:** When a decorated function is called inside ``with control(ctrl):``, Jasp automatically controls **only the computational effects/uses** and leaves the computation and uncomputation of temporaries uncontrolled—saving T-gates and allowing measurement-based uncomputation (such as Gidney's logical AND in ``<``) inside controlled blocks.


Mental Model: How Jasp Differs from Static Mode
-----------------------------------------------

To know immediately what :func:`~qrisp.auto_uncompute` can and cannot do in Jasp, keep **one core architectural difference** in mind:

* **In Static Mode (Circuit Level)**, Qrisp executes your Python loops first and builds a flat :class:`~qrisp.QuantumCircuit`. Unqomp sees every individual concrete wire (``qv[0]`` vs. ``qv[1]``) and, if it encounters an unknown custom gate, can compute its :math:`2^k \times 2^k` unitary matrix to check whether it is reversible (``qfree``) or read-only (``permeable``).
* **In Jasp Mode (Symbolic Jaspr Level)**, sizes like ``QuantumFloat(n)`` and loop bounds like ``jrange(n)`` are symbolic runtime values—there is no unrolled circuit and no fixed-size :math:`2^n \times 2^n` matrix to inspect. Therefore, Jasp runs Unqomp **symbolically at the register and control-flow level**:

  1. **Scope-based:** It uncomputes temporaries at structured scope boundaries (``@auto_uncompute`` functions and :func:`~qrisp.jasp.jrange` / :func:`~qrisp.jasp.q_cond` / :func:`~qrisp.control` bodies) rather than via imperative mid-function ``qv.uncompute()`` calls.
  2. **Register-grained:** It tracks dependencies per :class:`~qrisp.QuantumVariable` register rather than per dynamically indexed qubit.
  3. **Structure-checked:** It verifies ``qfree``-ness and permeability from built-in gate properties, ``with conjugate(...):`` blocks, and :func:`~qrisp.gate_wrap` declarations rather than dense matrix multiplication.

At-a-Glance Comparison: Static Mode vs. Jasp Mode
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :widths: 38 12 12 38
   :header-rows: 1

   * - Capability
     - Static Mode
     - Jasp Mode
     - Notes / Jasp Pattern
   * - Uncompute local temporaries in ``@auto_uncompute`` functions
     - ✅
     - ✅
     - Identical decorator syntax in both modes.
   * - Return newly computed ``QuantumVariable``\ s while uncomputing intermediates
     - ✅
     - ✅
     - Returned variables are kept; unreturned temporaries are uncomputed & deleted.
   * - Interleave multiple temporary computations, phase tags, and in-place updates
     - ✅
     - ✅
     - Uncomputes each temporary after its last use (and *before* inputs are overwritten).
   * - Dynamic register sizes (``QuantumFloat(n)``) & fast MLIR/QIR compilation
     - ❌
     - ✅
     - Exclusive to Jasp.
   * - Temporaries created & used inside a ``jrange`` loop iteration or ``q_cond`` branch
     - ✅ *(unrolled)*
     - ✅ *(per iteration)*
     - Cleaned up at the end of every loop iteration in constant qubit memory.
   * - Controlled execution (``with control(ctrl): fn(...)``) with Gidney comparisons
     - ⚠️ *(gate ctrl)*
     - ✅ *(skips temp ctrl)*
     - Jasp leaves temporary compute/uncompute uncontrolled automatically.
   * - Imperative ``qv.uncompute()`` / ``do_it=False`` / ``recompute=True`` mid-function
     - ✅
     - ❌
     - Use ``@auto_uncompute`` on a helper function (or ``with conjugate(...):``).
   * - Read ``qv[i]`` into a temporary, then modify ``qv[j]`` (:math:`i \neq j`) on the **same** register
     - ✅
     - ⚠️
     - In Jasp, dynamic indices on the same register may alias; use separate registers or ``conjugate``.
   * - Unmarked custom subroutines using ``H``/``RX`` internally for a ``qfree`` operation
     - ✅ *(via matrix)*
     - ⚠️ *(needs hint)*
     - Wrap internal basis changes with ``with conjugate(...):`` or declare ``@gate_wrap(..., is_qfree=True)``.


What ``@auto_uncompute`` in Jasp Can Do (Positive Examples)
-----------------------------------------------------------

1. Functions That Return Quantum Values (Cleaning Up Intermediates)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A decorated function does not have to be a phase-only oracle. Any :class:`~qrisp.QuantumVariable` allocated inside the function and **returned** is preserved; all intermediate allocations are uncomputed and deleted:

.. code-block:: python

    from qrisp import QuantumFloat, auto_uncompute, measure
    from qrisp.jasp import boolean_simulation


    @auto_uncompute
    def in_shifted_window(qf):
        shifted = qf + 1          # Temporary QuantumFloat -> uncomputed & deleted
        low_ok = shifted >= 2     # Temporary QuantumBool  -> uncomputed & deleted
        high_ok = shifted < 5     # Temporary QuantumBool  -> uncomputed & deleted
        return low_ok & high_ok   # Returned QuantumBool   -> kept!


    @boolean_simulation
    def main(val):
        qf = QuantumFloat(4)
        qf[:] = val
        res = in_shifted_window(qf)
        return measure(qf), measure(res)


    print(main(2))  # (2, True)  -> shifted = 3 is in [2, 5), qf is still 2
    print(main(5))  # (5, False) -> shifted = 6 is not in [2, 5), qf is still 5

2. Interleaved Uses and In-Place Input Updates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unlike simple ``compute ; use ; uncompute`` wrappers (:func:`~qrisp.conjugate`), :func:`~qrisp.auto_uncompute` builds a Permeability-DAG dependency graph over your Jasp equations:

* In-place updates to inputs **before** a temporary is computed are **preserved** (never accidentally reverted).
* In-place updates to inputs **after** a temporary's last use automatically trigger uncomputation of that temporary **before** the input is modified.

.. code-block:: python

    from qrisp import QuantumBool, QuantumFloat, auto_uncompute, cx, measure
    from qrisp.jasp import boolean_simulation


    @auto_uncompute
    def conditional_step(qf, was_small):
        qf += 1                # 1. Preserved in-place update on input qf
        flag = qf < 4          # 2. Temporary computed from the updated qf
        cx(flag, was_small)    # 3. Last use of `flag`
        # <-- Jasp automatically inserts uncomputation & deletion of `flag` HERE!
        qf += 2                # 4. Safe to modify `qf` now that `flag` is already uncomputed


    @boolean_simulation
    def main(val):
        qf = QuantumFloat(4)
        qf[:] = val
        out_flag = QuantumBool()
        conditional_step(qf, out_flag)
        return measure(qf), measure(out_flag)


    print(main(2))  # (5, True)  -> 2 + 1 = 3 (< 4 -> True), then 3 + 2 = 5
    print(main(3))  # (6, False) -> 3 + 1 = 4 (< 4 -> False), then 4 + 2 = 6

3. Loop-Local Temporaries Inside ``jrange``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

You can allocate and use temporaries directly inside a :func:`~qrisp.jasp.jrange` loop (or ``ClControlEnvironment`` / :func:`~qrisp.jasp.q_cond` branch), as long as the temporary does not escape the loop body. Jasp uncomputes and recycles the temporary **at the end of every iteration**:

.. code-block:: python

    from qrisp import auto_uncompute, control, p
    from qrisp.jasp import jrange


    @auto_uncompute
    def apply_harmonic_phases(qf, k):
        # `match` is allocated, used, uncomputed, and deleted in every iteration i
        for i in jrange(1, k):
            match = qf == i
            with control(match):
                p(1.0 / i, qf[0])

4. Nesting and Controlling ``@auto_uncompute`` Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Decorated functions compose freely: an outer ``@auto_uncompute`` function can call an inner ``@auto_uncompute`` function, treat its returned :class:`~qrisp.QuantumBool` as a temporary, or wrap it in ``with control(ctrl):``:

.. code-block:: python

    from qrisp import auto_uncompute, control, cx


    @auto_uncompute
    def is_valid_candidate(qf):
        return (qf > 1) & (qf < 6)


    @auto_uncompute
    def controlled_tag(qf, ctrl, target):
        with control(ctrl):
            # `cand` is computed, used to flip `target`, and uncomputed;
            # only the `cx` effect is controlled on `ctrl`!
            cand = is_valid_candidate(qf)
            cx(cand, target)


What ``@auto_uncompute`` Cannot Do (Negative Examples & Fixes)
--------------------------------------------------------------

Whenever a function violates a physical reversibility rule or a Jasp symbolic analysis boundary, Qrisp **rejects it at compile time** with an :class:`~qrisp.UncomputationError` rather than silently producing a corrupted quantum state.

1. Non-``qfree`` Operations (Superposition) on Temporaries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. warning::

   Every operation that computes or modifies a temporary :class:`~qrisp.QuantumVariable` must be **strictly** ``qfree``—meaning it maps computational basis states :math:`\lvert x\rangle` to computational basis states :math:`\lvert \pi(x)\rangle` without creating superpositions or un-canceled relative phases (like ``x``, ``cx``, ``mcx``, comparisons, and arithmetic).

.. code-block:: python

    # FAILS: Hadamard creates superposition on temporary `anc`
    @auto_uncompute
    def broken_bell_helper(target):
        anc = QuantumBool()
        h(anc)              # Non-qfree! Puts `anc` into |+>
        cx(anc, target)     # Entangles `anc` and `target` into (|00> + |11>)/sqrt(2)

* **Why it fails:** After ``cx(anc, target)``, ``anc`` and ``target`` form a Bell state. No operation on ``anc`` alone (including reversing ``h(anc)``) can disentangle ``anc`` back to :math:`\lvert 0\rangle` without destroying the state of ``target``.
* **How to fix it:**

  * If ``anc`` is part of the entangled output state, **return** ``anc`` so it is not treated as garbage.
  * If non-``qfree`` gates (such as ``QFT`` or ``H``) are only used *temporarily* as an internal basis change whose net effect is ``qfree`` (like Fourier addition), wrap the basis change in ``with conjugate(QFT)(...):``—Jasp automatically recognizes ``qfree``/permeable conjugations.

2. Overwriting an Input When a Later Gate Needs Both Old and New Values (Cyclic Dependency)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    # FAILS: Cyclic dependency between `qf` and `flag`
    @auto_uncompute
    def broken_order(qf, target):
        flag = qf < 3                       # `flag` depends on the initial value of `qf`
        qf += 1                             # Overwrites `qf` to its updated value
        mcx([flag[0], qf[0]], target[0])    # Needs BOTH `flag` (old `qf`) and `qf[0]` (new `qf`)!

* **Why it fails:** To uncompute ``flag``, Qrisp must wait until after ``mcx([flag[0], qf[0]], target[0])``, which itself depends on ``qf += 1``—at which point ``qf`` no longer holds the value ``flag`` was computed from. This creates an irreducible dependency cycle (``qf += 1`` :math:`\to` ``mcx`` :math:`\to` ``uncompute(flag)`` :math:`\to` ``qf += 1``). (Note: If the downstream gate did *not* touch ``qf``—for example ``cx(flag, target)``—Jasp's Permeability DAG automatically commutes ``cx(flag, target)`` and ``flag``'s uncomputation ahead of ``qf += 1`` and succeeds!)
* **How to fix it:** Finish using ``flag`` before overwriting ``qf``, or reverse/save the shift cleanly:

  .. code-block:: python

      # FIXED: Compute the shifted value into a separate temporary if both old and new values are needed
      @auto_uncompute
      def fixed_order(qf, target):
          flag = qf < 3
          shifted = qf + 1
          mcx([flag[0], shifted[0]], target[0])

3. Reading and Modifying Disjoint Qubits of the *Same* Register via Dynamic Indices
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This is the most common place where **static mode succeeds** while **Jasp mode rejects**:

.. code-block:: python

    # FAILS in Jasp (though it works in static mode when i != 0):
    @auto_uncompute
    def dynamic_same_register(qv, i, beta):
        # Suppose the programmer knows i >= 1, so qv[0] and qv[i] never collide:
        flag = QuantumBool()
        cx(qv[0], flag[0])          # Reads from register `qv`
        with control(flag):
            rx(beta, qv[i])         # Modifies register `qv` at dynamic index `i`!

* **Why it fails in Jasp:** At compile time, ``i`` is an unknown runtime integer (``int64[]`` tracer). Jasp cannot statically prove that ``i != 0``. Because ``rx(beta, qv[i])`` modifies the same underlying register ``qv`` that ``flag`` was computed from *while* using ``flag``, Jasp conservatively flags a potential dependency cycle on ``qv``.
* **How to fix it:**

  1. **Store distinct logical data in separate** ``QuantumVariable``\ **s** (e.g., ``control_reg`` vs. ``target_reg``), **or**
  2. **Use** ``with conjugate(...):`` when you know by domain invariant (e.g., a graph with no self-loops :math:`i \notin N(i)`) that the target index ``i`` is disjoint from the control indices:

     .. code-block:: python

         # FIXED: Explicit `conjugate` expresses programmer-known index disjointness
         def dynamic_same_register_fixed(qv, i, beta):
             flag = QuantumBool()
             with conjugate(cx)(qv[0], flag[0]):
                 with control(flag):
                     rx(beta, qv[i])
             flag.delete()

4. Imperative ``qv.uncompute()`` Calls or Accumulating Temporaries Across Dynamic Loops
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    # FAILS in Jasp: Mid-function `.uncompute()`
    def unsupported_imperative_style(qf):
        temp = qf < 3
        ...
        temp.uncompute()  # Raises TracingModeError in Jasp!

* **Why it fails in Jasp:** Jasp traces functions into immutable SSA expressions (:ref:`Jaspr <jaspr>`). Calling ``.uncompute()`` mid-function attempts to mutate a static circuit session that does not exist during tracing. Similarly, temporaries allocated inside a dynamic loop must be uncomputed **within that same loop iteration** so qubit memory stays bounded independent of runtime ``n``.
* **How to fix it:** Factor scoped sub-tasks into ``@auto_uncompute`` helper functions, or keep temporary allocations local to the :func:`~qrisp.jasp.jrange` loop body as shown in Positive Example 3.

5. Custom Low-Level Subroutines with Non-``qfree`` Internals and No ``@gate_wrap`` Contract
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    # FAILS in Jasp: Custom subroutine uses `H` internally without `conjugate` or `@gate_wrap`
    @qache
    def custom_cz_via_h(a, target):
        # Mathematically equals CX(a, target), which is qfree and permeable on `a`,
        # but written manually with raw H and CZ gates instead of `with conjugate(h)(target):`
        h(target)
        cz(a, target)
        h(target)


    @auto_uncompute
    def caller(a, out):
        tmp = QuantumBool()
        custom_cz_via_h(a, tmp)   # Jasp sees raw `h(tmp)` inside `custom_cz_via_h` and rejects!
        cx(tmp, out)

* **Why it fails in Jasp:** In static mode, Qrisp could multiply the :math:`4 \times 4` matrix of ``custom_cz_via_h`` to discover that the two Hadamards cancel into a ``qfree`` CNOT. In Jasp, register sizes can be dynamic, so Jasp never multiplies dense matrices; seeing raw ``h(target)`` without a ``conjugate`` structure, it conservatively rejects ``custom_cz_via_h`` as non-``qfree``.
* **How to fix it:**

  * **Preferred (Safe & Verified):** Write basis changes using ``with conjugate(h)(target): cz(a, target)``. Jasp analyzes ``conjugate`` blocks structurally.
  * **Expert Escape Hatch:** Annotate the subroutine with ``@gate_wrap(permeability=[0], is_qfree=True)``:

    .. code-block:: python

        # FIXED: Declare permeability & qfree contract for custom low-level primitives
        @gate_wrap(permeability=[0], is_qfree=True)
        @qache
        def custom_cz_via_h(a, target):
            h(target)
            cz(a, target)
            h(target)

.. tip::

   Because ``@gate_wrap(permeability=..., is_qfree=True)`` cannot be matrix-verified at compile time for dynamic-size Jasp registers, Qrisp trusts your annotation.

   When testing custom ``@gate_wrap`` primitives inside ``@auto_uncompute`` functions:

   * For classical-gate primitives (``X``, ``CX``, ``MCX``, ``SWAP``, phase gates), run :func:`~qrisp.jasp.boolean_simulation`—it executes classical-logic Jasp programs at scale and automatically warns if any deleted temporary qubit was left dirty (:math:`\lvert 1\rangle` instead of :math:`\lvert 0\rangle`).
   * For primitives that use non-classical gates internally (such as ``H`` or ``QFT``), verify in superposition with :func:`~qrisp.jasp.terminal_sampling` or :func:`~qrisp.jasp.jaspify` (e.g., checking ``fn(...)`` followed by ``with invert(): fn(...)`` returns inputs to :math:`\lvert 0\rangle` with ``finally_allocated`` matching your live registers).


End-to-End Showcase: Compile-Once Constrained 0-1 Knapsack Solver
-----------------------------------------------------------------

To see where Jasp and :func:`~qrisp.auto_uncompute` shine together, consider solving **multi-constraint 0-1 Knapsack (project selection)** problems with **Exact Grover's Algorithm**:

Given :math:`n` candidate items with classical **JAX arrays** ``weights`` and ``values``, a budget ``max_weight``, a profit target ``min_value``, and an incompatibility pair ``conflict_pair = [a, b]`` (items ``a`` and ``b`` cannot both be chosen), we want to find the subset :math:`x \in \{0, 1\}^n` satisfying:

.. math::

   \sum_{i=0}^{n-1} w_i x_i \le W_{\max} \quad \land \quad \sum_{i=0}^{n-1} v_i x_i \ge V_{\min} \quad \land \quad \neg(x_a \land x_b)

Why This Is Painful Without Jasp + ``@auto_uncompute``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **In Static Mode:** Because ``weights``, ``values``, and ``conflict_pair`` are baked into the unrolled Python circuit, **every new problem instance forces a full Python re-compilation** from scratch.
* **In Jasp Without** ``@auto_uncompute``: Evaluating this predicate allocates **8 distinct temporary quantum registers**—two multi-qubit :class:`~qrisp.QuantumFloat` accumulators (``total_weight``, ``total_value``) populated by :func:`~qrisp.jasp.jrange` loops, plus six intermediate :class:`~qrisp.QuantumBool`\ s (``<=``, ``>=``, conflict ``mcx``, ``~``, and two ``&``\ s). Uncomputing all 8 manually requires writing explicit reverse ``jrange`` subtraction loops, pre-allocating all 8 registers, and nesting 7 levels of ``with conjugate(...)`` + ``.delete()`` boilerplate.

With ``@auto_uncompute`` in Jasp: Compile Once, Solve Any Instance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    import jax.numpy as jnp
    from qrisp import QuantumBool, QuantumFloat, QuantumVariable, auto_uncompute, control, mcx, p
    from qrisp.grover import grovers_alg
    from qrisp.jasp import jrange, terminal_sampling


    def weighted_sum(selection, coeffs, acc_bits=5):
        total = QuantumFloat(acc_bits)
        for i in jrange(selection.size):
            with control(selection[i]):
                total += coeffs[i]
        return total


    def has_conflict(selection, idx_a, idx_b):
        both = QuantumBool()
        mcx([selection[idx_a], selection[idx_b]], both[0])
        return both


    @auto_uncompute
    def knapsack_oracle(selection, weights, values, max_weight, min_value, conflict_pair, phase=jnp.pi):
        # Allocates 2 QuantumFloat accumulators (via symbolic jrange loops) + 6 QuantumBools;
        # @auto_uncompute automatically reverses the boolean tree, Gidney comparisons,
        # and BOTH jrange accumulation loops, recycling all 16 ancilla qubits every iteration!
        total_weight = weighted_sum(selection, weights)
        total_value = weighted_sum(selection, values)

        within_budget = total_weight <= max_weight
        meets_target = total_value >= min_value
        no_conflict = ~has_conflict(selection, conflict_pair[0], conflict_pair[1])

        feasible = within_budget & meets_target & no_conflict
        p(phase, feasible)


    @terminal_sampling
    def solve_knapsack(weights, values, max_weight, min_value, conflict_pair):
        selection = QuantumVariable(4)
        grovers_alg(
            selection,
            knapsack_oracle,
            kwargs={
                "weights": weights,
                "values": values,
                "max_weight": max_weight,
                "min_value": min_value,
                "conflict_pair": conflict_pair,
            },
            winner_state_amount=1,
            exact=True,
        )
        return selection


    # Instance 1: weights=[3,4,5,2], values=[4,5,8,4], W_max=7, V_min=10, conflict=(0, 2)
    # Unique optimal subset: items {2, 3} -> bitmask 0b1100 = 12 (weight 7 <= 7, value 12 >= 10)
    res_1 = solve_knapsack(jnp.array([3, 4, 5, 2]), jnp.array([4, 5, 8, 4]), 7, 10, jnp.array([0, 2]))
    print("Instance 1:", res_1)
    # Instance 1: {12: 1.0}

    # Instance 2: Solve a completely different problem instance with the SAME Jasp solver (no re-tracing!)
    # weights=[2,6,3,4], values=[5,9,6,7], W_max=6, V_min=12, conflict=(2, 3)
    # Unique optimal subset: items {0, 3} -> bitmask 0b1001 = 9 (weight 6 <= 6, value 12 >= 12)
    res_2 = solve_knapsack(jnp.array([2, 6, 3, 4]), jnp.array([5, 9, 6, 7]), 6, 12, jnp.array([2, 3]))
    print("Instance 2:", res_2)
    # Instance 2: {9: 1.0}

Measured Impact (3-Iteration Grover Search + ``Jaspr.num_qubits`` Profiler)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Comparing the same 3-iteration Grover search on Instance 2 **with** vs. **without** :func:`~qrisp.auto_uncompute`:

.. list-table::
   :widths: 28 20 20 32
   :header-rows: 1

   * - Metric (4-item, 3-iteration Grover)
     - Without ``@auto_uncompute``
     - With ``@auto_uncompute``
     - Why It Matters
   * - **Probability of Optimal Subset (** ``9`` **)**
     - **6.25%** *(random 1/16 noise)*
     - **96.13%** *(100.0% with* ``exact=True`` *)*
     - Leaked weight/value registers stay entangled with ``selection``, destroying Grover interference.
   * - **Peak Qubits (** ``peak_allocations`` **)**
     - **54 qubits** *(grows* :math:`O(k)` *)*
     - **22 qubits** *(constant* :math:`O(1)` *)*
     - Every temporary accumulator and comparison ancilla is recycled before the next Grover step.
   * - **Final Live Qubits (** ``finally_allocated`` **)**
     - **52 qubits** *(48 leaked qubits)*
     - **4 qubits** *(all ancillas recycled)*
     - Zero leaked qubits at circuit completion.
   * - **Re-compilation per Problem Instance**
     - Required in static mode
     - **None** *(dynamic JAX array inputs)*
     - One compiled ``Jaspr`` / QIR binary solves arbitrary runtime weights, values, budgets, and conflict rules.

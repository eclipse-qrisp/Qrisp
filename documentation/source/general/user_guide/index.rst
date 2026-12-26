.. _user_guide:

User Guide
==========

Welcome to the Qrisp User Guide! This guide is a **chapter-by-chapter introduction to programming in Qrisp**. Rather than teaching quantum computing through low-level gate circuits or walking through one specific algorithm at a time, it focuses on **Qrisp's high-level programming paradigm**: typed quantum variables, built-in arithmetic, modular functions, automatic uncomputation, quantum control flow, data structures, operators, and block encodings.

The goal is to give you the mental model and building blocks you need to translate **your own problems** into clean, maintainable Qrisp code.

Where should I start?
---------------------

* **New to quantum computing?** Start at :doc:`Chapter 0: Quantum Computing in 10 Minutes <ch0_quantum_primer>`. It introduces qubits, superposition, interference, measurement, and entanglement through small runnable Qrisp experiments—no physics background required.
* **Already familiar with qubits, superposition, and entanglement?** Jump straight into :doc:`Chapter 1: Variables and Types <ch1_variables_and_types>`.

If you haven't installed Qrisp yet, follow the :doc:`setup instructions <../setup>`. You can also download any chapter as a Jupyter notebook using the download button in the right sidebar.

Part I: Core Qrisp Programming
------------------------------

.. list-table::
   :widths: 15 35 50
   :header-rows: 1

   * - Chapter
     - Title
     - What you will learn
   * - **Chapter 0** *(Optional)*
     - :doc:`Quantum Computing in 10 Minutes <ch0_quantum_primer>`
     - Qubits, superposition, amplitudes, interference, measurement, and entanglement—just enough quantum intuition to program in Qrisp.
   * - **Chapter 1**
     - :doc:`Variables and Types <ch1_variables_and_types>`
     - ``QuantumVariable``, ``QuantumFloat``, ``QuantumBool``, ``QuantumChar``, ``QuantumModulus``, and defining your own custom quantum types.
   * - **Chapter 2**
     - :doc:`Quantum Arithmetic and Logic <ch2_arithmetic_and_logic>`
     - Infix arithmetic, comparisons, boolean logic, in-place vs. out-of-place operations, and managing precision.
   * - **Chapter 3**
     - :doc:`Functions and Uncomputation <ch3_functions_and_uncomputation>`
     - Writing modular quantum functions, why leftover intermediates break interference, ``@auto_uncompute``, manual uncomputation, and qubit recycling.
   * - **Chapter 4**
     - :doc:`Control Flow and Quantum Environments <ch4_control_flow_and_environments>`
     - Quantum conditions (``with qbool:``), ``with control(...)``, ``with invert()``, and ``with conjugate(...)`` for structured, composable control flow.
   * - **Chapter 5**
     - :doc:`Quantum Data Structures <ch5_data_structures>`
     - ``QuantumArray`` (NumPy-like arrays and views) and ``QuantumDictionary`` (loading classical lookup tables into quantum programs).
   * - **Chapter 6**
     - :doc:`Inspecting, Running, and Scaling <ch6_inspecting_running_and_scaling>`
     - Compiling and inspecting resource usage, simulators vs. real hardware backends, Qiskit export, and scaling with Jasp (including ``<<`` manual uncomputation).
   * - **Chapter 7**
     - :doc:`Modeling Your Own Problem <ch7_modeling_your_problem>`
     - A reusable four-step blueprint for turning your own problem into Qrisp code, plus a roadmap to Qrisp's applied tutorials.

Part II: Advanced & Domain Abstractions *(Optional)*
----------------------------------------------------

Interested in physics, quantum chemistry, quantum linear algebra, or scaling up with Jasp? These short chapters introduce Qrisp's specialized high-level abstractions before pointing you to the dedicated in-depth tutorials.

.. list-table::
   :widths: 15 35 50
   :header-rows: 1

   * - Chapter
     - Title
     - What you will learn
   * - **Chapter 8** *(Optional)*
     - :doc:`Quantum Operators <ch8_operators>`
     - ``QubitOperator`` (Pauli Hamiltonians, expectation values, Trotterization) and ``FermionicOperator`` (creation/annihilation operators and Jordan–Wigner mapping).
   * - **Chapter 9** *(Optional)*
     - :doc:`Block Encodings <ch9_block_encodings>`
     - ``BlockEncoding`` constructors, NumPy-like matrix arithmetic, GQSP transformations (``.poly``, ``.inv``, ``.sim``), ``.apply_rus()``, and ``.resources()``.
   * - **Chapter 10** *(Optional)*
     - :doc:`Introduction to Jasp <ch10_jasp>`
     - Tracing with ``@jaspify`` and ``@terminal_sampling``, real-time hybrid control flow (``jrange``, ``@RUS``), ``<<`` uncomputation, and large-scale resource estimation (``num_qubits``, ``count_ops``).

.. toctree::
   :maxdepth: 2
   :hidden:

   ch0_quantum_primer.ipynb
   ch1_variables_and_types.ipynb
   ch2_arithmetic_and_logic.ipynb
   ch3_functions_and_uncomputation.ipynb
   ch4_control_flow_and_environments.ipynb
   ch5_data_structures.ipynb
   ch6_inspecting_running_and_scaling.ipynb
   ch7_modeling_your_problem.ipynb
   ch8_operators.ipynb
   ch9_block_encodings.ipynb
   ch10_jasp.ipynb

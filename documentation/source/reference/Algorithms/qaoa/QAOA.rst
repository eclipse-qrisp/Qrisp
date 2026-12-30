.. _QAOA:

Quantum Approximate Optimization Algorithm
==========================================

.. currentmodule:: qrisp.qaoa

.. toctree::
   :hidden:
   
   QAOAProblem
   QAOABenchmark
   QAOAImplementations
   QAOAMixers
   JaspQAOA

This module facilitates the execution of the Quantum Approximate Optimization Algorithm (QAOA) (:cite:t:`farhi2014quantum`) and related techniques called the Quantum Alternating Operator Ansatz (:cite:t:`hadfield2019from`). 

The end goal in QAOA is to optimize the variational parameters $\gamma_p$ and $\beta_p$ in order to minimize the expectation value of the cost function with respect to the final state $\ket{\psi_p}$. You can read more about the theoretical fundamentals behind QAOA in the tutorial :ref:`Theoretical Overview <TheoryQAOA>`. You can also find efficient implementations of this algorithm for :ref:`MaxCut <MaxCutQAOA>` and :ref:`MkCSQAOA` in an easy to read, insightful tutorials in which we describe the recipe to implement QAOA for other problem instances in a modular way, and independent of the encoding used. 

The central data structure of the QAOA module is the :ref:`QAOAProblem` class.

:ref:`QAOAProblem`
------------------

The :ref:`QAOAProblem` class is like a blueprint for a implementing QAOA for a specific problem instance we're trying to solve. When we create an instance of this class, we need to provide three things:

- Cost operator aka phase separator: a function that represents the problem we’re trying to solve, defining what makes a good or bad solution.
- Mixer operator: a function that drives transitions between different states. In the Quantum Alternating Operator Ansatz, mixers can be chosen from a broader set of unitaries, also specified below.
- Classical cost function: a function that takes a potential solution and calculates its cost.

Apart from the basic three ingredients mentioned above, some problems require the specification of the initial state. This can be achieved using the :meth:`.set_init_function <qrisp.qaoa.QAOAProblem.set_init_function>` method.

The :meth:`.run <qrisp.qaoa.QAOAProblem.run>` method prepares the initial state, applies $p$ layers of phase separators and mixers, and compiles a quantum circuit with intended measurements. Subsequently, the optimization algorithm is executed and the measurement results of the optimized circuit are returned.

For benchmarking, we provide the :meth:`.benchmark <qrisp.qaoa.QAOAProblem.benchmark>` method, which allows you to collect performance data about your implementation.

Additionally, a circuit can be pretrained with the method :meth:`.train_function <qrisp.qaoa.QAOAProblem.train_function>` . This allows preparing a new :ref:`QuantumVariable` with already optimized parameters, such that no new optimization is conducted. The results will therefore be the same. 
   
:ref:`QAOABenchmark`
--------------------

As an approximation algorithm, benchmarking various aspects such as solution quality and execution cost is a central question for QAOA. The results of the benchmarks of :ref:`QAOAProblem` are represented in a class called :ref:`QAOABenchmark`. This enables convenient evaluation of several important metrics as well as visualization of the results.

.. _MIXers:

Collection of mixers and implemented problem instances
------------------------------------------------------
Qrisp comes with a variety of predefined mixers to tackle various types of problem instances:


.. autosummary::
   
   RX_mixer
   RY_mixer
   RZ_mixer
   XY_mixer
   grover_mixer
   constrained_mixer_gen
   controlled_RX_mixer_gen

   
The following problem instances have already been successfully implemented using the Qrisp framework:

.. list-table::
   :widths: 45 45 10
   :header-rows: 1

   * - PROBLEM INSTANCE
     - MIXER TYPE
     - IMPLEMENTED IN QRISP
   * - :ref:`MaxCut <maxCutQAOA>`
     - X mixer
     -    ✅
   * - :ref:`Max-$\\ell$-SAT <maxsatQAOA>`
     - X mixer
     -    ✅
   * - :ref:`E3Lin2 <eThrLinTwoQAOA>`
     - X mixer
     -    ✅
   * - :ref:`QUBO <QUBOQAOA>`
     - X mixer
     -    ✅ 
   * - :ref:`MaxIndependentSet <maxIndepSetQAOA>`
     - Controlled X mixer
     -    ✅
   * - :ref:`MaxClique <maxCliqueQAOA>`
     - Controlled X mixer
     -    ✅
   * - :ref:`MaxSetPacking <maxSetPackingQAOA>`
     - Controlled X mixer
     -    ✅
   * - :ref:`MinSetCover <minSetCoverQAOA>`
     - Controlled X mixer
     -    ✅
   * - :ref:`Max-$\\kappa$-Colorable Subgraph <MkCSQAOA>`
     - XY mixer
     -    ✅

**References**

.. bibliography::
   :filter: docname in docnames

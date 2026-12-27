.. _tutorial:

Tutorials
=========

Hands-on tutorials covering high-level quantum programming with :ref:`QuantumVariables <QuantumVariable>`, variational and backtracking algorithms, JAX-based compilation with Jasp, and quantum linear algebra.

New to Qrisp? See :doc:`../setup` for installation instructions. Every tutorial can be downloaded as a Jupyter notebook from the right sidebar of its page.


Foundations and First Steps
---------------------------

Core Qrisp syntax, arithmetic, and textbook algorithms built with typed quantum variables instead of manual gate sequences.

.. grid:: 1 1 2 3
    :gutter: 3

    .. grid-item-card:: Getting Started with Qrisp
        :img-top: ../../_static/hello_world.png
        :img-alt: Superposition state equation illustrating quantum variables
        :link: tutorial
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Solve a quadratic equation using Grover's algorithm and Quantum Phase Estimation.

        +++
        Grover · QPE

    .. grid-item-card:: Factoring with Shor's Algorithm
        :img-top: ../../_static/period_finding.svg
        :img-alt: Period finding plot for Shor's algorithm
        :link: Shor
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Factor integers and experiment with encrypting and decrypting messages using modular arithmetic.

        +++
        Shor · Modular arithmetic


Optimization and Numerics
-------------------------

Combinatorial optimization, constraint satisfaction, and numerical integration using variational methods, quantum backtracking, and amplitude estimation.

.. grid:: 1 1 2 3
    :gutter: 3

    .. grid-item-card:: Traveling Salesperson Problem
        :img-top: ../../_static/tsp.svg
        :img-alt: Traveling Salesperson Problem route diagram
        :link: TSP
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Prepare a superposition of routes, evaluate route distances, and construct a Grover oracle.

        +++
        Grover · Oracle design

    .. grid-item-card:: Combinatorial Optimization with QAOA
        :img-top: ../../_static/maxcut_tutorial.png
        :img-alt: MaxCut graph partition diagram
        :link: QAOAtutorial/index
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Implement QAOA for MaxCut, graph coloring, QUBO, and constrained mixers.

        +++
        QAOA · Mixers

    .. grid-item-card:: Quantum-Informed Recursive Optimization
        :img-top: ../../_static/maxIndepSet.png
        :img-alt: Maximal independent set graph diagram
        :link: QIROtutorial
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Solve the Maximal Independent Set problem by updating the problem graph iteratively.

        +++
        QIRO · Graph optimization

    .. grid-item-card:: Counterdiabatic Driving Protocols
        :img-top: ../../_static/cold.png
        :img-alt: Bloch sphere trajectory for counterdiabatic driving
        :link: CD
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Solve a QUBO problem with local counterdiabatic driving (LCD) and COLD.

        +++
        QUBO · Counterdiabatic driving

    .. grid-item-card:: Solving Sudoku with Quantum Backtracking
        :img-top: ../../_static/backtracking.svg
        :img-alt: Quantum backtracking search tree diagram
        :link: Sudoku
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Implement Sudoku constraint oracles and apply Qrisp's Quantum Backtracking algorithm.

        +++
        Backtracking · Constraint satisfaction

    .. grid-item-card:: Quantum Monte Carlo Integration
        :img-top: ../../_static/qmci.svg
        :img-alt: Quantum Monte Carlo Integration plot
        :link: QMCItutorial
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Estimate definite integrals using Iterative Quantum Amplitude Estimation.

        +++
        QMCI · IQAE


High-Performance Compilation and Execution with Jasp
----------------------------------------------------

Scalable compilation and real-time hybrid control flow via JAX tracing, MLIR, and QIR, including fault-tolerant resource estimation.

.. grid:: 1 1 2 3
    :gutter: 3

    .. grid-item-card:: Hybrid Real-Time Control with Jasp
        :img-top: ../../_static/hybrid_realtime.png
        :img-alt: Hybrid quantum-classical processor icon
        :link: Jasp
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Accelerate algorithm compilation and run classical logic within quantum execution.

        +++
        Jasp · Real-time control

    .. grid-item-card:: Running Qrisp on CUDA-Q
        :img-top: ../../_static/cudaq_thumbnail_blue.png
        :img-alt: cudaq_kernel decorator logo
        :link: CUDAQ
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Compile and execute Qrisp kernels on NVIDIA CUDA-Q, from Bell states to hybrid workflows.

        +++
        CUDA-Q · Backends

    .. grid-item-card:: Fault-Tolerant Compilation
        :img-top: ../../_static/torus.png
        :img-alt: Torus representing fault-tolerant encoding
        :link: FT_compilation
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Explore compilation techniques tailored for fault-tolerant quantum devices.

        +++
        FTQC · Compilation

    .. grid-item-card:: 2048-Bit Shor's with BigInteger
        :img-top: ../../_static/order_finding_qre.svg
        :img-alt: Shor quantum resource estimation plot
        :link: BigInteger
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Avoid integer overflow in JAX with ``BigInteger`` and estimate large-scale resources.

        +++
        Resource estimation · BigInteger

    .. grid-item-card:: Building QAOA in Jasp
        :img-top: ../../_static/maxcut_jasp.png
        :img-alt: MaxCut graph with hybrid Jasp emblem
        :link: JaspQAOAtutorial
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Implement a custom MaxCut QAOA workflow with a JAX-traceable objective function.

        +++
        Jasp · QAOA


Scientific Computing and Quantum Linear Algebra
-----------------------------------------------

Quantum chemistry, Hamiltonian simulation, and linear systems using :ref:`BlockEncoding` and quantum signal processing.

.. grid:: 1 1 2 3
    :gutter: 3

    .. grid-item-card:: Simulating the Hydrogen Molecule
        :img-top: ../../_static/hydrogen.png
        :img-alt: Hydrogen molecular orbital density plot
        :link: H2
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Simulate the quantum dynamics of molecular hydrogen from chemistry data.

        +++
        Chemistry · Dynamics

    .. grid-item-card:: Quantum Linear Algebra
        :img-top: ../../_static/BE_thumbnail.png
        :img-alt: Block encoding matrix syntax example
        :link: BE_tutorial/index
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Use block encodings as programming abstractions with a NumPy-like interface.

        +++
        BlockEncoding · GQSP

    .. grid-item-card:: Eigenstate Filtering with QSP
        :img-top: ../../_static/filtering_thumb_placeholder.png
        :img-alt: Gaussian eigenstate filter curve
        :link: GQSP_filtering
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Prepare ground states of lattice models using Gaussian filtering via GQSP.

        +++
        GQSP · Ground states

    .. grid-item-card:: Solving Linear Systems via HHL
        :img-top: ../../_static/HHL.png
        :img-alt: Linear system equation A|x> = |b>
        :link: HHL
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Solve systems of linear equations using hybrid workflows with Catalyst and Qrisp.

        +++
        HHL · Catalyst

    .. grid-item-card:: Dynamical Cooling
        :img-top: ../../_static/cooling.png
        :img-alt: Energy filter curve shifting toward the ground state
        :link: dynamical_cooling
        :link-type: doc
        :class-card: tutorial-card
        :class-img-top: tutorial-card-img
        :shadow: none

        Prepare Hamiltonian ground states with block encodings and dynamical cooling.

        +++
        BlockEncoding · Ground states


.. toctree::
   :maxdepth: 2
   :hidden:

   tutorial.ipynb
   Shor.ipynb
   TSP.ipynb
   QAOAtutorial/index
   QIROtutorial.ipynb
   CD.ipynb
   Sudoku.ipynb
   QMCItutorial.ipynb
   Jasp.ipynb
   CUDAQ.ipynb
   FT_compilation.ipynb
   BigInteger.ipynb
   JaspQAOAtutorial.ipynb
   H2.ipynb
   BE_tutorial/index
   GQSP_filtering.ipynb
   HHL.ipynb
   dynamical_cooling.ipynb

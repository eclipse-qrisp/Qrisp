.. _DevGuideGettingStarted:

Getting Started
===============

Welcome, and thank you for your interest in contributing to Qrisp!

This page walks you through setting up a local development environment and
verifying that everything works before you make any changes.

Environment setup
-----------------

Qrisp needs **Python 3.11 or later, up to and including Python 3.13**
(``>=3.11, <3.14``), so go ahead and set up a virtual environment with
``venv``, ``conda``, or whatever you normally use.

Supported platforms
^^^^^^^^^^^^^^^^^^^

Qrisp itself is pure Python, but some dependencies don't publish builds for
every platform. Environment markers in ``pyproject.toml`` skip those packages
automatically, so you don't have to install them by hand.

.. list-table::
   :header-rows: 1
   :widths: 18 18 64

   * - Platform
     - Status
     - Notes
   * - Linux
     - Supported
     - Full development environment.
   * - macOS (Apple chips)
     - Supported
     - M-series only. ``pennylane-catalyst`` is also available.
   * - Windows
     - Core library only
     - ``pyscf`` and ``pennylane-catalyst`` are unavailable, so some tests are
       skipped.
   * - macOS (Intel)
     - Not supported
     - ``jaxlib==0.7.1`` has no macOS ``x86_64`` wheel, so pip skips the
       ``jax``/``jaxlib`` requirements and ``import qrisp`` fails with
       ``ModuleNotFoundError``.

.. warning::
    We recommend developing on Linux or macOS with an Apple chip (M-series).
    Windows works for the core library, but many development dependencies
    (such as ``pyscf`` and ``pennylane-catalyst``) are not supported there.
    **pip skips those packages automatically**, and the affected tests are skipped
    too; see :ref:`DevGuideRunningTests`.

We recommend installing Qrisp in *editable* mode so that every change you make to the source is
reflected immediately without reinstalling:

.. code-block:: bash

    pip install -e .

For development you will also want the test and documentation dependencies:

.. code-block:: bash

    # Complete development environment
    pip install -e ".[all]"

If you only need the tests and docs, this is enough:

.. code-block:: bash

    pip install -e ".[dev,docs,xdsl]"

Optional dependency groups
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 15 55

   * - Group
     - What it installs
   * - ``dev``
     - Test runner, simulators, and chemistry (``pyscf``; skipped on Windows)
   * - ``docs``
     - Sphinx and related extensions for building the documentation
   * - ``qiskit``
     - Qiskit Aer simulator and IBM Quantum Runtime hardware
   * - ``iqm``
     - Client for IQM quantum hardware
   * - ``catalyst``
     - PennyLane Catalyst JIT compiler (Linux and M-series Macs only)
   * - ``xdsl``
     - xDSL compiler infrastructure
   * - ``aqt``
     - Client for AQT quantum hardware. Excluded from ``all``; its pytest
       plugin also needs ``pytest-httpx``.
   * - ``all``
     - Base install plus ``dev``, ``docs``, ``qiskit``, ``iqm``, ``catalyst``,
       and ``xdsl``. Unsuitable packages are skipped per platform.

Include the groups you need in brackets, either at install time or later:

.. code-block:: bash

    # Everything (base install plus every optional group)
    pip install -e ".[all]"

    # Or individual groups after the base install
    pip install -e ".[dev]"
    pip install -e ".[iqm]"

.. note::

    The quotes around the bracket expression are required in most shells (``zsh``, ``bash``, etc.)
    to prevent the shell from interpreting the square brackets.

Verify the installation
-----------------------

Confirm that Qrisp can be imported and reports the expected version:

.. code-block:: bash

    python -c "import qrisp; from importlib.metadata import version; print(version('qrisp'))"

.. _DevGuideRunningTests:

Running the test suite
----------------------

Before you change anything, try to get the existing test suite passing on your
machine. That gives you a clean baseline to compare against later.

**Linux**

.. code-block:: bash

    # Run the full suite (it currently takes up to ~1 hour)
    pytest tests/

**macOS**

.. code-block:: bash

    # Run the full suite (it currently takes up to ~1 hour)
    pytest tests/

If you're on an Intel Mac, you're out of luck: the pinned ``jaxlib==0.7.1``
has no macOS ``x86_64`` wheel, so JAX is not installed and Qrisp cannot run.
Use a Mac with an Apple chip (M-series) instead.

**Windows**

On Windows, ``pyscf`` and ``pennylane-catalyst`` aren't supported. The ``dev``
extra skips ``pyscf`` automatically, so the pyscf-based tests are deselected
below. The modules that need PennyLane or Catalyst are ignored:
``test_converter_qrisp_to_qml.py`` imports PennyLane at the top (and PennyLane
only comes in through the ``catalyst`` extra), while the two JAX modules call
Catalyst's ``qjit`` without checking whether Catalyst is installed:

.. code-block:: bash

    # --ignore skips a file entirely (import-time failures);
    # --deselect removes one collected test (lazy imports).
    # Run the full suite while skipping unsupported dependency tests
    pytest tests/ \
      --ignore=tests/interface_tests/test_converter_qrisp_to_qml.py \
      --ignore=tests/jax_tests/test_catalyst_interface.py \
      --ignore=tests/jax_tests/test_qubit_array_fusion.py \
      --deselect=tests/operators_tests/test_pyscf_interface.py::test_pyscf_interface \
      --deselect=tests/operators_tests/test_fermionic_to_qubit.py::test_hamiltonian_H2 \
      --deselect=tests/operators_tests/test_VQE_electronic_structure.py::test_vqe_electronic_structure_H2 \
      --deselect=tests/operators_tests/test_VQE_electronic_structure.py::test_jasp_vqe_electronic_structure_H2 \
      --deselect=tests/jax_tests/test_jasp_hamiltonian_simulation.py::test_jasp_hamiltonian_simulation_H2

    # Or use the Make target
    make test-windows

.. note::
    The catalyst ignores are split across test groups in CI: the two JAX
    modules belong to the core group, while ``test_converter_qrisp_to_qml.py``
    belongs to the algorithms-and-integrations group. See
    ``.github/workflows/qrisp_test_cross_platform.yml`` for the exact flags.

**Subsystem testing (All Platforms)**

.. code-block:: bash

    # Run only a specific subsystem — much faster during development
    pytest tests/circuit_tests/

    # Run a single file
    pytest tests/circuit_tests/test_quantum_circuit.py

If any tests fail *before* you have made changes, please open a GitHub issue
rather than working around the failure. Keep in mind that some tests are
stochastic (depending on random seeds, a test may fail in one run and pass in
another). If you see an isolated failure that disappears on a second run, try
running the test a few more times before concluding there is a bug.

.. note::

    The test suite is organised by subsystem and mirrors the layout of the
    source tree. See :ref:`WritingTests` for the full directory structure and
    guidance on adding new tests.

Next steps
----------

Once your environment is set up and the baseline tests pass, continue with the
rest of this guide:

- :ref:`DevGuideCodeQuality` — static analysis, style, and type annotations
- :ref:`WritingTests` — how to write and structure tests
- :ref:`DevGuideDocumentation` — building and checking the documentation
- :ref:`DevGuideIssuesPullRequests` — opening issues and pull requests, asking for help, and common mistakes to avoid

Further reading 
---------------

If you are completly new to open source development of scientific software, please give the resources below a read. 

* `pythonpackaging.info <https://pythonpackaging.info/>`_

    A guide covering current best practices for developing, publishing, and maintaining a scientific Python package.

* `Research Software Engineering with Python <https://third-bit.com/py-rse/>`_

    Full workflow of building reliable research software covering topics like Git, testing, automation, and project organization.

* `GitHub Docs – Creating a Pull Request <https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request>`_

    Proposing changes to a repository by opening a pull request, covering how to create one from a branch, add a description, and submit it for review.
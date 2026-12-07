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

Qrisp itself is pure Python and runs on Linux, macOS, and Windows. That said, a
few optional dependencies don't publish builds for every platform, so the
install command you want depends on the operating system you're on.

.. warning::
    We recommend developing on Linux or macOS. Windows is fine for the core
    library, but many development dependencies (such as ``pyscf`` and
    ``pennylane-catalyst``) are not supported there. If you do develop on
    Windows, expect to leave out a few extras and skip the tests that need them.

We recommend installing Qrisp in *editable* mode so that every change you make to the source is
reflected immediately without reinstalling:

.. code-block:: bash

    pip install -e .

For development you will also want the test and documentation dependencies.
Pick the command that matches your platform:

**Linux**

.. code-block:: bash

    # Complete development environment, including every optional extra
    pip install -e ".[all]"

**macOS**

.. code-block:: bash

    # Complete development environment, including every optional extra
    pip install -e ".[all]"

.. note::
    ``pennylane-catalyst`` only publishes macOS wheels for Macs with Apple
    chips (M-series, ``arm64``). If you're on an Intel Mac, install the extras
    without ``catalyst``:

    .. code-block:: bash

        pip install -e ".[qiskit,iqm,xdsl,docs,dev]"

**Windows**

.. code-block:: bash

    # Complete development environment supported on Windows
    pip install -e ".[all-windows]"

.. note::
    ``pyscf`` (which comes with ``dev``) and ``pennylane-catalyst`` (the
    ``catalyst`` extra) aren't supported on Windows. ``all-windows`` swaps
    ``dev-windows`` in for ``dev`` and leaves out ``catalyst``. If you only need
    the tests and docs, this is enough:

    .. code-block:: bash

        pip install -e ".[dev-windows,docs]"

Platform compatibility of optional dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Here's a quick rundown of which extras work where:

.. list-table::
   :header-rows: 1
   :widths: 20 10 15 10 45

   * - Group
     - Linux
     - macOS
     - Windows
     - What it installs
   * - ``dev``
     - Yes
     - Yes
     - No
     - Test runner, simulators, and chemistry (``pyscf``). Use ``dev-windows`` on Windows.
   * - ``dev-windows``
     - Yes
     - Yes
     - Yes
     - Same as ``dev`` but without ``pyscf``.
   * - ``docs``
     - Yes
     - Yes
     - Yes
     - Sphinx and related extensions for building the documentation.
   * - ``aqt``
     - Yes
     - Yes
     - Yes
     - Client for AQT quantum hardware. Excluded from ``all``; its pytest plugin
       also needs ``pytest-httpx``.
   * - ``qiskit``
     - Yes
     - Yes
     - Yes
     - Qiskit Aer simulator and IBM Quantum Runtime hardware.
   * - ``iqm``
     - Yes
     - Yes
     - Yes
     - Client for IQM quantum hardware.
   * - ``catalyst``
     - Yes
     - M-series Macs only
     - No
     - PennyLane Catalyst JIT compiler. No Windows wheels, and no Intel macOS wheel.
   * - ``xdsl``
     - Yes
     - Yes
     - Yes
     - xDSL compiler infrastructure.
   * - ``all``
     - Yes
     - M-series Macs only
     - No
     - Everything except ``aqt``: the base install plus ``dev``, ``docs``, and
       every backend/client/compiler extra. Inherits the ``catalyst`` limitations.
   * - ``all-windows``
     - Yes
     - Yes
     - Yes
     - Windows version of ``all``: ``dev-windows`` instead of ``dev``, and no
       ``catalyst``.

Include the groups you need in brackets, either at install time or later:

.. code-block:: bash

    # Everything (base install plus every optional group) (Linux/macOS)
    pip install -e ".[all]"

    # Everything that is supported on Windows
    pip install -e ".[all-windows]"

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

If you're on an Intel Mac, the ``catalyst`` extra won't install, so PennyLane
and Catalyst won't be available. Skip the modules that import them:

.. code-block:: bash

    pytest tests/ \
      --ignore=tests/interface_tests/test_converter_qrisp_to_qml.py \
      --ignore=tests/jax_tests/test_catalyst_interface.py \
      --ignore=tests/jax_tests/test_qubit_array_fusion.py

**Windows**

On Windows, ``pyscf`` and ``pennylane-catalyst`` aren't supported, so install
``dev-windows`` (which leaves out ``pyscf``) and skip the modules that need
PennyLane or Catalyst. ``test_converter_qrisp_to_qml.py`` imports PennyLane at
the top, and PennyLane only comes in through the ``catalyst`` extra. The two JAX
modules call Catalyst's ``qjit`` without checking whether Catalyst is
installed, so they need skipping too:

.. code-block:: bash

    # Run the full suite while ignoring unsupported dependency tests
    pytest tests/ --ignore=tests/interface_tests/test_converter_qrisp_to_qml.py --ignore=tests/jax_tests/test_catalyst_interface.py --ignore=tests/jax_tests/test_qubit_array_fusion.py

.. note::
    The ignores are split across test groups in CI: the two JAX modules belong
    to the core group, while ``test_converter_qrisp_to_qml.py`` belongs to the
    algorithms-and-integrations group. See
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
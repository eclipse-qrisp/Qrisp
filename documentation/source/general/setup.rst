.. _setup:

Setup
=====

Qrisp is written in pure Python, so you can install it straight from
`PyPI <https://pypi.org/project/qrisp/>`_ with pip. It runs on Linux, Windows,
and macOS on Apple chips (M-series), and supports Python 3.11 through 3.13
(``>=3.11, <3.14``).

.. note::
    Some dependencies don't support every platform:

    .. list-table::
       :header-rows: 1
       :widths: 18 18 64

       * - Platform
         - Status
         - Notes
       * - Linux
         - Supported
         - Full installation.
       * - macOS (Apple chips)
         - Supported
         - M-series only. ``pennylane-catalyst`` is also available.
       * - Windows
         - Core library only
         - ``pyscf`` and ``pennylane-catalyst`` are not supported.
       * - macOS (Intel chips)
         - Not supported
         - ``jaxlib==0.7.1`` has no macOS ``x86_64`` wheel.

    The ``all`` extra skips unsupported optional packages automatically. For
    details, see :ref:`DevGuideGettingStarted`.

Simply execute:

::

   pip install qrisp

Optional Qiskit integration (Qiskit Aer simulator and IBM Quantum Runtime) can
be installed with:

::

   pip install qrisp[qiskit]


Visit our :ref:`tutorial` page to get started with building your first algorithms!
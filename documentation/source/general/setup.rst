.. _setup:

Setup
=====

Qrisp is written in pure Python, so you can install it straight from
`PyPI <https://pypi.org/project/qrisp/>`_ with pip. It runs on Linux, Windows,
and macOS on Apple chips (M-series), and supports Python 3.11 through 3.13
(``>=3.11, <3.14``).

.. note::
    Some optional dependencies don't support every platform:

    - **Windows:** ``pyscf`` and ``pennylane-catalyst`` are not supported.
    - **macOS:** Intel Macs are not supported because the pinned
      ``jaxlib==0.7.1`` has no macOS ``x86_64`` wheel. Use a Mac with an Apple chip
      (M-series), where ``pennylane-catalyst`` is also available.

    The ``all`` extra skips unsupported optional packages automatically. For
    details, see :ref:`DevGuideGettingStarted`.

Simply execute:

::

   pip install qrisp


Visit our :ref:`tutorial` page to get started with building your first algorithms!
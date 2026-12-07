.. _setup:

Setup
=====

Qrisp is written in pure Python, so you can install it straight from
`PyPI <https://pypi.org/project/qrisp/>`_ with pip. It runs on Linux, macOS, and
Windows, and supports Python 3.11 through 3.13 (``>=3.11, <3.14``).

.. note::
    The core library works on all three platforms, but some optional
    dependencies don't. In particular, ``pyscf`` and ``pennylane-catalyst`` are
    not supported on Windows, and ``pennylane-catalyst`` on macOS requires a
    Mac with an Apple chip (M-series). The ``all`` extra skips these packages
    automatically when you install it. For details, see
    :ref:`DevGuideGettingStarted`.

Simply execute:

::

   pip install qrisp


Visit our :ref:`tutorial` page to get started with building your first algorithms!
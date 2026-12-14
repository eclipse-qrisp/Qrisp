.. _DevGuideDocumentation:

Documentation
=============

Qrisp's documentation is built with `Sphinx <https://www.sphinx-doc.org/>`_
and hosted at `qrisp.eu <https://www.qrisp.eu>`_. Contributions that add or
modify public functionality should include corresponding documentation updates.

Building the docs locally
--------------------------

All documentation source files live under ``documentation/source/``. To build
and preview them, follow the steps for your operating system. On every
operating system, run these commands inside the virtual environment you set up
in :ref:`DevGuideGettingStarted`, so the docs dependencies stay isolated from
your system Python.

Linux
^^^^^

.. code-block:: bash

    # From the repository root
    cd documentation

    # One-shot build — output lands in documentation/build/html/
    make html

Windows
^^^^^^^

The build needs `Pandoc <https://pandoc.org/>`_ to convert the Jupyter
notebooks in the documentation. Install it once with ``winget``:

.. code-block:: powershell

    winget install --id JohnMacFarlane.Pandoc

Open a new terminal afterwards so that ``pandoc`` is on your ``PATH``. Then
reactivate the virtual environment, install the requirements, 
and build the docs with the ``make.bat`` script:

.. code-block:: powershell

    # From the repository root
    cd documentation
    pip install --no-deps -r requirements-cudaq.txt

    # One-shot build — output lands in documentation\build\html\
    .\make.bat html

Open ``documentation/build/html/index.html`` in your browser to inspect the
result. Always verify that pages render correctly before submitting a pull
request — formatting that looks fine in raw reStructuredText may not render
well in Sphinx.

Docstrings
----------

Public functions and classes should have docstrings that use section headers
separated by dashes (``Parameters``, ``Returns``, ``Examples``, etc.),
following the `NumPy docstring style <https://numpydoc.readthedocs.io/en/latest/format.html>`_.
This is the pattern already used in the existing codebase.

Linking to other pages
----------------------

In reStructuredText documents, internal links must use Sphinx roles so that
they are validated during the build and by the scheduled link check:

- ``:doc:`` links to another document.
- ``:ref:`` links to a label. Labels are case-insensitive, so use the
  lowercase form in directives such as sphinx-design cards.
- Clickable images and cards should use the sphinx-design ``:link:`` option
  with ``:link-type: doc`` (or ``:link-type: ref`` when the target document
  path contains spaces) instead of an image ``:target:`` or a raw anchor.

Markdown cells in Jupyter notebooks cannot use Sphinx roles. Link to other
source documents with a path relative to the notebook that ends in ``.rst``
for reference pages or ``.ipynb`` for notebooks (URL-encode spaces as ``%20``).
The link checker validates these paths too:

.. code-block:: markdown

    [QuantumFloat](../../reference/Quantum%20Types/QuantumFloat.rst)

For example:

.. code-block:: rst

    See :doc:`Contributing Guide </reference/Development Guide/index>`
    and :ref:`quantumfloat`.

Do not hardcode generated ``*.html`` paths such as
``general/tutorial/Shor.html``, and do not write internal links as raw HTML
``<a href="...html">``. Those point at build output rather than source, so the
link checker cannot verify them and they silently rot when pages are renamed.

Checklist for documentation contributions:

- All docstring ``Examples`` blocks execute correctly.
- New pages are registered in the appropriate ``index.rst`` ``toctree``.
- Internal links use Sphinx roles (or relative ``.rst``/``.ipynb`` paths in
  notebook Markdown), not hardcoded ``*.html`` paths or raw anchors.
- Cross-references (e.g., ``:ref:`QuantumFloat```) resolve without warnings.
- The build produces zero new Sphinx warnings.

Useful references
-----------------

- Sphinx documentation: https://www.sphinx-doc.org/
- NumPy docstring style: https://numpydoc.readthedocs.io/en/latest/format.html
- Google docstring style: https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings
- reStructuredText primer: https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html

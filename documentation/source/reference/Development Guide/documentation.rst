.. _DevGuideDocumentation:

Documentation
=============

Qrisp's documentation is built with `Sphinx <https://www.sphinx-doc.org/>`_
and hosted at `qrisp.eu <https://www.qrisp.eu>`_. Contributions that add or
modify public functionality should include corresponding documentation updates.

Building the docs locally
--------------------------

All documentation source files live under ``documentation/source/``. To build
and preview them:

.. code-block:: bash

    # From the repository root
    cd documentation

    # One-shot build — output lands in documentation/build/html/
    make html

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

Citing references
-----------------

Scientific papers are stored in ``documentation/source/references.bib`` and
rendered with ``sphinxcontrib-bibtex``. Entries are organized alphabetically by
citation key. Add the paper to ``references.bib`` in the right place (reuse an
existing entry instead of duplicating it), then cite it with a Sphinx role:

- ``:cite:t:`key``` produces a textual citation such as "Seidel et al. [1]".
- ``:cite:p:`key``` produces a parenthetical citation such as "[1]".

RST pages
^^^^^^^^^

In RST pages, cite papers with ``:cite:t:`` or ``:cite:p:`` and include a
References section at the end of the page:

.. code-block:: rst

    **References**

    .. bibliography::
       :filter: docname in docnames

The ``:filter:`` option limits the reference list to entries cited on that
page.

Docstrings
^^^^^^^^^^

Docstrings are parsed as reStructuredText, so the same ``:cite:t:`` and
``:cite:p:`` roles work in docstrings. Ensure that the RST page rendering the
docstring has a References section with the bibliography directive above so
the cited entries appear alongside the generated API documentation.

Tutorials
^^^^^^^^^

Citations in tutorial notebooks are currently a work in progress. They depend
on `issue #558 <https://github.com/eclipse-qrisp/Qrisp/issues/558>`_ being
resolved first, so do not add tutorial citations until the notebook workflow is
agreed.

Checklist for documentation contributions:

- All docstring ``Examples`` blocks execute correctly.
- New pages are registered in the appropriate ``index.rst`` ``toctree``.
- Internal links use Sphinx roles (or relative ``.rst``/``.ipynb`` paths in
  notebook Markdown), not hardcoded ``*.html`` paths or raw anchors.
- Cross-references (e.g., ``:ref:`QuantumFloat```) resolve without warnings.
- Paper citations use ``:cite:`` roles, and pages with citations include a References section.
- The build produces zero new Sphinx warnings.

Useful references
-----------------

- Sphinx documentation: https://www.sphinx-doc.org/
- NumPy docstring style: https://numpydoc.readthedocs.io/en/latest/format.html
- Google docstring style: https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings
- reStructuredText primer: https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html
- sphinxcontrib-bibtex: https://sphinxcontrib-bibtex.readthedocs.io/

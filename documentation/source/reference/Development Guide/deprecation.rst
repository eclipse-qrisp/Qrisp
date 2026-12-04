.. _DevGuideDeprecation:

Deprecation Guide
=================

Sometimes a public API has to change in a way that would break existing user
code. Rather than removing it immediately, Qrisp *deprecates* the old feature:
it keeps working, but warns users and gives them time to switch to the
replacement. This page describes the cycle, the warning to emit, the
documentation to add, and how to test it.

The deprecation cycle
---------------------

A feature is supported for one full release after it is deprecated and is
removed in the release after that:

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Version
     - Status of the feature
   * - ``v0.0.a``
     - Deprecated. It still works but emits a warning naming the replacement
       and the removal version.
   * - ``v0.0.a+1``
     - Still works. The warning remains.
   * - ``v0.0.a+2``
     - Removed. Using it now fails.

For example, a feature deprecated in Qrisp 0.10 keeps working in 0.11 and is
removed in 0.12. This gives users at least one release in which their code
runs with a warning before it stops working.

Deprecating a feature is preferable to changing its behaviour silently. If a
change is unavoidable and cannot go through this cycle, it is a breaking
change and must be agreed with the maintainers first (see
:ref:`DevGuideCodeQuality`).

Emitting the warning
--------------------

Use Python's :mod:`warnings` module with Qrisp's own warning class,
:class:`QrispDeprecationWarning <qrisp.misc.exceptions.QrispDeprecationWarning>`.
Pass ``stacklevel=2`` so the warning points at the caller's code rather than at
the Qrisp source file:

.. code-block:: python

    import warnings

    from qrisp.misc.exceptions import QrispDeprecationWarning


    def new_api(...):
        ...


    def old_api(...):
        warnings.warn(
            "'old_api' is deprecated and will be removed in v0.12. "
            "Use 'new_api' instead.",
            QrispDeprecationWarning,
            stacklevel=2,
        )
        return new_api(...)

The message should be a single, standard sentence that names:

- the old feature,
- the replacement,
- the version in which the old feature will be removed.

Write the removal version explicitly (``v0.12``), not vaguely (``a future
release``), so users and maintainers both know when the removal is due. If the
replacement is not a one-to-one rename, briefly explain the migration in the
docstring instead of trying to fit it into the warning.

.. note::

    :class:`QrispDeprecationWarning <qrisp.misc.exceptions.QrispDeprecationWarning>`
    is a subclass of :class:`UserWarning`, not of Python's built-in
    :class:`DeprecationWarning`. Use the Qrisp class so that users and tests can
    filter Qrisp deprecations specifically.

Changing behaviour
------------------

A deprecation may also cover a change that is not a plain rename, such as a
renamed argument or a changed default. In that case:

- Keep the old spelling working for the deprecation cycle.
- Translate the old spelling into the new one internally.
- Emit the warning only when the old spelling is actually used.

For a renamed keyword argument, warn only if the old name was passed:

.. code-block:: python

    def run(precision=None, *, atol=None):
        if precision is not None:
            warnings.warn(
                "'precision' is deprecated and will be removed in v0.12. "
                "Use 'atol' instead.",
                QrispDeprecationWarning,
                stacklevel=2,
            )
            atol = precision
        ...

Documentation
-------------

Every deprecation needs to be visible in three places.

**Docstring.** Add a ``.. deprecated::`` directive at the top of the docstring.
State the replacement and the removal version, and link to the new API where
possible:

.. code-block:: python

    def old_api(...):
        """Do the thing.

        .. deprecated:: 0.10

            ``old_api`` is deprecated and will be removed in Qrisp v0.12.
            Use :func:`new_api <qrisp.new_api>` instead. Calling ``old_api``
            emits a
            :class:`QrispDeprecationWarning <qrisp.misc.exceptions.QrispDeprecationWarning>`.

        Parameters
        ----------
        ...
        """

**Changelog.** Add an entry to the development changelog in
``documentation/source/general/changelog/changelog-dev.rst``. Record the
deprecation under ``Compatibility`` (or ``API Changes``) and link the pull
request, following the style of the existing entries. Mention the replacement
and the promised removal version.

**Removal.** When the feature is actually removed, add a second changelog
entry in the same release section. This tells users that the removal has
happened and points at the migration path. Do not silently drop the old entry
from the changelog.

Testing the warning
-------------------

Check that the warning is emitted with ``pytest.warns``. Match part of the
message so the test also confirms that the replacement and removal version are
mentioned:

.. code-block:: python

    import pytest

    from qrisp.misc.exceptions import QrispDeprecationWarning


    def test_old_api_deprecation_warning():
        with pytest.warns(QrispDeprecationWarning, match="old_api.*v0.12"):
            old_api(...)

If the old feature is used by other tests, filter the warning there rather
than letting it leak into unrelated output:

.. code-block:: python

    import warnings

    from qrisp.misc.exceptions import QrispDeprecationWarning

    warnings.simplefilter("ignore", QrispDeprecationWarning)

Finally, make sure the replacement's tests still pass without any deprecation
warning. This keeps the new API clean and confirms that the old code path is
only reached when the deprecated feature is used. See :ref:`WritingTests` for
the general testing conventions.

Checklist
---------

Before opening a pull request that deprecates something:

- The old feature still works and the new one is documented.
- ``QrispDeprecationWarning`` is emitted with ``stacklevel=2``.
- The message names the replacement and the removal version.
- A ``.. deprecated::`` directive is in the docstring.
- The deprecation is in the development changelog.
- A ``pytest.warns`` test covers the warning.
- An issue to remove the feature has been opened and added to the milestone
  for the removal release (``v0.0.a+2``, e.g. the 0.12 milestone for a feature
  deprecated in 0.10). Link this issue in the deprecation's pull request and
  changelog entry so the removal is not forgotten.
- The removal is scheduled for one release after the deprecation.

Useful references
-----------------

- NumPy NEP 23 — Backwards compatibility: https://numpy.org/neps/nep-0023-backwards-compatibility.html
- pandas version policy: https://pandas.pydata.org/docs/development/policies.html
- Python PEP 387 — Backwards Compatibility Policy: https://peps.python.org/pep-0387/
- Sphinx ``deprecated`` directive: https://www.sphinx-doc.org/en/master/usage/domains/python.html#directive-deprecated
- Python ``warnings`` module: https://docs.python.org/3/library/warnings.html

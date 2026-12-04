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

Deprecating a feature is preferable to changing its behavior silently. If a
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
docstring instead of trying to fit it into the warning (see
:ref:`the docstring guidance <DevGuideDeprecationDocstring>`).

.. note::

    :class:`QrispDeprecationWarning <qrisp.misc.exceptions.QrispDeprecationWarning>`
    is a subclass of :class:`UserWarning`, not of Python's built-in
    :class:`DeprecationWarning`. Use the Qrisp class so that users and tests can
    filter Qrisp deprecations specifically.

The example uses ``stacklevel=2`` because the warning is raised in the function
the user called, so Python points the warning at the caller's line. If you raise
the warning inside a **helper**, the count starts at the **helper**, and the user
sees a Qrisp line instead of their own. Add one for each extra function between
the user and ``warnings.warn``. **A helper called by a public function usually
needs** ``stacklevel=3``. The easiest fix is to raise the warning in the public
function itself.

Warn once per call
------------------

If a deprecated function calls another deprecated function, the user gets two
warnings for a single call. That is noisy and makes tests harder to write. Warn
only at the public entry point, and let the internal steps call private
functions that do not warn.

Changing behavior
------------------

A deprecation may also cover a change that is not a plain rename, such as a
renamed argument or a changed default. In that case:

- Keep the old spelling working for the deprecation cycle.
- Translate the old spelling into the new one internally.
- Emit the warning only when the old spelling is actually used. For a changed
  default, that means only when the argument is omitted.

For a renamed keyword argument, warn whenever the old name was passed, even
with a value like ``None``. Use a placeholder default so an omitted argument
looks different from an explicit one, and reject calls that pass both names:

.. code-block:: python

    _NO_VALUE = object()  # stands for "the caller did not pass this argument"


    def run(precision=_NO_VALUE, *, atol=_NO_VALUE):
        if precision is not _NO_VALUE and atol is not _NO_VALUE:
            raise ValueError("Pass only one of precision or atol.")
        if precision is not _NO_VALUE:
            warnings.warn(
                "'precision' is deprecated and will be removed in v0.12. "
                "Use 'atol' instead.",
                QrispDeprecationWarning,
                stacklevel=2,
            )
            atol = precision
        if atol is _NO_VALUE:
            atol = None  # the real default
        ...

Changing a default is trickier, so it helps to see the problem first. Suppose
the function currently looks like this:

.. code-block:: python

    def run(atol=0.01):  # old default
        ...

You want the default to become ``0.001``. You cannot just write
``def run(atol=0.001)``: everyone who calls ``run()`` would silently get the new
value. But keeping ``atol=0.01`` does not help either, because then ``run()``
and ``run(0.01)`` look exactly the same, and you don't know whether to warn.

The fix is to make the default a value that no user would ever pass. ``object()``
creates a brand-new object, and nothing else is that same object. Use it as the
default and check for it:

.. code-block:: python

    _NO_VALUE = object()  # stands for "the caller did not pass atol"


    def run(atol=_NO_VALUE):
        if atol is _NO_VALUE:
            # The caller left it out: keep the old default and warn.
            warnings.warn(
                "The default tolerance will change from 0.01 to 0.001 in v0.12. "
                "Pass atol explicitly to keep the current behavior.",
                QrispDeprecationWarning,
                stacklevel=2,
            )
            atol = 0.01  # old default
        # Otherwise the caller passed a value, so use it as it is.

The ``is`` operator asks "is this the exact same object?". Since ``_NO_VALUE`` is unique,
``atol is _NO_VALUE`` is true only when the caller skipped ``atol``. If they
pass anything, even ``None`` or ``0.01``, it is not that object, so no warning
is shown.

After the deprecation cycle, delete the placeholder and the warning, and write
the new default directly:

.. code-block:: python

    def run(atol=0.001):  # new default
        ...

Documentation
-------------

Every deprecation needs to be visible in three places.

.. _DevGuideDeprecationDocstring:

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
        with pytest.warns(
            QrispDeprecationWarning, match="old_api.*v0.12.*new_api"
        ):
            old_api(...)

If the old feature is used by other tests, silence the warning there rather
than letting it leak into unrelated output. The easiest way is to mark just
those tests:

.. code-block:: python

    import pytest


    @pytest.mark.filterwarnings(
        "ignore::qrisp.misc.exceptions.QrispDeprecationWarning"
    )
    def test_something_that_uses_old_api():
        ...

Avoid a module-level ``warnings.simplefilter("ignore", ...)``. It turns the
warning off for the whole file, so a real unhandled deprecation can sneak by.

Finally, make sure the replacement's tests still pass without any deprecation
warning. Turn the warning into an error for that check so a stray warning fails
the test:

.. code-block:: python

    import warnings

    from qrisp.misc.exceptions import QrispDeprecationWarning


    def test_new_api_has_no_deprecation_warning():
        with warnings.catch_warnings():
            warnings.simplefilter("error", QrispDeprecationWarning)
            new_api(...)

This keeps the new API clean and confirms that the old code path is only
reached when the deprecated feature is used. See :ref:`WritingTests` for the
general testing conventions.

Checklist
---------

Before opening a pull request that deprecates something:

- The old feature still works and the new one is documented.
- ``QrispDeprecationWarning`` is emitted once, with a ``stacklevel`` that
  points at the user's code.
- The message names the replacement and the removal version.
- A ``.. deprecated::`` directive is in the docstring.
- The deprecation is in the development changelog.
- A ``pytest.warns`` test covers the warning.
- An issue to remove the feature has been opened and added to the milestone
  for the removal release (``v0.0.a+2``, e.g. the 0.12 milestone for a feature
  deprecated in 0.10). Link this issue in the deprecation's pull request and
  changelog entry so the removal is not forgotten.
- The removal is scheduled for two releases after the deprecation.

Useful references
-----------------

These are the tooling docs for the steps above:

- Sphinx ``deprecated`` directive: https://www.sphinx-doc.org/en/master/usage/domains/python.html#directive-deprecated
- Python ``warnings`` module: https://docs.python.org/3/library/warnings.html

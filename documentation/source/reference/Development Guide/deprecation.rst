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
   * - ``v0.a``
     - Deprecated. It still works but emits a warning naming the replacement
       and the removal version.
   * - ``v0.(a+1)``
     - Still works. The warning remains.
   * - ``v0.(a+2)``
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

Use Qrisp's public deprecation helper, :func:`~qrisp.warn_deprecated`. It emits
a :class:`QrispDeprecationWarning <qrisp.misc.exceptions.QrispDeprecationWarning>`
with the standard wording and computes the removal version, which is two minor
releases after the version that deprecates the feature:

.. code-block:: python

    from qrisp import warn_deprecated


    def new_api(...):
        ...


    def old_api(...):
        warn_deprecated("old_api", "new_api", deprecated_in="0.10")
        return new_api(...)

This emits:

.. code-block:: text

    'old_api' is deprecated and will be removed in v0.12. Use 'new_api' instead.

``deprecated_in`` is the release that introduces the deprecation.
:func:`~qrisp.removal_version` adds two to its minor version, so the warning
never hardcodes the removal version. Do not derive it from the running version
(``qrisp.__version__``): the removal version is fixed when the deprecation
ships, and computing it at runtime would announce a different removal version
in every subsequent release.

Different kinds of deprecations use different helpers so the wording stays
consistent. Each takes ``deprecated_in`` and computes the removal version
itself; the examples are in :ref:`the section on changing behavior
<DevGuideDeprecationChangingBehavior>`.

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Kind of deprecation
     - Helper
   * - Deprecated feature
     - :func:`~qrisp.warn_deprecated`
   * - Renamed argument
     - :func:`~qrisp.warn_renamed_argument`
   * - Changed default
     - :func:`~qrisp.warn_changed_default`

The message should be a single, standard sentence that names:

- the old feature,
- the replacement,
- the version in which the old feature will be removed.

If the replacement is not a one-to-one rename, pass ``detail`` with a brief
migration hint instead of trying to fit it into the standard sentence (see
:ref:`the docstring guidance <DevGuideDeprecationDocstring>`):

.. code-block:: python

    warn_deprecated(
        "The QCLA adder (qcla)",
        deprecated_in="0.10",
        detail=(
            "Removing it is part of the plan to introduce a new quantum adder "
            "interface."
        ),
    )

.. note::

    :class:`QrispDeprecationWarning <qrisp.misc.exceptions.QrispDeprecationWarning>`
    is a subclass of :class:`UserWarning`, not of Python's built-in
    :class:`DeprecationWarning`. Use the Qrisp class so that users and tests can
    filter Qrisp deprecations specifically.

``stacklevel`` controls which line the warning points to. Think of it as the
number of frames Python looks up: ``1`` points at the line that calls the
helper, ``2`` points at the code that called that function, and so on.

The default is ``stacklevel=2``, so the warning points at the code that called
the public function, which is what users should see. Follow these rules:

- Raise the warning in the public function the user called, and keep the default.
- If the warning is raised in an internal helper, add one for each extra function
  between the user and that helper. A helper called from a public function
  usually needs ``stacklevel=3``.

If the warning points at a Qrisp source line instead of the user's code, the
value is one too low. Raising the warning in the public function avoids the
problem entirely.

Warn once per call
------------------

A single user call can reach more than one deprecated function. If both emit a
warning, the user sees two warnings for one call, which is noisy and makes tests
harder to write.

The usual fix is to warn only at the public entry point and let internal steps
call private helpers that do not warn. This removes duplicates that cross a
public/private boundary. It cannot remove duplicates when two **public** API
functions call each other, because each is a legitimate entry point and should
warn when called directly:

.. code-block:: python

    def old_a(...):
        warn_deprecated("old_a", "new_a", deprecated_in="0.10")
        return old_b(...)  # old_b warns too: two warnings are acceptable


    def old_b(...):
        warn_deprecated("old_b", "new_b", deprecated_in="0.10")

In that case, accept the duplicate. Two warnings are better than none for a user
who called the nested function directly. This is the one situation where
breaking the "warn once per call" rule is fine.

Do not try to suppress these duplicates by overriding ``warnings.showwarning``
and tracking stack depth. That state is global, fragile, and hard to test, and
it can hide a warning the user should see. If a test triggers an accepted
duplicate, match the warning you care about with ``pytest.warns`` and ignore the
other as needed.

.. _DevGuideDeprecationChangingBehavior:

Changing behavior
-----------------

A deprecation can also cover a change to a function's arguments, such as a
renamed argument or a changed default. In that case:

- Keep the old spelling working for the deprecation cycle.
- Translate the old spelling into the new one internally.
- Emit the warning only when the old spelling is actually used. For a changed
  default, that means only when the argument is omitted.

Both cases need to know whether the caller passed an argument or left it out.
A normal default such as ``None`` cannot tell: inside the function, ``run()``
and ``run(atol=None)`` look the same. Use a placeholder default instead, one
that no caller can pass by accident:

.. code-block:: python

    _NO_VALUE = object()  # means "the caller did not pass this argument"

    _OLD_DEFAULT = 0.01
    _NEW_DEFAULT = 0.001
    _DEPRECATED_IN = "0.10"

``object()`` creates a new object that is equal only to itself, so
``atol is _NO_VALUE`` is true only when the caller left ``atol`` out. Any value
the caller passes, even ``None``, is a different object. Because the signature
now shows the placeholder instead of the real default, state the real default
in the docstring.

Keep the values in named constants and let the type-specific warning helpers
build the message. The helpers take ``deprecated_in`` and compute the removal
version from it, so the examples below never repeat the version or the numbers
by hand.

**Renamed argument.** Suppose ``precision`` is renamed to ``atol`` and the
default stays ``0.01``. Warn whenever ``precision`` is passed, and reject calls
that pass both names:

.. code-block:: python

    def run(precision=_NO_VALUE, atol=_NO_VALUE):
        if precision is not _NO_VALUE:
            if atol is not _NO_VALUE:
                raise ValueError("Pass only one of 'precision' or 'atol'.")
            warn_renamed_argument("precision", "atol", deprecated_in=_DEPRECATED_IN)
            atol = precision
        if atol is _NO_VALUE:
            atol = _OLD_DEFAULT  # the real default
        ...

**Changed default.** Suppose the default of ``atol`` changes from
``_OLD_DEFAULT`` to ``_NEW_DEFAULT``. You cannot just write
``def run(atol=_NEW_DEFAULT)``, because everyone who calls ``run()`` would
silently get the new value. Keep the old default for now and warn when ``atol``
is left out:

.. code-block:: python

    def run(atol=_NO_VALUE):
        if atol is _NO_VALUE:
            warn_changed_default(
                "atol", _OLD_DEFAULT, _NEW_DEFAULT, deprecated_in=_DEPRECATED_IN
            )
            atol = _OLD_DEFAULT  # old default, kept until the removal release
        ...

**After the cycle**, delete the placeholder and the warning, and write the
final signature directly: ``def run(atol=_OLD_DEFAULT)`` for the renamed
argument, ``def run(atol=_NEW_DEFAULT)`` for the changed default.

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
from the changelog. Also delete the deprecation warning, the ``pytest.warns``
test added for it, and any other tests that only exercise the removed feature,
so the suite does not keep testing code that no longer exists.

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
than letting it leak into unrelated output. Choose the narrowest filter that
works. For a test that deliberately exercises the deprecated feature, mark only
that test:

.. code-block:: python

    import pytest


    @pytest.mark.filterwarnings(
        "ignore::qrisp.misc.exceptions.QrispDeprecationWarning"
    )
    def test_something_that_uses_old_api():
        ...

A module-level ``warnings.simplefilter("ignore", ...)`` is sometimes tempting:
a module that tests a deprecated feature can produce many warnings. It is
acceptable only when the whole module is dedicated to that deprecated feature
and every warning in it is expected. Keep such a filter clearly marked and
remove it together with the feature.

Avoid a module-level ignore in ordinary test modules. It can hide an indirect
deprecation, for example when a test for ``A`` calls a deprecated ``B``. That
warning is useful: it shows that ``A`` should be migrated before ``B`` is
removed. Prefer per-test filtering so new indirect deprecations still surface.

A workable policy is to allow file-wide ignores only in modules dedicated to a
deprecated feature and require inline ignores elsewhere. A lint check in CI can
help keep that exception rare and explicit.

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
reached when the deprecated feature is used. When the feature is removed, delete
its tests as well: the deprecation-warning test, any module-level filter, and
any other test that only exercises the removed feature. See :ref:`WritingTests`
for the general testing conventions.

Checklist
---------

Before opening a pull request that deprecates something:

- The old feature still works and the new one is documented.
- ``QrispDeprecationWarning`` is emitted once per entry point (two public APIs
  calling each other may each warn), with a ``stacklevel`` that points at the
  user's code.
- The message names the replacement and the removal version.
- A ``.. deprecated::`` directive is in the docstring.
- The deprecation is in the development changelog.
- A ``pytest.warns`` test covers the warning.
- Warning filters are per-test, or module-wide only in modules dedicated to the
  deprecated feature.
- An issue to remove the feature has been opened and added to the milestone
  for the removal release (``v0.(a+2)``, e.g. the 0.12 milestone for a feature
  deprecated in 0.10). Link this issue in the deprecation's pull request and
  changelog entry so the removal is not forgotten.
- The removal is scheduled for two releases after the deprecation.
- When the feature is removed, delete its tests as well: the ``pytest.warns``
  test for the deprecation and any other tests that only exercise the removed
  feature.

Deprecation helper API
----------------------

The helpers are public and can be imported directly from :mod:`qrisp`.

.. currentmodule:: qrisp

.. autofunction:: warn_deprecated

.. autofunction:: warn_renamed_argument

.. autofunction:: warn_changed_default

.. autofunction:: removal_version

Useful references
-----------------

These are the tooling docs for the steps above:

- Sphinx ``deprecated`` directive: https://www.sphinx-doc.org/en/master/usage/domains/python.html#directive-deprecated
- Python ``warnings`` module: https://docs.python.org/3/library/warnings.html

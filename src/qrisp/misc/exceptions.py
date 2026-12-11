# ********************************************************************************
# * Copyright (c) 2026 the Qrisp authors
# *
# * This program and the accompanying materials are made available under the
# * terms of the Eclipse Public License 2.0 which is available at
# * http://www.eclipse.org/legal/epl-2.0.
# *
# * This Source Code may also be made available under the following Secondary
# * Licenses when the conditions for such availability set forth in the Eclipse
# * Public License, v. 2.0 are satisfied: GNU General Public License, version 2
# * with the GNU Classpath Exception which is
# * available at https://www.gnu.org/software/classpath/license.html.
# *
# * SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
# ********************************************************************************

"""This module defines exceptions used in Qrisp."""

import warnings


class QrispDeprecationWarning(UserWarning):
    """Warning for deprecated features in Qrisp."""


def removal_version(deprecated_in: str, offset: int = 2) -> str:
    """Return the version in which a feature deprecated in ``deprecated_in`` is removed.

    Parameters
    ----------
    deprecated_in : str
        The Qrisp release that deprecates the feature, e.g. ``"0.10"``.
    offset : int, optional
        The number of minor releases the feature stays available. The default is 2.

    Returns
    -------
    str
        The removal version without a leading ``v``, e.g. ``"0.12"``.

    """
    major, minor = (int(part) for part in deprecated_in.split(".")[:2])
    return f"{major}.{minor + offset}"


def _emit(message: str, stacklevel: int) -> None:
    """Emit ``message`` as a :class:`QrispDeprecationWarning`."""
    warnings.warn(
        message,
        QrispDeprecationWarning,
        stacklevel=stacklevel + 1,
    )


def warn_deprecated(
    old: str,
    replacement: str | None = None,
    *,
    deprecated_in: str,
    stacklevel: int = 2,
    detail: str | None = None,
) -> None:
    """Emit a consistently formatted :class:`QrispDeprecationWarning`.

    Parameters
    ----------
    old : str
        Name of the deprecated feature.
    replacement : str, optional
        Name of the feature that replaces ``old``. If omitted, the message only
        announces the removal.
    deprecated_in : str
        The Qrisp release that deprecates the feature, e.g. ``"0.10"``. The
        removal version is computed as two minor releases later.
    stacklevel : int, optional
        The ``stacklevel`` of the caller, as if it had called :func:`warnings.warn`
        directly. The default is 2, which points at the caller of the function
        that emits the warning. Use 3 when this helper is called from another
        helper.
    detail : str, optional
        Extra migration details appended to the standard sentence.

    """
    message = f"'{old}' is deprecated and will be removed in v{removal_version(deprecated_in)}."
    if replacement is not None:
        message += f" Use '{replacement}' instead."
    if detail is not None:
        message += f" {detail}"
    _emit(message, stacklevel)


def warn_renamed_argument(
    old: str,
    new: str,
    *,
    deprecated_in: str,
    stacklevel: int = 2,
) -> None:
    """Emit a warning for an argument that is renamed to ``new``.

    The removal version is computed from ``deprecated_in``, so call sites never
    hardcode it.

    Parameters
    ----------
    old : str
        The old argument name.
    new : str
        The new argument name.
    deprecated_in : str
        The Qrisp release that deprecates the argument, e.g. ``"0.10"``.
    stacklevel : int, optional
        The ``stacklevel`` of the caller, as if it had called :func:`warnings.warn`
        directly. The default is 2. Use 3 when this helper is called from another
        helper.

    """
    message = (
        f"The '{old}' argument is deprecated and will be removed in "
        f"v{removal_version(deprecated_in)}. Use '{new}' instead."
    )
    _emit(message, stacklevel)


def warn_changed_default(
    argument: str,
    old_default: object,
    new_default: object,
    *,
    deprecated_in: str,
    stacklevel: int = 2,
) -> None:
    """Emit a warning for an argument whose default value will change.

    The removal version is computed from ``deprecated_in``, so call sites never
    hardcode it.

    Parameters
    ----------
    argument : str
        The argument whose default changes.
    old_default : object
        The default value kept for the current deprecation cycle.
    new_default : object
        The default value that will take effect after the deprecation cycle.
    deprecated_in : str
        The Qrisp release that deprecates the current default, e.g. ``"0.10"``.
    stacklevel : int, optional
        The ``stacklevel`` of the caller, as if it had called :func:`warnings.warn`
        directly. The default is 2. Use 3 when this helper is called from another
        helper.

    """
    message = (
        f"The default of '{argument}' will change from {old_default!r} to "
        f"{new_default!r} in v{removal_version(deprecated_in)}. "
        f"Pass {argument}={old_default!r} to keep the current behavior."
    )
    _emit(message, stacklevel)

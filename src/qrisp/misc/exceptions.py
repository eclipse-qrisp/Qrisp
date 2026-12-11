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
    message = (
        f"'{old}' is deprecated and will be removed in "
        f"v{removal_version(deprecated_in)}."
    )
    if replacement is not None:
        message += f" Use '{replacement}' instead."
    if detail is not None:
        message += f" {detail}"
    warnings.warn(
        message,
        QrispDeprecationWarning,
        stacklevel=stacklevel + 1,
    )

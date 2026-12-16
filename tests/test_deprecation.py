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

"""Tests the shared deprecation warning helpers."""

import warnings

import pytest

from qrisp.misc.exceptions import (
    QrispDeprecationWarning,
    removal_version,
    warn_changed_default,
    warn_deprecated,
    warn_renamed_argument,
)


@pytest.mark.parametrize(
    ("deprecated_in", "offset", "expected"),
    [
        ("0.10", 2, "0.12"),
        ("0.9", 2, "0.11"),
        ("1.0", 2, "1.2"),
        ("0.9.10", 2, "0.11"),
        ("0.10", 3, "0.13"),
    ],
)
def test_removal_version(deprecated_in, offset, expected):
    """The removal version is computed from the deprecation version and offset."""
    assert removal_version(deprecated_in, offset=offset) == expected


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        (
            {"replacement": "new_api"},
            r"'old_api' is deprecated and will be removed in v0\.12\. "
            r"Use 'new_api' instead\.",
        ),
        (
            {"detail": "No replacement yet."},
            r"'old_api' is deprecated and will be removed in v0\.12\. "
            r"No replacement yet\.",
        ),
    ],
)
def test_warn_deprecated_message(kwargs, pattern):
    """The helper emits the standard sentence and appends optional details."""
    with pytest.warns(QrispDeprecationWarning, match=pattern):
        warn_deprecated("old_api", deprecated_in="0.10", **kwargs)


@pytest.mark.parametrize(
    ("helper", "args", "pattern"),
    [
        (
            warn_renamed_argument,
            ("precision", "atol"),
            r"The 'precision' argument is deprecated and will be removed in "
            r"v0\.12\. Use 'atol' instead\.",
        ),
        (
            warn_changed_default,
            ("atol", 0.01, 0.001),
            r"The default of 'atol' will change from 0\.01 to 0\.001 in v0\.12\. "
            r"Pass atol=0\.01 to keep the current behavior\.",
        ),
        (
            warn_changed_default,
            ("method", "exact", "approx"),
            r"The default of 'method' will change from 'exact' to 'approx' in "
            r"v0\.12\. Pass method='exact' to keep the current behavior\.",
        ),
    ],
)
def test_warn_type_specific_helpers(helper, args, pattern):
    """The argument helpers generate the message for their deprecation type."""
    with pytest.warns(QrispDeprecationWarning, match=pattern):
        helper(*args, deprecated_in="0.10")


def _emit_deprecation():
    warn_deprecated("old_api", "new_api", deprecated_in="0.10")


def test_warn_deprecated_stacklevel_points_at_caller():
    """The helper adds its own frame so the default points at the caller."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _emit_deprecation()

    assert len(caught) == 1
    assert caught[0].filename == __file__

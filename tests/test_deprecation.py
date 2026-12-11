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
    warn_deprecated,
)


@pytest.mark.parametrize(
    ("deprecated_in", "expected"),
    [("0.10", "0.12"), ("0.9", "0.11"), ("1.0", "1.2"), ("0.9.10", "0.11")],
)
def test_removal_version_defaults_to_two_minor_releases(deprecated_in, expected):
    """A feature is removed two minor releases after it is deprecated."""
    assert removal_version(deprecated_in) == expected


def test_removal_version_honors_offset():
    """The offset can be overridden for special cases."""
    assert removal_version("0.10", offset=3) == "0.13"


def _deprecated_call():
    warn_deprecated("old_api", "new_api", deprecated_in="0.10")


def test_warn_deprecated_standard_message():
    """The helper emits the standard old/replacement/removal sentence."""
    with pytest.warns(
        QrispDeprecationWarning,
        match=r"'old_api' is deprecated and will be removed in v0\.12\. "
        r"Use 'new_api' instead\.",
    ):
        _deprecated_call()


def test_warn_deprecated_without_replacement_uses_detail():
    """A deprecation without a replacement appends the detail text."""
    with pytest.warns(
        QrispDeprecationWarning,
        match=r"'old_api' .* v0\.12\. No replacement yet\.",
    ):
        warn_deprecated("old_api", deprecated_in="0.10", detail="No replacement yet.")


def test_warn_deprecated_stacklevel_points_at_caller():
    """The helper adds its own frame so the default points at the caller."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _deprecated_call()

    assert len(caught) == 1
    assert caught[0].filename == __file__

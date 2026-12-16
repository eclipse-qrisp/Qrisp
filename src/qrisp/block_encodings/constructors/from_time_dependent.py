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

"""Constructor for time-dependent block encodings."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.time_indexed import TimeDependentBlockEncoding


def build_from_time_dependent(  # noqa: D417
    cls,
    terms: Sequence[tuple[Callable[[float], float], BlockEncoding]],
) -> TimeDependentBlockEncoding:
    r"""Construct a time-dependent operator $H(t) = \sum_k f_k(t) H_k$.

    Parameters
    ----------
    terms : Sequence[tuple[Callable[[float], float], BlockEncoding]]
        Pairs ``(f_k, B_k)`` where ``f_k(t)`` is a real-valued scalar envelope
        and ``B_k`` is a static :class:`BlockEncoding` of $H_k$.

    Returns
    -------
    TimeDependentBlockEncoding
        Grid-free continuous-time operator supporting ``H_t.sim(t, eps)``,
        evaluation ``H_t(t)``, discretization ``H_t.discretize(T, J)``, and
        arithmetic with static :class:`BlockEncoding` instances.

    """
    return TimeDependentBlockEncoding(terms)

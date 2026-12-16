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
        and ``B_k`` is a static :class:`BlockEncoding` of a **Hermitian** operator $H_k$.
        If a block has ``is_hermitian=False``, one-flag Hermitian dilation replaces the
        encoded operator by $(H_k + H_k^\dagger)/2$ upon discretization (doubling oracle
        calls for that term).

    Returns
    -------
    TimeDependentBlockEncoding
        Grid-free continuous-time operator supporting ``H_t.sim(t, eps)``,
        evaluation ``H_t(t)``, discretization ``H_t.discretize(T, J)``, and
        arithmetic with static :class:`BlockEncoding` instances.

    Raises
    ------
    ValueError
        If ``terms`` is empty or operand counts differ across terms.
    TypeError
        If an element is not a ``(callable, BlockEncoding)`` pair.

    Examples
    --------
    Simulate a rotating single-qubit drive :math:`H(t) = \cos(2t) Z + \sin(2t) X`:

    ::

        import numpy as np
        from qrisp import QuantumFloat, terminal_sampling
        from qrisp.block_encodings import BlockEncoding
        from qrisp.operators import X, Z

        BE_Z = BlockEncoding.from_operator(Z(0))
        BE_X = BlockEncoding.from_operator(X(0))
        H_t = BlockEncoding.from_time_dependent([
            (lambda t: np.cos(2.0 * t), BE_Z),
            (lambda t: np.sin(2.0 * t), BE_X),
        ])

        U_t = H_t.sim(t=1.0, eps=1e-2)

        @terminal_sampling
        def main():
            return U_t.apply_rus(lambda: QuantumFloat(1))()

        main()

    """
    return TimeDependentBlockEncoding(terms)

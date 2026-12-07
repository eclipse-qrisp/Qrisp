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

"""Opaque, optionally costed block encodings used as oracle ports (transducer prototype, M0)."""

from __future__ import annotations

import math
from typing import Any

import jax
import numpy as np
from jax.tree_util import register_pytree_node_class

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.predicates import _is_static_scalar


def _validate_cost(cost: Any) -> float | None:
    """Return ``cost`` as a positive Python float, or ``None``."""
    if cost is None:
        return None
    if isinstance(cost, jax.core.Tracer):
        raise TypeError("The oracle cost must be a static number; it fixes the query schedule at trace time.")
    if not _is_static_scalar(cost) or isinstance(cost, (complex, np.complexfloating)):
        raise TypeError(f"Expected the oracle cost to be a real number, but got {type(cost).__name__}.")
    value = float(cost)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"The oracle cost must be finite and positive, but got {cost}.")
    return value


@register_pytree_node_class
class OracleBlockEncoding(BlockEncoding):
    r"""A block encoding treated as one opaque oracle, optionally carrying its query cost.

    It reuses the unitary, ancillas, normalization and hermiticity of the wrapped block encoding.
    Because it is not a :class:`LinearCombinationBlockEncoding`, sums containing it do not flatten
    into it: the wrapped encoding stays a single term (a single transducer port).

    Parameters
    ----------
    block_encoding : BlockEncoding
        The block encoding to wrap.
    cost : float, optional
        The gate cost of one *controlled* call of the block-encoding unitary. Must be a static,
        finite, positive number. The default ``None`` means "unspecified" (query counting).

    """

    def __init__(self, block_encoding: BlockEncoding, cost: float | None = None) -> None:
        """Wrap ``block_encoding`` as one opaque oracle with an optional static ``cost``."""
        super().__init__(
            block_encoding.alpha,
            block_encoding._anc_templates,
            block_encoding.unitary,
            num_ops=block_encoding.num_ops,
            is_hermitian=block_encoding.is_hermitian,
        )
        self.cost = _validate_cost(cost)

    def tree_flatten(self):
        """PyTree flatten for JAX; the static ``cost`` travels in ``aux_data``."""
        children, aux_data = super().tree_flatten()
        return children, (*aux_data, self.cost)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """PyTree unflatten for JAX."""
        *base_aux, cost = aux_data
        base = BlockEncoding.tree_unflatten(tuple(base_aux), children)
        return cls(base, cost)


def apply_as_oracle(self: BlockEncoding, cost: float | None = None) -> OracleBlockEncoding:  # noqa: D417
    r"""Returns this block encoding as one opaque oracle, optionally with a query cost.

    Sums of block encodings flatten into their terms (see :meth:`linear_combination`). Wrapping a
    block encoding with ``as_oracle`` keeps it as a single term, for example a single costed port
    of a transducer.

    Parameters
    ----------
    cost : float, optional
        The gate cost of one controlled call of the unitary. If ``self`` is already an oracle and
        ``cost`` is ``None``, its existing cost is kept.

    Returns
    -------
    OracleBlockEncoding
        The wrapped block encoding.

    Examples
    --------
    ::

        from qrisp.block_encodings import BlockEncoding
        from qrisp.operators import X, Z

        H_cheap = BlockEncoding.from_operator(Z(0)) + BlockEncoding.from_operator(X(0))
        H_exp = BlockEncoding.from_operator(Z(1)).as_oracle(cost=100)

        H = H_cheap.as_oracle(cost=2) + 0.01 * H_exp
        print(len(H.terms))
        # 2

    """
    if isinstance(self, OracleBlockEncoding) and cost is None:
        return self
    return OracleBlockEncoding(self, cost)

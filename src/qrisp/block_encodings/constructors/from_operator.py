# ********************************************************************************
# * Copyright (c) 2026 Contributors to the Eclipse Foundation
# *
# * See the NOTICE file(s) distributed with this work for additional
# * information regarding copyright ownership.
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

"""Builds a BlockEncoding from a QubitOperator or FermionicOperator via its Pauli-string LCU decomposition."""

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_lcu import build_from_lcu
from qrisp.operators import FermionicOperator, QubitOperator


def build_from_operator(
    cls: type[BlockEncoding],
    O: QubitOperator | FermionicOperator,  # noqa: E741 -- public, keyword-callable API name
) -> BlockEncoding:
    r"""Constructs a BlockEncoding from an operator.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    O : QubitOperator | FermionicOperator
        The operator to be block-encoded.

    Returns
    -------
    BlockEncoding
        A BlockEncoding representing the operator $O$.

    Notes
    -----
    - Block encoding based on Pauli decomposition $O=\sum_i \alpha_i P_i$ where $\alpha_i \in \mathbb{C}$ are
      coefficients and $P_i$ are Pauli strings. Each coefficient's phase is absorbed into the corresponding
      Pauli unitary so that the LCU uses real non-negative weights $|\alpha_i|$.
    - If $O$ is Hermitian (all Pauli coefficients are real up to numerical precision), the resulting
      :class:`BlockEncoding` has ``is_hermitian=True``; otherwise ``is_hermitian=False``.
    - For non-Hermitian $O$, transformations based on qubitization (such as :meth:`~BlockEncoding.poly` and
      :meth:`~BlockEncoding.sim`) act on the Hermitian part $(O + O^{\dagger})/2$ with an additional ancilla and
      larger normalization $\alpha$; pass ``O.hermitize()`` explicitly if only the Hermitian part is needed.
    - **Normalization**: The block-encoding normalization factor is $\alpha = \sum_i |\alpha_i|$.

    Examples
    --------
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Y, Z
    >>> H = X(0)*X(1) + 0.2*Y(0)*Y(1)
    >>> B = BlockEncoding.from_operator(H)

    """
    if isinstance(O, FermionicOperator):
        O = O.to_qubit_operator()

    coeffs, unitaries, is_hermitian = O.lcu_decomposition()
    return build_from_lcu(cls, coeffs, unitaries, is_hermitian=is_hermitian)

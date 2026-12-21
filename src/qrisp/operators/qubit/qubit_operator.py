# ********************************************************************************
# * Copyright (c) 2024 the Qrisp authors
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

"""Implements the QubitOperator class for Pauli/ladder operators, measurement, and trotterization."""

from __future__ import annotations

import operator
import warnings
from collections.abc import Callable
from itertools import product
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp_sparse  # aliased: `sp` is already sympy, below
import sympy as sp
from jax import random
from numpy import ndarray
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from qrisp import (
    IterationEnvironment,
    QuantumCircuit,
    QuantumVariable,
    conjugate,
    cx,
    cz,
    h,
    invert,
    merge,
    s,
    sx,
)
from qrisp.jasp import check_for_tracing_mode, jrange, q_switch
from qrisp.misc.exceptions import QrispDeprecationWarning
from qrisp.operators.hamiltonian import Hamiltonian
from qrisp.operators.hamiltonian_tools import group_up_iterable
from qrisp.operators.qubit.commutativity_tools import construct_change_of_basis
from qrisp.operators.qubit.jasp_measurement import _check_jasp_arguments, _jasp_expectation_value_helper
from qrisp.operators.qubit.measurement import _expectation_value_helper
from qrisp.operators.qubit.measurement_plan import _check_tolerance, _create_measurement_plan, _resolve_tolerances
from qrisp.operators.qubit.qubit_term import QubitTerm

if TYPE_CHECKING:
    from qrisp.interface import BackendLike

# Cutoff below which term coefficients are pruned as zero during operator arithmetic.
threshold = 1e-9
# Relative tolerance (scaled by the largest |coefficient|) for treating imaginary parts of
# Pauli coefficients as zero in lcu_decomposition().
_TOLERANCE = 1e-10


def _qubit_amount(terms_dict: dict) -> int:
    """One plus the largest qubit index any term of ``terms_dict`` has a factor on, or 0 if there is none."""
    amount = 0
    for term in terms_dict:
        if term.factor_dict:
            amount = max(amount, max(term.factor_dict) + 1)
    return amount


#
# QubitOperator
#


class QubitOperator(Hamiltonian):
    r"""Linear operator acting on a set of qubits.

    This class provides an efficient implementation of operators acting on an
    :math:`n`-qubit Hilbert space :math:`(\mathbb{C}^2)^{\otimes n}` of the
    following form:
    
    .. math::
        
        O=\sum\limits_{j}\alpha_j O_j 
        
    where :math:`O_j=\bigotimes_i o_{j,i}` is a tensor product of the following
    single-qubit operators:
    
    .. list-table::
       :header-rows: 1
       :widths: 20 40 40
    
       * - Operator
         - Ket-Bra Realization
         - Description
       * - $X$
         - :math:`\ket{0}\bra{1} + \ket{1}\bra{0}`
         - Pauli-X operator (bit flip)
       * - $Y$
         - :math:`-i\ket{0}\bra{1} + i\ket{1}\bra{0}`
         - Pauli-Y operator (bit flip with phase)
       * - $Z$
         - :math:`\ket{0}\bra{0} - \ket{1}\bra{1}`
         - Pauli-Z operator (phase flip)
       * - $A$
         - :math:`\ket{0}\bra{1}`
         - Annihilation operator
       * - $C$
         - :math:`\ket{1}\bra{0}`
         - Creation operator
       * - $P_0$
         - :math:`\ket{0}\bra{0}`
         - Projector onto the :math:`\ket{0}` state
       * - $P_1$
         - :math:`\ket{1}\bra{1}`
         - Projector onto the :math:`\ket{1}` state
       * - $I$
         - :math:`\ket{1}\bra{1} + \ket{0}\bra{0}`
         - Identity operator
    
    If you already have some experience you might wonder why to include the
    non-Pauli operators - after all they can be represented as a linear
    combination of ``X``, ``Y`` and ``Z``. 
    
    .. math::
        
        \begin{align}
        A_0 C_1 &= (X_0 - i Y_0)(X_1 + Y_1)/4 \\
        & = (X_0X_1 + X_0Y_1 - Y_0X_1 + Y_0Y_1)/4
        \end{align}
    
    Recently, a much more efficient method of simulating ``A`` and ``C`` `has 
    been proposed by Kornell and Selinger <https://arxiv.org/abs/2310.12256>`_,
    which avoids decomposing these Operators into Paulis strings
    but instead simulates 
    
    .. math::
        H = A_0C_1 + h.c. 
        
    within a single step.
    This idea is deeply integrated into the Operators module of Qrisp. For an
    example circuit see below.

    Every operator also carries the amount of qubits it acts on,
    :attr:`num_qubits`: one plus the largest qubit index of any factor it was
    built from. The identity factor ``I(k)`` contributes to it like any other
    factor, but leaves the operator itself unchanged. That way a Pauli string
    on ten qubits, which acts non-trivially on only two of them, is

    >>> from qrisp.operators import I, X
    >>> P = X(3)*X(4)*I(9)
    >>> P.num_qubits
    10

    Examples
    --------
    A QubitOperator can be specified conveniently in terms of arithmetic 
    combinations of the mentioned operators:

    ::
        
        from qrisp.operators.qubit import X,Y,Z,A,C,P0,P1

        H = 1+2*X(0)+3*X(0)*Y(1)*A(2)+C(4)*P1(0)
        H

    Yields $1 + P^1_0C_4 + 2X_0 + 3X_0Y_1A_2$.

    We create a QubitOperator and perform Hamiltonian simulation via :meth:`trotterization <QubitOperator.trotterization>`:

    ::
        
        from sympy import Symbol
        from qrisp.operators import A,C,Z,Y
        from qrisp import QuantumVariable
        O = A(0)*C(1)*Z(2)*A(3) + Y(3)
        
        t = Symbol("t")
        def state_prep(t):
            qv = QuantumVariable(4)
            U = O.trotterization()
            U(qv, t = t)
            return qv
        
        qv = state_prep(t)
        
    >>> print(qv.qs)
    QuantumCircuit:
    ---------------
              ┌───┐                                                                »
        qv.0: ┤ X ├────────────o──────────────────────────────────────o────────────»
              └─┬─┘┌───┐       │                                      │       ┌───┐»
        qv.1: ──┼──┤ X ├───────■──────────────────────────────────────■───────┤ X ├»
                │  └─┬─┘       │                                      │       └─┬─┘»
        qv.2: ──┼────┼─────────┼────■────────────────────────────■────┼─────────┼──»
                │    │  ┌───┐  │  ┌─┴─┐     ┌────────────┐     ┌─┴─┐  │  ┌───┐  │  »
        qv.3: ──■────■──┤ H ├──┼──┤ X ├──■──┤ Rz(-0.5*t) ├──■──┤ X ├──┼──┤ H ├──■──»
                        └───┘┌─┴─┐└───┘┌─┴─┐├───────────┬┘┌─┴─┐└───┘┌─┴─┐└───┘     »
    hs_anc.0: ───────────────┤ X ├─────┤ X ├┤ Rz(0.5*t) ├─┤ X ├─────┤ X ├──────────»
                             └───┘     └───┘└───────────┘ └───┘     └───┘          »
    «          ┌───┐                            
    «    qv.0: ┤ X ├────────────────────────────
    «          └─┬─┘                            
    «    qv.1: ──┼──────────────────────────────
    «            │                              
    «    qv.2: ──┼──────────────────────────────
    «            │  ┌────┐┌────────────┐┌──────┐
    «    qv.3: ──■──┤ √X ├┤ Rz(-2.0*t) ├┤ √Xdg ├
    «               └────┘└────────────┘└──────┘
    «hs_anc.0: ─────────────────────────────────
    «                                           
    Live QuantumVariables:
    ----------------------
    QuantumVariable qv
    
    Call the simulator:
        
    >>> O.expectation_value(state_prep)(0.5)  # Calculate the expectation value
    0.007990479428765712

    """

    def __init__(self, terms_dict={}, num_qubits=None):
        """Initializes the operator from its terms.

        Parameters
        ----------
        terms_dict : dict, optional
            Maps each :class:`QubitTerm` to its coefficient. The default is the
            zero operator.
        num_qubits : int, optional
            The amount of qubits the operator acts on, see :attr:`num_qubits`.
            By default, the amount the terms act on.

        """
        self.terms_dict = dict(terms_dict)
        if num_qubits is None:
            num_qubits = _qubit_amount(self.terms_dict)
        else:
            num_qubits = operator.index(num_qubits)
        # Arithmetic passes this on (by maximum), see the num_qubits property.
        self._num_qubits = num_qubits

    def len(self):
        return len(self.terms_dict)

    def coeffs(self):
        """Returns the coefficients of the operator.

        Returns
        -------
        ndarray
            The coefficients.

        Examples
        --------
        >>> from qrisp.operators import X, Y, Z
        >>> H = X(0)*X(1)+Y(0)*Y(1)+0.5*Z(0)*Z(1)
        >>> H.coeffs()
        array([1. , 1. , 0.5])

        """
        return np.array(list(self.terms_dict.values()))

    #
    # Printing
    #

    def _repr_latex_(self):
        # Convert the sympy expression to LaTeX and return it
        expr = self.to_expr()
        return f"${sp.latex(expr)}$"

    def __str__(self):
        # Convert the sympy expression to a string and return it
        expr = self.to_expr()
        return str(expr)

    def __repr__(self):
        # Convert the sympy expression to a string and return it
        return str(self)

    def to_expr(self):
        """Returns a SymPy expression representing the operator.

        Returns
        -------
        expr : sympy.expr
            A SymPy expression representing the operator.

        """
        expr = 0
        for term, coeff in self.terms_dict.items():
            expr += coeff * term.to_expr()
        return expr

    #
    # Arithmetic
    #

    @classmethod
    def sum(cls, operators):
        """Efficiently sums many QubitOperators.

        Equivalent to Python's built-in ``sum(operators)``, but performs a
        single accumulation pass over all terms instead of folding pairwise
        with :meth:`__add__`, which copies the entire running result on every
        addition. For an iterable contributing $M$ total terms, ``sum()``
        costs $O(M^2)$ while this costs $O(M)$ -- relevant when building
        Hamiltonians as a sum over $O(N^2)$ terms (e.g. dense QUBO couplings).

        Parameters
        ----------
        operators : iterable of :ref:`QubitOperator`
            The operators to sum.

        Returns
        -------
        result : QubitOperator
            The sum of all given operators.

        """
        res_terms_dict = {}
        num_qubits = 0
        for op in operators:
            num_qubits = max(num_qubits, op._num_qubits)
            for term, coeff in op.terms_dict.items():
                new_coeff = res_terms_dict.get(term, 0) + coeff
                if abs(new_coeff) < threshold:
                    res_terms_dict.pop(term, None)
                else:
                    res_terms_dict[term] = new_coeff
        return cls(res_terms_dict, num_qubits=num_qubits)

    def __pow__(self, e):
        res = 1
        for i in range(e):
            res = res * self
        return res

    def __add__(self, other: "int | float | complex | QubitOperator") -> "QubitOperator":
        """Returns the sum of the operator self and other.

        Parameters
        ----------
        other : int, float, complex or QubitOperator
            A scalar or a QubitOperator to add to the operator self.

        Returns
        -------
        result : QubitOperator
            The sum of the operator self and other.

        """
        if isinstance(other, (int, float, complex)):
            other = QubitOperator({QubitTerm(): other}, num_qubits=0)
        if not isinstance(other, QubitOperator):
            raise TypeError("Cannot add QubitOperator and " + str(type(other)))

        res_terms_dict = {}

        for term, coeff in self.terms_dict.items():
            res_terms_dict[term] = res_terms_dict.get(term, 0) + coeff
            if abs(res_terms_dict[term]) < threshold:
                del res_terms_dict[term]

        for term, coeff in other.terms_dict.items():
            res_terms_dict[term] = res_terms_dict.get(term, 0) + coeff
            if abs(res_terms_dict[term]) < threshold:
                del res_terms_dict[term]

        return QubitOperator(res_terms_dict, num_qubits=max(self._num_qubits, other._num_qubits))

    def __sub__(self, other: "int | float | complex | QubitOperator") -> "QubitOperator":
        """Returns the difference of the operator self and other.

        Parameters
        ----------
        other : int, float, complex or QubitOperator
            A scalar or a QubitOperator to substract from the operator self.

        Returns
        -------
        result : QubitOperator
            The difference of the operator self and other.

        """
        if isinstance(other, (int, float, complex)):
            other = QubitOperator({QubitTerm(): other}, num_qubits=0)
        if not isinstance(other, QubitOperator):
            raise TypeError("Cannot substract QubitOperator and " + str(type(other)))

        res_terms_dict = {}

        for term, coeff in self.terms_dict.items():
            res_terms_dict[term] = res_terms_dict.get(term, 0) + coeff
            if abs(res_terms_dict[term]) < threshold:
                del res_terms_dict[term]

        for term, coeff in other.terms_dict.items():
            res_terms_dict[term] = res_terms_dict.get(term, 0) - coeff
            if abs(res_terms_dict[term]) < threshold:
                del res_terms_dict[term]

        return QubitOperator(res_terms_dict, num_qubits=max(self._num_qubits, other._num_qubits))

    def __rsub__(self, other: "int | float | complex | QubitOperator") -> "QubitOperator":
        """Returns the difference of the operator other and self.

        Parameters
        ----------
        other : int, float, complex or QubitOperator
            A scalar or a QubitOperator to substract the operator self from.

        Returns
        -------
        result : QubitOperator
            The difference of the operator other and self.

        """
        if isinstance(other, (int, float, complex)):
            other = QubitOperator({QubitTerm(): other}, num_qubits=0)
        if not isinstance(other, QubitOperator):
            raise TypeError("Cannot substract QubitOperator and " + str(type(other)))

        res_terms_dict = {}

        for term, coeff in self.terms_dict.items():
            res_terms_dict[term] = res_terms_dict.get(term, 0) - coeff
            if abs(res_terms_dict[term]) < threshold:
                del res_terms_dict[term]

        for term, coeff in other.terms_dict.items():
            res_terms_dict[term] = res_terms_dict.get(term, 0) + coeff
            if abs(res_terms_dict[term]) < threshold:
                del res_terms_dict[term]

        return QubitOperator(res_terms_dict, num_qubits=max(self._num_qubits, other._num_qubits))

    def __mul__(self, other: "int | float | complex | QubitOperator") -> "QubitOperator":
        """Returns the product of the operator self and other.

        Parameters
        ----------
        other : int, float, complex or QubitOperator
            A scalar or a QubitOperator to multiply with the operator self.

        Returns
        -------
        result : QubitOperator
            The product of the operator self and other.

        """
        if isinstance(other, (int, float, complex)):
            other = QubitOperator({QubitTerm(): other}, num_qubits=0)
        if not isinstance(other, QubitOperator):
            raise TypeError("Cannot multipliy QubitOperator and " + str(type(other)))

        res_terms_dict = {}

        for term1, coeff1 in self.terms_dict.items():
            for term2, coeff2 in other.terms_dict.items():
                curr_term, curr_coeff = term1 * term2
                res_terms_dict[curr_term] = res_terms_dict.get(curr_term, 0) + curr_coeff * coeff1 * coeff2

        res_terms_dict = {term: coeff for term, coeff in res_terms_dict.items() if abs(coeff) >= threshold}
        return QubitOperator(res_terms_dict, num_qubits=max(self._num_qubits, other._num_qubits))

    __radd__ = __add__
    __rmul__ = __mul__

    #
    # Inplace arithmetic
    #

    def __iadd__(self, other):
        """Adds other to the operator self.

        Parameters
        ----------
        other : int, float, complex or QubitOperator
            A scalar or a QubitOperator to add to the operator self.

        """
        if isinstance(other, (int, float, complex)):
            self.terms_dict[QubitTerm()] = self.terms_dict.get(QubitTerm(), 0) + other
            return self
        if not isinstance(other, QubitOperator):
            raise TypeError("Cannot add QubitOperator and " + str(type(other)))

        for term, coeff in other.terms_dict.items():
            self.terms_dict[term] = self.terms_dict.get(term, 0) + coeff
            if abs(self.terms_dict[term]) < threshold:
                del self.terms_dict[term]
        self._num_qubits = max(self._num_qubits, other._num_qubits)
        return self

    def __isub__(self, other):
        """Substracts other from the operator self.

        Parameters
        ----------
        other : int, float, complex or QubitOperator
            A scalar or a QubitOperator to substract from the operator self.

        """
        if isinstance(other, (int, float, complex)):
            self.terms_dict[QubitTerm()] = self.terms_dict.get(QubitTerm(), 0) - other
            return self
        if not isinstance(other, QubitOperator):
            raise TypeError("Cannot add QubitOperator and " + str(type(other)))

        for term, coeff in other.terms_dict.items():
            self.terms_dict[term] = self.terms_dict.get(term, 0) - coeff
            if abs(self.terms_dict[term]) < threshold:
                del self.terms_dict[term]
        self._num_qubits = max(self._num_qubits, other._num_qubits)
        return self

    def __imul__(self, other):
        """Multiplys other to the operator self.

        Parameters
        ----------
        other : int, float, complex or QubitOperator
            A scalar or a QubitOperator to multiply with the operator self.

        """
        if isinstance(other, (int, float, complex)):
            # other = QubitOperator({QubitTerm():other})
            for term in self.terms_dict:
                self.terms_dict[term] *= other

            res_terms_dict = {term: coeff for term, coeff in self.terms_dict.items() if abs(coeff) >= threshold}
            self.terms_dict = res_terms_dict
            return self

        if not isinstance(other, QubitOperator):
            raise TypeError("Cannot multipliy QubitOperator and " + str(type(other)))

        res_terms_dict = {}

        for term1, coeff1 in self.terms_dict.items():
            for term2, coeff2 in other.terms_dict.items():
                curr_term, curr_coeff = term1 * term2
                res_terms_dict[curr_term] = res_terms_dict.get(curr_term, 0) + curr_coeff * coeff1 * coeff2

        res_terms_dict = {term: coeff for term, coeff in res_terms_dict.items() if abs(coeff) >= threshold}
        self.terms_dict = res_terms_dict
        self._num_qubits = max(self._num_qubits, other._num_qubits)
        return self

    #
    # Substitution
    #

    def subs(self, subs_dict):
        """Parameters
        ----------
        subs_dict : dict
            A dictionary with indices (int) as keys and numbers (int, float, complex) as values.

        Returns
        -------
        result : QubitOperator
            The resulting QubitOperator.

        """
        res_terms_dict = {}

        for term, coeff in self.terms_dict.items():
            curr_term, curr_coeff = term.subs(subs_dict)
            res_terms_dict[curr_term] = res_terms_dict.get(curr_term, 0) + curr_coeff * coeff

        return QubitOperator(res_terms_dict, num_qubits=self._num_qubits)

    #
    # Miscellaneous
    #

    def find_minimal_qubit_amount(self):
        """Returns the amount of qubits the terms of the operator act on.

        Unlike :attr:`num_qubits`, this only looks at the current terms: it
        ignores identity factors and shrinks when terms cancel.

        Returns
        -------
        int
            One plus the largest qubit index any term has a factor on, or 0.

        """
        return _qubit_amount(self.terms_dict)

    @property
    def num_qubits(self) -> int:
        r"""The amount of qubits the operator acts on.

        This is one plus the largest qubit index of any factor the operator
        was built from, including the identity factor ``I(k)``. Arithmetic
        takes the maximum over the operands, so unlike
        :meth:`find_minimal_qubit_amount` it does not shrink when terms cancel.
        It can also be given explicitly as ``QubitOperator(terms_dict,
        num_qubits=n)``, and :meth:`from_matrix` sets it from the matrix
        dimension. It is never less than :meth:`find_minimal_qubit_amount`.

        Returns
        -------
        int
            The amount of qubits.

        Examples
        --------
        >>> from qrisp.operators import I, X
        >>> P = X(3)*X(4)*I(9)
        >>> P.num_qubits, P.find_minimal_qubit_amount()
        (10, 5)
        >>> (X(9)*X(9)).num_qubits
        10

        """
        # The terms are scanned as well, in case terms_dict was edited directly.
        return max(self._num_qubits, _qubit_amount(self.terms_dict))

    def commutator(self, other):
        """Computes the commutator.

        .. math::

            [A,B] = AB - BA

        Parameters
        ----------
        other : QubitOperator
            The second argument of the commutator.

        Returns
        -------
        commutator : QubitOperator
            The commutator operator.

        Examples
        --------
        We compute the commutator of a ladder operator with a Pauli string.

        >>> from qrisp.operators import A,C,X,Z
        >>> O_0 = A(0)*C(1)*A(2)
        >>> O_1 = Z(0)*X(1)*X(1)
        >>> print(O_0.commutator(O_1))
        2*A_0*C_1*A_2


        """
        res = QubitOperator({}, num_qubits=max(self._num_qubits, other._num_qubits))

        for term_self, coeff_self in self.terms_dict.items():
            for term_other, coeff_other in other.terms_dict.items():
                res += coeff_self * coeff_other * term_self.commutator(term_other)

        min_coeff_self = min([abs(coeff) for coeff in self.terms_dict.values()])
        min_coeff_other = min([abs(coeff) for coeff in other.terms_dict.values()])

        res.apply_threshold(min_coeff_self * min_coeff_other / 2)

        return res

    def apply_threshold(self, threshold):
        """Removes all terms with coefficient absolute value below the specified threshold.

        Parameters
        ----------
        threshold : float
            The threshold for the coefficients of the terms.

        """
        delete_list = []
        new_terms_dict = dict(self.terms_dict)
        for term, coeff in self.terms_dict.items():
            if abs(coeff) <= threshold:
                delete_list.append(term)
        for term in delete_list:
            del new_terms_dict[term]
        return QubitOperator(new_terms_dict, num_qubits=self._num_qubits)

    @classmethod
    def from_numpy_array(cls, numpy_array, threshold=np.inf):

        from qrisp.operators import X, Y, Z

        n = int(np.log2(numpy_array.shape[0]))
        H = 0

        for pauli_indicator_tuple in product(range(4), repeat=n):
            temp_H = 1
            for i in range(n):
                if pauli_indicator_tuple[i] == 1:
                    temp_H = X(i) * temp_H
                if pauli_indicator_tuple[i] == 2:
                    temp_H = Y(i) * temp_H
                if pauli_indicator_tuple[i] == 3:
                    temp_H = Z(i) * temp_H

            if isinstance(temp_H, int) and temp_H == 1:
                temp_H_array = np.eye(2**n)
            else:
                temp_H_array = temp_H.to_array(n)

            coefficient = np.dot(temp_H_array.flatten().conjugate(), numpy_array.flatten())

            H += (coefficient / 2 ** (n)) * temp_H

        if isinstance(H, QubitOperator):
            # The qubits the matrix is the identity on carry no term, but still count.
            H = QubitOperator(H.terms_dict, num_qubits=max(H._num_qubits, n))
        return H

    @classmethod
    def from_matrix(
        cls: "type[QubitOperator]", matrix: ndarray | csr_matrix, reverse_endianness: bool = False
    ) -> "QubitOperator":
        r"""Represents a matrix as an operator

        .. math::

            O=\sum_i\alpha_i\bigotimes_{j=0}^{n-1}O_{ij}

        where $O_{ij}\in\{A,C,P_0,P_1\}$.

        Parameters
        ----------
        matrix : numpy.ndarray or scipy.sparse.csr_matrix
            The matrix.
        reverse_endianness : bool, optional
            If ``True``, the endianness is reversed. The default is ``False``.

        Returns
        -------
        QubitOperator
            The operator represented by the matrix.


        Examples
        --------
        ::

            from scipy.sparse import csr_matrix
            from qrisp.operators import QubitOperator

            sparse_matrix = csr_matrix([[0, 5, 0, 1],
                                        [5, 0, 0, 0],
                                        [0, 0, 0, 2],
                                        [1, 0, 2, 0]])

            O = QubitOperator.from_matrix(sparse_matrix)
            print(O)
            # Yields: A_0*A_1 + C_0*C_1 + 5*P^0_0*A_1 + 5*P^0_0*C_1 + 2*P^1_0*A_1 + 2*P^1_0*C_1

        """

        OPERATOR_TABLE = {(0, 0): "P0", (0, 1): "A", (1, 0): "C", (1, 1): "P1"}

        if isinstance(matrix, ndarray):
            new_matrix = csr_matrix(matrix)
        elif isinstance(matrix, csr_matrix):
            new_matrix = matrix.copy()
        else:
            raise Exception("Cannot construct QubitOperator from type " + str(type(matrix)))

        M, N = new_matrix.shape
        n = max(int(np.ceil(np.log2(M))), int(np.ceil(np.log2(N))))

        new_matrix.eliminate_zeros()

        rows, cols = new_matrix.nonzero()
        values = new_matrix.data

        res = QubitOperator({}, num_qubits=n)
        for row, col, value in zip(rows, cols, values):
            factor_dict = {}
            for k in range(n):
                i = (row >> k) & 1
                j = (col >> k) & 1
                if reverse_endianness:
                    factor_dict[k] = OPERATOR_TABLE[(i, j)]
                else:
                    factor_dict[n - k - 1] = OPERATOR_TABLE[(i, j)]

            res.terms_dict[QubitTerm(factor_dict)] = value
        return res

    def to_sparse_matrix(self, factor_amount: int | None = None) -> "sp_sparse.csr_matrix":
        r"""Returns a scipy matrix representing the operator

        .. math::

            O=\sum_i\alpha_i\bigotimes_{j=0}^{n-1}O_{ij}

        where $O_{ij}\in\{X,Y,Z,A,C,P_0,P_1,I\}$.

        Parameters
        ----------
        factor_amount : int, optional
            The amount of factors $n$ to represent this matrix. The matrix will have
            the dimension $2^n \times 2^n$, where n is the amount of factors.
            By default :attr:`num_qubits` is chosen.

        Returns
        -------
        scipy.sparse.csr_matrix
            The sparse matrix representing the operator.

        """
        operator_matrices = {
            "I": sp_sparse.csr_matrix([[1, 0], [0, 1]], dtype=complex),
            "X": sp_sparse.csr_matrix([[0, 1], [1, 0]], dtype=complex),
            "Y": sp_sparse.csr_matrix([[0, -1j], [1j, 0]], dtype=complex),
            "Z": sp_sparse.csr_matrix([[1, 0], [0, -1]], dtype=complex),
            "A": sp_sparse.csr_matrix([[0, 1], [0, 0]], dtype=complex),
            "C": sp_sparse.csr_matrix([[0, 0], [1, 0]], dtype=complex),
            "P0": sp_sparse.csr_matrix([[1, 0], [0, 0]], dtype=complex),
            "P1": sp_sparse.csr_matrix([[0, 0], [0, 1]], dtype=complex),
        }

        def recursive_kron(keys, term_dict):
            if len(keys) == 1:
                return operator_matrices[term_dict.get(keys[0], "I")]
            return sp_sparse.kron(
                operator_matrices[term_dict.get(keys.pop(0), "I")],
                recursive_kron(keys, term_dict),
                format="csr",
            )

        term_dicts = []
        coeffs = []

        participating_indices = set()
        for term, coeff in self.terms_dict.items():
            curr_dict = term.factor_dict
            term_dicts.append(curr_dict)
            coeffs.append(coeff)
            participating_indices = participating_indices.union(term.non_trivial_indices())

        if factor_amount is None:
            factor_amount = self.num_qubits
        elif participating_indices and factor_amount < max(participating_indices) + 1:
            raise ValueError("Tried to construct matrix with insufficient factor_amount")

        if factor_amount == 0:
            # Without qubits, the only possible term is the identity.
            return sp_sparse.csr_matrix([[sum(coeffs)]], dtype=complex)

        keys = list(range(factor_amount))

        M = sp_sparse.csr_matrix((2**factor_amount, 2**factor_amount))
        for k, coeff in enumerate(coeffs):
            M += complex(coeff) * recursive_kron(keys.copy(), term_dicts[k])

        return M

    def to_array(self, factor_amount=None):
        r"""Returns a numpy array representing the operator

        .. math::

            O=\sum_i\alpha_i\bigotimes_{j=0}^{n-1}O_{ij}

        where $O_{ij}\in\{X,Y,Z,A,C,P_0,P_1,I\}$.

        Parameters
        ----------
        factor_amount : int, optional
            The amount of factors $n$ to represent this matrix. The matrix will have
            the dimension $2^n \times 2^n$, where n is the amount of factors.
            By default :attr:`num_qubits` is chosen.

        Returns
        -------
        np.ndarray
            The array representing the operator.

        Examples
        --------
        >>> from qrisp.operators import *
        >>> O = X(0)*X(1) + 2*P0(0)*P0(1) + 3*P1(0)*P1(1)
        >>> O.to_array()
        matrix([[2.+0.j, 0.+0.j, 0.+0.j, 1.+0.j],
                [0.+0.j, 0.+0.j, 1.+0.j, 0.+0.j],
                [0.+0.j, 1.+0.j, 0.+0.j, 0.+0.j],
                [1.+0.j, 0.+0.j, 0.+0.j, 3.+0.j]])

        """
        return np.array(self.to_sparse_matrix(factor_amount).todense())

    def to_pauli(self):
        """Returns an equivalent operator, which however only contains Pauli factors.

        Returns
        -------
        QubitOperator
            An operator that contains only Pauli factors.

        Examples
        --------
        We create a QubitOperator containing A and C terms and convert it to a
        Pauli based representation.

        >>> from qrisp.operators import A,C,Z
        >>> H = A(0)*C(1)*Z(2)
        >>> print(H.to_pauli())
        0.25*X_0*X_1*Z_2 + 0.25*I*X_0*Y_1*Z_2 - 0.25*I*Y_0*X_1*Z_2 + 0.25*Y_0*Y_1*Z_2

        """
        res = 0
        for term, coeff in self.terms_dict.items():
            res += coeff * term.to_pauli()
        if not isinstance(res, QubitOperator):
            # Only identity terms: the sum stayed a scalar.
            return QubitOperator({QubitTerm({}): res}, num_qubits=self._num_qubits)
        return QubitOperator(res.terms_dict, num_qubits=max(res._num_qubits, self._num_qubits))

    def _to_pauli_dict(self) -> dict:
        r"""Return the Pauli expansion of this :class:`QubitOperator` as a dictionary.

        The operator is first converted to Pauli form using :meth:`to_pauli`.
        Each dictionary key represents one Pauli string as a tuple of
        ``(index, pauli)`` pairs, sorted by qubit index. The corresponding value is
        the coefficient of that Pauli string.

        The empty tuple ``()`` represents the identity term.

        Returns
        -------
        dict
            Dictionary mapping Pauli strings to coefficients.

            The keys have the form
            ::
                ((int, str), (int, str), ...)

            where the integer is the qubit index and the string is one of
            ``"X"``, ``"Y"``, or ``"Z"``.

            The values are the corresponding scalar coefficients, which may be
            complex.

        Examples
        --------
        We define an operator containing Pauli, ladder, and projector terms and
        convert it to a dictionary representation of its Pauli expansion.

        ::
            from qrisp.operators import X, Y, Z, A, C, P1
            H = 1 + 2 * X(0) + 3 * X(0) * Y(1) * A(2) + C(4) * P1(0)
            res = H._to_pauli_dict()
            print(res) # Yields example output

        Example output:
        ::
            {
                ((0, 'X'),): 2,
                (): 1,
                ((0, 'X'), (1, 'Y'), (2, 'X')): 1.5,
                ((0, 'X'), (1, 'Y'), (2, 'Y')): 1.5j,
                ((0, 'Z'), (4, 'X')): -0.25,
                ((0, 'Z'), (4, 'Y')): 0.25j,
                ((4, 'X'),): 0.25,
                ((4, 'Y'),): -0.25j}

        """
        O = self.to_pauli()
        result = {}

        for term, coeff in O.terms_dict.items():
            factors = tuple(sorted((int(index), str(pauli)) for index, pauli in term.factor_dict.items()))
            result[factors] = result.get(factors, 0) + coeff

        return result

    def adjoint(self):
        """Returns the adjoint operator.

        Returns
        -------
        QubitOperator
            The adjoint operator.

        Examples
        --------
        We create a QubitOperator and inspect its adjoint.

        >>> from qrisp.operators import A,C,Z
        >>> H = A(0)*C(1)*Z(2)
        >>> print(H.adjoint())
        C_0*A_1*Z_2

        """
        new_terms_dict = {}
        for term, coeff in self.terms_dict.items():
            new_terms_dict[term.adjoint()] = np.conjugate(coeff)
        return QubitOperator(new_terms_dict, num_qubits=self._num_qubits)

    def hermitize(self):
        r"""Returns the hermitian part of self.

        $H = (O + O^\dagger)/2$

        Returns
        -------
        QubitOperator
            The hermitian part.

        """
        return 0.5 * (self + self.adjoint())

    def eliminate_ladder_conjugates(self):
        new_terms_dict = {}
        for term, coeff in self.terms_dict.items():
            for factor in term.factor_dict.values():
                if factor in ["A", "C"]:
                    break
            else:
                new_terms_dict[term] = coeff
                continue

            if term.adjoint() in new_terms_dict:
                new_terms_dict[term.adjoint()] += coeff
            else:
                new_terms_dict[term] = coeff

        return QubitOperator(new_terms_dict, num_qubits=self._num_qubits).apply_threshold(0)

    def ground_state_energy(self) -> float:
        """Calculates the ground state energy (i.e., the minimum eigenvalue) of the operator classically.

        Returns
        -------
        float
            The ground state energy.

        """

        hamiltonian = self.hermitize()
        hamiltonian = hamiltonian.eliminate_ladder_conjugates()
        hamiltonian = hamiltonian.apply_threshold(0)

        if len(hamiltonian.terms_dict) == 0:
            return 0

        # Qubits the terms don't act on only repeat each eigenvalue, so they are
        # left out. eigsh treats the complex matrix like eigs, which needs at
        # least 4x4, so pad to two qubits.
        hermitian = self.hermitize()
        M = hermitian.to_sparse_matrix(factor_amount=max(2, hermitian.find_minimal_qubit_amount()))
        # Compute the smallest eigenvalue
        eigenvalues, _ = eigsh(M, k=1, which="SA")  # 'SA' stands for smallest algebraic
        E = eigenvalues[0]

        return E

    #
    # Partitions
    #

    # Commutativity: Partitions the QubitOperator into QubitOperators with pairwise commuting QubitTerms
    def commuting_groups(self):
        r"""Partitions the QubitOperator into QubitOperators with pairwise commuting terms. That is,

        .. math::

            H = \sum_{i=1}^mH_i

        where the terms in each $H_i$ are mutually commuting.

        Returns
        -------
        groups : list[QubitOperator]
            The partition of the Hamiltonian.

        """
        groups = []  # Groups of commuting QubitTerms

        # Sorted insertion heuristic https://quantum-journal.org/papers/q-2021-01-20-385/pdf/
        sorted_terms = sorted(self.terms_dict.items(), key=lambda item: abs(item[1]), reverse=True)

        for term, coeff in sorted_terms:
            commute_bool = False
            if len(groups) > 0:
                for group in groups:
                    for term_, coeff_ in group.terms_dict.items():
                        commute_bool = term_.commute(term)
                        if not commute_bool:
                            break
                    if commute_bool:
                        group.terms_dict[term] = coeff
                        break
            if len(groups) == 0 or not commute_bool:
                groups.append(QubitOperator({term: coeff}, num_qubits=self._num_qubits))

        return groups

    def group_up(self, group_denominator):
        """Partitions the QubitOperator into QubitOperators whose terms pairwise satisfy a predicate.

        Parameters
        ----------
        group_denominator : callable
            A function ``(QubitTerm, QubitTerm) -> bool`` returning ``True`` if two terms may be
            placed in the same group. The predicate must be symmetric, i.e.
            ``group_denominator(a, b) == group_denominator(b, a)``. This is not checked: the
            predicate is only evaluated for one ordering of each pair of terms, so an asymmetric
            predicate can yield groups containing pairs that violate it.

        Returns
        -------
        groups : list[QubitOperator]
            The partition of the QubitOperator.

        """
        term_groups = group_up_iterable(list(self.terms_dict.keys()), group_denominator)
        if len(term_groups) == 0:
            return [self]
        groups = []
        for term_group in term_groups:
            H = QubitOperator({term: self.terms_dict[term] for term in term_group}, num_qubits=self._num_qubits)
            groups.append(H)

        return groups

    # Qubit-wise commutativity: Partitions the QubitOperator into QubitOperators with pairwise qubit-wise commuting QubitTerms
    def commuting_qw_groups(self, show_bases=False, use_graph_coloring=True):
        r"""Partitions the QubitOperator into QubitOperators with pairwise qubit-wise commuting terms. That is,

        .. math::

            H = \sum_{i=1}^mH_i

        where the terms in each $H_i$ are mutually qubit-wise commuting.

        Returns
        -------
        groups : list[QubitOperator]
            The partition of the Hamiltonian.

        """
        groups = []  # Groups of qubit-wise commuting QubitTerms
        bases = []  # Bases as termTerms

        if use_graph_coloring:
            term_groups = group_up_iterable(list(self.terms_dict.keys()), lambda a, b: a.commute_qw(b))
            for term_group in term_groups:
                H = QubitOperator({term: self.terms_dict[term] for term in term_group}, num_qubits=self._num_qubits)
                groups.append(H)

                if show_bases:
                    factor_dict = {}

                    for term in term_group:
                        for index, factor in term.factor_dict.items():
                            if factor in ["X", "Y", "Z"]:
                                factor_dict[index] = factor

                    bases.append(QubitTerm(factor_dict))

            if show_bases:
                return groups, bases
            else:
                return groups

        # Sorted insertion heuristic https://quantum-journal.org/papers/q-2021-01-20-385/pdf/
        sorted_terms = sorted(self.terms_dict.items(), key=lambda item: abs(item[1]), reverse=True)

        for term, coeff in sorted_terms:
            commute_bool = False
            if len(groups) > 0:
                n = len(groups)
                for i in range(n):
                    commute_bool = bases[i].commute_qw(term)
                    if commute_bool:
                        bases[i].update(term.factor_dict)
                        groups[i].terms_dict[term] = coeff
                        break
            if len(groups) == 0 or not commute_bool:
                groups.append(QubitOperator({term: coeff}, num_qubits=self._num_qubits))
                bases.append(term.copy())

        if show_bases:
            return groups, bases
        else:
            return groups

    #
    # Measurement settings and measurement
    #

    def change_of_basis(self, qarg=None, method="commuting_qw"):
        """Performs several operations on a quantum argument such that the hermitian
        part of self is diagonal when conjugated with these operations.

        Parameters
        ----------
        qarg : QuantumVariable or list[Qubit], optional
            The quantum argument to apply the change of basis on.
        method : str, optional
            The method for calculating the change of basis.
            Available are ``commuting`` (all QubitTerms must mutually commute) and ``commuting_qw`` (all QubitTerms must mutually commute qubit-wise).
            The default is ``commuting_qw``.

        Returns
        -------
        res : QubitOperator
            A qubit operator that contains only diagonal entries (I, Z, P0, P1).

        """
        # Assuming all terms of self commute qubit-wise,
        # the basis change for Pauli factor is trivial:
        # Z stays the same, for X we apply an h gate and for Y an SX gate.

        # For ladder operators, the situation is more intricate.

        # Take for instance the ladder operators A(0)*A(1)*A(2) + h.c.

        # In Bra-Ket form, this is |000><111| + |111><000|

        # The considerations from Selingers Paper https://arxiv.org/abs/2310.12256

        # In this work, the above term is simulated by the following circuit

        #                ┌───┐                                                        ┌───┐
        #   qv_0.0: ─────┤ X ├────────────■─────────────────────────■─────────────────┤ X ├─────
        #                └─┬─┘┌───┐       │                         │            ┌───┐└─┬─┘
        #   qv_0.1: ───────┼──┤ X ├───────■─────────────────────────■────────────┤ X ├──┼───────
        #           ┌───┐  │  └─┬─┘┌───┐  │  ┌───┐┌──────────────┐  │  ┌───┐┌───┐└─┬─┘  │  ┌───┐
        #   qv_0.2: ┤ X ├──■────■──┤ X ├──┼──┤ H ├┤ Rz(-1.0*phi) ├──┼──┤ H ├┤ X ├──■────■──┤ X ├
        #           └───┘          └───┘┌─┴─┐└───┘└──────┬───────┘┌─┴─┐└───┘└───┘          └───┘
        # hs_anc.0: ────────────────────┤ X ├────────────■────────┤ X ├─────────────────────────
        #                               └───┘                     └───┘

        # From this we conclude that H can be expressed as a conjugation of the following form.

        # H = U^dg (|110><110| - |111><111|)/2 U

        # Where U is the following circuit:

        #             ┌───┐
        # qb_90: ─────┤ X ├───────────────
        #             └─┬─┘┌───┐
        # qb_91: ───────┼──┤ X ├──────────
        #        ┌───┐  │  └─┬─┘┌───┐┌───┐
        # qb_92: ┤ X ├──■────■──┤ X ├┤ H ├
        #        └───┘          └───┘└───┘

        # This is because

        # exp(i*t*H) = U^dg MCRZ(i*t) U
        #            = U^dg exp(i*t*(|110><110| - |111><111|)/2) U

        # The bra-ket term is already diagonal but how to express it via operators?

        # The answer is P1(0)*P1(1)*Z(2)

        # From this we conclude the underlying rule here. For ladder terms we can
        # pick an arbitrary qubit that we call "anchor qubit" which is conjugated
        # with an H gate.

        # After performing the conjugation with the CX gates to complete the inverse
        # GHZ preparation, the ladder operator transforms into a chain of projectors
        # whereas the anchor qubit becomes a Z gate.

        n = self.find_minimal_qubit_amount()
        if qarg is not None and not check_for_tracing_mode() and len(qarg) < n:
            raise Exception("Tried to change the basis of an Operator on a quantum argument with insufficient qubits.")

        # This dictionary will contain the new terms/coefficient comination for the
        # diagonal operator
        new_terms_dict = {}

        new_factor_dicts = []
        prefactors = []

        ladder_conjugation_performed = False
        ladder_indices = []

        if method == "commuting_qw":
            # We track which qubit is in which basis to raise an error if a
            # violation with the requirement of qubit wise commutativity is detected.
            basis_dict = {}

            # We iterate through the terms and apply the appropriate basis transformation
            for term, coeff in self.terms_dict.items():
                factor_dict = term.factor_dict
                # This dictionary will contain the factors of the new term
                new_factor_dict = {}

                new_factor_dicts.append(new_factor_dict)

                prefactor = 1
                prefactors.append(prefactor)

                for j in range(n):
                    # If there is no entry in the factor dict, this corresponds to
                    # identity => no basis change required.
                    if j not in factor_dict:
                        continue

                    # If j is already in the basis dict, we assert that the bases agree
                    # (otherwise there is a violation of qubit-wise commutativity)
                    if j in basis_dict:
                        if basis_dict[j] != factor_dict[j]:
                            assert basis_dict[j] in ["Z", "P0", "P1"]
                        new_factor_dict[j] = "Z"
                        continue

                    # We treat ladder operators in the next section
                    if factor_dict[j] not in ["X", "Y", "Z"]:
                        continue

                    # Update the basis dict
                    basis_dict[j] = factor_dict[j]

                    # Append the appropriate basis-change gate
                    if qarg is not None:
                        if factor_dict[j] == "X":
                            h(qarg[j])

                        if factor_dict[j] == "Y":
                            sx(qarg[j])

                    new_factor_dict[j] = "Z"

        if method == "commuting":
            # Calculate S: Matrix where the colums correspond to the binary representation (Z/X) of the Pauli terms
            x_vectors = []
            z_vectors = []
            for term, coeff in self.terms_dict.items():
                x_vector, z_vector = term.binary_representation(n)
                x_vectors.append(x_vector)
                z_vectors.append(z_vector)
            x_matrix = np.stack(x_vectors, axis=1)
            z_matrix = np.stack(z_vectors, axis=1)

            # Find qubits (rows) on which Pauli X,Y,Z operatos act
            qb_indices = []
            for k in range(n):
                if not (np.all(x_matrix[k] == 0) and np.all(z_matrix[k] == 0)):
                    qb_indices.append(k)
            m = len(qb_indices)

            if m == 0:
                new_factor_dicts = [{} for _ in range(self.len())]
                prefactors = [1] * self.len()
            else:
                S = np.vstack((z_matrix[qb_indices], x_matrix[qb_indices]))

                # Construct and apply change of basis
                A, R_inv, h_list, s_list, perm = construct_change_of_basis(S)

                def inv_graph_state(qarg):
                    for i in range(m):
                        for j in range(i):
                            if A[i, j] == 1:
                                cz(qarg[qb_indices[perm[i]]], qarg[qb_indices[perm[j]]])
                    for i in qb_indices:
                        h(qarg[i])

                def change_of_basis(qarg):
                    for i in h_list:
                        h(qarg[qb_indices[i]])
                    for i in s_list:
                        s(qarg[qb_indices[perm[i]]])
                    inv_graph_state(qarg)

                if qarg is not None:
                    change_of_basis(qarg)

                # Construct new QubitOperator
                #
                # Factor (-1) appears if S gate is applied to X, or Hadamard gate H is applied to Y:
                # S^dagger X S = -Y
                # S^dagger Y S = X
                # S^dagger Z S = Z
                # H X H = Z
                # H Y H = -Y
                # H Z H = X
                # For the original Pauli terms this translates to: Factor (-1) appears if S gate is applied to Y, or Hadamard gate H is applied to Y
                # No factor (-1) occurs if H S^{-1} P S H is applied (i.e., H and S) for any P in {X,Y,Z}

                s_vector = np.zeros(m, dtype=int)
                s_vector[s_list] = 1
                h_vector = np.zeros(m, dtype=int)
                h_vector[h_list] = 1
                sh_vector = s_vector[perm] + h_vector % 2
                sign_vector = sh_vector @ (x_matrix[qb_indices] * z_matrix[qb_indices]) % 2

                # Lower triangular part of A
                A_low = np.tril(A)

                for index, z_vector in enumerate(R_inv.T):
                    # Determine the sign of the product of the selected graph state stabilizers:
                    #
                    # Consider product of stabilizers S_{i_1}*S_{i_2}*...*S_{i_m} with (w.l.o.g.) i_1<i_2<...<i_m
                    # For each i: Swap X_i with all Z_i's from stabilizers if index > i such that all Z_i's are on the left of X_i
                    # Calculate the paritiy n1 of the sum of the numbers of 1's with position j>i for each row of the square submatrix A defined by z_vector
                    # Yields a factor (-1)^n1

                    n1 = sum((z_vector @ A_low) * z_vector) % 2

                    # For each i: Count the number of Z_i's: if even, no factor, if odd: factor i (ZX=iY)
                    # Count the number n2 of rows of the square submatrix of A defined by z_vector, such that the number of 1's in each row is odd
                    # This number is always even since A is a symmetric matrix with 0's on the diagonal
                    # Yields a factor i^n2=(-1)^(n2/2)

                    n2 = sum((z_vector @ A) * z_vector % 2)

                    new_factor_dict = {qb_indices[perm[i]]: "Z" for i in range(m) if z_vector[i] == 1}
                    new_factor_dicts.append(new_factor_dict)

                    prefactor = (-1) ** sign_vector[index] * (-1) ** (n1 + n2 / 2)
                    prefactors.append(prefactor)

        processed_ladder_index_sets = []

        # Ladder operators
        for term, coeff in self.terms_dict.items():
            prefactor = prefactors.pop(0)
            new_factor_dict = new_factor_dicts.pop(0)

            # Next we treat the ladder operators
            ladder_operators = [base for base in term.factor_dict.items() if base[1] in ["A", "C"]]
            ladder_operators.sort(key=lambda x: x[0])

            if ladder_operators:
                # The anchor factor is the "last" ladder operator.
                # This is the qubit where the H gate will be executed.
                anchor_factor = ladder_operators[-1]
                new_factor_dict[ladder_operators[-1][0]] = "Z"

                ladder_indices = set(ladder_factor[0] for ladder_factor in ladder_operators)

                # Perform the cnot gates
                for j in range(len(ladder_operators) - 1):
                    if anchor_factor[1] == "C":
                        if ladder_operators[j][1] == "A":
                            new_factor_dict[ladder_operators[j][0]] = "P1"
                        else:
                            new_factor_dict[ladder_operators[j][0]] = "P0"
                    elif ladder_operators[j][1] == "A":
                        new_factor_dict[ladder_operators[j][0]] = "P0"
                    else:
                        new_factor_dict[ladder_operators[j][0]] = "P1"

                for ind_set in processed_ladder_index_sets:
                    if ind_set.intersection(ladder_indices):
                        if ladder_indices != ind_set:
                            raise Exception(
                                "Tried to perform change of basis on operator containing non-matching ladder indices"
                            )
                        break
                else:
                    # Perform the cnot gates
                    if qarg is not None:
                        for j in range(len(ladder_operators) - 1):
                            cx(qarg[anchor_factor[0]], qarg[ladder_operators[j][0]])

                        # Execute the H-gate
                        h(qarg[anchor_factor[0]])

                    processed_ladder_index_sets.append(ladder_indices)

                prefactor *= 0.5

            for k, v in term.factor_dict.items():
                if v in ["P0", "P1"]:
                    new_factor_dict[k] = v

            new_term = QubitTerm(new_factor_dict)
            new_terms_dict[new_term] = prefactor * self.terms_dict[term]

        return QubitOperator(new_terms_dict, num_qubits=self._num_qubits)

    def get_conjugation_circuit(self):
        # This method returns a QuantumCircuit that should be applied
        # before a measurement of self is peformed.
        # The method assumes that all terms within this Operator commute qubit-
        # wise. For instance, if an X operator is supposed to be measured,
        # the conjugation circuit will contain an H gate at that point,
        # because the X operator can be measured by measuring the Z Operator
        # in the H-transformed basis.

        # For the ladder operators, the conjugation circuit not this straight-
        # forward. To understand how we measure the ladder operators, consider
        # the operator

        # H = (A(0)*A(1)*A(2) + h.c.)
        #   = (|000><111| + |111><000|)

        # The considerations from Selingers Paper https://arxiv.org/abs/2310.12256
        # motivate that H can be expressed as a conjugation of the following form.

        # H = U^dg (|110><110| - |111><111|)/2 U

        # This is because

        # exp(i*t*H) = U^dg MCRZ(i*t) U
        #            = U^dg exp(i*t*(|110><110| - |111><111|)/2) U

        # We use this insight because the Operator
        # |111><111| - |110><110| = |11><11| (x) (|0><0| - |1><1|)
        # = |11><11| (x) Z
        # can be measured via postprocessing.

        # The postprocessing to do is essentially measuring the last qubit as
        # a regular Z operator and only add the result to the expectation value
        # if the first two qubits are measured to be in the |1> state.
        # If they are in any other state nothing should be added.

        # From this we can also conclude how the conjugation circuit needs to
        # look like: Essentially like the conjugation circuit from the paper.

        # For our example above (when simulated) gives:

        #                ┌───┐                                                        ┌───┐
        #   qv_0.0: ─────┤ X ├────────────■─────────────────────────■─────────────────┤ X ├─────
        #                └─┬─┘┌───┐       │                         │            ┌───┐└─┬─┘
        #   qv_0.1: ───────┼──┤ X ├───────■─────────────────────────■────────────┤ X ├──┼───────
        #           ┌───┐  │  └─┬─┘┌───┐  │  ┌───┐┌──────────────┐  │  ┌───┐┌───┐└─┬─┘  │  ┌───┐
        #   qv_0.2: ┤ X ├──■────■──┤ X ├──┼──┤ H ├┤ Rz(-1.0*phi) ├──┼──┤ H ├┤ X ├──■────■──┤ X ├
        #           └───┘          └───┘┌─┴─┐└───┘└──────┬───────┘┌─┴─┐└───┘└───┘          └───┘
        # hs_anc.0: ────────────────────┤ X ├────────────■────────┤ X ├─────────────────────────
        #                               └───┘                     └───┘

        # Where the construction of the MCRZ gate is is encoded into the Toffolis
        # and the controlled RZ-Gate.

        # The conjugation circuit therefore needs to look like this:

        #             ┌───┐
        # qb_90: ─────┤ X ├───────────────
        #             └─┬─┘┌───┐
        # qb_91: ───────┼──┤ X ├──────────
        #        ┌───┐  │  └─┬─┘┌───┐┌───┐
        # qb_92: ┤ X ├──■────■──┤ X ├┤ H ├
        #        └───┘          └───┘└───┘

        # To learn more about how the post-processing is implemented check the
        # comments of QubitTerm.serialize

        # ===============

        # Create a QuantumCircuit that contains the conjugation

        n = self.find_minimal_qubit_amount()
        qc = QuantumCircuit(n)

        # We track which qubit is in which basis to raise an error if a
        # violation with the requirement of qubit wise commutativity is detected.
        basis_dict = {}

        # We iterate through the terms and apply the appropriate basis transformation
        for term, coeff in self.terms_dict.items():
            factor_dict = term.factor_dict
            for j in range(n):
                # If there is no entry in the factor dict, this corresponds to
                # identity => no basis change required.
                if j not in factor_dict:
                    continue

                # If j is already in the basis dict, we assert that the bases agree
                # (otherwise there is a violation of qubit-wise commutativity)
                if j in basis_dict:
                    assert basis_dict[j] == factor_dict[j]
                    continue

                # We treat ladder operators in the next section
                if factor_dict[j] not in ["X", "Y", "Z"]:
                    continue

                # Update the basis dict
                basis_dict[j] = factor_dict[j]

                # Append the appropriate basis-change gate
                if factor_dict[j] == "X":
                    qc.h(j)
                if factor_dict[j] == "Y":
                    qc.sx(j)

            # Next we treat the ladder operators
            ladder_operators = [base for base in term.factor_dict.items() if base[1] in ["A", "C"]]

            if ladder_operators:
                # The anchor factor is the "last" ladder operator.
                # This is the qubit where the H gate will be executed.
                anchor_factor = ladder_operators[-1]

                # Flip the anchor qubit if the ladder operator is an annihilator
                if anchor_factor[1] == "C":
                    qc.x(anchor_factor[0])

                # Perform the cnot gates
                for j in range(len(ladder_operators) - 1):
                    qc.cx(anchor_factor[0], ladder_operators[j][0])

                # Flip the anchor qubit back
                if anchor_factor[1] == "C":
                    qc.x(anchor_factor[0])

                # Execute the H-gate
                qc.h(anchor_factor[0])

        return qc, QubitOperator(self.terms_dict, num_qubits=self._num_qubits)

    def get_operator_variance(self, n=1):
        """Estimate the variance of the hermitian part of the operator, averaged over all states.

        The expectation-value measurement uses this estimate to distribute the shots over
        the measurement groups, following https://quantum-journal.org/papers/q-2021-01-20-385/pdf/.

        Normally to compute the variance of an operator, the distribution has to be known.
        Since the distribution is not known without querying the quantum device,
        the authors estimate the variance as the expectation value of a distribution
        of quantum states. This distribution is uniform across the unit sphere.

        For an arbitrary Pauli-Operator P != I they conclude

        E(Var(P)) = alpha_n = 1 - 1/(2^n + 1)

        Where 2^n is the dimension of the comprising space

        Since the QubitOperator class also contains A, C and P operators, we have to
        do more work.

        To understand how the variance can be estimated, recall that every
        QubitOperator O can be transformed to a sum of Pauli strings

        Var(O) = Var(sum_i(c_i*P_i))
               = sum_i(Var(c_i*P_i)) + 2*sum_[0<=i<j<=n](Cov(c_i*P_i,c_j*P_j))

        The last line can be found in https://arxiv.org/pdf/1907.13623 section 10.1.
        Theorem 2 of that very same source states that for the above distribution
        of states, we have E(Cov(P_i, P_j)) = 0 if P_i != P_j

        From that we conclude

        E(Var(O)) = sum_i(E(Var(c_i*P_i)))
                  = sum_i(abs(c_i)**2*E(Var(P_i)))
                  = alpha_n * sum_i(abs(c_i)**2)

        It therefore suffices to compute the variance of the Pauli form of the
        QubitOperator.

        Parameters
        ----------
        n : int, optional
            The number of qubits of the state space. The default is 1.

        Returns
        -------
        float
            The variance averaged over all states, alpha_n * sum_i(abs(c_i)**2), where the
            sum runs over the non-identity Pauli terms.

        """
        var = 0
        pauli_form = self.hermitize().to_pauli()
        for term, coeff in pauli_form.terms_dict.items():
            if len(term.factor_dict) != 0:
                var += abs(coeff) ** 2
        alpha_n = 1 - 1 / (2**n + 1)

        return var * alpha_n

    def expectation_value(
        self,
        state_prep: Callable[..., QuantumVariable],
        *,
        atol: float | None = None,
        rtol: float | None = None,
        diagonalization_method: Literal["commuting", "commuting_qw"] | None = None,
        backend: BackendLike | None = None,
        compile: bool = True,
        compilation_kwargs: dict[Any, Any] | None = None,
        precompiled_qc: QuantumCircuit | None = None,
        precision: float | None = None,
        diagonalisation_method: Literal["commuting", "commuting_qw"] | None = None,
        subs_dic: dict[Any, Any] | None = None,
    ) -> Callable[..., float | jax.Array]:
        r"""Return a function that estimates the expectation value of the operator.

        The returned function passes its arguments to ``state_prep``, measures
        the operator on the prepared state $\ket{\psi}$ and returns an estimate
        of $\bra{\psi}H\ket{\psi}$. It can be called in static mode, where the
        circuits are run on a backend, and inside :ref:`Jasp <jasp>` functions,
        where the measurement is traced with :func:`~qrisp.jasp.sample`.

        Only the **hermitian part** of the operator $O$ is measured:

        .. math::

            H = (O + O^\dagger)/2

        **How the measurement works**

        #. The terms of $H$ are split into groups of commuting terms, as
           selected by ``diagonalization_method``.
        #. For each group, the prepared state is followed by a change of basis
           that diagonalizes the group, and the qubits are measured in the
           computational basis.
        #. The expectation value of each group is computed from the measured
           bitstrings, and the results are summed.

        Each evaluation therefore runs one circuit per group. The grouping and
        the shot allocation depend only on the operator, so they are computed
        once, when ``expectation_value`` is called, and reused by every
        evaluation of the returned function. Later in-place changes of the
        operator, for example with ``+=``, do not affect a function that was
        already created.

        **Precision and number of shots**

        The result is a statistical estimate. Its precision is set by the
        targeted standard deviation $\epsilon$ of the estimate, given either as
        an absolute value with ``atol`` or relative to the size of the
        operator with ``rtol``:

        .. math::

            \epsilon = \texttt{atol}
            \qquad\text{or}\qquad
            \epsilon = \texttt{rtol} \cdot \|H\|_1,
            \qquad
            \|H\|_1 = \sum_{P \neq I} |c_P|.

        Here, $H = \sum_P c_P P$ is the decomposition of $H$ into Pauli
        strings $P$. The identity term is left out because it does not need to
        be measured. If neither ``atol`` nor ``rtol`` is given, ``rtol=0.01``
        is used.

        The shots are distributed over the groups in proportion to the
        standard deviations $\sigma_i$ of the groups, which minimizes the total
        number of shots for a given $\epsilon$. Group $i$ receives

        .. math::

            N_i = \left\lceil \frac{\sigma_i \sum_j \sigma_j}{\epsilon^2} \right\rceil

        shots. The $\sigma_i$ cannot be known before measuring, so they are
        estimated as the average over all states, following
        `Crawford et al. <https://quantum-journal.org/papers/q-2021-01-20-385/>`_.
        $\epsilon$ is therefore a target rather than a guaranteed bound.

        The total number of shots grows as $1/\epsilon^2$:

        * With ``atol``, it grows quadratically with the size of the operator:
          measuring $100 H$ to the same ``atol`` takes $10^4$ times as many
          shots as measuring $H$.
        * With ``rtol``, it does not depend on the size of the operator. For a
          sum of Pauli strings, it is at most $1/\texttt{rtol}^2$ plus one
          shot per group, i.e., about $10^4$ shots for the default
          ``rtol=0.01``.

        Use ``rtol`` to keep the measurement cost bounded, and ``atol`` when a
        fixed absolute accuracy is required, for example chemical accuracy
        for molecular energies.

        .. note::

            In Jasp mode, the state is always prepared by ``state_prep`` and
            simulated by the Jasp interpreter. ``backend``, ``compile=False``,
            ``compilation_kwargs``, ``precompiled_qc`` and ``subs_dic`` only
            apply to static execution and raise a ``ValueError`` in Jasp mode.

        Parameters
        ----------
        state_prep : callable
            A function returning the :ref:`QuantumVariable` whose state is
            measured. The arguments of the returned function are passed to
            ``state_prep``. They can only be classical values, because a
            quantum state cannot be copied for repeated measurements
            (no-cloning theorem).
        atol : float, optional
            Targeted standard deviation of the estimate, as an absolute value.
            Cannot be combined with ``rtol``.
        rtol : float, optional
            Targeted standard deviation of the estimate, relative to the sum
            $\|H\|_1$ of the absolute values of the non-identity Pauli
            coefficients. Cannot be combined with ``atol``. If neither
            ``atol`` nor ``rtol`` is given, ``rtol=0.01`` is used.
        diagonalization_method : str, optional
            How the terms are grouped for measurement. The default is
            ``"commuting_qw"``.

            * ``"commuting_qw"``: terms that commute qubit-wise are grouped.
              The change of basis only uses single-qubit gates.
            * ``"commuting"``: terms that commute are grouped. This yields
              fewer groups and therefore fewer shots, but the change of basis
              requires entangling gates.

        backend : BackendLike, optional
            The backend that runs the circuits. By default, the backend of the
            :ref:`QuantumSession` of the prepared variable is used if it has
            one, and the default simulator otherwise.
        compile : bool, optional
            Whether to compile the :ref:`QuantumSession` before measuring. The
            default is ``True``.
        compilation_kwargs : dict, optional
            Keyword arguments for the compilation. For more details, see
            :meth:`QuantumSession.compile <qrisp.QuantumSession.compile>`.
        precompiled_qc : QuantumCircuit, optional
            A compiled circuit that prepares the state. If given,
            ``state_prep`` is not called, and the operator is measured on the
            first qubits of this circuit. Combined with the ``subs_dic``
            argument of the returned function, a parametrized circuit can be
            evaluated for many parameter values without recompiling it.
        precision : float, optional
            Deprecated. Use ``atol``, which has the same meaning.
        diagonalisation_method : str, optional
            Deprecated. Use ``diagonalization_method``.
        subs_dic : dict, optional
            Deprecated. Pass ``subs_dic`` to the returned function instead.

        Returns
        -------
        callable
            A function ``f(*args, subs_dic=None)`` that returns the estimated
            expectation value: a ``float`` in static mode and a
            zero-dimensional ``jax.Array`` in Jasp mode. ``args`` are passed to
            ``state_prep``. ``subs_dic`` maps the SymPy symbols of circuits with
            :ref:`abstract parameters <QuantumCircuit>` to values for this
            evaluation. It cannot be used in Jasp mode.

        Raises
        ------
        ValueError
            If more than one of ``atol``, ``rtol`` and ``precision`` is given,
            if a tolerance is not a finite positive number, if both spellings
            of the diagonalization method are given, if the diagonalization
            method is unknown, or if an argument that only applies to static
            execution is used in Jasp mode.
        TypeError
            When the returned function is evaluated, if ``state_prep`` does not
            return a :ref:`QuantumVariable`.

        Warns
        -----
        QrispDeprecationWarning
            If ``precision``, ``diagonalisation_method`` or ``subs_dic`` is
            passed.

        Examples
        --------
        We define a Hamiltonian, and measure its expectation value for the
        state of a :ref:`QuantumFloat`. We prepare the state

        .. math::

            \ket{\psi_{\theta}} = (\cos(\theta)\ket{0}+\sin(\theta)\ket{1})^{\otimes 2}

        ::

            from qrisp import *
            from qrisp.operators import X, Y, Z
            import numpy as np

            def state_prep(theta):
                qv = QuantumFloat(2)

                ry(theta, qv)

                return qv

        and compute the expectation value of the Hamiltonian $H=Z_0Z_1$ for
        the state $\ket{\psi_{\theta}}$:

        ::

            H = Z(0)*Z(1)

            ev_function = H.expectation_value(state_prep)

            print(ev_function(np.pi/2))
            # Yields: 0.010126265783222899

        The exact value is $0$. Since $\|H\|_1 = 1$, the default ``rtol=0.01``
        targets a standard deviation of $0.01$.

        Similarly, expectation values can be calculated with Jasp:

        ::

            @jaspify(terminal_sampling=True)
            def main():

                H = Z(0)*Z(1)

                ev_function = H.expectation_value(state_prep)

                return ev_function(np.pi/2)

            print(main())
            # Yields: 0.010126265783222899

        **Absolute and relative tolerance**

        For the Heisenberg interaction $H = X_0X_1 + Y_0Y_1 + Z_0Z_1$, we have
        $\|H\|_1 = 3$. The default ``rtol=0.01`` therefore targets a standard
        deviation of $0.03$. To target a standard deviation of $0.01$
        instead, either tighten ``rtol`` or specify ``atol``:

        ::

            H = X(0)*X(1) + Y(0)*Y(1) + Z(0)*Z(1)

            ev_rel = H.expectation_value(state_prep)              # epsilon = 0.03
            ev_abs = H.expectation_value(state_prep, atol=0.01)   # epsilon = 0.01

        Both estimate the same value; ``ev_abs`` uses about nine times as many
        shots. For $100 H$, ``rtol=0.01`` targets $\epsilon = 3$ with the same
        number of shots as for $H$, while ``atol=0.01`` would need $10^4$
        times as many shots as for $H$.

        **Evaluating a parametrized circuit**

        To evaluate the same circuit for many parameter values, compile it
        once with :ref:`abstract parameters <QuantumCircuit>` and pass the
        values to the returned function:

        ::

            from sympy import Symbol

            theta = Symbol("theta")
            qc = state_prep(theta).qs.compile()

            H = Z(0)*Z(1)
            ev_function = H.expectation_value(state_prep, precompiled_qc=qc)

            energies = [ev_function(subs_dic={theta: t}) for t in np.linspace(0, np.pi, 5)]

        **Inspecting the circuits sent to the backend**

        When evaluating an expectation value, the operator is grouped by
        commutativity, change-of-basis gates are appended to the state
        preparation circuit, and one circuit per group is submitted to
        the backend — details that are not obvious from the operator
        expression.  You can inspect these circuits by passing a
        :class:`~qrisp.interface.QrispSimulatorBackend` with a
        :class:`~qrisp.PassManager` that ends with
        :func:`~qrisp.visualize`:

        .. code-block:: python

            from qrisp import QuantumFloat, ry, PassManager, visualize, decompose
            from qrisp.operators import X, Z
            from qrisp.interface import QrispSimulatorBackend
            import numpy as np

            def state_prep(theta):
                qv = QuantumFloat(2)
                ry(theta, qv)
                return qv

            H = X(0)*Z(1) + Z(0)*X(1) + X(0)

            pm = PassManager()
            pm += decompose()
            pm += visualize
            backend = QrispSimulatorBackend(pm=pm)

            ev_function = H.expectation_value(state_prep, backend=backend)
            result = ev_function(np.pi/2)

        .. code-block:: none

                   ┌─────────┐┌───┐┌─┐
             qv.0: ┤ Ry(π/2) ├┤ H ├┤M├
                   ├─────────┤└┬─┬┘└╥┘
             qv.1: ┤ Ry(π/2) ├─┤M├──╫─
                   └─────────┘ └╥┘  ║
            cb_15: ═════════════╬═══╩═
                                ║
            cb_16: ═════════════╩═════

                   ┌─────────┐     ┌─┐
             qv.0: ┤ Ry(π/2) ├─────┤M├───
                   ├─────────┤┌───┐└╥┘┌─┐
             qv.1: ┤ Ry(π/2) ├┤ H ├─╫─┤M├
                   └─────────┘└───┘ ║ └╥┘
            cb_21: ═════════════════╩══╬═
                                       ║
            cb_22: ════════════════════╩═

        The operator contains three terms.  ``X(0)*Z(1)`` and ``X(0)``
        commute qubit-wise and are measured together in the first circuit
        (an H gate rotates X to Z on qubit 0).  ``Z(0)*X(1)`` does not
        commute with the others and requires a separate circuit (with an
        H gate on qubit 1).  :func:`~qrisp.visualize` reveals exactly
        which circuits reach the backend and how the basis rotations are
        applied.

        """
        if diagonalization_method is not None and diagonalisation_method is not None:
            raise ValueError("Specify only one of diagonalization_method and diagonalisation_method.")

        if diagonalisation_method is not None:
            warnings.warn(
                "diagonalisation_method is deprecated; use diagonalization_method instead.",
                QrispDeprecationWarning,
                stacklevel=2,
            )
            diagonalization_method = diagonalisation_method

        if diagonalization_method is None:
            diagonalization_method = "commuting_qw"
        if diagonalization_method not in ["commuting", "commuting_qw"]:
            raise ValueError(f"Unknown diagonalization method: {diagonalization_method}.")

        if precision is not None:
            if atol is not None or rtol is not None:
                raise ValueError("Specify only one of precision, atol and rtol.")
            _check_tolerance("precision", precision)
            warnings.warn(
                "precision is deprecated; use atol, which has the same meaning, "
                "or rtol for a tolerance relative to the size of the operator.",
                QrispDeprecationWarning,
                stacklevel=2,
            )
            atol = precision

        # Arguments that only apply to backend execution.
        static_only_arguments = [
            name
            for name, given in (
                ("backend", backend is not None),
                ("compile=False", compile is not True),
                ("compilation_kwargs", compilation_kwargs is not None),
                ("precompiled_qc", precompiled_qc is not None),
                ("subs_dic", subs_dic is not None),
            )
            if given
        ]
        if check_for_tracing_mode():
            _check_jasp_arguments(static_only_arguments)

        if subs_dic is not None:
            warnings.warn(
                "Passing subs_dic to expectation_value is deprecated; pass it to the returned function "
                "instead, e.g. H.expectation_value(state_prep)(subs_dic=...).",
                QrispDeprecationWarning,
                stacklevel=2,
            )

        atol, rtol = _resolve_tolerances(atol, rtol)

        # Everything that depends only on the operator is computed once here. The plan is
        # built from a normalized copy, so later in-place changes of self do not affect it.
        plan = _create_measurement_plan(self, diagonalization_method)
        shots = plan.allocate_shots(atol=atol, rtol=rtol)
        num_qubits = plan.num_qubits
        fixed_subs_dic = subs_dic or {}

        def return_function(*args, subs_dic=None):

            if check_for_tracing_mode():
                call_arguments = (
                    ["subs_dic"] if subs_dic is not None and "subs_dic" not in static_only_arguments else []
                )
                _check_jasp_arguments(static_only_arguments + call_arguments)
                return _jasp_expectation_value_helper(plan, state_prep, shots, state_args=args)

            if precompiled_qc is not None:
                qarg = QuantumVariable(num_qubits)
            else:
                qarg = state_prep(*args)

            return _expectation_value_helper(
                plan,
                qarg,
                shots,
                backend=backend,
                compile=compile,
                compilation_kwargs=compilation_kwargs,
                subs_dic={**fixed_subs_dic, **(subs_dic or {})},
                precompiled_qc=precompiled_qc,
            )

        return return_function

    #
    # Trotterization
    #

    def trotterization(self, order=1, method="commuting_qw", forward_evolution=True):
        r"""Returns a function for performing Hamiltonian simulation, i.e., approximately implementing the unitary operator $U(t) = e^{-itH}$ via Trotterization.
        Note that this method will always simulate the **hermitized** operator, i.e.

        .. math::

            H = (O + O^\dagger)/2


        Parameters
        ----------
        order : int, optional
            The order of Trotter-Suzuki formula.
            Available are `1` and `2`, corresponding to the first and second order formulae.
        method : str, optional
            The method for grouping the QubitTerms.
            Available are ``commuting`` (groups such that all QubitTerms mutually commute) and ``commuting_qw`` (groups such that all QubitTerms mutually commute qubit-wise).
            The default is ``commuting_qw``.
        forward_evolution : bool, optional
            If set to False $U(t)^\dagger = e^{itH}$ will be executed (usefull for quantum phase estimation). The default is ``True``.

        Returns
        -------
        callable
            A Python function that implements the first order Suzuki-Trotter formula.
            Given a Hamiltonian $H=H_1+\dotsb +H_m$ the unitary evolution $e^{-itH}$ is
            approximated by

            .. math::

                e^{-itH}\approx U(t,N)=\left(e^{-iH_1t/N}\dotsb e^{-iH_mt/N}\right)^N

            for the first order Trotterization, and for the second order

            .. math::

                e^{-itH} \approx U_2(t, N) = \left( e^{-iH_1 \frac{t}{2N}} e^{-iH_2 \frac{t}{2N}} \dotsb e^{-iH_m \frac{t}{N}} \dotsb e^{-iH_2 \frac{t}{2N}} e^{-iH_1 \frac{t}{2N}} \right)^N.

            This function receives the following arguments:

            * qarg : :ref:`QuantumVariable`
                The quantum argument.
            * t : float, optional
                The evolution time $t$. The default is 1.
            * steps : int, optional
                The number of Trotter steps $N$. The default is 1.
            * iter : int, optional
                The number of iterations the unitary $U(t,N)$ is applied. The default is 1.

        Examples
        --------
        We simulate a simple QubitOperator.

        >>> from sympy import Symbol
        >>> from qrisp.operators import A,C,Z,Y
        >>> from qrisp import QuantumVariable
        >>> O = A(0)*C(1)*Z(2) + Y(3)
        >>> U = O.trotterization()
        >>> qv = QuantumVariable(4)
        >>> t = Symbol("t")
        >>> U(qv, t = t)
        >>> print(qv.qs)
        QuantumCircuit:
        ---------------
              ┌───┐                      ┌───┐┌────────────┐┌───┐          ┌───┐
        qv.0: ┤ X ├──────────────────────┤ X ├┤ Rz(-0.5*t) ├┤ X ├──────────┤ X ├
              └─┬─┘     ┌───┐     ┌───┐  └─┬─┘├───────────┬┘└─┬─┘┌───┐┌───┐└─┬─┘
        qv.1: ──■───────┤ H ├─────┤ X ├────■──┤ Rz(0.5*t) ├───■──┤ X ├┤ H ├──■──
                        └───┘     └─┬─┘       └───────────┘      └─┬─┘└───┘
        qv.2: ──────────────────────■──────────────────────────────■────────────
              ┌────┐┌───────────┐┌──────┐
        qv.3: ┤ √X ├┤ Rz(2.0*t) ├┤ √Xdg ├───────────────────────────────────────
              └────┘└───────────┘└──────┘
        Live QuantumVariables:
        ----------------------
        QuantumVariable qv

        Execute a simulation:

        >>> print(qv.get_measurement(subs_dic = {t : 0.5}))
        {'0000': 0.77015, '0001': 0.22985}

        """
        O = self.hermitize().eliminate_ladder_conjugates()
        commuting_groups = O.group_up(lambda a, b: a.commute_pauli(b))

        if method == "commuting_qw":
            com_qw_cache = []
            for com_group in commuting_groups:
                qw_groups = com_group.group_up(lambda a, b: a.commute_qw(b) and a.ladders_agree(b))
                com_qw_cache.append(qw_groups)

            # Lazy cache: this level's structural result can only be obtained via a
            # real qarg (change_of_basis's internal qubit-count check requires one
            # outside tracing mode), so populate it on first real invocation.
            intersect_cache = {}

            def trotter_step(qarg, t, steps):
                for qw_groups in com_qw_cache:
                    for qw_group in qw_groups:
                        with conjugate(qw_group.change_of_basis)(qarg) as diagonal_operator:
                            key = id(qw_group)
                            cached = intersect_cache.get(key)
                            if cached is None:
                                cached = diagonal_operator.group_up(lambda a, b: not a.intersect(b))
                                intersect_cache[key] = cached
                            for intersect_group in cached:
                                for term, coeff in intersect_group.terms_dict.items():
                                    coeff = jnp.real(coeff)
                                    term.simulate(
                                        -coeff * t / steps * (-1) ** int(forward_evolution),
                                        qarg,
                                    )

        if method == "commuting":
            com_qw_cache = []
            for com_group in commuting_groups:
                qw_groups = com_group.group_up(lambda a, b: a.ladders_agree(b))
                com_qw_cache.append((com_group, qw_groups))

            intersect_cache = {}

            def trotter_step(qarg, t, steps):
                for com_group, qw_groups in com_qw_cache:
                    for qw_group in qw_groups:
                        with conjugate(com_group.change_of_basis)(qarg, method="commuting") as diagonal_operator:
                            key = id(com_group)
                            cached = intersect_cache.get(key)
                            if cached is None:
                                cached = diagonal_operator.group_up(lambda a, b: not a.intersect(b))
                                intersect_cache[key] = cached
                            for intersect_group in cached:
                                for term, coeff in intersect_group.terms_dict.items():
                                    coeff = jnp.real(coeff)
                                    term.simulate(
                                        -coeff * t / steps * (-1) ** int(forward_evolution),
                                        qarg,
                                    )

        def U(qarg, t=1, steps=1, iter=1):
            if check_for_tracing_mode():
                for i in jrange(iter * steps):
                    if order == 1:
                        trotter_step(qarg, t, steps)
                    elif order == 2:
                        trotter_step(qarg, t, steps * 2)
                        with invert():
                            trotter_step(qarg, -t, steps * 2)
            else:
                merge([qarg])
                with IterationEnvironment(qarg.qs, iter * steps):
                    if order == 1:
                        trotter_step(qarg, t, steps)
                    elif order == 2:
                        trotter_step(qarg, t, steps * 2)
                        with invert():
                            trotter_step(qarg, -t, steps * 2)

        return U

    #
    # QDrift
    #

    def qdrift(self, forward_evolution=True):
        r"""Simulates the time-evolution of a quantum state under a Hamiltonian using the **QDrift** algorithm.

        QDrift (`Quantum Stochastic Drift Protocol <https://arxiv.org/pdf/1811.08017>`_) approximates the exact
        time-evolution operator

        .. math::
            U(t) = e^{-i H t}, \qquad 
            H = \sum_j h_j H_j,

        by replacing it with a stochastic product of simpler exponentials

        .. math::
            \tilde{U}(t) = \prod_{k=1}^N e^{-i \, \tau \, H_{j_k}},

        where each term :math:`H_j` is sampled independently with probability

        .. math::
            p_j = \frac{|h_j|}{\lambda}, \qquad 
            \lambda = \sum_j |h_j|.
        
        Each sampled exponential uses a fixed time-step parameter 
        
        .. math:: 
            \tau = \frac{\lambda t}{N}.

        The number of samples :math:`N` controls the overall simulation accuracy. 
        Achieving a target precision :math:`\epsilon` requires

        .. math::
            N = \mathcal{O}\!\left( \frac{\lambda^2 t^2}{\epsilon} \right).

        QDrift is particularly suited for large quantum systems whose Hamiltonian are decomposed into a sum of local Pauli terms. 

        Parameters
        ----------
        forward_evolution : bool, optional
            If set to False, $U(t)^\dagger = e^{itH}$ will be executed (usefull for quantum phase estimation). The default is True.

        Returns
        -------
        callable
            A function that implements QDrift.
            This function receives the following arguments:

            * qarg : :ref:`QuantumVariable`
                The quantum argument.
            * t : float, optional
                The evolution time $t$. The default is 1.0.
            * samples : int, optional
                The number of random samples $N$ (the number of exponentials in the product). The default is 100.
                Larger values yield higher accuracy at the cost of higher runtime.
            * seed : int, optional
                Seed for pseudo-random number generator. The default is 42.
            * iter : int, optional
                The number of iterations the unitary $U(t,N)$ is applied. The default is 1.
        
        Examples
        --------
        Below is an example usage of the :func:`qdrift` function to simulate a quantum system governed
        by an Ising Hamiltonian on a one-dimensional chain graph.

        In this example, we build a chain graph, define an Ising Hamiltonian with given coupling and
        magnetic field strengths, and compute the magnetization of the system over a range of evolution
        times using the QDrift algorithm.

        ::

            import matplotlib.pyplot as plt
            import networkx as nx
            import numpy as np
            from qrisp import QuantumVariable
            from qrisp.operators import X, Z, QubitOperator

            # Helper functions
            def generate_chain_graph(N):
                G = nx.Graph()
                G.add_edges_from((k, k+1) for k in range(N-1))
                return G

            def create_ising_hamiltonian(G, J, B):
                # H = -J ∑ Z_i Z_{i+1} - B ∑ X_i
                H = sum(-J * Z(i)*Z(j) for (i,j) in G.edges()) \
                    + sum(B * X(i) for i in G.nodes())
                return H

            def create_magnetization(G):
                return (1.0 / G.number_of_nodes()) * sum(Z(i) for i in G.nodes())

            # Simulation setup
            G = generate_chain_graph(6)
            H = create_ising_hamiltonian(G, J=1.0, B=1.0)
            U = H.qdrift()
            M = create_magnetization(G)

            # Choose N according to the theoretical scaling.
            # The QDrift bound suggests:  N ≈ ceil(2 (λ t)² / ε), where λ = ∑|h_j|. 
            # Choose any alternative formula for N, 
            # depending on desired accuracy and runtime.
            lam = np.sum(np.abs(H.coeffs()))
            epsilon = 0.1

            def psi(t):
                qv = QuantumVariable(G.number_of_nodes())
                N = int(np.ceil(2 * (lam * t) ** 2) / epsilon)
                U(qv, t=t, samples=N)
                return qv

            # Compute magnetization expectation.
            T_values = np.arange(0, 1.5, 0.05)
            M_values = []
            for t in T_values:
                ev_M = M.expectation_value(psi, atol=0.01)
                M_values.append(float(ev_M(t)))

            plt.scatter(T_values, M_values, color='#6929C4', marker="o", 
                        linestyle="solid", s=20, label=r"Ising chain")
            plt.xlabel(r"Evolution time", fontsize=15, color="#444444")
            plt.ylabel(r"Magnetization", fontsize=15, color="#444444")
            plt.legend(fontsize=15, labelcolor="#444444")
            plt.tick_params(axis='both', labelsize=12)
            plt.grid()
            plt.show()

        .. image:: /_static/qdrift.png
            :alt: QDRIFT Ising magnetization simulation
            :align: center
            :width: 600px

        For the sake of demonstration, this example uses the **theoretical bound**

        .. math::
            N = \left\lceil \frac{2 \lambda^2 t^2}{\epsilon} \right\rceil,

        where :math:`\lambda = \sum_j |h_j|` and :math:`\epsilon` is the target precision.

        While this choice guarantees the formal error bound from 
        `Random Compiler for Fast Hamiltonian Simulation, Physical Review Letters 123, 070503 (2019) <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.123.070503>`_, 
        it can produce extremely large circuit depths (here on the order of up to thousands of Pauli rotations).

        QDrift is not ideal for Hamiltonians with many large coefficients (like the Ising chain),
        because the total weight :math:`\lambda` is high, leading to large :math:`N`.
        However, it is very effective for sparse or weakly weighted Hamiltonians
        where :math:`\lambda` is small—common in chemistry or local lattice models—
        making it a powerful tool for large-scale quantum simulations with bounded resources.

        """
        # JAX-traceable implementation of https://arxiv.org/pdf/1811.08017.
        # We create a list of term.simulate functions for all terms in the operator
        # and use the q_switch with classical index to apply the j-th function
        # within a (dynamic) loop where j is sampled at random.
        O = self.hermitize().eliminate_ladder_conjugates()
        terms = list(O.terms_dict.keys())
        coeffs = np.array(list(O.terms_dict.values()))
        signs = (-1) ** int(not forward_evolution) * jnp.sign(coeffs)

        # List of functions performing forward evolution e^{-itH_j}.
        branches = [terms[j].simulate for j in range(len(terms))]

        # Calculate probability distribution for random sampling of terms.
        lambda_ = np.sum(np.abs(coeffs))
        probs = np.abs(coeffs) / lambda_

        def U(qarg, t=1.0, samples=100, seed=42, iter=1):

            key = random.key(seed)
            tau = lambda_ * t / jnp.maximum(samples, 1)

            for i in jrange(samples * iter):
                # Sample index j.
                subkey = random.fold_in(key, i)
                j = random.choice(subkey, a=len(probs), p=probs)
                # Apply e^{-i tau H_j}.
                q_switch(j, branches, tau * signs[j], qarg)

        return U

    #
    # LCU
    #

    def lcu_decomposition(self) -> tuple[npt.NDArray[np.floating[Any]], list[Callable[..., Any]], bool]:
        r"""Decomposes the operator into a Linear Combination of Unitaries (LCU).

        The Pauli representation reads

        .. math::

            O = \sum_{i=0}^{M-1} \alpha_i P_i = \sum_{i=0}^{M-1} |\alpha_i| (e^{i \theta_i} P_i)

        where $\alpha_i \in \mathbb{C}$ are coefficients and $P_i \in \{I, X, Y, Z\}^{\otimes n}$
        are Pauli operators. The returned coefficients $|\alpha_i|$ are real and nonnegative, and
        each phase $e^{i \theta_i}$ (including $\pm 1$ signs) is absorbed into the corresponding
        Pauli unitary via a global phase shift.

        Returns
        -------
        coeffs : numpy.ndarray
            Real nonnegative coefficients $|\alpha_i|$.
        unitaries : list[Callable]
            Callables applying each phased Pauli unitary $e^{i \theta_i} P_i$ to a
            :ref:`QuantumVariable`.
        is_hermitian : bool
            ``True`` if every emitted unitary is Hermitian (all Pauli coefficients are real up to
            numerical precision), ``False`` otherwise.

        Examples
        --------
        >>> from qrisp.operators import X, Z
        >>> H = 2 * X(0) * X(1) - Z(0) * Z(1)
        >>> coeffs, unitaries, is_hermitian = H.lcu_decomposition()
        >>> coeffs
        array([2., 1.])
        >>> is_hermitian
        True

        """
        items = [(term, complex(coeff)) for term, coeff in self.to_pauli().terms_dict.items()]
        scale = max((abs(c) for _, c in items), default=0.0)
        is_hermitian = all(abs(c.imag) <= _TOLERANCE * scale for _, c in items)

        coefficients = []
        unitaries = []

        for term, c in items:
            if is_hermitian:
                unitaries.append(term.unitary(sign=(c.real < 0)))
                coefficients.append(abs(c.real))
            else:
                unitaries.append(term.unitary(phase=float(np.angle(c))))
                coefficients.append(abs(c))

        return np.array(coefficients, dtype=float), unitaries, is_hermitian

    def unitaries(self):
        r"""Returns unitiaries and coefficients for the Pauli representation of the operator.

        .. deprecated:: 0.10

            ``unitaries`` is deprecated and will be removed in Qrisp 0.12.
            Use :meth:`lcu_decomposition` instead, which returns ``(coeffs, unitaries, is_hermitian)``
            without implicitly hermitizing the operator (note the swapped return order).

        Note that this method will always consider the **hermitized** operator, i.e.

        .. math::

            H = (O + O^\dagger)/2

        The Pauli representation reads

        .. math::

            H = \sum_{i=0}^{M-1}\alpha_iP_i

        where $\alpha_i$ are real coefficients, $P_i\in\{I,X,Y,Z\}^{\otimes n}$ are Pauli operators. Coefficients $\alpha_i$ are nonnegative and each Pauli carries a $\pm1$ sign (corressponding to a phase shift).

        Returns
        -------
        list[callable]
            A list of functions performing the Pauli unitaries on a :ref:`QuantumVariable` for the terms in the Pauli Hamiltonian.
        numpy.ndarray
            An array of nonnegative coefficents for the terms in the Pauli Hamiltonian.

        Examples
        --------
        Applying a Hamiltonian operator via Linear Combination of Unitaries.

        ::

            from qrisp import QuantumVariable, barrier
            from qrisp.operators import X,Y,Z

            H = 2*X(0)*X(1)-Z(0)*Z(1)

            unitaries, coeffs = H.unitaries()
            print(coeffs)
            # [2. 1.]

        Note that all coefficients are nonnegative. The unitaries are $P_0=XX$, and $P_1=-ZZ$ where the minus sign is accounted for by a phase shift:

        ::

            qv = QuantumVariable(2)
            unitaries[0](qv)
            barrier(qv)
            unitaries[1](qv)

        >>> print(qv.qs)
        QuantumCircuit:
        ---------------
              ┌───┐ ░ ┌───┐┌────────┐
        qv.0: ┤ X ├─░─┤ Z ├┤ gphase ├
              ├───┤ ░ ├───┤└────────┘
        qv.1: ┤ X ├─░─┤ Z ├──────────
              └───┘ ░ └───┘
        Live QuantumVariables:
        ----------------------
        QuantumVariable qv

        The Hamiltonian operator $H$ can be applied to a :ref:`QuantumVariable` using Qrisp's :ref:`LCU` implementation:

        ::

            from qrisp import QuantumVariable, LCU, prepare, terminal_sampling
            from qrisp.operators import X, Y, Z
            import numpy as np

            @terminal_sampling
            def main():

                H = 2*X(0)*X(1)-Z(0)*Z(1)

                unitaries, coeffs = H.unitaries()

                def operand_prep():
                    return QuantumVariable(2)

                def state_prep(case):
                    prepare(case, np.sqrt(coeffs))

                qv = LCU(operand_prep, state_prep, unitaries)
                return qv

            res_dict = main()

        We convert the resulting measurement probabilities to amplitudes by applying the square root.
        Note that, minus signs of amplitudes cannot be recovered from measurement probabilities.


        ::

            for k, v in res_dict.items():
                res_dict[k] = v**0.5

            print(res_dict)
            # Yields: {3: 0.8944272109919233, 0: 0.4472135555159407}

        Here, the unitary $P_0=XX$ acts as $\ket{0}\rightarrow\ket{3}$, the unitary $P_1=-ZZ$ acts as $\ket{0}\rightarrow -\ket{0}$,
        and the resulting state is $(2\ket{3}-\ket{0})/\sqrt{5}$.

        """
        warnings.warn(
            "'QubitOperator.unitaries()' is deprecated and will be removed in Qrisp 0.12. "
            "Use 'QubitOperator.lcu_decomposition()' instead.",
            QrispDeprecationWarning,
            stacklevel=2,
        )

        hamiltonian = self.hermitize()
        hamiltonian = hamiltonian.to_pauli()

        unitaries = []
        coefficients = []

        for term, coeff in hamiltonian.terms_dict.items():
            coeff_ = np.real(coeff)
            unitaries.append(term.unitary(sign=(coeff_ < 0)))
            coefficients.append(np.abs(coeff_))

        return unitaries, np.array(coefficients, dtype=float)

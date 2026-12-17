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

"""Implements a reflection operator around a prepared quantum state, used e.g. in amplitude amplification."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from qrisp import (
    QuantumArray,
    QuantumVariable,
    conjugate,
    control,
    gphase,
    h,
    invert,
    mcp,
    mcx,
    x,
    z,
)
from qrisp.jasp import jlen
from qrisp.typing import FloatLike


def reflection(
    qargs: QuantumVariable | QuantumArray | Sequence[QuantumVariable | QuantumArray],
    state_function: Callable | None = None,
    args: Sequence[Any] | None = None,
    kwargs: dict[str, Any] | None = None,
    phase: FloatLike = np.pi,
    reflection_indices: list[int] | None = None,
    method: str = "auto",
):
    r"""Applies a reflection around a state of (multiple) QuantumVariables.

    Applies the operator

    .. math::

        R = ((1 - e^{i\phi})\ket{\psi}\bra{\psi} - \mathbb{I})
          = U((1 - e^{i\phi})\ket{0}\bra{0} - \mathbb{I})U^{\dagger},

    where $\ket{\psi} = U\ket{0}$ is the state prepared by ``state_function`` (or $\ket{0}$ by default).


    Parameters
    ----------
    qargs : QuantumVariable | QuantumArray | Sequence[QuantumVariable | QuantumArray]
        The quantum variable, array, or collection thereof on which the reflection is performed.
    state_function : Callable, optional
        A Python function ``state_function(*qargs, *args, **kwargs)`` preparing the state $\ket{\psi}$ in variables ``qargs`` around which to reflect.
        By default, the reflection is performed around the $\ket{0}$ state.
    args : Sequence[Any], optional
        Additional arguments for the state function.
    kwargs : dict, optional
        Keyword arguments for the state function.
    phase : FloatLike, optional
        Specifies the phase shift. The default is $\pi$.
    reflection_indices : list[int], optional
        A list of indices indicating with respect to which variables the reflection is performed.
        This is used for `oblivious amplitude amplification <https://arxiv.org/pdf/1312.1414>`_.
        Indices correspond to the flattened ``qargs``, e.g., if ``qargs = QuantumArray(QuantumFloat(3), (6,))``,
        ``reflection_indices=[0,1,2,3]`` corresponds to the first four variables in the array.
        By default, the reflection is performed with respect to all variables in ``qargs``.
    method : str, optional
        The method for the multi-controlled phase gate, passed to
        `mcp` (e.g. `"khattar"`). The default is ``"auto"`` which picks ``"gray"`` for any qubit count less than 4 and ``"balauca"``
        otherwise.

    Examples
    --------
    We prepare a QuantumVariable in state $\ket{1}^{\otimes n}$, and reflect around the GHZ state $\frac{1}{\sqrt{2}}(\ket{0}^{\otimes n} + \ket{1}^{\otimes n})$.
    The resulting state is $\ket{0}^{\otimes n}$.

    >>> from qrisp import QuantumVariable, cx, h, reflection, x
    >>>
    >>> def ghz(qv):
    ...     h(qv[0])
    ...     for i in range(1, qv.size):
    ...         cx(qv[0], qv[i])
    >>>
    >>> # Prepare |1> state
    >>> qv = QuantumVariable(5)
    >>> x(qv)
    >>> print(qv)
    {'11111': 1.0}
    >>>
    >>> # Reflection around GHZ state
    >>> reflection(qv, ghz)
    >>> print(qv)
    {'00000': 1.0}

    The reflection can also be applied to lists of QuantumVariables and QuantumArrays:

    >>> from qrisp import QuantumArray, QuantumVariable, cx, h, multi_measurement, reflection, x
    >>>
    >>> def ghz(qv, qa):
    ...     h(qv[0])
    ...     for i in range(1, qv.size):
    ...         cx(qv[0], qv[i])
    ...     for var in qa:
    ...         for i in range(var.size):
    ...             cx(qv[0], var[i])
    >>>
    >>> # Prepare |1> state
    >>> qv = QuantumVariable(5)
    >>> qa = QuantumArray(QuantumVariable(3), shape=(3,))
    >>> x(qv)
    >>> x(qa)
    >>> print(multi_measurement([qv, qa]))
    {('11111', OutcomeArray(['111', '111', '111'], dtype=object)): 1.0}
    >>>
    >>> # Reflection around GHZ state
    >>> reflection([qv, qa], ghz)
    >>> print(multi_measurement([qv, qa]))
    {('00000', OutcomeArray(['000', '000', '000'], dtype=object)): 1.0}

    Additional arguments can be passed to the state function:

    >>> import numpy as np
    >>> from qrisp import QuantumVariable, cx, h, reflection, ry, x
    >>>
    >>> def perturbed_ghz(qv, a, b):
    ...     h(qv[0])
    ...     ry(a, qv[1])
    ...     ry(b, qv[2])
    ...     for i in range(1, qv.size):
    ...         cx(qv[0], qv[i])
    >>>
    >>> # Prepare |1> state
    >>> qv = QuantumVariable(5)
    >>> x(qv)
    >>> reflection(qv, perturbed_ghz, args=(0.1, 0.1))
    >>> res = qv.get_measurement()
    >>> print(res)  # doctest: +SKIP
    {'00000': 0.99006, '01000': 0.00248, '00100': 0.00248, '11011': 0.00248, '10111': 0.00248, '11111': 2e-05}
    >>> bool(np.isclose(res["00000"], 0.99006, atol=0.02))
    True

    """
    if args is None:
        args = []

    if kwargs is None:
        kwargs = {}

    if isinstance(qargs, (list, tuple)) and not qargs:
        return

    # Convert qargs into a list
    if isinstance(qargs, (QuantumVariable, QuantumArray)):
        qargs = [qargs]

    # Generate a (flat) list of all QuantumVariables in input_object
    flattened_qargs = []

    for arg in qargs:
        if isinstance(arg, QuantumVariable):
            flattened_qargs.append(arg)

        elif isinstance(arg, QuantumArray):
            flattened_qargs.extend([qv for qv in arg.flatten()])

        else:
            raise TypeError("Arguments must be of type QuantumVariable or QuantumArray")

    indices = reflection_indices if reflection_indices is not None else range(len(flattened_qargs))
    qubits = sum([flattened_qargs[i].reg for i in indices], [])

    # Reflection around |0> state
    def inner_reflection(qubits, phase):

        with control(phase == np.pi):
            x(qubits[-1])

            with control(jlen(qubits) == 1):
                z(qubits[0])

            with control(jlen(qubits) > 1):
                h(qubits[-1])
                mcx(qubits[:-1], qubits[-1], ctrl_state=0)
                h(qubits[-1])

            x(qubits[-1])

        with control(phase != np.pi):
            mcp(phase, qubits, ctrl_state=0, method=method)

    if state_function is not None:

        def inv_state_function(qargs, args, kwargs):
            with invert():
                state_function(*qargs, *args, **kwargs)

        with conjugate(inv_state_function)(qargs, args, kwargs):
            inner_reflection(qubits, phase)
    else:
        inner_reflection(qubits, phase)

    # One qubit only: gphase broadcasts over a QuantumVariable, which would apply the phase once per qubit
    gphase(np.pi, flattened_qargs[0][0])

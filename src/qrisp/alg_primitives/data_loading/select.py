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

"""SELECT over a classical number of branches: unary iteration with elbows, or a q_switch tree."""

import functools
import operator
import types
from collections.abc import Callable

from qrisp.alg_primitives.data_loading._utils import (
    _AddressWindow,
    _and,
    _and_dg,
    _check_engine,
    _check_size,
    _index_bits,
    _index_slice,
    _static_size,
    _tracing,
    _with_width,
)
from qrisp.circuit import Qubit
from qrisp.core import QuantumVariable, cx, mcx, x
from qrisp.environments import control, custom_control
from qrisp.jasp import jrange, q_cond
from qrisp.qtypes import QuantumBool


def _unary_iterate(ctrl, index_bits, level: int, offset: int, length: int, leaf: Callable) -> None:  # noqa: PLR0913, PLR0917
    """Unary iteration over index values ``offset .. offset + length - 1`` (Babbush et al., arXiv:1805.03662).

    Branches on ``index_bits[level]``, then on the lower bits. ``leaf(i, q)`` receives a qubit ``q``
    that is ``|1>`` exactly when ``ctrl`` is set and the index equals ``i``. ``ctrl=None`` means
    uncontrolled: the top index bit itself then serves as the first control. Every AND is a Gidney
    elbow computed from ``|0>``; moving between siblings costs a single CNOT.
    """
    if level < 0:
        leaf(offset, ctrl)
        return
    half = 1 << level
    bit = index_bits[level]
    if ctrl is None:
        x(bit)
        _unary_iterate(bit, index_bits, level - 1, offset, min(length, half), leaf)
        x(bit)
        if length > half:
            _unary_iterate(bit, index_bits, level - 1, offset + half, length - half, leaf)
        return
    anc = QuantumBool()
    x(bit)
    _and(ctrl, bit, anc[0])  # anc = ctrl AND NOT bit
    x(bit)
    _unary_iterate(anc[0], index_bits, level - 1, offset, min(length, half), leaf)
    if length > half:
        cx(ctrl, anc[0])  # anc = ctrl AND bit, no T
        _unary_iterate(anc[0], index_bits, level - 1, offset + half, length - half, leaf)
        _and_dg(ctrl, bit, anc[0])
    else:
        x(bit)
        _and_dg(ctrl, bit, anc[0])
        x(bit)
    anc.delete()


def _fuse_qubits(qubits: list):
    """Join a list of (traced) qubits into one DynamicQubitArray, as :func:`q_switch <qrisp.q_switch>` expects."""
    from qrisp.jasp import DynamicQubitArray
    from qrisp.jasp.primitives.abstract_quantum_register import fuse_qb_array

    array = DynamicQubitArray(fuse_qb_array(qubits[0], qubits[1]))
    for qubit in qubits[2:]:
        array = array + qubit
    return array


def _select_exact(index_bits, n: int, branch: Callable, n_branches: int, operands, engine: str, ctrl) -> None:  # noqa: PLR0913, PLR0917
    """SELECT over exactly ``n`` index bits, optionally conditioned on ``ctrl``."""
    if engine == "tree" and isinstance(index_bits, list) and _tracing():
        # q_switch only treats a list as a quantum index if it holds static Qubits; a list of traced
        # qubits has to become a qubit array. A single index qubit cannot be fused; for it the elbow
        # engine is the same SELECT (no elbows, no T gates) anyway.
        if n >= 2:  # noqa: PLR2004
            index_bits = _fuse_qubits(index_bits)
        else:
            engine = "elbow"
    if n == 0:
        if ctrl is None:
            branch(0, *operands)
        else:
            with control(ctrl):
                branch(0, *operands)
        return
    if engine == "tree":
        from qrisp.jasp import q_switch

        if isinstance(index_bits, _AddressWindow):
            index_bits = index_bits.array()
        if ctrl is None:
            q_switch(index_bits, branch, *operands, branch_amount=n_branches, method="tree")
        else:
            with control(ctrl):
                q_switch(index_bits, branch, *operands, branch_amount=n_branches, method="tree")
    else:

        def leaf(i, c):
            with control(c):
                branch(i, *operands)

        _unary_iterate(ctrl, index_bits, n - 1, 0, n_branches, leaf)


def _flag_all_zero(bits, flag) -> None:
    """``flag ^= (all bits are 0)``. ``bits`` is a list, an address window or a DynamicQubitArray."""
    if isinstance(bits, _AddressWindow):
        bits = [bits[j] for j in range(bits.size)]
    if isinstance(bits, list):
        mcx(bits, flag, ctrl_state="0" * len(bits))
        return
    for i in jrange(bits.size):
        x(bits[i])
    mcx(bits, flag)
    for i in jrange(bits.size):
        x(bits[i])


def _select_guarded(address, n: int, branch: Callable, n_branches: int, operands, engine: str, ctrl) -> None:  # noqa: PLR0913, PLR0917
    """SELECT on an address wider than ``n`` bits: the branches only act if all higher bits are 0 (and ``ctrl``)."""
    in_range = QuantumBool()
    high = _index_slice(address, n)
    _flag_all_zero(high, in_range[0])
    if ctrl is None:
        _select_exact(_index_slice(address, 0, n), n, branch, n_branches, operands, engine, in_range[0])
    else:
        both = QuantumBool()
        _and(ctrl, in_range[0], both[0])
        _select_exact(_index_slice(address, 0, n), n, branch, n_branches, operands, engine, both[0])
        _and_dg(ctrl, in_range[0], both[0])
        both.delete()
    _flag_all_zero(high, in_range[0])
    in_range.delete()


def _select(address, branch: Callable, n_branches: int, *operands, engine: str = "elbow", ctrl=None) -> None:
    """SELECT on an address of any width >= ``ceil(log2 n_branches)``; addresses >= ``n_branches`` act as identity.

    Without surplus address bits this is the plain SELECT. Surplus high bits are folded in with a
    single flag qubit, so out-of-range addresses never alias onto a branch. In Jasp mode the
    address size is only known at run time, so both variants are traced and ``q_cond`` picks one.
    ``ctrl`` conditions the whole SELECT on one more qubit; with the elbow engine it becomes the
    root of the unary iteration, which costs a single extra elbow.
    """
    if ctrl is not None:
        # The control may itself be one of the address qubits, e.g. control(a[top]) around a SELECT
        # on a. The root elbow would then receive the same qubit twice. A copy of the control (two
        # CNOTs, no T) keeps control and address independent. It is undone correctly because the
        # SELECT leaves the address, and hence such a control, unchanged.
        root = QuantumBool()
        cx(ctrl, root[0])
        _select_with_root(address, branch, n_branches, operands, engine, root[0])
        cx(ctrl, root[0])
        root.delete()
        return
    _select_with_root(address, branch, n_branches, operands, engine, None)


def _select_with_root(address, branch: Callable, n_branches: int, operands, engine: str, ctrl) -> None:  # noqa: PLR0913, PLR0917
    """:func:`_select` once the control (if any) is a qubit of its own."""
    n = _index_bits(n_branches)
    size = _static_size(address)
    if size is not None:
        if size < n:
            raise ValueError(
                f"The address needs at least {n} qubits to select between {n_branches} branches, got {size}"
            )
        if size == n:
            _select_exact(_index_slice(address, 0, n), n, branch, n_branches, operands, engine, ctrl)
        else:
            _select_guarded(address, n, branch, n_branches, operands, engine, ctrl)
        return
    q_cond(
        address.size == n,
        lambda: _select_exact(_index_slice(address, 0, n), n, branch, n_branches, operands, engine, ctrl),
        lambda: _select_guarded(address, n, branch, n_branches, operands, engine, ctrl),
    )


@functools.lru_cache(maxsize=128)
def _select_operation(n_branches: int, engine: str, address_width: int | None):
    # custom_control qaches the function, which would turn keyword arguments into tracers, so the
    # parameters that fix the circuit structure are closed over instead.
    def operation(address, branch, *operands, ctrl=None):
        _select(_with_width(address, address_width), branch, n_branches, *operands, engine=engine, ctrl=ctrl)

    return custom_control(operation)


def select(
    address: QuantumVariable | list[Qubit],
    branch: Callable,
    n_branches: int,
    *operands,
    engine: str = "elbow",
    address_width: int | None = None,
) -> None:
    r"""SELECT over a classical number of branches.

    Applies

    .. math::

        \text{SELECT} = \sum_{i < L} |i\rangle\langle i| \otimes U_i
        + \sum_{i \geq L} |i\rangle\langle i| \otimes \mathbb{1},

    where $L$ = ``n_branches`` and $U_i$ is ``branch(i, *operands)``. Two engines are available:

    * ``engine="elbow"`` (default): unary iteration with Gidney logical-AND elbows
      (`Babbush et al. <https://arxiv.org/abs/1805.03662>`_, Fig. 7). The index is walked as a
      binary tree whose inner nodes are elbows computed from $|0\rangle$
      (`Gidney <https://arxiv.org/abs/1709.06648>`_); moving between siblings costs one CNOT. For
      a power-of-two $L$ this needs $L-2$ elbows, i.e. $4(L-2)$ T gates (for other $L$ at most
      $4(2^{\lceil \log_2 L \rceil} - 2)$, the cost of the full tree). In Jasp mode the elbow
      uncomputations are measurement based (0 T); in static mode they are unitary. The recursion
      runs in Python, so ``branch`` receives a plain ``int`` and the program grows linearly in $L$.
    * ``engine="tree"``: :func:`q_switch <qrisp.q_switch>` with ``method="tree"``
      (`arXiv:2407.17966 <https://arxiv.org/abs/2407.17966>`_). In Jasp mode the leaves are visited
      in a loop, so ``branch`` receives a *traced* integer and the program stays small, at about
      2.5 times the T count of ``"elbow"``.

    The address may have more than $n = \lceil \log_2 L \rceil$ qubits. The surplus high bits are
    folded in with one flag qubit (a multi-controlled X computed and uncomputed around the SELECT),
    so addresses $\geq L$ act as the identity instead of aliasing onto $x \bmod 2^n$. In Jasp mode the
    address size is a tracer, so both variants are traced and the right one is picked at run time;
    pass ``address_width`` to decide at trace time instead and keep the program small.

    **Controlled use.** The function supports :func:`custom_control <qrisp.custom_control>`.
    Inside a :func:`control <qrisp.control>` environment the control qubit becomes the root of the
    unary iteration, which costs a single extra elbow (4 T; $4(L-1)$ instead of $4(L-2)$ T gates
    for a power-of-two $L$),
    instead of controlling every gate.

    Parameters
    ----------
    address : QuantumVariable or list[Qubit]
        The index register (little endian), with at least $\lceil \log_2 L \rceil$ qubits.
    branch : callable
        A function ``branch(i, *operands)`` applying $U_i$. With ``engine="tree"`` in Jasp mode,
        ``i`` is traced.
    n_branches : int
        The number of branches $L$, known when the circuit is built.
    *operands
        The quantum arguments passed to ``branch``.
    engine : str, optional
        ``"elbow"`` or ``"tree"``. Default is ``"elbow"``.
    address_width : int, optional
        Use only the low ``address_width`` qubits of ``address`` as the address. Default is all
        of them.

    Examples
    --------
    Apply a different increment to an operand depending on the address, with the address in
    superposition:

    ::

        from qrisp import QuantumFloat, h

        from qrisp.alg_primitives.data_loading import select
        from qrisp.jasp import terminal_sampling

        @terminal_sampling
        def main():
            address = QuantumFloat(2)
            operand = QuantumFloat(3)
            h(address)

            def branch(i, op):
                op += i + 1

            select(address, branch, 3, operand)
            return address, operand

        print(main())
        # {(0.0, 1.0): 0.25, (1.0, 2.0): 0.25, (2.0, 3.0): 0.25, (3.0, 0.0): 0.25}

    """
    _check_engine(engine)
    n_branches = operator.index(n_branches)
    if n_branches < 1:
        raise ValueError("Argument 'n_branches' must be positive")
    _check_size("address", _with_width(address, address_width), _index_bits(n_branches))
    if not isinstance(branch, types.FunctionType):
        # Qrisp passes plain functions to JAX as static data, but bound methods, functools.partial
        # objects and other callables would become (invalid) array arguments of the cached trace.
        callback = branch

        def branch(i, *ops):
            return callback(i, *ops)

    _select_operation(n_branches, engine, address_width)(address, branch, *operands)

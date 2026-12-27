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

"""Implements the quantum Fourier transform (QFT) for both static and Jasp execution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from qrisp.core import cp, cx, h, p, s, swap, x
from qrisp.jasp import check_for_tracing_mode, jlen, jrange, qache

if TYPE_CHECKING:
    from qrisp.circuit import Qubit
    from qrisp.core import QuantumVariable

# The module is star-imported into qrisp, which should only receive QFT
__all__ = ["QFT"]


def _validate_inplace_mult(inplace_mult: int | Tracer) -> None:
    """Validate that ``inplace_mult`` is an odd integer (or integer scalar tracer)."""
    if isinstance(inplace_mult, Tracer):
        if not jnp.issubdtype(inplace_mult.dtype, jnp.integer):
            raise TypeError(f"Expected 'inplace_mult' tracer to have an integer dtype, got {inplace_mult.dtype}.")
        if inplace_mult.ndim != 0:
            raise ValueError(f"Expected scalar 'inplace_mult' tracer, got shape {inplace_mult.shape}.")
        return

    if isinstance(inplace_mult, bool) or not isinstance(inplace_mult, (int, np.integer)):
        raise TypeError(f"Expected 'inplace_mult' to be an integer, got {type(inplace_mult).__name__}.")
    if int(inplace_mult) % 2 == 0:
        raise ValueError(
            f"Tried to perform non-invertible inplace multiplication during Fourier transform: "
            f"'inplace_mult' must be odd, got {inplace_mult}."
        )


def _swap_register(qv: QuantumVariable | Sequence[Qubit]) -> None:
    """Reverse the qubit order of ``qv`` in-place."""
    n = jlen(qv)
    loop = range if isinstance(qv, list) else jrange
    for i in loop(n // 2):
        swap(qv[i], qv[n - 1 - i])


@qache(static_argnums=(1, 2))
def _qft_standard(
    qv: QuantumVariable | Sequence[Qubit],
    exec_swap: bool,
    qiskit_endian: bool,
    inplace_mult: int | Tracer,
) -> None:
    """Apply the standard QFT using Hadamard, controlled-phase, and optional SWAP gates."""
    n = jlen(qv)
    loop = range if isinstance(qv, list) else jrange

    for i in loop(n):
        target_idx = (n - 1 - i) if qiskit_endian else i
        h(qv[target_idx])
        for k in loop(n - i - 1):
            ctrl_idx = (n - 1 - (k + i + 1)) if qiskit_endian else (k + i + 1)
            phase = inplace_mult * 2.0 * np.pi / (2.0 ** (k + 2))
            cp(phase, qv[ctrl_idx], qv[target_idx])

    if exec_swap:
        _swap_register(qv)


def _qft_gms(
    qv: QuantumVariable | Sequence[Qubit],
    exec_swap: bool,
    qiskit_endian: bool,
    inplace_mult: int,
) -> None:
    """Apply the QFT inside ``GMSEnvironment`` blocks (static mode only)."""
    from qrisp.environments.GMS_environment import GMSEnvironment

    qubits = list(qv)
    n = len(qubits)
    if qiskit_endian:
        qubits = qubits[::-1]

    for i in range(n):
        h(qubits[i])
        if i == n - 1:
            break
        with GMSEnvironment():
            for k in range(n - i - 1):
                phase = inplace_mult * 2.0 * np.pi / (2.0 ** (k + 2))
                cp(phase, qubits[i], qubits[k + i + 1])

    if exec_swap:
        for i in range(n // 2):
            swap(qubits[i], qubits[n - 1 - i])


def _prepare_phase_gradient(reservoir: QuantumVariable) -> None:
    """Prepare the phase-gradient reservoir state."""
    m = jlen(reservoir)
    h(reservoir)
    for i in jrange(m):
        p(np.pi * 2.0 ** (i - m + 1), reservoir[i])


def _qft_adder_supported(
    qv: QuantumVariable | Sequence[Qubit],
    inpl_adder: Callable[[Any, Any], None],
    exec_swap: bool,
    qiskit_endian: bool,
) -> None:
    """Apply the addition-based QFT using a phase-gradient reservoir."""
    from qrisp import QuantumFloat, conjugate

    n = jlen(qv)
    if not isinstance(n, Tracer) and n == 0:
        return

    if not qiskit_endian:
        _swap_register(qv)

    reservoir = QuantumFloat(n + 1)
    with conjugate(_prepare_phase_gradient)(reservoir):
        for i in jrange(n - 1):
            ctrl = qv[n - 1 - i]
            h(ctrl)
            num_phase = n - 1 - i
            for k in jrange(num_phase):
                cx(ctrl, qv[k])

            inpl_adder(qv[:num_phase], reservoir[i:])

            for k in jrange(num_phase):
                cx(ctrl, qv[k])

            x(reservoir)
            inpl_adder(qv[:num_phase], reservoir[i:])
            x(reservoir)

        h(qv[0])
        s(qv)

        # The final addition requires qv in reversed order; swapping here also
        # performs the trailing QFT swap when exec_swap is True.
        _swap_register(qv)
        inpl_adder(qv, reservoir)
        if not exec_swap:
            _swap_register(qv)

    reservoir.delete()

    if not qiskit_endian:
        _swap_register(qv)


def QFT(  # noqa: PLR0913, PLR0917
    qv: QuantumVariable | Sequence[Qubit],
    inv: bool = False,
    exec_swap: bool = True,
    qiskit_endian: bool = True,
    inplace_mult: int | Tracer = 1,
    use_gms: bool = False,
    inpl_adder: Callable[[Any, Any], None] | None = None,
) -> QuantumVariable | Sequence[Qubit]:
    r"""Perform the quantum Fourier transform (QFT) in-place on ``qv``.

    For an $n$-qubit register in computational basis state $\ket{x}$ with
    $x = \sum_{j=0}^{n-1} x_j 2^j$ (when ``qiskit_endian=True`` and ``exec_swap=True``),
    this applies

    .. math::

        \mathrm{QFT}\ket{x} = \frac{1}{\sqrt{2^n}}
        \sum_{k=0}^{2^n - 1} e^{2 \pi i \frac{m x k}{2^n}} \ket{k},

    where $m$ is ``inplace_mult``.

    Parameters
    ----------
    qv : QuantumVariable or Sequence[Qubit]
        QuantumVariable (or sequence of qubits) to transform in-place.
    inv : bool, optional
        If ``True``, the inverse QFT is applied. The default is ``False``.
    exec_swap : bool, optional
        If ``False``, the bit-reversal SWAP gates at the end of the transform are
        skipped. The default is ``True``.
    qiskit_endian : bool, optional
        If ``True`` (default), uses little-endian (Qiskit) ordering where ``qv[0]``
        is the least significant bit. If ``False``, uses big-endian ordering where
        ``qv[0]`` is the most significant bit.
    inplace_mult : int or Tracer, optional
        Odd integer factor multiplying the register during the transform. For
        background, see `this publication <https://ieeexplore.ieee.org/document/9815035>`_.
        The default is ``1``.
    use_gms : bool, optional
        If ``True``, compiles controlled-phase layers using ``GMSEnvironment``
        (static mode only). The default is ``False``.
    inpl_adder : Callable, optional
        An in-place adder ``inpl_adder(a, b)`` used with a phase-gradient reservoir
        to execute the addition-based QFT. Read more in the `tutorial on fault-tolerant
        compilation <https://www.qrisp.eu/general/tutorial/FT_compilation.html>`_.
        The default is ``None``.

    Returns
    -------
    QuantumVariable or Sequence[Qubit]
        The transformed input ``qv``.

    Raises
    ------
    TypeError
        If ``inplace_mult`` is not an integer (or integer scalar tracer).
    ValueError
        If ``inplace_mult`` is even, if ``use_gms=True`` is combined with
        ``inpl_adder``, or if ``inplace_mult != 1`` is combined with ``inpl_adder``.
    NotImplementedError
        If ``use_gms=True`` is requested in Jasp tracing mode.

    Notes
    -----
    - Both standard and addition-based (``inpl_adder``) QFT are supported in static
      and Jasp modes, including dynamic-size ``QuantumVariable`` registers.
    - For a traced ``inplace_mult`` in Jasp mode, oddness cannot be checked at trace
      time and must be ensured by the caller.

    Examples
    --------
    Prepare a uniform superposition via QFT on $\ket{0}$ and verify that the inverse
    QFT recovers the original basis state:

    >>> from qrisp import QFT, QuantumFloat, x
    >>> qf = QuantumFloat(3)
    >>> x(qf[0])
    >>> _ = QFT(qf)
    >>> _ = QFT(qf, inv=True)
    >>> qf.get_measurement()
    {1: 1.0}

    The same call works directly inside a ``@jaspify`` function:

    >>> from qrisp import QFT, QuantumFloat, jaspify, measure, x
    >>> @jaspify
    ... def main():
    ...     qf = QuantumFloat(3)
    ...     x(qf[0])
    ...     QFT(qf)
    ...     QFT(qf, inv=True)
    ...     return measure(qf)
    >>> float(main())
    1.0

    """
    from qrisp import gate_wrap, invert

    _validate_inplace_mult(inplace_mult)

    if use_gms and check_for_tracing_mode():
        raise NotImplementedError("use_gms=True is not supported in Jasp tracing mode.")
    if use_gms and inpl_adder is not None:
        raise ValueError("Cannot combine 'use_gms=True' with 'inpl_adder'.")
    if inpl_adder is not None and (isinstance(inplace_mult, Tracer) or int(inplace_mult) != 1):
        raise ValueError("'inplace_mult != 1' is not supported when using 'inpl_adder'.")

    name = "QFT"
    if not exec_swap:
        name += " no swap"
    if not isinstance(inplace_mult, Tracer) and int(inplace_mult) != 1:
        name += f" inpl mult {inplace_mult}"
    if inpl_adder is not None:
        name += "_adder_supported"

    def _apply(reg: QuantumVariable | Sequence[Qubit]) -> None:
        if isinstance(reg, tuple):
            reg = list(reg)
        if use_gms:
            _qft_gms(reg, exec_swap, qiskit_endian, int(inplace_mult))
        elif inpl_adder is not None:
            _qft_adder_supported(reg, inpl_adder, exec_swap, qiskit_endian)
        else:
            _qft_standard(reg, exec_swap, qiskit_endian, inplace_mult)

    wrapped = gate_wrap(permeability=[], is_qfree=False, name=name)(_apply)

    if inv:
        with invert():
            wrapped(qv)
    else:
        wrapped(qv)

    return qv

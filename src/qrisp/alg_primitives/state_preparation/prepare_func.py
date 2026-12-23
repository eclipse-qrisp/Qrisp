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

"""Implements prepare(), dispatching quantum state preparation across available backends."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from jax.errors import TracerArrayConversionError

from qrisp.alg_primitives.state_preparation.iten_state_preparation import (
    prepare_iten,
)
from qrisp.alg_primitives.state_preparation.mottonen_state_preparation import (
    extract_uniform_phase_real,
    prepare_mottonen,
)
from qrisp.alg_primitives.state_preparation.qiskit_state_preparation import (
    prepare_qiskit,
)
from qrisp.alg_primitives.state_preparation.qswitch_state_preparation import (
    prepare_qswitch,
)
from qrisp.jasp import check_for_tracing_mode

if TYPE_CHECKING:
    from qrisp.core import QuantumVariable
    from qrisp.typing import NDArrayLike


def _check_power_of_two(length: int) -> None:
    """Raise ``ValueError`` if ``length`` is not a positive power of two."""
    if length == 0 or (length & (length - 1)) != 0:
        raise ValueError(f"Statevector length must be a power of two, got {length}.")


def _coerce_and_validate_state(
    qv: QuantumVariable,
    target_array: NDArrayLike,
) -> Any:
    """Coerce ``target_array`` to a normalized 1-D NumPy (concrete) or JAX (traced) vector."""
    try:
        arr = np.asarray(target_array).reshape(-1)
    except TracerArrayConversionError:
        arr_jax = jnp.asarray(target_array).reshape(-1)
        _check_power_of_two(int(arr_jax.shape[0]))
        dtype = jnp.complex128 if jnp.iscomplexobj(arr_jax) else jnp.float64
        arr_jax = arr_jax.astype(dtype)
        # Scale by max magnitude before taking the norm so small nonzero vectors don't underflow.
        scale = jnp.max(jnp.abs(arr_jax))
        scaled = arr_jax / jnp.where(scale > 0, scale, 1.0)
        norm = jnp.linalg.norm(scaled)
        return scaled / jnp.where(norm > 0, norm, 1.0)

    length = int(arr.size)
    if not check_for_tracing_mode():
        expected = 1 << qv.size
        if length != expected:
            raise ValueError(f"Statevector length must be {expected} for {qv.size} qubits, got {length}.")
    else:
        _check_power_of_two(length)
    dtype = np.complex128 if np.iscomplexobj(arr) else np.float64
    arr = arr.astype(dtype, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("The provided statevector contains non-finite entries.")
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        raise ValueError("The provided statevector has zero norm.")
    scaled = arr / scale
    return scaled / float(np.linalg.norm(scaled))


def prepare(
    qv: QuantumVariable,
    target_array: NDArrayLike,
    reversed: bool = False,
    method: str = "auto",
    threshold: float = 0.0,
):
    r"""Prepare a quantum state on ``qv`` from a target amplitude vector.

    Given a vector :math:`b=(b_0,\dotsc,b_{N-1})` (corresponding to ``target_array``),
    this routine prepares the quantum state:

    .. math::

        \sum_{i=0}^{N-1} b_i \ket{i}.

    The ``target_array`` input vector is normalized internally, i.e.

    .. math::

        \tilde b_i = \frac{b_i}{\|b\|},
        \qquad
        \ket{0} \;\mapsto\; \sum_{i=0}^{N-1} \tilde b_i \ket{i}.

    By default, the little-endian convention is used for the computational basis ordering.
    For example, for a 2-qubit system, the basis states are ordered as

    .. math::

        \ket{0} \equiv \ket{q_0 = 0, q_1 = 0}, \quad \ket{1} \equiv \ket{q_0 = 1, q_1 = 0}, \dotsc


    Parameters
    ----------
    qv : QuantumVariable
        Quantum variable to prepare.

    target_array : NDArrayLike
        Target amplitude vector :math:`b`. Must have length :math:`2^n` where
        :math:`n` is the size of ``qv`` (validated for concrete arrays).

    reversed : bool, optional
        If ``True``, applies a bit-reversal permutation (big-endian ordering).
        Default is ``False``.

    method : {'auto', 'iten', 'mottonen', 'qiskit', 'qswitch'}, optional
        Compilation method for state preparation. Possible values are:

        - ``'auto'``: selects the best native backend automatically —
          ``'mottonen'`` for real (or uniform-phase) states, traced JAX arrays,
          and approximate synthesis (``threshold > 0``); ``'iten'`` for exact
          concrete complex states.
        - ``'iten'``: `Iten et al. (2016) <https://arxiv.org/abs/1501.06911>`_
          for exact concrete statevectors (0 ancillas, at most
          :math:`2^n - n - 1` CNOTs, :math:`O(n)` controlled T-gates when
          controlled).
        - ``'mottonen'``: `Möttönen et al. (2004) <https://arxiv.org/abs/quant-ph/0407010>`_
          (0 ancillas, at most :math:`2^n - 2` CNOTs for real states and
          :math:`2(2^n - 2)` for complex states, 0 controlled T-gates when
          controlled). Supports both concrete and traced arrays, as well as
          optional compression (``threshold > 0``).
        - ``'qiskit'``: delegates to Qiskit's ``StatePreparation`` (requires
          concrete arrays and Qiskit).
        - ``'qswitch'``: supports traced arrays via ``q_switch`` in Jasp mode.
          Note that only power-of-two length validation is performed in Jasp mode.

        Default is ``'auto'``.

    threshold : float, optional
        Approximation threshold for reducing gate count on concrete inputs
        (supported for ``method="auto"`` and ``"mottonen"``). Internal
        Walsh-Hadamard rotation angles with magnitude ``<= threshold`` are
        omitted and adjacent CNOTs are cancelled by parity, following the
        compression scheme of `Camps & Van Beeumen (2022)
        <https://arxiv.org/abs/2205.00081>`_.

        Most effective for smooth or localized distributions (e.g. Gaussians,
        Lorentzians, PDE grids, smooth wavepackets), where values around
        ``1e-3`` to ``1e-2`` typically cut CNOT counts by 3x–25x while keeping
        state fidelity above 0.999. Has little effect on unstructured random
        states. Default is ``0.0`` (exact synthesis).

    Examples
    --------
    In this example, we create a :ref:`QuantumFloat` and prepare the normalized state
    $\sum_{i=0}^3 \tilde b_i\ket{i}$ for $\tilde b=(0,1,2,3)/\sqrt{14}$.

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, prepare
    >>>
    >>> b = np.array([0, 1, 2, 3], dtype=float)
    >>> b /= np.linalg.norm(b)
    >>> qf = QuantumFloat(2)
    >>> prepare(qf, b)

    We can verify that the state has been correctly prepared.

    For example, we can use the ``statevector`` method to get a function that maps basis states to amplitudes:

    >>> sv_function = qf.qs.statevector("function")
    >>> print(f"b[1]: {b[1]:.6f} -> {sv_function({qf: 1}):.6f}")  # doctest: +SKIP
    b[1]: 0.267261 -> 0.267261-0.000000j
    >>> print(f"b[2]: {b[2]:.6f} -> {sv_function({qf: 2}):.6f}")  # doctest: +SKIP
    b[2]: 0.534522 -> 0.534522-0.000000j
    >>> np.allclose([sv_function({qf: i}) for i in range(4)], b)
    True

    where index 1 in little-endian corresponds to the basis state :math:`\ket{q_0=1, q_1=0}`
    and index 2 to :math:`\ket{q_0=0, q_1=1}`.  With ``reversed=True``, we can
    switch to big-endian ordering. That is, we can map ``b[1]`` to ``sv_function({qf: 2})``
    instead, and so on.

    We can perform a similar verification even if the statevector is not directly
    accessible (for example when running on hardware), by using measurement results:

    >>> qf = QuantumFloat(2)
    >>> prepare(qf, b)
    >>> res_dict = qf.get_measurement()
    >>> ref = np.sqrt(res_dict[1])
    >>> amps = {k: round(np.sqrt(v) / ref) for k, v in res_dict.items()}
    >>> amps == {1: 1, 2: 2, 3: 3}
    True

    The output indicates that the magnitudes of the amplitudes for the basis states
    :math:`\ket{1}`, :math:`\ket{2}`, and :math:`\ket{3}` are in the ratio :math:`1 : 2 : 3`,
    exactly matching the input vector :math:`b = (0,1,2,3)` up to normalization.

    For smooth distributions, setting ``threshold > 0`` compresses the circuit
    by omitting small rotation angles and cancelling redundant CNOTs:

    >>> xs = np.linspace(-3.0, 3.0, 1 << 6)
    >>> gauss = np.exp(-0.5 * xs**2)
    >>> gauss /= np.linalg.norm(gauss)
    >>> qf_exact = QuantumFloat(6)
    >>> prepare(qf_exact, gauss)
    >>> qf_approx = QuantumFloat(6)
    >>> prepare(qf_approx, gauss, threshold=1e-2)
    >>> qf_exact.qs.compile().count_ops()["cx"], qf_approx.qs.compile().count_ops()["cx"]
    (62, 30)
    >>> sv_approx = qf_approx.qs.statevector("function")
    >>> fidelity = float(abs(sum(np.conj(gauss[i]) * sv_approx({qf_approx: i}) for i in range(1 << 6))))
    >>> fidelity > 0.9999
    True

    .. note::

        It is currently not possible to prepare
        a state with 64 or more qubits using the ``qswitch`` method.

    """
    if method not in {"auto", "iten", "mottonen", "qiskit", "qswitch"}:
        raise ValueError("method must be 'auto', 'iten', 'mottonen', 'qiskit', or 'qswitch'")
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative.")

    target_array = _coerce_and_validate_state(qv, target_array)

    if method == "auto":
        use_mottonen = (
            not isinstance(target_array, np.ndarray)
            or threshold > 0.0
            or extract_uniform_phase_real(target_array)[0] is not None
        )
        if use_mottonen:
            prepare_mottonen(qv, target_array, reversed, threshold=threshold)
        else:
            prepare_iten(qv, target_array, reversed)
    elif method == "mottonen":
        prepare_mottonen(qv, target_array, reversed, threshold=threshold)
    else:
        if threshold > 0.0:
            raise ValueError("threshold > 0 is only supported for method='auto' or 'mottonen'.")
        if method == "iten":
            prepare_iten(qv, target_array, reversed)
        elif method == "qiskit":
            prepare_qiskit(qv, target_array, reversed)
        else:
            prepare_qswitch(qv, target_array, reversed)

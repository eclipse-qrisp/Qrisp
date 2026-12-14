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

"""Implements quantum amplitude amplification, including oblivious and fixed-point variants."""

from collections.abc import Callable, Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np

from qrisp.alg_primitives.reflection import reflection
from qrisp.core import QuantumArray, QuantumVariable, merge, recursive_qs_search
from qrisp.environments import IterationEnvironment
from qrisp.jasp import check_for_tracing_mode, jrange


def amplitude_amplification(
    args: QuantumVariable | QuantumArray | Sequence[QuantumVariable | QuantumArray],
    state_function: Callable,
    oracle_function: Callable,
    kwargs_oracle: dict[str, Any] | None = None,
    iter: int = 1,
    reflection_indices: list[int] | None = None,
) -> None:
    r"""This method performs `quantum amplitude amplification <https://arxiv.org/abs/quant-ph/0005055>`_.

    The problem of quantum amplitude amplification is described as follows:

    * Given a unitary operator :math:`\mathcal{A}`, let :math:`\ket{\Psi}=\mathcal{A}\ket{0}`.
    * Write :math:`\ket{\Psi}=\ket{\Psi_1}+\ket{\Psi_0}` as a superposition of the orthogonal good and bad components of :math:`\ket{\Psi}`.
    * Enhance the probability :math:`a=\langle\Psi_1|\Psi_1\rangle` that a measurement of :math:`\ket{\Psi}` yields a good state.

    Let :math:`\theta_a\in [0,\pi/2]` such that :math:`\sin^2(\theta_a)=a`. Then the amplitude amplification operator :math:`\mathcal Q` acts as

    .. math::

        \mathcal Q^j\ket{\Psi}=\frac{1}{\sqrt{a}}\sin((2j+1)\theta_a)\ket{\Psi_1}+\frac{1}{\sqrt{1-a}}\cos((2j+1)\theta_a)\ket{\Psi_0}.

    Therefore, after :math:`m` iterations the probability of measuring a good state is :math:`\sin^2((2m+1)\theta_a)`.

    Parameters
    ----------
    args : QuantumVariable | QuantumArray | Sequence[QuantumVariable | QuantumArray]
        The quantum variable, array, or collection thereof on which amplitude amplification
        is performed. These variables must already be prepared in the initial state
        :math:`\ket{\Psi}` before calling this method (i.e., the user is responsible
        for applying the ``state_function`` to the zero state prior to execution).
    state_function : Callable
        A Python function preparing the state :math:`\ket{\Psi}` from the zero state.
        The required signature of this function depends on the input ``args``:

        - if ``args`` is a single variable or array, it receives that single object.
        - if ``args`` is a list, the elements are unpacked and passed as separate
          positional arguments (e.g., for ``args=[qv1, qv2]``, the signature
          must be ``state_function(qv1, qv2)``).

        Although ``args`` must already be in the state :math:`\ket{\Psi}` upon input,
        this function is strictly required internally to construct the amplitude
        amplification operator :math:`\mathcal{Q}` (specifically to perform the
        reflection about the initial state).
    oracle_function : Callable
        A Python function tagging the good state :math:`\ket{\Psi_1}`.
        Like ``state_function``, its required signature matches the structure of ``args``:
        it takes a single argument if ``args`` is a single object, or unpacked
        positional arguments if ``args`` is a list.
    kwargs_oracle : dict, optional
        A dictionary containing keyword arguments for the oracle. The default is None.
    iter : int, optional
        The exact amount of amplitude amplification iterations to perform. The default is 1.
    reflection_indices : list[int], optional
        A list of indices indicating with respect to which variables the reflection is performed, i.e.,
        `oblivious amplitude amplification <https://arxiv.org/pdf/1312.1414>`_ is performed.
        Indices correspond to the flattened ``args`` (e.g., if ``args = QuantumArray(QuantumFloat(3), (6,))``,
        ``reflection_indices=[0,1,2,3]`` corresponds to the first four variables in the array).
        By default, the reflection is performed with respect to all variables in ``args``
        (standard amplitude amplification).

    Examples
    --------
    We define a function that prepares the state :math:`\ket{\Psi}=\cos(\frac{\pi}{16})\ket{0}+\sin(\frac{\pi}{16})\ket{1}`
    and an oracle that tags the good state :math:`\ket{1}`. In this case, we have :math:`a=\sin^2(\frac{\pi}{16})\approx 0.19509`.

    ::

        from qrisp import z, ry, QuantumBool, amplitude_amplification
        import numpy as np

        def state_function(qb):
            ry(np.pi/8,qb)

        def oracle_function(qb):
            z(qb)

        qb = QuantumBool()

        state_function(qb)

    >>> qb.qs.statevector(decimals=5)
    0.98079∣False⟩+0.19509∣True⟩

    We can enhance the probability of measuring the good state with amplitude amplification:

    >>> amplitude_amplification([qb], state_function, oracle_function)
    >>> qb.qs.statevector(decimals=5)
    0.83147*|False> + 0.55557*|True>

    >>> amplitude_amplification([qb], state_function, oracle_function)
    >>> qb.qs.statevector(decimals=5)
    0.55557*|False> + 0.83147*|True>

    >>> amplitude_amplification([qb], state_function, oracle_function)
    >>> qb.qs.statevector(decimals=5)
    0.19509*|False> + 0.98079*|True>

    """
    if kwargs_oracle is None:
        kwargs_oracle = {}

    if isinstance(args, (QuantumVariable, QuantumArray)):
        args = [args]

    if check_for_tracing_mode():
        for _ in jrange(iter):
            oracle_function(*args, **kwargs_oracle)
            reflection(
                args,
                state_function=state_function,
                reflection_indices=reflection_indices,
            )
    else:
        merge(args)
        qs = recursive_qs_search(args)[0]
        if iter > 0:
            with IterationEnvironment(qs, iter):
                oracle_function(*args, **kwargs_oracle)
                reflection(
                    args,
                    state_function=state_function,
                    reflection_indices=reflection_indices,
                )


def _ylc_phases(p_min: float, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute Yoder--Low--Chuang fixed-point amplitude amplification phases ``(alphas, betas)``."""
    if not (0.0 < p_min <= 1.0):
        raise ValueError(f"Expected p_min in (0, 1], got {p_min}.")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"Expected delta in (0, 1), got {delta}.")

    if p_min >= 1.0 - delta:
        return np.array([], dtype=float), np.array([], dtype=float)

    delta_amp = np.sqrt(delta)
    L_min = np.arccosh(1.0 / delta_amp) / np.arccosh(1.0 / np.sqrt(1.0 - p_min))
    num_iters = max(int(np.ceil((L_min - 1.0) / 2.0)), 0)
    if num_iters == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    L = 2 * num_iters + 1
    gamma = 1.0 / np.cosh(np.arccosh(1.0 / delta_amp) / L)
    sqrt_1_m_gamma2 = np.sqrt(max(0.0, 1.0 - gamma**2))
    j = np.arange(1, num_iters + 1, dtype=float)
    alphas = 2.0 * np.arctan2(1.0, np.tan(2.0 * np.pi * j / L) * sqrt_1_m_gamma2)
    betas = -alphas[::-1]
    return alphas, betas


def fixed_point_amplitude_amplification(  # noqa: PLR0913, PLR0917
    args: QuantumVariable | QuantumArray | Sequence[QuantumVariable | QuantumArray],
    state_function: Callable,
    oracle_function: Callable,
    p_min: float,
    delta: float = 1e-2,
    kwargs_oracle: dict[str, Any] | None = None,
    reflection_indices: list[int] | None = None,
) -> None:
    r"""Perform `fixed-point quantum amplitude amplification <https://arxiv.org/abs/1409.3305>`_.

    Unlike standard :func:`amplitude_amplification`, which can overshoot the target state
    when the exact success probability :math:`p` is unknown, fixed-point amplitude
    amplification (Yoder, Low, & Chuang, 2014) guarantees a final success probability of
    at least :math:`1 - \delta` for every initial success probability :math:`p \ge p_{\min}`,
    using :math:`O(\frac{1}{\sqrt{p_{\min}}} \log(1/\delta))` queries.

    Parameters
    ----------
    args : QuantumVariable | QuantumArray | Sequence[QuantumVariable | QuantumArray]
        The quantum variable, array, or collection thereof on which amplitude amplification
        is performed. These variables must already be prepared in the initial state
        :math:`\ket{\Psi}` before calling this method.
    state_function : Callable
        A Python function preparing the state :math:`\ket{\Psi}` from the zero state,
        following the same unpacking convention as :func:`amplitude_amplification`.
    oracle_function : Callable
        A Python function ``oracle_function(*args, phase=beta, **kwargs_oracle)`` applying
        a phase shift :math:`e^{i \beta}` to the good subspace (i.e.,
        :math:`I - (1 - e^{i \beta}) \Pi_{\mathrm{good}}`).
    p_min : float
        Lower bound on the initial success probability, in ``(0, 1]``.
    delta : float, optional
        Upper bound on the failure probability after amplification, in ``(0, 1)``.
        The final success probability is at least ``1 - delta``. Default is ``1e-2``.
    kwargs_oracle : dict, optional
        Additional keyword arguments forwarded to ``oracle_function``. Default is ``None``.
    reflection_indices : list[int], optional
        Indices of flattened ``args`` on which to perform the diffusion reflection
        (oblivious variant). By default, reflects on all variables in ``args``.

    Raises
    ------
    ValueError
        If ``p_min`` is not in ``(0, 1]`` or ``delta`` is not in ``(0, 1)``.

    Examples
    --------
    Amplify a state with unknown success probability :math:`p \ge 0.04` to at least
    :math:`1 - \delta = 0.99`:

    ::

        import numpy as np
        from qrisp import QuantumBool, fixed_point_amplitude_amplification, p, ry

        def state_function(qb):
            ry(np.pi / 8, qb)

        def oracle_function(qb, phase):
            p(phase, qb)

        qb = QuantumBool()
        state_function(qb)
        fixed_point_amplitude_amplification([qb], state_function, oracle_function, p_min=0.04, delta=0.01)
        qb.get_measurement()[True]
        # >= 0.99

    """
    alphas, betas = _ylc_phases(p_min, delta)
    if len(alphas) == 0:
        return

    if kwargs_oracle is None:
        kwargs_oracle = {}

    if isinstance(args, (QuantumVariable, QuantumArray)):
        args = [args]

    if check_for_tracing_mode():
        jnp_alphas = jnp.asarray(alphas)
        jnp_betas = jnp.asarray(betas)
        for i in jrange(len(alphas)):
            oracle_function(*args, phase=jnp_betas[i], **kwargs_oracle)
            reflection(
                args,
                state_function=state_function,
                phase=-jnp_alphas[i],
                reflection_indices=reflection_indices,
            )
    else:
        merge(args)
        for alpha, beta in zip(alphas, betas):
            oracle_function(*args, phase=float(beta), **kwargs_oracle)
            reflection(
                args,
                state_function=state_function,
                phase=float(-alpha),
                reflection_indices=reflection_indices,
            )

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

"""Builds a BlockEncoding of a multi-diagonal (banded Toeplitz or Circulant) matrix."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from qrisp.alg_primitives.arithmetic.adders.cuccaro_adder import cuccaro_adder
from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_eye import build_from_eye
from qrisp.block_encodings.predicates import _is_non_negative_real, _is_static_scalar, _validate_scalar
from qrisp.environments import conjugate, invert
from qrisp.jasp import check_for_tracing_mode, qache
from qrisp.qtypes import QuantumBool, QuantumFloat

if TYPE_CHECKING:
    import numpy.typing as npt

    from qrisp.typing import ScalarLike

_TOLERANCE = 1e-12


def _validate_and_merge_diags(diagonals: Any, offsets: Any) -> dict[int, Any]:
    """Validate 1-D ``diagonals`` and static integer ``offsets``, sum duplicates, and prune static zeros."""
    if not hasattr(offsets, "__len__") or getattr(offsets, "ndim", 1) != 1 or len(offsets) == 0:
        raise ValueError("Expected 'offsets' to be a non-empty 1-D sequence of integers.")
    off_list: list[int] = []
    for o in offsets:
        s = _validate_scalar(o, "every offset")
        if isinstance(s, (bool, np.bool_)) or not isinstance(s, Integral):
            raise TypeError(f"Expected 'offsets' to contain static integers, got {type(s).__name__}.")
        off_list.append(int(s))

    if not hasattr(diagonals, "__len__") or getattr(diagonals, "ndim", 1) != 1 or len(diagonals) != len(off_list):
        raise ValueError("Expected 'diagonals' to be a 1-D sequence matching the length of 'offsets'.")

    merged: dict[int, Any] = {}
    for raw_val, off in zip(diagonals, off_list):
        val = _validate_scalar(raw_val, "every diagonal weight")
        if _is_static_scalar(val) and not np.isfinite(val):
            raise ValueError("Diagonal weights must contain only finite numbers.")
        merged[off] = val if off not in merged else merged[off] + val

    active: dict[int, Any] = {}
    for off, val in merged.items():
        if _is_static_scalar(val):
            if abs(val) <= _TOLERANCE:
                continue
            active[off] = float(np.real(val)) if abs(np.imag(val)) <= _TOLERANCE else complex(val)
        else:
            active[off] = val

    if not active:
        raise ValueError("The matrix to be block-encoded is zero (all diagonal weights vanish).")
    return active


def _apply_shift_addition(s_reg: QuantumFloat, target: Any, k: int) -> None:
    """Apply ``target += s_reg - k`` in place using purely unitary Cuccaro addition."""
    cuccaro_adder(s_reg, target)
    if k > 0:
        with invert():
            cuccaro_adder(k, target)
    elif k < 0:
        cuccaro_adder(-k, target)


def _check_static_operand_bound(operand: Any, max_abs_offset: int) -> None:
    """Reject non-periodic shifts whose offset exceeds the operand dimension in static mode."""
    if not check_for_tracing_mode() and (1 << operand.size) < max_abs_offset:
        raise ValueError(
            f"Operand dimension 2^{operand.size} = {1 << operand.size} is smaller than "
            f"maximum diagonal offset magnitude {max_abs_offset}."
        )


def _build_single_diag(
    cls: type[BlockEncoding],
    off0: int,
    val0: Any,
    *,
    periodic: bool,
) -> BlockEncoding:
    """Fast path for a single active diagonal (0 ancillas on main/periodic shift; 1 ancilla on non-periodic)."""
    if off0 == 0:
        return build_from_eye(cls, 0) * val0

    shift0 = -off0
    if periodic:

        @qache
        def single_periodic_unitary(operand):
            if shift0 > 0:
                cuccaro_adder(shift0, operand)
            else:
                with invert():
                    cuccaro_adder(-shift0, operand)

        return cls(1.0, [], single_periodic_unitary) * val0

    max_abs0 = abs(off0)

    @qache
    def single_toeplitz_unitary(ovf, operand):
        _check_static_operand_bound(operand, max_abs0)
        ext = operand[:] + ovf[:]
        if shift0 > 0:
            cuccaro_adder(shift0, ext)
        else:
            with invert():
                cuccaro_adder(-shift0, ext)

    return cls(1.0, [QuantumBool().template()], single_toeplitz_unitary) * val0


def _build_multi_diag(
    cls: type[BlockEncoding],
    active: dict[int, Any],
    *,
    periodic: bool,
) -> BlockEncoding:
    """Unified concrete/traced multi-diagonal PREP - ADD - UNPREP block-encoding construction."""
    xp: Any = jnp if any(not _is_static_scalar(v) for v in active.values()) else np

    shifts = [-off for off in active]
    min_shift = min(shifts)
    max_shift = max(shifts)
    max_abs_offset = max(abs(off) for off in active)

    k = -min_shift
    span = max_shift - min_shift
    d = max(1, int(span).bit_length())

    shift_to_val = {-off: val for off, val in active.items()}
    c = xp.asarray([shift_to_val.get(s - k, 0.0) for s in range(1 << d)])
    abs_c = xp.abs(c)
    alpha: Any = float(np.sum(abs_c)) if xp is np else xp.sum(abs_c)

    if _is_non_negative_real(c):
        prep_amps = xp.sqrt(xp.real(c) / alpha)
        if periodic:

            @qache
            def unitary_pos_periodic(s_reg, operand):
                with conjugate(prepare)(s_reg, prep_amps):
                    _apply_shift_addition(s_reg, operand, k)

            return cls(alpha, [QuantumFloat(d).template()], unitary_pos_periodic)

        @qache
        def unitary_pos_toeplitz(s_reg, ovf, operand):
            _check_static_operand_bound(operand, max_abs_offset)
            with conjugate(prepare)(s_reg, prep_amps):
                _apply_shift_addition(s_reg, operand[:] + ovf[:], k)

        return cls(alpha, [QuantumFloat(d).template(), QuantumBool().template()], unitary_pos_toeplitz)

    # Signed, complex, or dynamically traced weights: asymmetric state-preparation pair (PREP_L, PREP_R)
    # where PREP_R is strictly real non-negative so <0| PREP_R^dagger * PREP_L |0> -> c_s / alpha.
    safe_abs = xp.where(abs_c > _TOLERANCE, abs_c, xp.ones_like(abs_c))
    amps_mag = xp.sqrt(abs_c / alpha)
    phases = xp.where(abs_c > _TOLERANCE, c / safe_abs, xp.ones_like(c))
    prep_l = amps_mag * phases
    if xp is np and np.all(np.abs(np.imag(prep_l)) <= _TOLERANCE):
        prep_l = np.real(prep_l)
    prep_r = amps_mag

    if periodic:

        @qache
        def unitary_periodic(s_reg, operand):
            prepare(s_reg, prep_l)
            _apply_shift_addition(s_reg, operand, k)
            with invert():
                prepare(s_reg, prep_r)

        return cls(alpha, [QuantumFloat(d).template()], unitary_periodic)

    @qache
    def unitary_toeplitz(s_reg, ovf, operand):
        _check_static_operand_bound(operand, max_abs_offset)
        prepare(s_reg, prep_l)
        _apply_shift_addition(s_reg, operand[:] + ovf[:], k)
        with invert():
            prepare(s_reg, prep_r)

    return cls(alpha, [QuantumFloat(d).template(), QuantumBool().template()], unitary_toeplitz)


def build_from_diags(
    cls: type[BlockEncoding],
    diagonals: Sequence[ScalarLike | jax.Array] | npt.ArrayLike,
    offsets: Sequence[int] | npt.ArrayLike = (0,),
    *,
    periodic: bool = False,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding of a constant-diagonal (banded Toeplitz or Circulant) operator.

    Given scalar weights $v_0, \dots, v_{M-1} \in \mathbb{C}$ and integer diagonal offsets
    $k_0, \dots, k_{M-1} \in \mathbb{Z}$, this method block-encodes the $N \times N$ operator
    ($N = 2^n$, determined dynamically by the size $n$ of the operand :class:`~qrisp.QuantumFloat`):

    - **Non-periodic / Toeplitz** (``periodic=False``, default):

      .. math::

          A = \sum_{m=0}^{M-1} v_m \sum_{\substack{0 \le i, j < N \\ j - i = k_m}} \ket{i}\bra{j}

      Following `scipy.sparse.diags` and :meth:`~BlockEncoding.from_eye`, ``offset = 0`` refers
      to the main diagonal, ``offset > 0`` to upper superdiagonals, and ``offset < 0`` to lower
      subdiagonals.

    - **Periodic / Circulant** (``periodic=True``):

      .. math::

          A = \sum_{m=0}^{M-1} v_m \sum_{j=0}^{N-1} \ket{(j - k_m) \bmod N}\bra{j}

    Instead of multiplexing $M$ separate controlled shift circuits (which scales multiplicatively
    as $\mathcal{O}(M \cdot n)$ gates), this constructor loads the stencil weights into a
    $d$-qubit shift register ($d = \lceil \log_2(\max_m k_m - \min_m k_m + 1) \rceil$) and executes
    a **single** quantum-quantum register addition (`Sünderhauf et al., 2024 <https://arxiv.org/abs/2302.10949>`_),
    achieving additive $\mathcal{O}(2^d + n)$ gate complexity with zero comparator circuits.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    diagonals : Sequence[complex | float | jax.Array] | array_like
        1-D sequence of scalar weights corresponding to each diagonal in ``offsets``.
    offsets : Sequence[int] | array_like, optional
        1-D sequence of integer diagonal indices: ``0`` is the main diagonal, ``k > 0`` is the
        $k$-th upper diagonal, and ``k < 0`` is the $|k|$-th lower diagonal. Duplicate offsets
        are summed. Defaults to ``(0,)``.
    periodic : bool, optional
        If ``False`` (default), out-of-bounds shifts truncate to zero (Toeplitz boundary conditions)
        using a single overflow ancilla qubit. If ``True``, shifts wrap around modulo $2^n$
        (Circulant / periodic boundary conditions) without an overflow ancilla.

    Returns
    -------
    BlockEncoding
        An operand-size-agnostic BlockEncoding of the multi-diagonal operator with normalization
        $\alpha = \sum_k |\tilde{v}_k|$ (after summing duplicate offsets).

    Raises
    ------
    TypeError
        If ``periodic`` is not a ``bool``, or if ``offsets`` contains non-integers, booleans, or
        traced JAX values.
    ValueError
        If ``diagonals`` or ``offsets`` is empty or not 1-D, if their lengths do not match, if
        ``diagonals`` contains non-finite values, or if all diagonal weights sum to zero.

    Notes
    -----
    - **Ancillas:** For multiple diagonals spanning width $D = \max_m k_m - \min_m k_m + 1$,
      uses $\lceil \log_2 D \rceil + 1$ persistent ancilla qubits when ``periodic=False`` and
      $\lceil \log_2 D \rceil$ persistent ancilla qubits when ``periodic=True`` (independent of
      the operand qubit count $n$).
    - **Boundary validity:** When ``periodic=False``, the single overflow MSB qubit relies on
      $|\text{offset}| \le 2^n$ for an $n$-qubit operand (which holds automatically for every
      diagonal that exists inside a $2^n \times 2^n$ matrix, $|\text{offset}| \le 2^n - 1$).
    - **Controlled efficiency:** When all diagonal weights are concretely real and non-negative,
      state preparation uses :func:`~qrisp.conjugate`, so controlling the block-encoding only
      controls the inner addition.

    Examples
    --------
    Construct a 1-D discrete Laplace stencil $A = 2I - S_{+1} - S_{-1}$ and apply it via :ref:`RUS`:

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> BE = BlockEncoding.from_diags([-1.0, 2.0, -1.0], [-1, 0, 1])
    >>> BE.alpha
    4.0
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return BE.apply_rus(lambda: QuantumFloat(2))()
    >>>
    >>> res = main()
    >>> print(res)  # doctest: +SKIP
    {0.0: 0.8, 1.0: 0.2}
    >>> np.allclose([res[0.0], res[1.0]], [0.8, 0.2])
    True

    Setting ``periodic=True`` wraps off-diagonal shifts modulo $2^n$ (Circulant matrix):

    >>> BE_circ = BlockEncoding.from_diags([-1.0, 2.0, -1.0], [-1, 0, 1], periodic=True)
    >>> @terminal_sampling
    ... def main_circ():
    ...     return BE_circ.apply_rus(lambda: QuantumFloat(2))()
    >>>
    >>> res_circ = main_circ()
    >>> np.allclose([res_circ[0.0], res_circ[1.0], res_circ[3.0]], [2 / 3, 1 / 6, 1 / 6])
    True

    """
    if not isinstance(periodic, bool):
        raise TypeError(f"Expected 'periodic' to be a bool, got {type(periodic).__name__}.")

    active = _validate_and_merge_diags(diagonals, offsets)

    if len(active) == 1:
        (off0, val0) = next(iter(active.items()))
        return _build_single_diag(cls, off0, val0, periodic=periodic)

    return _build_multi_diag(cls, active, periodic=periodic)

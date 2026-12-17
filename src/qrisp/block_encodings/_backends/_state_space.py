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

"""Private state-space quantum transducer backend for :class:`BlockEncoding`.

Lowers a state-space realization ``(A, B, C, D)`` over ``m`` port block encodings
``X_0, ..., X_{m-1}`` into a block encoding of the transfer function
``T(X) = D + C Delta(X) (I - A Delta(X))^{-1} B``, where ``Delta(X) = bigoplus_j X_j``:

1. Normalize each port ``X_tilde_j = X_j / alpha_j`` and absorb ``alpha_j`` into
   columns of ``A`` and ``C`` so ``Delta(X_tilde)`` has subnormalization ``1``.
2. Multiplex ``Delta(X_tilde)`` on ``(coord, *sys)`` via ``q_switch`` (or bypass
   ``q_switch`` when all ports share the same :class:`BlockEncoding`).
3. Resolve the feedback loop ``(I - A_tilde Delta(X_tilde))^{-1}`` via finite
   Horner unrolling when ``A_tilde`` is nilpotent, or via QSVT inversion otherwise.
4. Project ``coord`` with ``<C_tilde^*| ... |B>`` (turning ``coord`` into an
   ancilla) and add the direct feedthrough ``D * I``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.ancilla_layout import (
    _AncillaLayout,
    _make_workspace_branch,
    _maximum_layout_size,
    _qf_template,
)
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array import build_from_array
from qrisp.block_encodings.predicates import _as_static_size
from qrisp.environments import conjugate, invert
from qrisp.jasp import q_switch, qache

_ZERO_TOL = 1e-12


def _eye_encoding(cls: type[BlockEncoding], num_ops: int) -> BlockEncoding:
    """Return an ancilla-free identity BlockEncoding on ``num_ops`` operands."""
    return cls(1.0, [], lambda *operands: None, num_ops=num_ops, is_hermitian=True)


def _encode_routing_matrix(cls: type[BlockEncoding], A_pad: np.ndarray) -> BlockEncoding:
    """Encode the padded routing matrix ``A_pad`` as a 1-operand BlockEncoding.

    Centralized hook so alternative matrix encodings (e.g., FABLE/S-FABLE,
    dictionary-based block encodings, or Halmos/SVD dilation) can be plugged in
    without changing the state-space lowering logic.
    """
    return build_from_array(cls, A_pad)


def _nilpotency_degree(A: np.ndarray, tol: float = _ZERO_TOL) -> int | None:
    """Return the smallest ``d >= 0`` such that ``A**(d + 1) == 0``, or ``None`` if not nilpotent."""
    m = A.shape[0]
    power = A
    for d in range(m):
        if np.linalg.norm(power, ord=2) <= tol:
            return d
        power = power @ A
    return None


def _normalized_encoding(cls: type[BlockEncoding], be: BlockEncoding) -> BlockEncoding:
    """Return a BlockEncoding representing ``be / be.alpha`` (with ``alpha == 1``)."""
    return cls(
        1.0,
        be._anc_templates,
        be.unitary,
        num_ops=be.num_ops,
        is_hermitian=be.is_hermitian,
    )


def _lift_coord_encoding(cls: type[BlockEncoding], be_coord: BlockEncoding, sys_num_ops: int) -> BlockEncoding:
    """Lift a 1-operand BlockEncoding on ``coord`` to act on ``(coord, *sys_operands)``."""
    num_ancs = be_coord.num_ancs
    child_unitary = be_coord.unitary

    @qache
    def unitary(*args):
        child_unitary(*args[:num_ancs], args[num_ancs])

    return cls(
        be_coord.alpha,
        be_coord._anc_templates,
        unitary,
        num_ops=1 + sys_num_ops,
        is_hermitian=be_coord.is_hermitian,
    )


def _build_select_encoding(
    cls: type[BlockEncoding],
    block_encodings: Sequence[BlockEncoding],
    coord_dim: int,
) -> BlockEncoding:
    """Build a BlockEncoding of ``Delta(X_tilde) = bigoplus_j (X_j / alpha_j)`` on ``(coord, *sys)``."""
    sys_num_ops = block_encodings[0].num_ops

    # Fast path when every port shares the exact same BlockEncoding (e.g. univariate rational functions):
    # I_coord ⊗ X_tilde acts identically on the active port subspace because A_pad, B_pad, C_pad are zero
    # on padded indices, avoiding q_switch control overhead completely.
    if all(be is block_encodings[0] for be in block_encodings):
        be = block_encodings[0]
        num_ancs = be.num_ancs
        child_unitary = be.unitary

        @qache
        def unitary(*args):
            child_unitary(*args[:num_ancs], *args[num_ancs + 1 :])

        return cls(
            1.0,
            be._anc_templates,
            unitary,
            num_ops=1 + sys_num_ops,
            is_hermitian=be.is_hermitian,
        )

    layouts = tuple(_AncillaLayout.from_templates(be._anc_templates) for be in block_encodings)
    workspace_size = _maximum_layout_size(layouts)
    has_workspace = _as_static_size(workspace_size) != 0

    branches: list[Callable[..., None]] = [
        _make_workspace_branch(be.unitary, layout, has_workspace) for be, layout in zip(block_encodings, layouts)
    ]
    # Unused padded coordination indices act as identity.
    branches.extend((lambda *args: None) for _ in range(coord_dim - len(branches)))

    if has_workspace:
        anc_templates = [_qf_template(workspace_size)]

        @qache
        def unitary(shared_workspace, coord, *sys_operands):
            q_switch(coord, branches, shared_workspace, *sys_operands)

    else:
        anc_templates = []

        @qache
        def unitary(coord, *sys_operands):
            q_switch(coord, branches, *sys_operands)

    return cls(
        1.0,
        anc_templates,
        unitary,
        num_ops=1 + sys_num_ops,
        is_hermitian=all(be.is_hermitian for be in block_encodings),
    )


def _project_coord(
    cls: type[BlockEncoding],
    be_inner: BlockEncoding,
    b_vec: np.ndarray,
    c_vec: np.ndarray,
    n_coord: int,
) -> BlockEncoding:
    """Sandwich ``be_inner`` on ``(coord, *sys)`` with ``<c^*| ... |b>``, making ``coord`` an ancilla."""
    norm_b = float(np.linalg.norm(b_vec))
    norm_c = float(np.linalg.norm(c_vec))
    amps_b = b_vec / norm_b
    # invert(prepare)(coord, v) projects onto <v| = sum_j v_j^* <j|, so passing C^* yields sum_j C_j <j|.
    amps_c_conj = c_vec.conj() / norm_c
    same_prep = bool(np.allclose(amps_b, amps_c_conj, atol=_ZERO_TOL))

    inner_unitary = be_inner.unitary
    sys_num_ops = be_inner.num_ops - 1

    if same_prep:

        @qache
        def unitary(coord, *rest):
            inner_ancs = rest[:-sys_num_ops]
            sys_operands = rest[-sys_num_ops:]
            with conjugate(prepare)(coord, amps_b):
                inner_unitary(*inner_ancs, coord, *sys_operands)

    else:

        @qache
        def unitary(coord, *rest):
            inner_ancs = rest[:-sys_num_ops]
            sys_operands = rest[-sys_num_ops:]
            prepare(coord, amps_b)
            inner_unitary(*inner_ancs, coord, *sys_operands)
            with invert():
                prepare(coord, amps_c_conj)

    return cls(
        float(be_inner.alpha) * norm_b * norm_c,
        [_qf_template(n_coord), *be_inner._anc_templates],
        unitary,
        num_ops=sys_num_ops,
        is_hermitian=same_prep and be_inner.is_hermitian,
    )


def _simplify_scalar(value: complex) -> float | complex:
    """Drop a negligible imaginary part from a complex scalar."""
    return float(value.real) if abs(value.imag) <= _ZERO_TOL else value


def _resolve_inv_bound(A_tilde: np.ndarray, kappa: float | None) -> float:
    """Return an upper bound on ``||(I - A_tilde @ Delta)^{-1}||_2``."""
    if kappa is not None:
        return float(kappa)
    norm_a = float(np.linalg.norm(A_tilde, ord=2))
    if norm_a >= 1.0 - _ZERO_TOL:
        raise ValueError("Cannot infer kappa when ||A * diag(alpha)||_2 >= 1; pass kappa explicitly.")
    return 1.0 / (1.0 - norm_a)


def _validate_transducer_inputs(  # noqa: PLR0913, PLR0917
    A: npt.ArrayLike,
    B: npt.ArrayLike,
    C: npt.ArrayLike,
    D: npt.ArrayLike,
    block_encodings: Sequence[BlockEncoding],
    method: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | complex, tuple[BlockEncoding, ...]]:
    """Validate shapes, types, and method for ``build_state_space_transducer``."""
    if method not in ("auto", "qsvt", "unroll"):
        raise ValueError(f"Unknown transducer method: {method!r}. Expected 'auto', 'qsvt', or 'unroll'.")

    encodings = tuple(block_encodings)
    m = len(encodings)
    if m == 0:
        raise ValueError("At least one block encoding is required.")
    for be in encodings:
        if not isinstance(be, BlockEncoding):
            raise TypeError(f"Expected every item to be a BlockEncoding, but got {type(be).__name__}.")

    sys_num_ops = encodings[0].num_ops
    if any(be.num_ops != sys_num_ops for be in encodings):
        raise ValueError("All block encodings must have the same number of operands.")

    A_arr = np.asarray(A, dtype=complex)
    B_arr = np.asarray(B, dtype=complex).reshape(-1)
    C_arr = np.asarray(C, dtype=complex).reshape(-1)
    D_arr = np.asarray(D, dtype=complex)
    if A_arr.shape != (m, m):
        raise ValueError(f"Expected A to have shape ({m}, {m}), but got {A_arr.shape}.")
    if B_arr.shape != (m,):
        raise ValueError(f"Expected B to have length {m}, but got shape {np.asarray(B).shape}.")
    if C_arr.shape != (m,):
        raise ValueError(f"Expected C to have length {m}, but got shape {np.asarray(C).shape}.")
    if D_arr.ndim != 0:
        raise ValueError(f"Expected D to be a scalar, but got shape {D_arr.shape}.")

    return A_arr, B_arr, C_arr, _simplify_scalar(complex(D_arr.item())), encodings


def _build_scalar_transducer(  # noqa: PLR0913, PLR0917
    cls: type[BlockEncoding],
    be: BlockEncoding,
    A_tilde: np.ndarray,
    B_arr: np.ndarray,
    C_tilde: np.ndarray,
    I_sys: BlockEncoding,
    *,
    chosen_method: str,
    eps: float,
    kappa: float | None,
) -> BlockEncoding:
    """Build the feedback term for a 1-port transducer without a coordination register."""
    be_norm = _normalized_encoding(cls, be)
    a_scalar = _simplify_scalar(complex(A_tilde[0, 0]))
    cb_scalar = _simplify_scalar(complex(C_tilde[0] * B_arr[0]))

    if chosen_method == "unroll":
        return cb_scalar * be_norm

    L = I_sys - a_scalar * be_norm
    # BlockEncoding.inv expects a bound on ||(L / L.alpha)^{-1}||_2 = L.alpha * ||L^{-1}||_2,
    # and the final output is scaled by cb_scalar, so tighten eps accordingly.
    kappa_L = float(L.alpha) * _resolve_inv_bound(A_tilde, kappa)
    L_inv = L.inv(eps=eps / max(1.0, abs(cb_scalar)), kappa=kappa_L, method="QSVT")
    return cb_scalar * (be_norm @ L_inv)


def _build_multiport_transducer(  # noqa: PLR0913
    cls: type[BlockEncoding],
    encodings: tuple[BlockEncoding, ...],
    A_tilde: np.ndarray,
    B_arr: np.ndarray,
    C_tilde: np.ndarray,
    *,
    unroll_degree: int | None,
    eps: float,
    kappa: float | None,
    routing_encoder: Callable[[type[BlockEncoding], np.ndarray], BlockEncoding],
) -> BlockEncoding:
    """Build the projected feedback term for an ``m >= 2`` multi-port transducer."""
    m = len(encodings)
    sys_num_ops = encodings[0].num_ops
    n_coord = (m - 1).bit_length()
    coord_dim = 1 << n_coord

    A_pad = np.zeros((coord_dim, coord_dim), dtype=complex)
    A_pad[:m, :m] = A_tilde
    B_pad = np.zeros(coord_dim, dtype=complex)
    B_pad[:m] = B_arr
    C_pad = np.zeros(coord_dim, dtype=complex)
    C_pad[:m] = C_tilde

    delta_be = _build_select_encoding(cls, encodings, coord_dim)
    I_full = _eye_encoding(cls, 1 + sys_num_ops)

    if unroll_degree is not None:
        if unroll_degree == 0:
            inner_be = delta_be
        else:
            be_A = _lift_coord_encoding(cls, routing_encoder(cls, A_pad), sys_num_ops)
            K = be_A @ delta_be
            # Evaluate the finite Neumann series sum_{k=0}^{unroll_degree} K^k via Horner's scheme.
            series = I_full
            for _ in range(unroll_degree):
                series = I_full + K @ series
            inner_be = delta_be @ series
    else:
        be_A = _lift_coord_encoding(cls, routing_encoder(cls, A_pad), sys_num_ops)
        L = I_full - (be_A @ delta_be)
        # Scale kappa by L.alpha for BlockEncoding.inv (which inverts L / L.alpha)
        # and tighten eps by ||B|| * ||C_tilde|| to keep the projected error within eps.
        kappa_L = float(L.alpha) * _resolve_inv_bound(A_tilde, kappa)
        norm_bc = float(np.linalg.norm(B_arr) * np.linalg.norm(C_tilde))
        L_inv = L.inv(eps=eps / max(1.0, norm_bc), kappa=kappa_L, method="QSVT")
        inner_be = delta_be @ L_inv

    return _project_coord(cls, inner_be, B_pad, C_pad, n_coord)


def build_state_space_transducer(  # noqa: PLR0913, PLR0917
    cls: type[BlockEncoding],
    A: npt.ArrayLike,
    B: npt.ArrayLike,
    C: npt.ArrayLike,
    D: npt.ArrayLike,
    block_encodings: Sequence[BlockEncoding],
    *,
    eps: float = 1e-3,
    kappa: float | None = None,
    method: Literal["auto", "qsvt", "unroll"] = "auto",
    routing_encoder: Callable[[type[BlockEncoding], np.ndarray], BlockEncoding] | None = None,
) -> BlockEncoding:
    r"""Construct a BlockEncoding from a state-space quantum transducer realization.

    Implements the non-commutative rational transfer function

    .. math::

        \mathcal{T}(\mathbf{X}) = D + C\,\Delta(\mathbf{X})\,\big(I - A\,\Delta(\mathbf{X})\big)^{-1} B,
        \qquad \Delta(\mathbf{X}) = \bigoplus_{j=0}^{m-1} X_j,

    where each :math:`X_j` is given by ``block_encodings[j]``.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The BlockEncoding class to construct.
    A : ArrayLike
        Feedback routing matrix of shape ``(m, m)``.
    B : ArrayLike
        Input coupling vector of shape ``(m,)`` or ``(m, 1)``.
    C : ArrayLike
        Output coupling vector of shape ``(m,)`` or ``(1, m)``.
    D : ArrayLike
        Scalar direct feedthrough coefficient.
    block_encodings : Sequence[BlockEncoding]
        Sequence of ``m`` block encodings acting on the same number of operands.
    eps : float, optional
        Target precision for QSVT inversion when ``method="qsvt"``. Default is ``1e-3``.
    kappa : float, optional
        Upper bound on :math:`\|(I - A\,\Delta(\mathbf{X}))^{-1}\|_2`. If omitted,
        estimated as :math:`1 / (1 - \|\tilde{A}\|_2)` when :math:`\|\tilde{A}\|_2 < 1`,
        where :math:`\tilde{A}_{ij} = A_{ij}\alpha_j`.
    method : {"auto", "qsvt", "unroll"}, optional
        - ``"unroll"``: exact finite expansion when :math:`A` is nilpotent (e.g. acyclic
          multivariate polynomials).
        - ``"qsvt"``: general feedback inversion via :meth:`BlockEncoding.inv`.
        - ``"auto"``: selects ``"unroll"`` if :math:`A` is nilpotent, otherwise ``"qsvt"``.
        Default is ``"auto"``.
    routing_encoder : Callable[[type[BlockEncoding], ndarray], BlockEncoding], optional
        Custom 1-operand block encoder for the padded routing matrix ``A_pad``.
        Defaults to :func:`_encode_routing_matrix` (Pauli LCU via ``from_array``).

    Returns
    -------
    BlockEncoding
        A BlockEncoding representing :math:`\mathcal{T}(\mathbf{X})`.

    Raises
    ------
    ValueError
        If dimensions are inconsistent, ``method`` is invalid, ``method="unroll"`` is
        requested for a non-nilpotent ``A``, or ``kappa`` is omitted when
        :math:`\|\tilde{A}\|_2 \ge 1`.
    TypeError
        If any entry of ``block_encodings`` is not a :class:`BlockEncoding`.

    """
    A_arr, B_arr, C_arr, D_scalar, encodings = _validate_transducer_inputs(A, B, C, D, block_encodings, method)

    # Absorb each child subnormalization alpha_j into columns of A and C so Delta(X_tilde) has alpha = 1.
    alphas = np.array([float(be.alpha) for be in encodings], dtype=float)
    A_tilde = A_arr * alphas[np.newaxis, :]
    C_tilde = C_arr * alphas

    I_sys = _eye_encoding(cls, encodings[0].num_ops)
    if float(np.linalg.norm(B_arr)) <= _ZERO_TOL or float(np.linalg.norm(C_tilde)) <= _ZERO_TOL:
        return D_scalar * I_sys if D_scalar != 0 else 0.0 * I_sys

    nilp_deg = _nilpotency_degree(A_tilde)
    chosen_method = ("unroll" if nilp_deg is not None else "qsvt") if method == "auto" else method
    if chosen_method == "unroll" and nilp_deg is None:
        raise ValueError("method='unroll' requires A to be nilpotent (A**(d+1) == 0).")

    if len(encodings) == 1:
        feedback_be = _build_scalar_transducer(
            cls,
            encodings[0],
            A_tilde,
            B_arr,
            C_tilde,
            I_sys,
            chosen_method=chosen_method,
            eps=eps,
            kappa=kappa,
        )
    else:
        encoder = _encode_routing_matrix if routing_encoder is None else routing_encoder
        feedback_be = _build_multiport_transducer(
            cls,
            encodings,
            A_tilde,
            B_arr,
            C_tilde,
            unroll_degree=nilp_deg if chosen_method == "unroll" else None,
            eps=eps,
            kappa=kappa,
            routing_encoder=encoder,
        )

    return feedback_be if D_scalar == 0 else D_scalar * I_sys + feedback_be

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

"""Builds the 1-sparse decomposition BlockEncoding of Lapworth, Smalley and Sünderhauf (arXiv:2610.27915)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np

from qrisp.alg_primitives.arithmetic import gidney_adder
from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array.one_sparse_decomposition import (
    DecompositionMethod,
    OneSparseDecomposition,
    _addr_width,
    decompose_one_sparse,
)
from qrisp.block_encodings.constructors.from_array.pauli import MatrixType
from qrisp.core.gate_application_functions import ry, rz, swap, x
from qrisp.environments import conjugate, control, custom_control
from qrisp.jasp import q_cond, q_switch
from qrisp.qtypes import QuantumBool, QuantumFloat

Addressing = Literal["auto", "row_col", "offset", "offset_list"]
Rotations = Literal["direct", "list", "bitwise"]

_ADDRESSING = ("auto", "row_col", "offset", "offset_list")
_ROTATIONS = ("direct", "list", "bitwise")


def _signed_width(dmin: int, dmax: int) -> int:
    """Smallest two's complement width holding every value in ``[dmin, dmax]``."""
    w = 1
    while not (-(1 << (w - 1)) <= dmin and dmax < (1 << (w - 1))):
        w += 1
    return w


@dataclass(frozen=True)
class OneSparseLayout:
    r"""Register widths and classical tables of a 1-sparse block encoding.

    The widths follow the columns of Tables 5 and 6 of arXiv:2610.27915: ``n_c`` system qubits,
    ``n_sp`` qubits selecting the 1-sparse matrix, ``n_d`` addressing qubits (row index, diagonal
    offset or position in the offset list) and ``n_rot`` qubits for the values (the data qubit,
    plus the value index of ``rotations="list"`` or the angle register of ``rotations="bitwise"``).
    Internal ancillas of ``q_switch`` and adders are not included.
    """

    addressing: str
    rotations: str
    n_c: int
    n_sp: int
    n_d: int
    n_val: int
    num_rotations: int
    offsets: tuple[int, ...]
    values: tuple
    value_offset: int
    fwd_table: tuple[int, ...]
    bwd_table: tuple[int, ...]
    present: tuple[bool, ...]

    @property
    def n_rot(self) -> int:
        """Value qubits including the data qubit."""
        return self.n_val + 1

    @property
    def num_ancillas(self) -> int:
        """Ancilla qubits of the block encoding (everything except the system register)."""
        return self.n_sp + self.n_d + self.n_rot

    @property
    def n_total(self) -> int:
        """System plus ancilla qubits."""
        return self.n_c + self.num_ancillas


def _resolve_addressing(addressing: str, dec: OneSparseDecomposition) -> str:
    if addressing != "auto":
        return addressing
    widths = {
        "row_col": dec.n,
        "offset": min(dec.n, _signed_width(min(dec.offsets), max(dec.offsets))),
        "offset_list": _addr_width(len(dec.offsets)),
    }
    # Ties go to the cheaper permutation: SWAP < one or two adders < one adder per offset.
    return min(("row_col", "offset", "offset_list"), key=lambda a: widths[a])


def _addressing_encoders(
    addressing: str, n: int, offsets: tuple[int, ...]
) -> tuple[int, Callable[[int, int], int], Callable[[int, int], int]]:
    """Return ``(n_d, fwd_addr, bwd_addr)`` for encoding row/column indices into the address register."""
    if addressing == "row_col":
        return n, lambda i, _j: i, lambda _i, j: j
    if addressing == "offset":
        width = _signed_width(offsets[0], offsets[-1])
        modulus = (1 << n) if width >= n else (1 << width)

        def offset_enc(i: int, j: int) -> int:
            return (i - j) % modulus

        return min(width, n), offset_enc, offset_enc
    pos = {d: p for p, d in enumerate(offsets)}

    def pos_enc(i: int, j: int) -> int:
        return pos[i - j]

    return _addr_width(len(offsets)), pos_enc, pos_enc


def _bitwise_code(a: float, bits: int) -> int:
    phi = 2.0 * np.arccos(np.clip(a, -1.0, 1.0))
    return int(np.clip(np.round(phi / (2.0 * np.pi) * (1 << bits)), 0, (1 << bits) - 1))


def _value_encoder(
    dec: OneSparseDecomposition, rotations: str, rot_bits: int, value_decimals: int
) -> tuple[int, int, int, tuple, int, Callable]:
    """Return ``(n_val, offset_r, empty_val, values, num_rotations, val_of)`` for the value field."""
    if rotations == "list":
        keys = {}
        for *_, a in dec.entries:
            key = (round(float(np.real(a)), value_decimals), round(float(np.imag(a)), value_decimals))
            keys.setdefault(key, a)
        # Index 0 is reserved for "no entry" when some column of some A_k is empty.
        offset_r = 1 if len(dec.entries) < dec.S * dec.N else 0
        values = tuple(keys.values())
        r_index = {key: t + offset_r for t, key in enumerate(keys)}
        n_val = _addr_width(len(values) + offset_r)
        num_rot = len(values) * (2 if dec.is_complex else 1)

        def val_of(a):
            return r_index[(round(float(np.real(a)), value_decimals), round(float(np.imag(a)), value_decimals))]

        return n_val, offset_r, 0, values, num_rot, val_of

    if rotations == "bitwise":
        n_val = int(rot_bits)
        # Angle pi leaves the data qubit in |1> for columns without an entry.
        return n_val, 0, 1 << (n_val - 1), (), n_val, lambda a: _bitwise_code(float(a), n_val)

    num_rot = len(dec.entries) * (2 if dec.is_complex else 1)
    return 0, 0, 0, (), num_rot, lambda _a: 0


def one_sparse_layout(
    decomposition: OneSparseDecomposition,
    addressing: Addressing = "auto",
    rotations: Rotations = "direct",
    rot_bits: int = 10,
    value_decimals: int = 12,
) -> OneSparseLayout:
    r"""Plan the registers and lookup tables of the 1-sparse block encoding without building a circuit.

    Useful to read off qubit counts for matrices too large to trace. Parameters as in
    :ref:`from_array(method="one_sparse") <BlockEncoding.from_array-one_sparse>`.

    Returns
    -------
    OneSparseLayout
        Register widths, the rotation count and the forward/backward lookup tables.

    """
    dec = decomposition
    if addressing not in _ADDRESSING:
        raise ValueError(f"Unknown addressing {addressing!r}; use one of {_ADDRESSING}")
    if rotations not in _ROTATIONS:
        raise ValueError(f"Unknown rotations {rotations!r}; use one of {_ROTATIONS}")
    if rotations == "bitwise" and dec.is_complex:
        raise ValueError("rotations='bitwise' supports real matrices only")
    if rotations == "bitwise" and int(rot_bits) < 1:
        raise ValueError(f"rot_bits must be a positive integer, got {rot_bits!r}")

    addressing = _resolve_addressing(addressing, dec)
    n_d, fwd_a, bwd_a = _addressing_encoders(addressing, dec.n, dec.offsets)
    n_val, offset_r, empty_val, values, num_rotations, val_of = _value_encoder(dec, rotations, rot_bits, value_decimals)

    N, K = dec.N, dec.S * dec.N
    fwd = [empty_val << n_d] * K
    bwd = [empty_val << n_d] * K
    present = [False] * K
    for k, i, j, a in dec.entries:
        v = val_of(a) << n_d
        fwd[j + N * k] = fwd_a(i, j) | v
        bwd[i + N * k] = bwd_a(i, j) | v
        present[j + N * k] = True

    return OneSparseLayout(
        addressing=addressing,
        rotations=rotations,
        n_c=dec.n,
        n_sp=dec.s,
        n_d=n_d,
        n_val=n_val,
        num_rotations=num_rotations,
        offsets=dec.offsets,
        values=values,
        value_offset=offset_r,
        fwd_table=tuple(fwd),
        bwd_table=tuple(bwd),
        present=tuple(present),
    )


def _is_static(value) -> bool:
    return isinstance(value, (int, np.integer))


def _rotation_angles(a) -> tuple[float, float]:
    """Return ``(ry_angle, rz_angle)`` rotating ``|1>`` to ``a|0> + ...`` (``|a| <= 1``)."""
    if np.iscomplexobj(a) and np.imag(a) != 0:
        theta = 2.0 * np.arccos(np.clip(abs(a), 0.0, 1.0))
        return float(theta - np.pi), float(-2.0 * np.angle(a))
    theta = 2.0 * np.arccos(np.clip(float(np.real(a)), -1.0, 1.0))
    return float(theta - np.pi), 0.0


def _build_angle_tables(
    entries: dict[int, float | complex], length: int, is_complex: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    """Precompute ``(ry_table, rz_table)`` arrays with ``0.0`` at absent entries."""
    ry_tab = np.zeros(length, dtype=np.float64)
    rz_tab = np.zeros(length, dtype=np.float64) if is_complex else None
    for idx, val in entries.items():
        p, q = _rotation_angles(val)
        ry_tab[idx] = p
        if rz_tab is not None:
            rz_tab[idx] = q
    return ry_tab, rz_tab


def _apply_table_xor(idx, table: np.ndarray, target, nbits: int) -> None:
    """XOR ``table[idx]`` into ``target`` for a static or Jasp-traced index."""
    if _is_static(idx):
        word = int(table[idx])
        for b in range(word.bit_length()):
            if (word >> b) & 1:
                x(target[b])
        return
    word = jnp.asarray(table, dtype=jnp.int64)[idx]
    for b in range(nbits):
        q_cond(((word >> b) & 1) == 1, lambda b=b: x(target[b]), lambda: None)


def _apply_table_rotation(idx, ry_tab: np.ndarray, rz_tab: np.ndarray | None, data) -> None:
    """Apply ``Ry`` (and ``Rz`` if complex) from angle tables for a static or Jasp-traced index."""
    if _is_static(idx):
        if ry_tab[idx]:
            ry(float(ry_tab[idx]), data)
        if rz_tab is not None and rz_tab[idx]:
            rz(float(rz_tab[idx]), data)
        return
    ry_angle = jnp.asarray(ry_tab, dtype=jnp.float64)[idx]
    q_cond(ry_angle != 0, lambda: ry(ry_angle, data), lambda: None)
    if rz_tab is not None:
        rz_angle = jnp.asarray(rz_tab, dtype=jnp.float64)[idx]
        q_cond(rz_angle != 0, lambda: rz(rz_angle, data), lambda: None)


def _xor_table_lookup(index, target, table: np.ndarray, nbits: int) -> None:
    """XOR ``table[index]`` into ``target`` via function-mode :func:`q_switch <qrisp.q_switch>`."""
    if np.any(table):
        q_switch(
            index,
            lambda t, tgt: _apply_table_xor(t, table, tgt, nbits),
            target,
            branch_amount=len(table),
            method="tree",
        )


def _apply_forward_lookup(  # noqa: PLR0913, PLR0917
    index,
    target,
    data,
    lay: OneSparseLayout,
    fwd_table: np.ndarray,
    leaf_ry: np.ndarray | None,
    leaf_rz: np.ndarray | None,
) -> None:
    """Load the address/value registers and (for ``"direct"``) rotate the data qubit."""
    n_tgt = lay.n_d + lay.n_val
    if lay.rotations != "direct":
        _xor_table_lookup(index, target, fwd_table, n_tgt)
        return
    assert leaf_ry is not None

    def direct_leaf(t, dq, tgt=None):
        if tgt is not None:
            _apply_table_xor(t, fwd_table, tgt, n_tgt)
        _apply_table_rotation(t, leaf_ry, leaf_rz, dq)

    if n_tgt:
        q_switch(
            index,
            lambda t, tgt, dq: direct_leaf(t, dq, tgt),
            target,
            data,
            branch_amount=len(fwd_table),
            method="tree",
        )
    else:
        q_switch(index, direct_leaf, data, branch_amount=len(fwd_table), method="tree")


def _apply_values(
    lay: OneSparseLayout,
    vreg,
    data,
    val_ry: np.ndarray | None,
    val_rz: np.ndarray | None,
) -> None:
    """Rotate the data qubit according to the value register (for ``"list"`` or ``"bitwise"``)."""
    if lay.rotations == "list":
        assert val_ry is not None
        if lay.n_val:
            q_switch(
                vreg,
                lambda r, dq: _apply_table_rotation(r, val_ry, val_rz, dq),
                data,
                branch_amount=len(val_ry),
                method="tree",
            )
        else:
            _apply_table_rotation(0, val_ry, val_rz, data)
    elif lay.rotations == "bitwise":
        for t in range(lay.n_val):
            with control(vreg[t]):
                ry(2.0 * np.pi * (1 << t) / (1 << lay.n_val), data)


def _apply_move(lay: OneSparseLayout, areg, sys, add_offsets: np.ndarray | None) -> None:
    """Move the system register from column ``j`` to row ``i`` according to ``lay.addressing``."""
    n, n_d = lay.n_c, lay.n_d
    N = 1 << n
    if lay.addressing == "row_col":
        for b in range(n):
            swap(areg[b], sys[b])
    elif lay.addressing == "offset":
        if n_d:
            gidney_adder(areg, sys)
            if n_d < n:
                # Sign extension: the top bit of a w-bit offset weighs -2^(w-1), not +2^(w-1).
                with control(areg[n_d - 1]):
                    gidney_adder((N - (1 << n_d)) % N, sys)
    else:
        assert add_offsets is not None
        if len(add_offsets) == 1:
            if add_offsets[0]:
                gidney_adder(int(add_offsets[0]), sys)
            return

        def leaf(pos, sysq):
            if _is_static(pos):
                if add_offsets[pos]:
                    gidney_adder(int(add_offsets[pos]), sysq)
            else:
                offset = jnp.asarray(add_offsets, dtype=jnp.int64)[pos]
                q_cond(offset != 0, lambda: gidney_adder(offset, sysq), lambda: None)

        q_switch(areg, leaf, sys, branch_amount=len(add_offsets), method="tree")


def build_from_one_sparse(  # noqa: PLR0913
    cls: type[BlockEncoding],
    A: MatrixType | OneSparseDecomposition,
    *,
    decomposition: DecompositionMethod = "max",
    addressing: Addressing = "auto",
    rotations: Rotations = "direct",
    rot_bits: int = 10,
) -> BlockEncoding:
    r"""Constructs a BlockEncoding of a sparse matrix from its decomposition into 1-sparse matrices.

    Implements the block encoding of `Lapworth, Smalley and Sünderhauf (2026)
    <https://arxiv.org/abs/2610.27915>`_. The matrix is written as $A=\sum_{k=0}^{S-1}A_k$ with
    1-sparse $A_k$ (at most one nonzero per row and column, see :func:`decompose_one_sparse`), and
    the 1-sparse matrices are combined as a linear combination of unitaries with weights
    $\beta_k=\|A_k\|_{\max}$, giving the subnormalisation

    .. math::

        \alpha = \sum_{k=0}^{S-1}\|A_k\|_{\max}.

    Max-search hides small entries behind large ones, so $\alpha$ is typically a small multiple of
    $\|A\|_2$ even for unstructured sparse matrices, and stays nearly constant when a sparse
    approximate inverse preconditioner adds infill.

    Each $A_k = D_k\Pi_k$ is a permutation $\Pi_k: j\mapsto i$ followed by a diagonal of values.
    With $s=\lceil\log_2 S\rceil$ the circuit is

    1. PREP: $|0\rangle_s\mapsto\alpha^{-1/2}\sum_k\sqrt{\beta_k}|k\rangle$.
    2. A lookup table over $(k, j)$ writes the address of the entry in column $j$ of $A_k$ into an
       address register, and (``rotations="direct"``) rotates the data qubit to
       $a|0\rangle+\sqrt{1-a^2}|1\rangle$, $a=A^{(k)}_{ij}/\beta_k$, in the same pass.
       Columns without an entry rotate the data qubit to $|1\rangle$.
    3. The system register is moved from $j$ to $i$ (``addressing``).
    4. A second lookup over $(k, i)$ erases the address register; then $\text{PREP}^\dagger$.

    **Addressing** (Sec. 2.1–2.3 of the paper):

    * ``"row_col"``: the address register holds the row index $i$ ($n$ qubits) and is swapped
      with the system register.
    * ``"offset"``: it holds the signed diagonal offset $d=i-j$ in two's complement with
      $\lceil\log_2\rceil$ of the offset range bits, added to the system register.
    * ``"offset_list"``: it holds the position $l$ in the list of the $L$ distinct offsets
      ($\lceil\log_2 L\rceil$ qubits); a SELECT over $l$ adds the offset. Best for meshes.
    * ``"auto"`` (default): the variant with the smallest address register.

    Reverse Cuthill-McKee reordering (:func:`rcm_reorder`) shrinks the offset range.

    **Values**:

    * ``"direct"`` (default, Fig. 2–4): one rotation per nonzero entry, inside the lookup;
      $Z$ rotations in total.
    * ``"list"`` (Sec. 2.4, Fig. 5, 6, 20): the lookup also writes the position $r$ of the entry
      in the list of $R$ distinct values, and a SELECT over $r$ applies each rotation once:
      $R$ rotations and $\lceil\log_2 R\rceil$ more qubits. Combine with
      ``decompose_one_sparse(A, digits=...)`` (Eq. 16) to bound $R\leq 2^{\text{digits}+1}+1$;
      this is the "1-sparse + digital rotations" encoding of Tables 5 and 6.
    * ``"bitwise"`` (App. A, Eq. 33): the lookup writes the rotation angle itself with
      ``rot_bits`` bits and ``rot_bits`` controlled rotations apply it, independent of $Z$ and
      $R$. The angle $\theta=2\arccos a$ is rounded to a multiple of $2\pi/2^{\text{rot\_bits}}$,
      which changes the encoded values by up to $\pi/2^{\text{rot\_bits}}$. Real matrices only.

    The rotation counts exclude the $2(S-1)$ rotations of PREP and $\text{PREP}^\dagger$ (the paper's $2S$).

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : array_like | csr_array | csr_matrix | OneSparseDecomposition
        Square real or complex matrix, or a precomputed :class:`OneSparseDecomposition` (for
        example from :func:`decompose_one_sparse` with ``digits``, ``bin_width``, or
        ``max_matrices``). A matrix size that is not a power of two is zero-padded.
    decomposition : {"max", "row", "rowmax"}
        The search heuristic of :func:`decompose_one_sparse` when ``A`` is a matrix. Ignored if
        ``A`` is already a :class:`OneSparseDecomposition`. Default is ``"max"``.
    addressing : {"auto", "row_col", "offset", "offset_list"}
        See above. Default is ``"auto"``.
    rotations : {"direct", "list", "bitwise"}
        See above. Default is ``"direct"``.
    rot_bits : int
        Angle precision of ``rotations="bitwise"``. Default is 10.

    Returns
    -------
    BlockEncoding
        A BlockEncoding with $\alpha=\sum_k\|A_k\|_{\max}$. Its ancillas are, in order, the data
        qubit, the $s$-qubit selection register (if $S>1$), the address register (if non-empty)
        and the value register (``"list"``/``"bitwise"``).

    Raises
    ------
    ValueError
        If the matrix is not square, is zero or contains non-finite entries, or an option is unknown.

    Notes
    -----
    - **Qubits:** $n + s + n_d + n_{\text{val}} + 1$, where $n_d$ is $n$, the offset width or
      $\lceil\log_2 L\rceil$, plus the internal ancillas of ``q_switch`` and adders.
      :func:`one_sparse_layout` returns the widths without building the circuit.
    - Encoded values are exact up to floating point for ``"direct"`` and ``"list"``. To trade
      accuracy for fewer distinct values or layers, preprocess with
      ``dec = decompose_one_sparse(A, digits=..., bin_width=..., max_matrices=...)`` and pass
      ``dec`` to ``BlockEncoding.from_array(dec, method="one_sparse", ...)``; the encoded matrix
      is then ``dec.to_sparse()``.
    - The block-encoding unitary is not Hermitian, also for Hermitian $A$
      (``is_hermitian=False``); :meth:`~BlockEncoding.qubitization` hermitianises it.

    Examples
    --------
    A 1D Laplacian has three 1-sparse matrices and $\alpha=\|A\|_{\max}$ summed over them:

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, prepare, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> N = 8
    >>> A = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    >>>
    >>> BE = BlockEncoding.from_array(A, method="one_sparse")
    >>> print(BE.alpha)
    4.0
    >>>
    >>> b = np.arange(1, N + 1)
    >>>
    >>> def prep_b():
    ...     qf = QuantumFloat(3)
    ...     prepare(qf, b)
    ...     return qf
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return BE.apply_rus(prep_b)()
    >>>
    >>> res = main()
    >>> Ab = A @ b
    >>> np.allclose([res.get(i, 0.0) for i in range(N)], Ab**2 / np.sum(Ab**2))
    True

    Reduced precision with a list of values (the paper's "1-sparse + digital rotations"):

    >>> from qrisp.block_encodings import decompose_one_sparse
    >>> dec = decompose_one_sparse(A, digits=6)
    >>> BE_list = BlockEncoding.from_array(dec, method="one_sparse", rotations="list")
    >>> BE_list.alpha
    4.0

    """
    dec = A if isinstance(A, OneSparseDecomposition) else decompose_one_sparse(A, method=decomposition)
    lay = one_sparse_layout(dec, addressing, rotations, rot_bits)
    N, n, S, s = dec.N, dec.n, dec.S, dec.s
    n_tgt = lay.n_d + lay.n_val
    K = S * N

    amps = np.zeros(1 << s)
    amps[:S] = np.sqrt(dec.beta / dec.alpha)
    fwd_table = np.asarray(lay.fwd_table, dtype=np.int64)
    bwd_table = np.asarray(lay.bwd_table, dtype=np.int64)
    add_offsets = np.asarray([d % N for d in lay.offsets], dtype=np.int64) if lay.addressing == "offset_list" else None

    leaf_ry, leaf_rz = (
        _build_angle_tables({j + N * k: a for k, _, j, a in dec.entries}, K, dec.is_complex)
        if rotations == "direct"
        else (None, None)
    )
    val_ry, val_rz = (
        _build_angle_tables(
            {lay.value_offset + r: a for r, a in enumerate(lay.values)},
            lay.value_offset + len(lay.values),
            dec.is_complex,
        )
        if rotations == "list"
        else (None, None)
    )

    has_k, has_a, has_v = s > 0, lay.n_d > 0, lay.n_val > 0
    # When ctrl is off, the controlled forward lookup leaves areg in |0>, so the offset adder is the
    # identity and stays uncontrolled — avoiding the controlled quantum-summand gidney_adder bug (#1087).
    uncontrolled_move = lay.addressing == "offset"

    @custom_control
    def unitary(*args, ctrl=None) -> None:
        it = iter(args)
        data = next(it)
        kreg = next(it) if has_k else None
        areg = next(it) if has_a else None
        vreg = next(it) if has_v else None
        operand = next(it)

        sys = operand.reg[:n]
        index = sys + kreg.reg if has_k else sys
        target = areg.reg + vreg.reg if (has_a and has_v) else (areg.reg if has_a else (vreg.reg if has_v else None))

        def controlled():
            return control(ctrl) if ctrl is not None else nullcontext()

        def body():
            with controlled():
                # |0> -> |1>: columns without an entry stay in |1> at zero rotation cost.
                if rotations != "bitwise":
                    x(data)
                _apply_forward_lookup(index, target, data, lay, fwd_table, leaf_ry, leaf_rz)
                _apply_values(lay, vreg, data, val_ry, val_rz)

            with nullcontext() if uncontrolled_move else controlled():
                _apply_move(lay, areg, sys, add_offsets)

            if target is not None:
                with controlled():
                    _xor_table_lookup(index, target, bwd_table, n_tgt)

        # PREP is a conjugation, so it stays uncontrolled.
        if has_k:
            with conjugate(prepare)(kreg, amps):
                body()
        else:
            body()

    templates = [QuantumBool().template()]
    for width in (s, lay.n_d, lay.n_val):
        if width:
            templates.append(QuantumFloat(width).template())

    return cls(dec.alpha, templates, unitary, num_ops=1, is_hermitian=False)

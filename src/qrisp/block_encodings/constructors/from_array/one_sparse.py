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

import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_bipartite_matching

from qrisp.alg_primitives.arithmetic import gidney_adder
from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors._data_loading_compat import qrom_xor, select
from qrisp.block_encodings.constructors.from_array.one_sparse_decomposition import (
    DecompositionMethod,
    OneSparseDecomposition,
    Rounding,
    _addr_width,
    decompose_one_sparse,
)
from qrisp.block_encodings.constructors.from_array.pauli import MatrixType
from qrisp.core.gate_application_functions import ry, rz, swap, x
from qrisp.environments import conjugate, control, custom_control, invert
from qrisp.jasp import q_cond
from qrisp.qtypes import QuantumBool, QuantumFloat

Addressing = Literal["auto", "row_col", "offset", "offset_list"]
Rotations = Literal["direct", "list", "bitwise"]

_ADDRESSING = ("auto", "row_col", "offset", "offset_list")
_ROTATIONS = ("direct", "list", "bitwise")
_ENGINES = ("elbow", "tree")


def _signed_width(dmin: int, dmax: int) -> int:
    """Smallest two's complement width holding every value in ``[dmin, dmax]``."""
    w = 1
    while not (-(1 << (w - 1)) <= dmin and dmax < (1 << (w - 1))):
        w += 1
    return w


def _offset_allowed(addressing: str, n: int, offsets: tuple[int, ...]):
    """Predicate for the diagonal offsets a completed permutation may use without growing the address register."""
    if addressing == "offset_list":
        allowed = set(offsets)
        return allowed.__contains__
    if addressing == "offset":
        w = _signed_width(min(offsets), max(offsets))
        if w < n:
            return lambda d: -(1 << (w - 1)) <= d < (1 << (w - 1))
    return lambda d: True


def _complete_permutations(  # noqa: PLR0912
    dec: OneSparseDecomposition, addressing: str
) -> list[tuple[int, int, int]]:
    r"""Extend every 1-sparse matrix to a full permutation of the computational basis.

    Returns dummy entries ``(k, i, j)`` (value zero) that map the unused columns of $A_k$ bijectively
    onto its unused rows. Measurement-based uncomputation needs this: its phase correction is read
    from the uncompute table, so every branch must hold exactly the tabulated value. Dummy offsets
    are taken from the existing ones where a bipartite matching allows it, so the address register
    does not grow; otherwise the remaining columns are paired with the remaining rows in order.
    """
    N = dec.N
    allowed = _offset_allowed(addressing, dec.n, dec.offsets)
    local_offsets = dec.offsets if addressing == "offset_list" else None
    used_r: list[set[int]] = [set() for _ in range(dec.S)]
    used_c: list[set[int]] = [set() for _ in range(dec.S)]
    for k, i, j, _ in dec.entries:
        used_r[k].add(i)
        used_c[k].add(j)

    dummies = []
    for k in range(dec.S):
        cols = [j for j in range(N) if j not in used_c[k]]
        if not cols:
            continue
        rows = [i for i in range(N) if i not in used_r[k]]
        row_pos = {i: b for b, i in enumerate(rows)}
        if addressing == "row_col":
            dummies += [(k, i, j) for i, j in zip(rows, cols)]
            continue
        # Sparse bipartite graph: column j may go to row i = j + d for an allowed offset d.
        if local_offsets is not None:
            candidates = local_offsets
        else:
            w = _signed_width(min(dec.offsets), max(dec.offsets))
            candidates = range(-(1 << (w - 1)), 1 << (w - 1)) if w < dec.n else None
        ea, eb = [], []
        for a, j in enumerate(cols):
            if candidates is None:
                targets = rows
            else:
                targets = [j + d for d in candidates if j + d in row_pos]
            for i in targets:
                if allowed(i - j):
                    ea.append(a)
                    eb.append(row_pos[i])
        match = -np.ones(len(cols), dtype=np.int64)
        if ea:
            graph = csr_array((np.ones(len(ea)), (ea, eb)), shape=(len(cols), len(rows)))
            match = maximum_bipartite_matching(graph, perm_type="column")
        matched = set(int(b) for b in match if b >= 0)
        free = iter(rows[b] for b in range(len(rows)) if b not in matched)
        for a, j in enumerate(cols):
            i = rows[match[a]] if match[a] >= 0 else next(free)
            dummies.append((k, i, j))
    return dummies


@dataclass(frozen=True)
class OneSparseLayout:
    r"""Register widths and classical tables of a 1-sparse block encoding.

    The widths follow the columns of Tables 5 and 6 of arXiv:2610.27915: ``n_c`` system qubits,
    ``n_sp`` qubits selecting the 1-sparse matrix, ``n_d`` addressing qubits (row index, diagonal
    offset or position in the offset list) and ``n_rot`` qubits for the values (the data qubit,
    plus the value index of ``rotations="list"`` or the angle register of ``rotations="bitwise"``).
    Internal ancillas of the QROM (unary iteration, adders) are not included.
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


def _bitwise_code(a: float, bits: int) -> int:
    phi = 2.0 * np.arccos(np.clip(a, -1.0, 1.0))
    return int(np.clip(np.round(phi / (2.0 * np.pi) * (1 << bits)), 0, (1 << bits) - 1))


def one_sparse_layout(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917
    decomposition: OneSparseDecomposition,
    addressing: Addressing = "auto",
    rotations: Rotations = "direct",
    rot_bits: int = 10,
    mbu: bool = False,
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
    N, n = dec.N, dec.n

    dummies = _complete_permutations(dec, addressing) if mbu else []
    offsets = tuple(sorted(set(dec.offsets) | {i - j for _, i, j in dummies}))

    # Addressing value written at (k, j) and erased at (k, i).
    if addressing == "row_col":
        n_d = n

        def fwd_a(i, j):
            return i

        def bwd_a(i, j):
            return j

    elif addressing == "offset":
        n_d = _signed_width(offsets[0], offsets[-1])
        modulus = N if n_d >= n else 1 << n_d
        n_d = min(n_d, n)

        def fwd_a(i, j):
            return (i - j) % modulus

        bwd_a = fwd_a
    else:
        n_d = _addr_width(len(offsets))
        pos = {d: p for p, d in enumerate(offsets)}

        def fwd_a(i, j):
            return pos[i - j]

        bwd_a = fwd_a

    # Value field: index into the list of distinct values, or the quantised rotation angle.
    values: tuple = ()
    offset_r = 0
    if rotations == "list":
        keys = {}
        for *_, a in dec.entries:
            key = (round(float(np.real(a)), value_decimals), round(float(np.imag(a)), value_decimals))
            keys.setdefault(key, a)
        # Index 0 is reserved for "no entry" when some column of some A_k is empty.
        offset_r = 1 if len(dec.entries) < dec.S * N else 0
        values = tuple(keys.values())
        r_index = {key: t + offset_r for t, key in enumerate(keys)}
        n_val = _addr_width(len(values) + offset_r)

        def val_of(a):
            return r_index[(round(float(np.real(a)), value_decimals), round(float(np.imag(a)), value_decimals))]

        empty_val = 0
        num_rotations = len(values) * (2 if dec.is_complex else 1)
    elif rotations == "bitwise":
        n_val = int(rot_bits)

        def val_of(a):
            return _bitwise_code(float(a), n_val)

        empty_val = 1 << (n_val - 1)  # angle pi: data qubit -> |1>
        num_rotations = n_val
    else:
        n_val = 0

        def val_of(a):
            return 0

        empty_val = 0
        num_rotations = len(dec.entries) * (2 if dec.is_complex else 1)

    K = dec.S * N
    fwd = [empty_val << n_d] * K
    bwd = [empty_val << n_d] * K
    present = [False] * K
    for k, i, j, a in dec.entries:
        v = val_of(a) << n_d
        fwd[j + N * k] = fwd_a(i, j) | v
        bwd[i + N * k] = bwd_a(i, j) | v
        present[j + N * k] = True
    for k, i, j in dummies:
        fwd[j + N * k] = fwd_a(i, j) | (empty_val << n_d)
        bwd[i + N * k] = bwd_a(i, j) | (empty_val << n_d)

    return OneSparseLayout(
        addressing=addressing,
        rotations=rotations,
        n_c=n,
        n_sp=dec.s,
        n_d=n_d,
        n_val=n_val,
        num_rotations=num_rotations,
        offsets=offsets,
        values=values,
        value_offset=offset_r,
        fwd_table=tuple(fwd),
        bwd_table=tuple(bwd),
        present=tuple(present),
    )


def _data_rotation(a, data) -> None:
    """Rotate the data qubit from |1> to a|0> + ... (for |a| <= 1, complex a allowed).

    The data qubit starts in |1> (the "no entry" state); Ry(theta - pi)|1> = Ry(theta)|0> with
    theta = 2 arccos(|a|), followed by a phase arg(a) on |0> for complex entries.
    """
    if np.iscomplexobj(a) and np.imag(a) != 0:
        theta = 2.0 * np.arccos(np.clip(abs(a), 0.0, 1.0))
        ry(float(theta - np.pi), data)
        rz(float(-2.0 * np.angle(a)), data)
    else:
        theta = 2.0 * np.arccos(np.clip(float(np.real(a)), -1.0, 1.0))
        ry(float(theta - np.pi), data)


def _write_bits(value: int, target) -> None:
    for b in range(value.bit_length()):
        if (value >> b) & 1:
            x(target[b])


# With engine="tree" in Jasp mode, the SELECT of the data-loading module calls the leaves with a
# traced index, so that the program stays compact. The helpers below are the traced counterparts of
# the Python leaves: table lookups by jnp indexing and gates behind classical q_cond.


def _is_static(value) -> bool:
    return isinstance(value, (int, np.integer))


def _rotation_angles(a) -> tuple[float, float]:
    """The (Ry, Rz) angles applied by :func:`_data_rotation`; ``(0, 0)`` for no entry."""
    if np.iscomplexobj(a) and np.imag(a) != 0:
        theta = 2.0 * np.arccos(np.clip(abs(a), 0.0, 1.0))
        return float(theta - np.pi), float(-2.0 * np.angle(a))
    theta = 2.0 * np.arccos(np.clip(float(np.real(a)), -1.0, 1.0))
    return float(theta - np.pi), 0.0


def _staged(values, dtype):
    """A classical table as a jnp array, for indexing with a traced leaf index (``engine="tree"``).

    The array is created inside the traced leaf, from one NumPy array, so it is a single constant of
    the leaf's jaxpr. Stacking scalar literals instead costs $O(K)$ equations on every leaf trace,
    which made tracing superlinear. The constant also reaches the inverse jaspr built by
    ``custom_inversion`` (dagger and ``mbu=True`` are tested with the tree engine).
    """
    return jnp.asarray(np.asarray(values), dtype=dtype)


def _traced_write(word, target, nbits: int) -> None:
    for b in range(nbits):
        q_cond(((word >> b) & 1) == 1, lambda b=b: x(target[b]), lambda: None)


def _traced_rotation(ry_angle, rz_angle, data, with_rz: bool) -> None:
    q_cond(ry_angle != 0, lambda: ry(ry_angle, data), lambda: None)
    if with_rz:
        q_cond(rz_angle != 0, lambda: rz(rz_angle, data), lambda: None)


def build_from_one_sparse(  # noqa: PLR0913, PLR0915
    cls: type[BlockEncoding],
    A: MatrixType | OneSparseDecomposition | None = None,
    *,
    decomposition: DecompositionMethod | OneSparseDecomposition = "max",
    addressing: Addressing = "auto",
    rotations: Rotations = "direct",
    rot_bits: int = 10,
    mbu: bool = False,
    engine: Literal["elbow", "tree"] = "elbow",
    qroam_k: int | Literal["auto"] | None = None,
    max_matrices: int | None = None,
    digits: int | None = None,
    rounding: Rounding = "nearest",
    bin_width: float | None = None,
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
      $R$ rotations and $\lceil\log_2 R\rceil$ more qubits. Combine with ``digits`` (Eq. 16) to
      bound $R\leq 2^{\text{digits}+1}+1$; this is the "1-sparse + digital rotations" encoding of
      Tables 5 and 6.
    * ``"bitwise"`` (App. A, Eq. 33): the lookup writes the rotation angle itself with
      ``rot_bits`` bits and ``rot_bits`` controlled rotations apply it, independent of $Z$ and
      $R$. The angle $\theta=2\arccos a$ is rounded to a multiple of $2\pi/2^{\text{rot\_bits}}$,
      which changes the encoded values by up to $\pi/2^{\text{rot\_bits}}$. Real matrices only.

    The rotation counts exclude the $2(S-1)$ rotations of PREP and $\text{PREP}^\dagger$ (the paper's $2S$).

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : array_like | csr_array | csr_matrix | OneSparseDecomposition, optional
        Square real or complex matrix, or a precomputed :class:`OneSparseDecomposition`. A matrix
        size that is not a power of two is zero-padded. Ignored if ``decomposition`` is an
        :class:`OneSparseDecomposition`.
    decomposition : {"max", "row", "rowmax"} or OneSparseDecomposition
        The search heuristic of :func:`decompose_one_sparse`, or a precomputed decomposition.
        Default is ``"max"``.
    addressing : {"auto", "row_col", "offset", "offset_list"}
        See above. Default is ``"auto"``.
    rotations : {"direct", "list", "bitwise"}
        See above. Default is ``"direct"``.
    rot_bits : int
        Angle precision of ``rotations="bitwise"``. Default is 10.
    mbu : bool
        If ``True``, the second lookup is erased by measurement-based uncomputation
        (`Berry et al. <https://arxiv.org/abs/1902.02134>`_, App. C; App. A of the paper): X-basis
        measurements and a phase lookup instead of a second unitary lookup, roughly halving its
        T count. Requires the data-loading module (:func:`qrisp.alg_primitives.data_loading.qrom`)
        and Jasp mode; otherwise the unitary lookup is used. The 1-sparse matrices are completed to
        full permutations so that the erasure is exact on every branch. ``dagger()``,
        ``control`` and the transformations stay valid: under inversion the roles of the two
        lookups swap. Default is ``False``.
    engine : {"elbow", "tree"}
        SELECT engine of the lookups (see :func:`qrisp.alg_primitives.data_loading.select`).
        ``"elbow"`` (default) is unary iteration with Gidney elbows, about $4L$ T gates for $L$
        leaves. ``"tree"`` costs about 2.6 times the T gates, but in Jasp mode it is traced as a
        loop, so the program and the tracing time stay small for large matrices.
    qroam_k : int or "auto", optional
        Load the lookup tables by SelectSwap (QROAM,
        :func:`qrisp.alg_primitives.data_loading.qroam`) with $2^{\text{qroam\_k}}$ temporary
        registers: about $2SN/2^k + b(2^k-1)$ Toffolis per lookup instead of about $SN$, for
        $b$-bit table words, at the cost of $b(2^k-1)$ more qubits. For a $64\times 64$ mesh
        matrix with ``rotations="list", digits=8, mbu=True``, ``qroam_k=2`` saves about 30% of
        the T gates for 37 more qubits; ``qroam_k=0`` costs more than the plain lookup.
        QROAM only replaces lookups that run unitarily. With ``rotations="direct"`` the rotations
        sit in the leaves of the loading lookup, so only the erasing lookup can use QROAM, and with
        ``mbu=True`` that lookup is measurement based and does not depend on ``qroam_k``: this
        combination warns and is equivalent to ``qroam_k=None``. Requires the data-loading module;
        ignored otherwise. Default is ``None`` (plain lookups).
    max_matrices, digits, rounding, bin_width
        Preprocessing passed to :func:`decompose_one_sparse` when ``decomposition`` is a method name.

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

    Warns
    -----
    UserWarning
        If ``qroam_k`` is set together with ``rotations="direct"`` and ``mbu=True``, where it has
        no effect.

    Notes
    -----
    - **Qubits:** $n + s + n_d + n_{\text{val}} + 1$, where $n_d$ is $n$, the offset width or
      $\lceil\log_2 L\rceil$, plus the internal ancillas of the lookups and adders.
      :func:`one_sparse_layout` returns the widths without building the circuit.
    - Encoded values are exact up to floating point for ``"direct"`` and ``"list"``. Use
      ``digits``/``bin_width`` to trade accuracy for fewer distinct values; the encoded matrix is
      then ``decompose_one_sparse(...).to_sparse()``.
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

    >>> BE_list = BlockEncoding.from_array(A, method="one_sparse", rotations="list", digits=6)
    >>> BE_list.alpha
    4.0

    """
    if engine not in _ENGINES:
        raise ValueError(f"Unknown engine {engine!r}; use one of {_ENGINES}")
    if qroam_k is not None and qroam_k != "auto" and (not isinstance(qroam_k, (int, np.integer)) or qroam_k < 0):
        raise ValueError(f"qroam_k must be a non-negative integer, 'auto' or None, got {qroam_k!r}")
    if qroam_k is not None and rotations == "direct" and mbu:
        warnings.warn(
            "qroam_k has no effect with rotations='direct' and mbu=True: the loading lookup holds the "
            "rotations and the erasing lookup is measurement based. Use rotations='list' or 'bitwise', "
            "or mbu=False, to load by SelectSwap.",
            UserWarning,
            stacklevel=3,
        )
    if isinstance(decomposition, OneSparseDecomposition):
        dec = decomposition
    elif isinstance(A, OneSparseDecomposition):
        dec = A
    else:
        if A is None:
            raise ValueError("Provide the matrix A or a precomputed OneSparseDecomposition")
        dec = decompose_one_sparse(
            A,
            method=decomposition,
            max_matrices=max_matrices,
            digits=digits,
            rounding=rounding,
            bin_width=bin_width,
        )

    lay = one_sparse_layout(dec, addressing, rotations, rot_bits, mbu)
    N, n, S, s = dec.N, dec.n, dec.S, dec.s
    n_d, n_val = lay.n_d, lay.n_val
    n_tgt = n_d + n_val
    index_width = n + s
    K = S * N
    fwd_table, bwd_table, present = lay.fwd_table, lay.bwd_table, lay.present
    values = lay.values

    amps = np.zeros(1 << s)
    amps[:S] = np.sqrt(dec.beta / dec.alpha)

    # Value of the entry in column j of A_k, for the fused rotation of the forward lookup.
    leaf_value = {j + N * k: a for k, _, j, a in dec.entries}

    # Offsets as additions modulo N (two's complement in the address register).
    if lay.addressing == "offset_list":
        add_offsets = [d % N for d in lay.offsets]

    # Rotation angles per leaf, for the traced leaves of engine="tree" ((0, 0) = no gate).
    is_complex = dec.is_complex
    leaf_angles = [(0.0, 0.0)] * K
    for t, a in leaf_value.items():
        leaf_angles[t] = _rotation_angles(a)
    value_angles = [(0.0, 0.0)] * lay.value_offset + [_rotation_angles(a) for a in values]

    def direct_leaf(t, dq, tgt=None):
        if _is_static(t):
            if tgt is not None:
                _write_bits(fwd_table[t], tgt)
            if present[t]:
                _data_rotation(leaf_value[t], dq)
            return
        if tgt is not None:
            _traced_write(_staged(fwd_table, jnp.int64)[t], tgt, n_tgt)
        ry_tab = _staged([p for p, _ in leaf_angles], jnp.float64)
        rz_tab = _staged([q for _, q in leaf_angles], jnp.float64) if is_complex else None
        _traced_rotation(ry_tab[t], rz_tab[t] if is_complex else None, dq, is_complex)

    def forward_lookup(index, target, data) -> None:
        if rotations == "direct":
            if n_tgt:
                select(index, index_width, lambda t, tgt, dq: direct_leaf(t, dq, tgt), K, target, data, engine=engine)
            else:
                select(index, index_width, direct_leaf, K, data, engine=engine)
        else:
            qrom_xor(index, index_width, target, fwd_table, engine=engine, qroam_k=qroam_k)

    def apply_values(vreg, data) -> None:
        if rotations == "list":
            offset_r = lay.value_offset

            def leaf(r, dq):
                if not _is_static(r):
                    ry_tab = _staged([p for p, _ in value_angles], jnp.float64)
                    rz_tab = _staged([q for _, q in value_angles], jnp.float64) if is_complex else None
                    _traced_rotation(ry_tab[r], rz_tab[r] if is_complex else None, dq, is_complex)
                elif r >= offset_r:
                    _data_rotation(values[r - offset_r], dq)

            if n_val:
                select(vreg, n_val, leaf, len(values) + offset_r, data, engine=engine)
            else:
                leaf(0, data)
        elif rotations == "bitwise":
            for t in range(n_val):
                with control(vreg[t]):
                    ry(2.0 * np.pi * (1 << t) / (1 << n_val), data)

    def move(areg, sys) -> None:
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
            if len(add_offsets) == 1:
                if add_offsets[0]:
                    gidney_adder(add_offsets[0], sys)
                return

            def leaf(pos, sysq):
                if not _is_static(pos):
                    # Skip the zero offset at run time too, as the static branch does.
                    offset = _staged(add_offsets, jnp.int64)[pos]
                    q_cond(offset != 0, lambda: gidney_adder(offset, sysq), lambda: None)
                elif add_offsets[pos]:
                    gidney_adder(add_offsets[pos], sysq)

            select(areg, n_d, leaf, len(add_offsets), sys, engine=engine)

    has_k = s > 0
    has_a = n_d > 0
    has_v = n_val > 0

    # The offset addition reads a register that the (controlled) forward lookup leaves at |0> when
    # the control is off, so it is the identity there and can run uncontrolled. This also avoids the
    # controlled quantum-summand gidney_adder, which has wrong relative phases (Qrisp issue #1087).
    uncontrolled_move = lay.addressing == "offset"

    @custom_control
    def unitary(*args, ctrl=None) -> None:
        data = args[0]
        pos = 1
        kreg = args[pos] if has_k else None
        pos += has_k
        areg = args[pos] if has_a else None
        pos += has_a
        vreg = args[pos] if has_v else None
        operand = args[-1]

        sys = operand.reg[:n]
        k_bits = kreg.reg if has_k else None
        target = None
        if has_a and has_v:
            target = areg.reg + vreg.reg
        elif has_a:
            target = areg.reg
        elif has_v:
            target = vreg.reg

        def controlled():
            return control(ctrl) if ctrl is not None else nullcontext()

        def body():
            with controlled():
                # |0> -> |1>: columns without an entry leave the data qubit in |1>, so they cost no rotation.
                if rotations != "bitwise":
                    x(data)
                index_in = sys + k_bits if has_k else sys
                forward_lookup(index_in, target, data)
                apply_values(vreg, data)
            if uncontrolled_move:
                move(areg, sys)
            else:
                with controlled():
                    move(areg, sys)
            index_out = sys + k_bits if has_k else sys
            if target is not None:
                with controlled(), invert():
                    qrom_xor(index_out, index_width, target, bwd_table, mbu=mbu, engine=engine, qroam_k=qroam_k)

        # PREP is a conjugation, so it stays uncontrolled.
        if has_k:
            with conjugate(prepare)(kreg, amps):
                body()
        else:
            body()

    templates = [QuantumBool().template()]
    if has_k:
        templates.append(QuantumFloat(s).template())
    if has_a:
        templates.append(QuantumFloat(n_d).template())
    if has_v:
        templates.append(QuantumFloat(n_val).template())

    return cls(dec.alpha, templates, unitary, num_ops=1, is_hermitian=False)

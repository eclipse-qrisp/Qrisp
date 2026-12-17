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

"""Builds a dictionary-based BlockEncoding of a sparse matrix (Yang et al., Quantum 9, 1805 (2025))."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_array, issparse

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array.pauli import MatrixType
from qrisp.core import QuantumVariable
from qrisp.core.gate_application_functions import cx, mcx, swap, x
from qrisp.environments import conjugate, control, custom_control, invert
from qrisp.jasp import jrange, qache
from qrisp.qtypes import QuantumBool

_MATRIX_NDIM = 2
_LOOKUPS = ("sequential", "low_depth", "unary")


def build_from_dictionary(
    cls: type[BlockEncoding],
    A: MatrixType,
    *,
    lookup: Literal["sequential", "low_depth", "unary"] = "sequential",
    decimals: int = 12,
    hermitian: bool = False,
) -> BlockEncoding:
    r"""Constructs a dictionary-based BlockEncoding of a sparse matrix.

    Implements the dictionary-based block-encoding of `Yang et al., Quantum 9, 1805 (2025)
    <https://arxiv.org/abs/2405.18007>`_, which decomposes a sparse matrix as
    $A=\sum_{l=0}^{s_0-1}A_lP_l$. Each data item $l$ groups entries $(i,j)$ of equal value
    $a_{ij}=A_l$ in distinct rows and columns ($i=c_l(j)$ injective on $S_c(l)$), partitioned
    optimally via bipartite edge coloring to minimize $s_0$ and $\alpha=\sum_l|A_l|$.

    The block-encoding unitary is $U_A = \mathrm{UNPREP}\,O_c\,\mathrm{PREP}$, where
    $\mathrm{PREP}$ encodes $\sqrt{|A_l|/\alpha}\,e^{i\arg A_l}$ on the $m$-qubit ``idx``
    register, $\mathrm{UNPREP}^\dagger$ encodes $\sqrt{|A_l|/\alpha}$, and the column oracle

    .. math::

        O_c\ket{l}_{\text{idx}}\ket{0}_{\text{del}}\ket{0}_{\text{out}}\ket{j} =
        \begin{cases}
            \ket{l}_{\text{idx}}\ket{0}_{\text{del}}\ket{0}_{\text{out}}\ket{c_l(j)}, & j\in S_c(l),\\
            \ket{l}_{\text{idx}}\ket{1}_{\text{del}}\ket{j}_{\text{out}}\ket{0}, & \text{otherwise},
        \end{cases}

    is realized by three sparse Boolean memories ($O_{c_1}, O_{c_2}, O_{c_3}$) and a SWAP.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : array_like | csr_array | csr_matrix
        2-D square array of shape ``(N, N)`` with ``N >= 2``. Real or complex. Non-power-of-two
        sizes are implicitly zero-padded to ``2**n`` at no extra gate cost.
    lookup : {"sequential", "low_depth", "unary"}, optional
        Lookup implementation for the sparse Boolean memories.

        - ``"sequential"`` (default): one multi-controlled X per nonzero entry; depth
          $O(s\log n)$, $O(n)$ ancillas, $O(1)$ Jaspr size.
        - ``"low_depth"``: Theorem 4.5 parallel CNOT-tree lookup; depth $O(\log((m+n)s))$
          (excluding PREP/UNPREP), $O((m+n)s)$ ancillas.
        - ``"unary"``: unary iteration with Gidney elbows (`Babbush et al. 2018
          <https://arxiv.org/abs/1805.03662>`_) that skips address ranges without entries; $O_c$ is
          two such lookups, the first writing ``del`` and ``out`` at once. About $4$ T gates per
          elbow and at most $s\log_2(s_0 2^n)$ elbows per lookup, so typically an order of magnitude
          fewer T and CX gates than ``"sequential"``, and $O(m + n)$ elbow ancillas. The Jaspr grows with $s$.

    decimals : int, optional
        Entries agreeing to ``decimals`` decimals are grouped; entries rounding to zero are
        dropped. Default is 12.
    hermitian : bool, optional
        If ``True``, builds the Hermitian block-encoding of Theorem 3.3 ($U_A = U_A^\dagger$,
        ``is_hermitian=True``). Requires ``A`` to be real, non-negative, symmetric, with
        $s_0 \le 2^n$. Default is ``False``.

    Returns
    -------
    BlockEncoding
        A BlockEncoding of $A$ with subnormalization $\alpha=\sum_l|A_l|$.

    Raises
    ------
    ValueError
        If ``A`` is not a 2-D square array with ``N >= 2``, contains non-finite values, or is
        zero; if ``lookup`` is unknown; if ``hermitian=True`` preconditions are violated; or
        if the packed lookup address exceeds the JAX integer width.

    Notes
    -----
    - **When to use**: Best for irregular or piecewise sparse matrices with repeated values
      (e.g., multi-physics finite-difference operators or unstructured sparse graphs), where it
      achieves near-optimal $\alpha$ ($1.2\text{–}3\times\|A\|_2$ in benchmarks) with a flat
      rotation count and fast classical setup. For shift/tensor-product matrices or compact
      Pauli expansions (e.g., regular grids), :meth:`~BlockEncoding.from_lcu` or
      :ref:`method="pauli" <BlockEncoding.from_array-pauli>` uses fewer gates.
    - **Ancillas**: $m + n + 1$ qubits in general mode ($m = \lceil\log_2 s_0\rceil$), or
      $2n + 2$ qubits in Hermitian mode (which avoids the Hermitian-embedding ancilla in
      :meth:`~BlockEncoding.poly` and qubitization), plus temporary lookup qubits.
    - Phases are applied by PREP only (using :func:`qrisp.prepare`) so UNPREP is real, and
      real non-negative matrices wrap PREP/UNPREP in :func:`qrisp.conjugate`. $O_{\text{SWAP}}$
      is uncontrolled because the ``del = 1`` branch is orthogonal to $\ket{0}_{\text{anc}}$.
    - Depths reported by :meth:`~BlockEncoding.resources` do not include mid-circuit measurement latency.

    Examples
    --------
    Block-encode the periodic 1-D discrete Laplacian ($2$ and $-1$, so $\alpha = 4 = \|A\|_2$):

    >>> import numpy as np
    >>> from qrisp import QuantumFloat, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>>
    >>> N = 8
    >>> A = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    >>> A[0, N - 1] = A[N - 1, 0] = -1
    >>>
    >>> BE = BlockEncoding.from_array(A, method="dictionary")
    >>> print(BE.alpha)
    4.0
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return BE.apply_rus(lambda: QuantumFloat(3))()
    >>>
    >>> res = main()
    >>> print(res)  # doctest: +SKIP
    {0.0: 0.666666567325592, 1.0: 0.16666671633720398, 7.0: 0.16666671633720398}
    >>> sorted(res)
    [0.0, 1.0, 7.0]
    >>> np.allclose([res[0.0], res[1.0], res[7.0]], [2 / 3, 1 / 6, 1 / 6])
    True

    Compare the lookup implementations (pass ``max_qubits=...`` for larger matrices):

    >>> BE_ld = BlockEncoding.from_array(A, method="dictionary", lookup="low_depth")
    >>> res_seq = BE.resources(QuantumFloat(3))
    >>> print("sequential", res_seq["depth"], res_seq["qubits"])  # doctest: +SKIP
    sequential 1054 14
    >>> res_ld = BE_ld.resources(QuantumFloat(3))
    >>> print("low_depth", res_ld["depth"], res_ld["qubits"])  # doctest: +SKIP
    low_depth 147 175
    >>> res_ld["depth"] < res_seq["depth"] and res_ld["qubits"] > res_seq["qubits"]
    True

    The unary-iteration lookups need far fewer gates and T gates:

    >>> BE_un = BlockEncoding.from_array(A, method="dictionary", lookup="unary")
    >>> res_un = BE_un.resources(QuantumFloat(3))
    >>> print("unary", res_un["depth"], res_un["qubits"], res_un["gate counts"]["t"])  # doctest: +SKIP
    unary 317 13 92
    >>> res_un["gate counts"]["t"] < res_seq["gate counts"]["t"] / 10
    True

    Build a Hermitian block-encoding directly for the signless cycle Laplacian:

    >>> Q = 2 * np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)
    >>> Q[0, N - 1] = Q[N - 1, 0] = 1
    >>> BE_h = BlockEncoding.from_array(Q, method="dictionary", hermitian=True)
    >>> print(BE_h.alpha, BE_h.is_hermitian)
    4.0 True

    """
    if lookup not in _LOOKUPS:
        raise ValueError(f"Unknown lookup {lookup!r}. Possible lookups are: {', '.join(map(repr, _LOOKUPS))}.")

    spec = _build_dictionary(A, decimals)
    if hermitian:
        return _build_hermitian(cls, spec, lookup)

    n, m = spec.num_sys_qubits, spec.num_idx_qubits
    magnitudes = np.sqrt(np.abs(spec.values) / spec.alpha)
    unprep_amplitudes = np.pad(magnitudes, (0, 2**m - len(spec.values)))
    is_real_nonneg = (not np.iscomplexobj(spec.values)) and bool(np.all(spec.values >= 0))
    if not is_real_nonneg:
        phases = np.exp(1j * np.angle(spec.values)) if np.iscomplexobj(spec.values) else np.sign(spec.values)
        prep_amplitudes = np.pad(magnitudes * phases, (0, 2**m - len(spec.values)))

    oracle = _make_column_oracle(spec.items, spec.rows, spec.cols, m, n, lookup)

    def column_oracle(idx, dl, out, system):
        # Act only on the lowest n system qubits so wider operand registers act as I_{2^{k-n}} x A.
        oracle([idx[i] for i in range(m)], dl[0], [out[i] for i in range(n)], [system[i] for i in range(n)])

    @qache
    def unitary(idx, dl, out, system):
        if is_real_nonneg:
            # Using conjugate() lets Qrisp skip controlling PREP/UNPREP when U_A is controlled.
            with conjugate(prepare)(idx, unprep_amplitudes):
                column_oracle(idx, dl, out, system)
        else:
            prepare(idx, prep_amplitudes)
            column_oracle(idx, dl, out, system)
            with invert():
                prepare(idx, unprep_amplitudes)

    ancillas = [
        QuantumVariable(m).template(),
        QuantumBool().template(),
        QuantumVariable(n).template(),
    ]
    return cls(spec.alpha, ancillas, unitary)


def _build_hermitian(
    cls: type[BlockEncoding],
    spec: "_SparseDictionary",
    lookup: Literal["sequential", "low_depth", "unary"],
) -> BlockEncoding:
    """Theorem 3.3 Hermitian block-encoding for non-negative symmetric matrices with s0 <= 2**n."""
    n, m = spec.num_sys_qubits, spec.num_idx_qubits
    if np.iscomplexobj(spec.values) or np.any(spec.values < 0):
        raise ValueError("Hermitian dictionary block-encoding requires a real non-negative matrix.")
    if not spec.is_symmetric:
        raise ValueError("Hermitian dictionary block-encoding requires a symmetric matrix.")
    if len(spec.values) > (1 << n):
        raise ValueError(
            f"Hermitian dictionary block-encoding requires s0 <= 2**n, but got s0={len(spec.values)} > {1 << n}."
        )

    amplitudes = np.pad(np.sqrt(spec.values / spec.alpha), (0, 2**m - len(spec.values)))

    # Column oracle O_c (Eq. 3.5): maps |l>_idx |0>_del1 |0>_out |j>_sys -> |c_j(l)>_idx |0>_del1 |0>_out |j>_sys
    tables = [
        _drop_zero_words(spec.items | (spec.cols << n), np.ones_like(spec.items)),  # O_c1: [idx, sys] -> del1
        _drop_zero_words(spec.items | (spec.cols << (n + 1)), spec.rows),  # O_c2: [idx, del1, sys] -> out
        _drop_zero_words(spec.rows | (spec.cols << (n + 1)), spec.items),  # O_c3: [out, del1, sys] -> idx
    ]
    idx_sizes = [m] + ([n - m] if n > m else [])

    def prep_and_oracle(*c_args):
        *c_idx, c_del, c_out, c_sys = c_args
        c_idx_q = [r[i] for r, k in zip(c_idx, idx_sizes) for i in range(k)]
        c_out_q = [c_out[i] for i in range(n)]
        c_sys_q = [c_sys[i] for i in range(n)]

        prepare(c_idx[0], amplitudes)
        x(c_del)
        _sparse_lookup(c_idx_q + c_sys_q, [c_del], *tables[0], lookup=lookup)
        _sparse_lookup(c_idx_q + [c_del] + c_sys_q, c_out_q, *tables[1], lookup=lookup)
        _sparse_lookup(c_out_q + [c_del] + c_sys_q, c_idx_q, *tables[2], lookup=lookup)
        for i in range(n):
            swap(c_idx_q[i], c_out_q[i])

    @qache
    def unitary(*args):
        *idx_regs, dels, out, system = args
        idx_q = [r[i] for r, k in zip(idx_regs, idx_sizes) for i in range(k)]
        sys_q = [system[i] for i in range(n)]
        del1, del0 = dels[0], dels[1]

        with conjugate(prep_and_oracle)(*idx_regs, del1, out, system):
            swap(del1, del0)
            for i in range(n):
                swap(idx_q[i], sys_q[i])

    ancillas = [QuantumVariable(k).template() for k in idx_sizes] + [
        QuantumVariable(2).template(),
        QuantumVariable(n).template(),
    ]
    return cls(spec.alpha, ancillas, unitary, is_hermitian=True)


@dataclass(frozen=True)
class _SparseDictionary:
    num_sys_qubits: int
    num_idx_qubits: int
    alpha: float
    is_symmetric: bool
    values: np.ndarray  # shape (s0,)
    items: np.ndarray  # shape (s,)
    rows: np.ndarray  # shape (s,)
    cols: np.ndarray  # shape (s,)


def _build_dictionary(A: MatrixType, decimals: int) -> _SparseDictionary:
    if not issparse(A):
        A = np.asarray(A)
    if A.ndim != _MATRIX_NDIM or A.shape[0] != A.shape[1]:
        raise ValueError(f"Array must be square (N, N), but got {A.shape}.")
    N = A.shape[0]
    if N < _MATRIX_NDIM:
        raise ValueError(f"Size N={N} must be at least 2.")
    n = (N - 1).bit_length()

    coo = coo_array(A)
    coo.sum_duplicates()
    if not np.all(np.isfinite(coo.data)):
        raise ValueError("The matrix to be block-encoded contains non-finite values.")
    diff = (coo - coo.T).tocoo()
    is_symmetric = len(diff.data) == 0 or bool(np.max(np.abs(diff.data)) <= 10.0 ** (-decimals))
    nonzero = np.round(coo.data, decimals) != 0
    rows = coo.row[nonzero].astype(np.int64)
    cols = coo.col[nonzero].astype(np.int64)
    data = coo.data[nonzero]
    if len(data) == 0:
        raise ValueError("The matrix to be block-encoded is zero.")

    values, items = _dictionary_items(rows, cols, data, decimals)
    m = max(1, (len(values) - 1).bit_length())
    alpha = float(np.sum(np.abs(values)))
    return _SparseDictionary(n, m, alpha, is_symmetric, values, items, rows, cols)


def _bipartite_edge_coloring(edges: list[tuple[int, int]]) -> list[int]:
    """Optimal edge coloring of a simple bipartite graph via Kempe-chain recoloring."""
    row_color: dict[int, dict[int, int]] = defaultdict(dict)
    col_color: dict[int, dict[int, int]] = defaultdict(dict)
    edge_color: dict[tuple[int, int], int] = {}

    for r, c in edges:
        c1 = 0
        while c1 in row_color[r]:
            c1 += 1
        c2 = 0
        while c2 in col_color[c]:
            c2 += 1

        if c1 not in col_color[c]:
            color = c1
        elif c2 not in row_color[r]:
            color = c2
        else:
            path = []
            curr_col = c
            while c1 in col_color[curr_col]:
                next_row = col_color[curr_col].pop(c1)
                row_color[next_row].pop(c1)
                path.append((next_row, curr_col, c2))
                if c2 not in row_color[next_row]:
                    break
                curr_col = row_color[next_row].pop(c2)
                col_color[curr_col].pop(c2)
                path.append((next_row, curr_col, c1))

            for pr, pc, new_c in path:
                row_color[pr][new_c] = pc
                col_color[pc][new_c] = pr
                edge_color[pr, pc] = new_c
            color = c1

        row_color[r][color] = c
        col_color[c][color] = r
        edge_color[r, c] = color

    return [edge_color[e] for e in edges]


def _dictionary_items(rows, cols, values, decimals):
    """Group nonzero entries by value and optimally split each group into injective data items."""
    groups = defaultdict(list)
    for idx, value in enumerate(values):
        groups[complex(np.round(value, decimals))].append(idx)

    items = np.empty(len(values), dtype=np.int64)
    item_values = []
    dtype = np.result_type(values, float)

    for entry_indices in groups.values():
        edges = [(int(rows[idx]), int(cols[idx])) for idx in entry_indices]
        colors = _bipartite_edge_coloring(edges)
        offset = len(item_values)
        num_colors = max(colors) + 1
        sums = np.zeros(num_colors, dtype=dtype)
        counts = np.zeros(num_colors, dtype=np.int64)
        for idx, color in zip(entry_indices, colors):
            items[idx] = offset + color
            sums[color] += values[idx]
            counts[color] += 1
        item_values.extend(sums / counts)

    item_values = np.asarray(item_values, dtype=dtype)
    if not np.any(np.imag(item_values)):
        item_values = item_values.real
    return item_values, items


def _column_oracle_tables(items, rows, cols, m: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sparse Boolean memory tables ``(addresses, words)`` of $O_{c_1}, O_{c_2}, O_{c_3}$ for ``m`` index qubits.

    Zero words are dropped since they are no-ops.
    """
    return [
        _drop_zero_words(items | (cols << m), np.ones_like(items)),  # O_c1: [idx, sys] -> del
        _drop_zero_words(items | (cols << (m + 1)), rows),  # O_c2: [idx, del, sys] -> out
        _drop_zero_words(items | (rows << (m + 1)), cols),  # O_c3: [idx, del, out] -> sys
    ]


def _make_column_oracle(items, rows, cols, m: int, n: int, lookup: str):  # noqa: PLR0913, PLR0917
    r"""Return ``oracle(idx_q, dl, out_q, sys_q)``, the column oracle $O_c$ on qubit lists.

    ``m`` and ``n`` are the widths of ``idx_q`` and ``sys_q``. For ``lookup="unary"`` see
    :func:`_unary_column_oracle`; otherwise it is :func:`_column_oracle` with three sparse lookups.
    """
    if lookup == "unary":
        return _unary_column_oracle(items, rows, cols, n)
    tables = _column_oracle_tables(items, rows, cols, m)

    def oracle(idx_q, dl, out_q, sys_q) -> None:
        _column_oracle(idx_q, dl, out_q, sys_q, tables, lookup)

    return oracle


def _unary_column_oracle(items, rows, cols, n: int):
    r"""Column oracle $O_c$ from two pruned unary-iteration lookups (Gidney elbows).

    1. ``x(dl)``, then one lookup on the address $(j, l)$ (column low, key high) writes
       $(\text{del},\text{out})\mathrel{\oplus}=(1, c_l(j))$ for every entry. This fuses $O_{c_1}$ and $O_{c_2}$.
    2. One lookup on $(c_l(j), l)$ erases the column: $\text{sys}\mathrel{\oplus}=j$ ($O_{c_3}$). Its address
       does not contain ``del``: on the ``del = 1`` branch it changes ``sys``, but that branch is
       orthogonal to the block-encoded subspace and no later gate maps it back.
    3. With ``sys = 0``, two CNOT layers move the row from ``out`` to ``sys`` (instead of a SWAP).

    Under control, the lookups are conditioned on the control qubit at the root of the unary
    iteration, and only the second CNOT layer becomes Toffolis.
    """
    from qrisp.block_encodings.constructors._data_loading_compat import _unary_lookup

    first = (cols | (items << n), 1 | (rows << 1))
    keep = cols != 0
    second = ((rows | (items << n))[keep], cols[keep])

    @custom_control
    def oracle(idx_q, dl, out_q, sys_q, ctrl=None) -> None:
        if ctrl is None:
            x(dl)
        else:
            cx(ctrl, dl)
        _unary_lookup(sys_q + idx_q, [dl, *out_q], *first, ctrl=ctrl)
        _unary_lookup(out_q + idx_q, sys_q, *second, ctrl=ctrl)
        for i in range(n):
            cx(out_q[i], sys_q[i])
            if ctrl is None:
                cx(sys_q[i], out_q[i])
            else:
                mcx([ctrl, sys_q[i]], out_q[i])

    return oracle


def _column_oracle(  # noqa: PLR0913, PLR0917
    idx_q: list,
    dl,
    out_q: list,
    sys_q: list,
    tables: list[tuple[np.ndarray, np.ndarray]],
    lookup: Literal["sequential", "low_depth"],
    between=None,
) -> None:
    r"""Apply the column oracle $O_c$ of Yang et al. (Eq. 3.4) on qubit lists.

    $O_c\ket{l}\ket{0}_{\text{del}}\ket{0}_{\text{out}}\ket{j} = \ket{l}\ket{0}\ket{0}\ket{c_l(j)}$
    for $j\in S_c(l)$, and $\ket{l}\ket{1}\ket{j}\ket{0}$ otherwise.

    ``between``, if given, is called after $O_{c_2}$ and before $O_{c_3}$. There ``out_q`` holds the
    row $c_l(j)$ and ``sys_q`` still holds the column $j$ (on the ``del = 0`` branch), which is where
    the block-sparse encoding by subnormalization applies its position-controlled block encodings.
    """
    x(dl)
    _sparse_lookup(idx_q + sys_q, [dl], *tables[0], lookup=lookup)
    _sparse_lookup(idx_q + [dl] + sys_q, out_q, *tables[1], lookup=lookup)
    if between is not None:
        between()
    _sparse_lookup(idx_q + [dl] + out_q, sys_q, *tables[2], lookup=lookup)
    for i in range(len(sys_q)):
        swap(sys_q[i], out_q[i])


def _drop_zero_words(addresses: np.ndarray, words: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = words != 0
    return addresses[mask], words[mask]


def _sparse_lookup(
    index,
    target,
    addresses: np.ndarray,
    words: np.ndarray,
    lookup: Literal["sequential", "low_depth", "unary"] = "sequential",
) -> None:
    """Apply ``|x>|y> -> |x>|y ^ f(x)>`` for a sparse lookup table ``f(addresses[t]) = words[t]``.

    Works in both static Qrisp mode and dynamic Jasp tracing mode via ``jrange``.
    ``addresses`` must be distinct and ``words`` nonzero.
    """
    if len(addresses) == 0:
        return
    max_bits = jnp.iinfo(jnp.int_).bits - 1
    if len(index) > max_bits:
        raise ValueError(
            f"Lookup address width {len(index)} exceeds the {max_bits}-bit signed integer "
            f"limit of JAX (enable jax_enable_x64 for up to 63 bits)."
        )

    if lookup == "low_depth":
        _lookup_low_depth(index, target, addresses, words)
    elif lookup == "unary":
        from qrisp.block_encodings.constructors._data_loading_compat import _unary_lookup

        _unary_lookup(index, target, addresses, words)
    else:
        _lookup_sequential(index, target, addresses, words)


def _lookup_sequential(index, target, addresses: np.ndarray, words: np.ndarray) -> None:
    j_addr, j_words = jnp.asarray(addresses), jnp.asarray(words)
    # method="balauca" is required: it accepts the traced ctrl_state produced inside jrange,
    # whereas "auto" builds a static MCXGate and fails with a TracerBoolConversionError.

    # Fast path for 1-bit targets (O_c1): every word is 1, so no flag qubit or uncomputation is needed.
    if len(target) == 1:
        for t in jrange(len(addresses)):
            mcx(index, target[0], method="balauca", ctrl_state=j_addr[t])
        return

    flag = QuantumBool()
    for t in jrange(len(addresses)):
        with conjugate(mcx)(index, flag[0], method="balauca", ctrl_state=j_addr[t]):
            for b in range(len(target)):
                with control((j_words[t] >> b) & 1 == 1):
                    cx(flag[0], target[b])
    flag.delete()


def _lookup_low_depth(index, target, addresses: np.ndarray, words: np.ndarray) -> None:
    s, k = len(addresses), len(index)

    # Work register layout: s copies of index (s * k qubits), then one flag per set bit of words.
    pairs = [(t, b) for t, word in enumerate(words.tolist()) for b in range(len(target)) if (word >> b) & 1]
    index_copies = [[t * k + i for t in range(s)] for i in range(k)]
    flags_of_entry = [[] for _ in range(s)]
    flags_of_bit = [[] for _ in range(len(target))]
    for p, (t, b) in enumerate(pairs):
        flags_of_entry[t].append(s * k + p)
        flags_of_bit[b].append(s * k + p)

    work = QuantumVariable(s * k + len(pairs))
    j_addr = jnp.asarray(addresses)
    j_first = jnp.asarray([flags[0] for flags in flags_of_entry])

    def compute_flags(index, work):
        for i in range(k):
            cx(index[i], work[i])
        _cnot_tree(work, index_copies, fan_out=True)
        for t in jrange(s):
            copy = [work[t * k + i] for i in range(k)]
            mcx(copy, work[j_first[t]], method="balauca", ctrl_state=j_addr[t])
        _cnot_tree(work, flags_of_entry, fan_out=True)
        _cnot_tree(work, flags_of_bit, fan_out=False)

    with conjugate(compute_flags)(index, work):
        for b, flags in enumerate(flags_of_bit):
            if flags:
                cx(work[flags[0]], target[b])
    work.delete()


def _cnot_tree(register: QuantumVariable, groups: list[list[int]], fan_out: bool) -> None:
    """Logarithmic-depth binary CNOT trees applied in parallel across all groups."""
    layers, step = [], 1
    while any(step < len(g) for g in groups):
        layers.append([(g[t], g[t + step]) for g in groups for t in range(0, len(g) - step, 2 * step)])
        step *= 2

    for layer in reversed(layers) if fan_out else layers:
        pairs = jnp.asarray(layer)
        for p in jrange(len(layer)):
            parent, child = register[pairs[p, 0]], register[pairs[p, 1]]
            if fan_out:
                cx(parent, child)
            else:
                cx(child, parent)


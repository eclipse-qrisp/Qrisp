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
from typing import Literal

import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_array

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.block_encodings.constructors.from_array import MatrixType
from qrisp.core import QuantumVariable
from qrisp.core.gate_application_functions import cx, mcx, swap, x
from qrisp.environments import conjugate, control, invert
from qrisp.jasp import jrange, qache
from qrisp.qtypes import QuantumBool


def build_from_dictionary(
    cls: type[BlockEncoding],
    A: MatrixType,
    method: Literal["sequential", "low_depth"] = "sequential",
    decimals: int = 12,
) -> BlockEncoding:
    r"""Constructs a dictionary-based BlockEncoding of a sparse matrix.

    The dictionary-based block-encoding (`Yang et al., Quantum 9, 1805 (2025)
    <https://arxiv.org/abs/2405.18007>`_) represents a sparse matrix as $A=\sum_{l=0}^{s_0-1}A_lP_l$,
    where each data item $l$ consists of a data value $A_l$ and a set of entries $(i,j)$ with
    $a_{ij}=A_l$ in distinct rows and columns, i.e., $i=c_l(j)$ for an injective function $c_l$
    on the column index set $S_c(l)$. The data items are found automatically: the nonzero
    entries are grouped by value, and every group is split greedily into data items without
    shared rows or columns.

    The block-encoding unitary is

    .. math::

        U_A = \mathrm{UNPREP}\; O_c\; \mathrm{PREP},
        \qquad
        \mathrm{PREP}\ket{0}_{\text{idx}} = \sum_l \sqrt{\frac{|A_l|}{\alpha}}e^{i\arg A_l}\ket{l}_{\text{idx}},
        \qquad
        \mathrm{UNPREP}^{\dagger}\ket{0}_{\text{idx}} = \sum_l \sqrt{\frac{|A_l|}{\alpha}}\ket{l}_{\text{idx}},

    with subnormalization $\alpha=\sum_l|A_l|$. The column oracle

    .. math::

        O_c\ket{l}_{\text{idx}}\ket{0}_{\text{del}}\ket{j} =
        \begin{cases}
            \ket{l}_{\text{idx}}\ket{0}_{\text{del}}\ket{c_l(j)}, & j\in S_c(l),\\
            \ket{l}_{\text{idx}}\ket{1}_{\text{del}}\ket{j}, & \text{otherwise},
        \end{cases}

    is implemented as $O_c = O_{\text{SWAP}}O_{c_3}O_{c_2}O_{c_1}X_{\text{del}}$ with three
    lookups (sparse Boolean memories) $\ket{x}\ket{y}\mapsto\ket{x}\ket{y\oplus f(x)}$:
    $O_{c_1}$ clears the del flag for valid $(l,j)$, $O_{c_2}$ writes $c_l(j)$ into an $n$-qubit
    output register, $O_{c_3}$ uncomputes $j$ from $(l, c_l(j))$, and $O_{\text{SWAP}}$ swaps the
    output into the system register.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    A : ndarray | csr_array | csr_matrix
        2-D array of shape ``(N, N)`` for a power of two ``N >= 2``. Real or complex.
    method : {"sequential", "low_depth"}
        Implementation of the lookups.

        - ``"sequential"`` (default): one comparison (a multi-controlled X gate) per nonzero entry.
          Depth $O(s\log n)$ for $s$ nonzero entries, $O(n)$ ancillas.
        - ``"low_depth"``: the construction of the paper (Section 4, Theorem 4.5). The index
          register is copied once per nonzero entry, all comparisons run in parallel, and the
          results are combined with CNOT trees. Depth $O(\log(n^2 s))$ (excluding PREP and
          UNPREP), $O(n^2 s)$ ancillas.

    decimals : int
        Entries that agree to ``decimals`` decimals are treated as equal data values. The default is 12.

    Returns
    -------
    BlockEncoding
        A BlockEncoding of $A$ with subnormalization $\alpha=\sum_l|A_l|$.

    Raises
    ------
    ValueError
        If ``A`` is not square, its size is not a power of two or it is zero, or if ``method`` is unknown.

    Notes
    -----
    - **Normalization**: $\alpha=\sum_l|A_l|$. Matrices with few distinct values per row and column
      (e.g. discretized differential operators) have a small $\alpha$.
    - **Ancillas**: $m=\lceil\log_2 s_0\rceil$ (idx) $+\,1$ (del) $+\,n$ (output) qubits, plus the
      temporary qubits of the lookups.
    - The phases of the data values are applied by PREP only, so that UNPREP is real (the paper
      splits $\sqrt{A_l}$, which has a branch cut for negative values). $O_{\text{SWAP}}$ is
      applied uncontrolled (the paper controls it on del being 0); this does not change the
      encoded block, since the output register holds 0 on the del = 1 branch.
    - PREP and UNPREP use :func:`qrisp.prepare` (depth $O(s_0)$), not the paper's
      $O(\log s_0)$-depth state preparation with $O(s_0)$ ancillas.

    Examples
    --------
    Block-encode the 1-D discrete Laplacian with periodic boundary conditions. It has
    only two data values ($2$ and $-1$), so $\alpha=2+1+1=4=\|A\|_2$.

    ::

        import numpy as np
        from qrisp import *
        from qrisp.block_encodings import BlockEncoding

        N = 8
        A = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
        A[0, N - 1] = A[N - 1, 0] = -1

        BE = BlockEncoding.from_dictionary(A)
        print(BE.alpha)
        # 4.0

        @terminal_sampling
        def main():
            return BE.apply_rus(lambda: QuantumFloat(3))()

        print(main())
        # {0.0: 0.6666665871938117, 1.0: 0.16666670640309414, 7.0: 0.16666670640309414}

    Compare the depth and qubit count of the two lookup implementations:

    ::

        BE_ld = BlockEncoding.from_dictionary(A, method="low_depth")

        res = BE.resources(QuantumFloat(3))
        print(res["depth"], res["qubits"])
        # 1311 14

        res_ld = BE_ld.resources(QuantumFloat(3))
        print(res_ld["depth"], res_ld["qubits"])
        # 147 175

    For larger matrices, the low-depth variant can exceed the default qubit limit of the depth
    computation; pass e.g. ``BE_ld.resources(QuantumFloat(n), max_qubits=16384)``.

    """
    if method not in ("sequential", "low_depth"):
        raise ValueError(f"Unknown method {method!r}. Possible methods are: 'sequential', 'low_depth'.")
    N = A.shape[0]
    if A.shape != (N, N):
        raise ValueError(f"Array must be square (N, N), but got {A.shape}.")
    if N <= 1 or N & (N - 1):
        raise ValueError(f"Size N={N} must be a power of two greater than or equal to 2.")
    n = N.bit_length() - 1

    # Nonzero entries (row i, column j, value a_ij), grouped into data items l
    coo = coo_array(A)
    nonzero = coo.data != 0
    rows, cols = coo.row[nonzero].astype(np.int64), coo.col[nonzero].astype(np.int64)
    values, items = _dictionary_items(rows, cols, coo.data[nonzero], decimals)
    if len(values) == 0:
        raise ValueError("The matrix to be block-encoded is zero.")

    # PREP and UNPREP amplitudes on the m-qubit idx register
    m = max(1, (len(values) - 1).bit_length())
    alpha = float(np.sum(np.abs(values)))
    magnitudes = np.sqrt(np.abs(values) / alpha)
    phases = np.exp(1j * np.angle(values)) if np.iscomplexobj(values) else np.sign(values)
    prep_amplitudes = np.pad(magnitudes * phases, (0, 2**m - len(values)))
    unprep_amplitudes = np.pad(magnitudes, (0, 2**m - len(values)))

    # The three lookups of O_c as (addresses, words); bit b of an address is the b-th index qubit.
    # Entries with word 0 act trivially and are dropped.
    tables = [
        (items | (cols << m), np.ones_like(items)),  # O_c1: [idx, sys] -> del
        (items | (cols << (m + 1)), rows),  # O_c2: [idx, del, sys] -> out
        (items | (rows << (m + 1)), cols),  # O_c3: [idx, del, out] -> sys
    ]
    tables = [(addresses[words != 0], words[words != 0]) for addresses, words in tables]
    lookup = _lookup_low_depth if method == "low_depth" else _lookup_sequential

    @qache
    def unitary(idx, dl, out, system):
        idx_q = [idx[i] for i in range(m)]
        out_q = [out[i] for i in range(n)]
        sys_q = [system[i] for i in range(n)]

        prepare(idx, prep_amplitudes)
        x(dl)
        lookup(idx_q + sys_q, [dl[0]], *tables[0])
        lookup(idx_q + [dl[0]] + sys_q, out_q, *tables[1])
        lookup(idx_q + [dl[0]] + out_q, sys_q, *tables[2])
        for i in range(n):
            swap(sys_q[i], out_q[i])
        with invert():
            prepare(idx, unprep_amplitudes)

    ancillas = [QuantumVariable(m).template(), QuantumBool().template(), QuantumVariable(n).template()]
    return cls(alpha, ancillas, unitary)


def _dictionary_items(rows, cols, values, decimals):
    """Split the nonzero entries into data items: entries with equal value in distinct rows and columns.

    Every entry goes into the first item of its (rounded) value that does not yet use its row or
    column (greedy first fit). Returns the item values $A_l$ and the item index $l$ of every entry.
    """
    used = defaultdict(set)  # (rounded value, k) -> rows ("r", i) and columns ("c", j) of that item
    labels = []
    for i, j, value in zip(rows, cols, values):
        key, k = complex(np.round(value, decimals)), 0
        while {("r", i), ("c", j)} & used[key, k]:
            k += 1
        used[key, k] |= {("r", i), ("c", j)}
        labels.append((key, k))

    numbering = {}  # items are numbered in order of appearance
    items = np.array([numbering.setdefault(label, len(numbering)) for label in labels], dtype=np.int64)
    item_values = np.zeros(len(numbering), dtype=np.result_type(values, float))
    item_values[items] = values
    if not np.any(np.imag(item_values)):
        item_values = item_values.real
    return item_values, items


def _lookup_sequential(index, target, addresses, words):
    """Apply ``target ^= words[t]`` if ``index == addresses[t]``, one entry ``t`` after the other.

    For every entry, a flag qubit is set to ``[index == addresses[t]]`` by a multi-controlled X gate,
    copied onto the target qubits selected by ``words[t]``, and reset by the inverse gate.
    ``addresses`` must be distinct and ``words`` nonzero.
    """
    if len(addresses) == 0:
        return
    addresses, words = jnp.asarray(addresses), jnp.asarray(words)

    flag = QuantumBool()
    for t in jrange(len(addresses)):
        with conjugate(mcx)(index, flag[0], method="balauca", ctrl_state=addresses[t]):
            for b in range(len(target)):
                with control((words[t] >> b) & 1 == 1):
                    cx(flag[0], target[b])
    flag.delete()


def _lookup_low_depth(index, target, addresses, words):
    """Apply ``target ^= words[t]`` if ``index == addresses[t]``, with all entries in parallel.

    The index register is copied once per entry (CNOT fan-out tree), every copy is compared with its
    address by a multi-controlled X gate onto a flag, every flag is copied once per set bit of its
    word, and for every target bit the flag copies are XOR-ed together by a CNOT tree.
    ``addresses`` must be distinct and ``words`` nonzero.
    """
    if len(addresses) == 0:
        return
    s, k = len(addresses), len(index)

    # Work register: copy t of the index register at t*k .. t*k + k-1, followed by
    # one flag qubit per pair (entry t, set bit b of words[t])
    pairs = [(t, b) for t, word in enumerate(words) for b in range(len(target)) if (int(word) >> b) & 1]
    index_copies = [[t * k + i for t in range(s)] for i in range(k)]  # bit i of every copy
    flags_of_entry = [[s * k + p for p, (u, _) in enumerate(pairs) if u == t] for t in range(s)]
    flags_of_bit = [[s * k + p for p, (_, c) in enumerate(pairs) if c == b] for b in range(len(target))]

    work = QuantumVariable(s * k + len(pairs))
    addresses = jnp.asarray(addresses)
    first_flag = jnp.asarray([flags[0] for flags in flags_of_entry])

    def compute_flags(index, work):
        for i in range(k):
            cx(index[i], work[i])
        _cnot_tree(work, index_copies, fan_out=True)
        for t in jrange(s):
            copy = [work[t * k + i] for i in range(k)]
            mcx(copy, work[first_flag[t]], method="balauca", ctrl_state=addresses[t])
        _cnot_tree(work, flags_of_entry, fan_out=True)
        _cnot_tree(work, flags_of_bit, fan_out=False)

    with conjugate(compute_flags)(index, work):
        for b, flags in enumerate(flags_of_bit):
            if flags:
                cx(work[flags[0]], target[b])
    work.delete()


def _cnot_tree(register, groups, fan_out):
    """Binary CNOT trees of logarithmic depth over the positions of every group, all groups in parallel.

    ``fan_out=True`` copies the first qubit of every group onto the other (clean) qubits of the group,
    ``fan_out=False`` XORs all qubits of every group into its first qubit. Each tree layer is applied
    in one ``jrange`` loop.
    """
    layers, step = [], 1  # layer of (parent, child) pairs, from the leaves to the root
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

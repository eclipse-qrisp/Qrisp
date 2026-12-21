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

"""Tests for qrisp.alg_primitives.data_loading in static and Jasp mode.

A loader is a function ``load(address, target)`` that XORs ``data[address]`` into ``target``. Loaders
are checked on a uniform address superposition (which covers every address at once), on basis states
for the light ones, and for coherence with ``H . load . load^dagger . H = id`` (which catches wrong
relative phases). Dirty-qubit loaders also have to restore borrowed qubits that are entangled with an
outside reference qubit.

To keep the runtime down, full parameter grids run on the default "elbow" engine and the "tree"
engine runs one representative configuration per primitive; both engines share everything except
the SELECT.
"""

import functools
import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import qrisp
from qrisp import (
    QuantumBool,
    QuantumFloat,
    QuantumModulus,
    QuantumVariable,
    conjugate,
    control,
    cx,
    h,
    invert,
    measure,
    multi_measurement,
    ry,
    rz,
    z,
)
from qrisp.alg_primitives.data_loading import (
    dense_qrom,
    dirty_select_swap_qrom,
    phase_lookup,
    qroam,
    qrom,
    select,
    select_swap_qrom,
)
from qrisp.alg_primitives.data_loading._routing import _swapped_contents
from qrisp.alg_primitives.data_loading._utils import _blocks, _measure_x_and_reset
from qrisp.jasp import count_ops, jaspify, make_jaspr, terminal_sampling

# L = 7 entries (not a power of two, so the padding path is exercised), 3 address qubits, 3 output bits.
DATA = (3, 5, 0, 7, 6, 2, 1)
N, B = 3, 3
# Two columns of different widths (3 and 2 bits) for the multi-target QROM.
DATA_2D = ((3, 1), (5, 2), (0, 3), (7, 0), (6, 1), (2, 3), (1, 2))
ENGINES = ["elbow", "tree"]
# Shots for round trips with mid-circuit measurements: a wrong phase fails a shot with probability
# about 1/2, so 6 shots miss it with probability ~2%; the negative control uses more.
SHOTS = 6


def grid(elbow_cases, tree_cases):
    """Every case on the elbow engine, the representative ``tree_cases`` on the tree engine."""
    return [("elbow", *c) for c in elbow_cases] + [("tree", *c) for c in tree_cases]


# Never clearing JAX's caches lets memory grow past 5 GB over this file. Clearing (and collecting
# garbage) after every test costs minutes, mostly in gc.collect() over a large heap. So both are
# done every few tests only.
_CLEAR_EVERY = 20
_tests_since_clear = [0]


@pytest.fixture(autouse=True)
def _bounded_jax_caches():
    yield
    _tests_since_clear[0] += 1
    if _tests_since_clear[0] >= _CLEAR_EVERY:
        jax.clear_caches()
        gc.collect()
        _tests_since_clear[0] = 0


@pytest.fixture(autouse=True, scope="module")
def _clear_jax_caches_after_module():
    yield
    jax.clear_caches()
    gc.collect()


def expected_table(data, n):
    return [data[i] if i < len(data) else 0 for i in range(2**n)]


EXPECTED = expected_table(DATA, N)


def as_int(v):
    return int(round(float(v)))


def t_count(ops):
    return ops.get("t", 0) + ops.get("t_dg", 0)


def t_of(program):
    return t_count(count_ops(meas_behavior="0")(program)())


def toffolis(body):
    """Paper convention: elbows count as one Toffoli. Every measurement is an elbow uncompute."""
    o = count_ops(meas_behavior="0")(body)()
    T, M = t_count(o), o.get("measure", 0)
    return M + (T - 4 * M) / 7


# ----------------------------------------------------------------------------------------
# Harness. Register widths are passed explicitly: in Jasp mode a QuantumVariable's size is traced.
# ----------------------------------------------------------------------------------------


def static_basis(load, n=N, b=B):
    got = []
    for i in range(2**n):
        a = QuantumFloat(n)
        a[:] = i
        t = QuantumFloat(b)
        load(a, t)
        meas = t.get_measurement()
        got.append(next(iter(meas)) if len(meas) == 1 else meas)
    return got


def jasp_basis(load, n=N, b=B):
    @terminal_sampling
    def run(i):
        a = QuantumFloat(n)
        a[:] = i
        t = QuantumFloat(b)
        load(a, t)
        return t

    got = []
    for i in range(2**n):
        d = run(i)
        got.append(as_int(next(iter(d))) if len(d) == 1 else d)
    return got


def static_superposition(load, expected, n=N, b=B):
    a = QuantumFloat(n)
    t = QuantumFloat(b)
    h(a)
    load(a, t)
    d = multi_measurement([a, t])
    return d.keys() == set(enumerate(expected)) and all(abs(p - 2**-n) < 1e-9 for p in d.values())


def jasp_superposition(load, expected, n=N, b=B):
    @terminal_sampling
    def run():
        a = QuantumFloat(n)
        t = QuantumFloat(b)
        h(a)
        load(a, t)
        return a, t

    d = {(as_int(k[0]), as_int(k[1])): p for k, p in run().items()}
    return d.keys() == set(enumerate(expected)) and all(abs(p - 2**-n) < 1e-6 for p in d.values())


def static_roundtrip(load, n=N, b=B):
    a = QuantumFloat(n)
    t = QuantumFloat(b)
    h(a)
    load(a, t)
    with invert():
        load(a, t)
    h(a)
    return multi_measurement([a, t])


def jasp_roundtrip(load, n=N, b=B, unload=None, shots=SHOTS):
    """Mid-circuit measurements make the outcome random, so several shots are sampled."""

    def run():
        a = QuantumFloat(n)
        t = QuantumFloat(b)
        h(a)
        load(a, t)
        if unload is None:
            with invert():
                load(a, t)
        else:
            unload(a, t)
        h(a)
        return measure(a), measure(t)

    runner = jaspify(run)
    return {tuple(as_int(v) for v in runner()) for _ in range(shots)}


def check_superposition(load, n=N, b=B, data=DATA):
    """Uniform superposition, static and Jasp: every address with its entry, all at once."""
    expected = expected_table(data, n)
    assert static_superposition(load, expected, n, b)
    assert jasp_superposition(load, expected, n, b)


def check_loader(load, n=N, b=B, data=DATA):
    """Basis states and uniform superposition, static and Jasp (for the light loaders)."""
    expected = expected_table(data, n)
    assert static_basis(load, n, b) == expected
    assert jasp_basis(load, n, b) == expected
    check_superposition(load, n, b, data)


def check_coherent(load, n=N, b=B):
    """H . load . load^dagger . H = id, static (unitary inverse) and Jasp (custom inverse, sampled)."""
    assert static_roundtrip(load, n, b) == {(0, 0): 1.0}
    assert jasp_roundtrip(load, n, b) == {(0, 0)}


# ----------------------------------------------------------------------------------------
# select
# ----------------------------------------------------------------------------------------


def _increment(i, op):
    op += i + 1


@pytest.mark.parametrize(("engine", "n_branches"), grid([(1,), (3,), (4,)], [(3,)]))
def test_select(engine, n_branches):
    def program():
        address = QuantumFloat(2)
        operand = QuantumFloat(3)
        h(address)
        select(address, _increment, n_branches, operand, engine=engine)
        return address, operand

    want = {(i, i + 1 if i < n_branches else 0) for i in range(4)}
    assert {(as_int(k[0]), as_int(k[1])) for k in terminal_sampling(program)()} == want
    assert set(multi_measurement(list(program()))) == want


@pytest.mark.parametrize("engine", ENGINES)
def test_select_controlled(engine):
    def program():
        c = QuantumBool()
        h(c)
        address = QuantumFloat(2)
        operand = QuantumFloat(3)
        h(address)
        with control(c):
            select(address, _increment, 4, operand, engine=engine)
        return c, address, operand

    want = {(False, i, 0) for i in range(4)} | {(True, i, i + 1) for i in range(4)}
    assert set(multi_measurement(list(program()))) == want
    assert {(bool(k[0]), as_int(k[1]), as_int(k[2])) for k in terminal_sampling(program)()} == want


@pytest.mark.parametrize("engine", ENGINES)
def test_select_controlled_by_its_own_address_qubit(engine):
    # The control is the top address qubit itself: only address 1 (control on) applies its branch.
    def program():
        a = QuantumFloat(1)
        h(a)
        t = QuantumFloat(2)
        with control(a[0]):
            select(a, _increment, 2, t, engine=engine)
        return a, t

    want = {(0, 0), (1, 2)}
    assert set(multi_measurement(list(program()))) == want
    assert {(as_int(k[0]), as_int(k[1])) for k in terminal_sampling(program)()} == want

    def qrom_program():
        a = QuantumFloat(2)
        h(a)
        t = QuantumFloat(3)
        with control(a[1]):
            qrom(a, t, [3, 5, 0, 7], engine=engine)
        return a, t

    want = {(0, 0), (1, 0), (2, 0), (3, 7)}
    assert set(multi_measurement(list(qrom_program()))) == want
    assert {(as_int(k[0]), as_int(k[1])) for k in terminal_sampling(qrom_program)()} == want


@pytest.mark.parametrize(("engine", "width", "n_branches"), grid([(2, 4), (1, 2), (3, 4)], [(2, 4), (1, 2), (3, 4)]))
def test_select_traced_qubit_list_address(engine, width, n_branches):
    # A list of traced qubits as the address. On the tree engine it is joined into a qubit array for
    # q_switch (a single qubit takes the elbow path); (3, 4) also exercises the surplus-bit guard.
    @terminal_sampling
    def run():
        a = QuantumFloat(width)
        h(a)
        t = QuantumFloat(3)
        select([a[j] for j in range(width)], _increment, n_branches, t, engine=engine)
        return a, t

    want = {(i, i + 1 if i < n_branches else 0) for i in range(2**width)}
    assert {(as_int(k[0]), as_int(k[1])) for k in run()} == want

    @terminal_sampling
    def run_qrom():
        a = QuantumFloat(3)
        h(a)
        t = QuantumFloat(B)
        qrom([a[0], a[1], a[2]], t, DATA, engine=engine)
        return a, t

    assert {(as_int(k[0]), as_int(k[1])) for k in run_qrom()} == set(enumerate(EXPECTED))


class _Incrementer:
    """A callable object; its bound method and the object itself serve as ``branch``."""

    def __init__(self, offset):
        self.offset = offset

    def add(self, i, op):
        op += i + self.offset

    def __call__(self, i, op):
        op += i + self.offset


@pytest.mark.parametrize("kind", ["bound_method", "callable_object", "partial"])
def test_select_accepts_any_callable(kind):
    # Not only plain functions: bound methods, callable objects and functools.partial, in both modes.
    inc = _Incrementer(1)
    branch = {
        "bound_method": inc.add,
        "callable_object": inc,
        "partial": functools.partial(_Incrementer.add, inc),
    }[kind]

    def program():
        a = QuantumFloat(2)
        h(a)
        t = QuantumFloat(3)
        select(a, branch, 4, t)
        return a, t

    want = {(i, i + 1) for i in range(4)}
    assert set(multi_measurement(list(program()))) == want
    assert {(as_int(k[0]), as_int(k[1])) for k in terminal_sampling(program)()} == want

    def controlled():
        c = QuantumBool()
        h(c)
        a = QuantumFloat(2)
        h(a)
        t = QuantumFloat(3)
        with control(c):
            select(a, branch, 4, t)
        return c, a, t

    want = {(False, i, 0) for i in range(4)} | {(True, i, i + 1) for i in range(4)}
    assert {(bool(k[0]), as_int(k[1]), as_int(k[2])) for k in terminal_sampling(controlled)()} == want


def test_select_validation():
    with pytest.raises(ValueError, match="at least 2 qubits"):
        select(QuantumFloat(1), _increment, 3, QuantumFloat(3))
    with pytest.raises(ValueError, match="positive"):
        select(QuantumFloat(2), _increment, 0, QuantumFloat(3))
    with pytest.raises(ValueError, match="Unknown engine"):
        select(QuantumFloat(2), _increment, 4, QuantumFloat(3), engine="gray")


# ----------------------------------------------------------------------------------------
# qrom
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("engine", "uncompute"), grid([("mbu",), ("unitary",)], [("mbu",)]))
def test_qrom(engine, uncompute):
    def load(a, t):
        qrom(a, t, DATA, engine=engine, uncompute=uncompute)

    check_loader(load)
    check_coherent(load)


@pytest.mark.parametrize(("engine", "mbu_k"), grid([(0,), (1,), (2,), (3,)], [(2,)]))
def test_qrom_mbu_splits(engine, mbu_k):
    assert jasp_roundtrip(lambda a, t: qrom(a, t, DATA, engine=engine, mbu_k=mbu_k)) == {(0, 0)}


def test_qrom_mbu_needs_phase_fixup():
    # Negative control: measuring the target without the phase lookup must break the round trip.
    res = jasp_roundtrip(lambda a, t: qrom(a, t, DATA), unload=lambda a, t: _measure_x_and_reset([t], [B]), shots=15)
    assert res != {(0, 0)}


def test_qrom_xors_into_nonzero_target():
    @terminal_sampling
    def run():
        a = QuantumFloat(N)
        t = QuantumFloat(B)
        h(a)
        t[:] = 5
        qrom(a, t, DATA)
        return a, t

    assert {(as_int(k[0]), as_int(k[1])) for k in run()} == {(i, v ^ 5) for i, v in enumerate(EXPECTED)}


@pytest.mark.parametrize("engine", ENGINES)
def test_qrom_multi_target(engine):
    expected = [DATA_2D[i] if i < len(DATA_2D) else (0, 0) for i in range(2**N)]

    def superposition():
        a = QuantumFloat(N)
        t0, t1 = QuantumFloat(3), QuantumFloat(2)
        h(a)
        qrom(a, [t0, t1], DATA_2D, engine=engine)
        return a, t0, t1

    want = {(i, *row) for i, row in enumerate(expected)}
    assert set(multi_measurement(list(superposition()))) == want
    assert {tuple(as_int(v) for v in k) for k in terminal_sampling(superposition)()} == want

    def roundtrip():
        a = QuantumFloat(N)
        t0, t1 = QuantumFloat(3), QuantumFloat(2)
        h(a)
        qrom(a, [t0, t1], DATA_2D, engine=engine, mbu_k=1)
        with invert():
            qrom(a, [t0, t1], DATA_2D, engine=engine, mbu_k=1)
        h(a)
        return measure(a), measure(t0), measure(t1)

    runner = jaspify(roundtrip)
    assert {tuple(as_int(v) for v in runner()) for _ in range(SHOTS)} == {(0, 0, 0)}


@pytest.mark.parametrize("engine", ENGINES)
def test_qrom_wide_address_loads_zero(engine):
    # Addresses >= L must load 0 instead of wrapping around modulo 2**ceil(log2 L).
    def load(a, t):
        qrom(a, t, DATA, engine=engine, mbu_k=1)

    check_loader(load, n=4)
    check_coherent(load, n=4)


def test_qrom_single_entry_and_zero_table():
    assert static_basis(lambda a, t: qrom(a, t, [6]), n=1) == [6, 0]
    assert jasp_basis(lambda a, t: qrom(a, t, [0, 0, 0]), n=2, b=1) == [0, 0, 0, 0]


def test_qrom_in_conjugate():
    # qrom as conjugator with the target allocated outside (see the Jasp conjugate caveat in the docs):
    # H . (phase -1 where data[x] = 1) . H gives the Walsh-Hadamard spectrum.
    data = [1, 0, 1, 1, 0, 0, 1, 0]

    @terminal_sampling
    def run():
        a = QuantumFloat(3)
        t = QuantumBool()
        h(a)
        with conjugate(qrom)(a, t, data):
            z(t)
        h(a)
        return a, t

    assert {(as_int(k[0]), bool(k[1])) for k in run()} == {(1, False), (2, False), (4, False), (7, False)}


def test_qrom_validation():
    a, t = QuantumFloat(3), QuantumFloat(3)
    with pytest.raises(ValueError, match="at least 3 qubits"):
        qrom(QuantumFloat(2), t, DATA)
    with pytest.raises(ValueError, match="at least 3 qubits"):
        qrom(a, QuantumFloat(2), DATA)
    with pytest.raises(ValueError, match="must be signed"):
        qrom(a, t, [1, -2, 3])  # negative entries need a signed target
    with pytest.raises(TypeError, match="integers"):
        qrom(a, t, [1.5, 2])  # floats are rejected, not truncated
    with pytest.raises(ValueError, match="empty"):
        qrom(a, t, [])
    with pytest.raises(ValueError, match="rectangular"):
        qrom(a, [t, t], [[1, 2], [3]])
    with pytest.raises(TypeError, match="sequence of 2 registers"):
        qrom(a, t, [[1, 2], [3, 0]])
    with pytest.raises(ValueError, match="Unknown engine"):
        qrom(a, t, DATA, engine="gray")
    with pytest.raises(ValueError, match="uncompute"):
        qrom(a, t, DATA, uncompute="none")
    with pytest.raises(ValueError, match="mbu_k"):
        qrom(a, t, DATA, mbu_k=4)


@pytest.mark.parametrize("L", [8, 16, 32, 64])
def test_qrom_t_count(L):
    # Babbush et al.: L - 2 elbows = 4(L - 2) T for a power-of-two L; the uncomputations are measurements.
    data = tuple(int(v) for v in np.random.default_rng(7).integers(1, 16, L))
    n = (L - 1).bit_length()
    ops = count_ops(meas_behavior="0")(lambda: qrom(QuantumFloat(n), QuantumFloat(4), data))()
    assert t_count(ops) == 4 * (L - 2)
    assert ops.get("measure", 0) == L - 2
    if L <= 16:  # the tree engine's count is slow to compute for large tables; the ratio is clear early
        tree = t_of(lambda: qrom(QuantumFloat(n), QuantumFloat(4), data, engine="tree"))
        assert tree > 2 * t_count(ops)


@pytest.mark.parametrize("L", [3, 5, 6, 9])
def test_qrom_t_count_other_table_sizes(L):
    # For a table length that is not a power of two, unary iteration costs more than 4(L - 2) but never
    # more than the full tree of the next power of two; a control adds exactly one elbow (4 T).
    n = (L - 1).bit_length()

    def uncontrolled():
        qrom(QuantumFloat(n), QuantumFloat(4), [1] * L)

    def controlled():
        c = QuantumBool()
        a, t = QuantumFloat(n), QuantumFloat(4)
        with control(c):
            qrom(a, t, [1] * L)

    t_unc = t_of(uncontrolled)
    assert 4 * (L - 2) <= t_unc <= 4 * (2**n - 2)
    assert t_of(controlled) == t_unc + 4


def test_qrom_mbu_adjoint_is_cheaper_than_reload():
    L = 32
    data = tuple(int(v) for v in np.random.default_rng(3).integers(1, 16, L))

    def load_and_erase(uncompute):
        def program():
            a, t = QuantumFloat(5), QuantumFloat(4)
            qrom(a, t, data, uncompute=uncompute)
            with invert():
                qrom(a, t, data, uncompute=uncompute)

        return t_of(program)

    load = 4 * (L - 2)
    assert load_and_erase("unitary") == 2 * load
    assert load_and_erase("mbu") - load < load / 2


# ----------------------------------------------------------------------------------------
# phase_lookup
# ----------------------------------------------------------------------------------------

F = [1, 0, 1, 1, 0, 0, 1, 0]
SIGNS = np.array([(-1) ** v for v in F])


@pytest.mark.parametrize(("engine", "k"), grid([(0,), (1,), (2,), (3,)], [(1,)]))
def test_phase_lookup_static(engine, k):
    a = QuantumFloat(3)
    h(a)
    phase_lookup(a, F, k=k, engine=engine)
    sv = np.asarray(a.qs.statevector("array")).ravel()
    amps = sv[np.abs(sv) > 1e-6] * np.sqrt(8)  # ancillas are back in |0>, only the address amplitudes remain
    assert len(amps) == 8
    assert np.allclose(amps, SIGNS, atol=1e-5)


@pytest.mark.parametrize(("engine", "k"), grid([(0,), (2,)], [(1,)]))
def test_phase_lookup_jasp_traced(engine, k):
    # H . phase_lookup . H on |0> gives the Walsh-Hadamard spectrum of (-1)^F.
    h2 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    w = functools.reduce(np.kron, [h2] * 3)  # symmetric under bit reversal, so endianness does not matter
    spectrum = {i: p for i, p in enumerate(np.abs(w @ (SIGNS / np.sqrt(8))) ** 2) if p > 1e-9}

    @terminal_sampling
    def run():
        a = QuantumFloat(3)
        h(a)
        phase_lookup(a, [jnp.int64(v) for v in F], k=k, engine=engine)  # traced phases, as inside MBU
        h(a)
        return a

    got = {as_int(i): p for i, p in run().items()}
    assert got.keys() == spectrum.keys()
    assert all(abs(got[i] - spectrum[i]) < 1e-6 for i in got)


@pytest.mark.parametrize("engine", ENGINES)
def test_phase_lookup_controlled(engine):
    # Twice under control is the identity, phases between the control's branches included.
    def run():
        c = QuantumBool()
        h(c)
        a = QuantumFloat(3)
        h(a)
        for _ in range(2):
            with control(c):
                phase_lookup(a, F, k=1, engine=engine)
        h(a)
        h(c)
        return measure(c), measure(a)

    runner = jaspify(run)
    assert {tuple(as_int(v) for v in runner()) for _ in range(SHOTS)} == {(0, 0)}

    # Once, checked per branch of the control: H on the address interferes the signs. Without the
    # signs (control |0>) the address returns to 0; with them (control |1>) it shows the
    # Walsh-Hadamard spectrum of (-1)^F, i.e. 1, 2, 4, 7 with probability 1/4 each. A regression that
    # put the signs into the wrong branch, or into both, gives a different joint distribution.
    def once():
        c = QuantumBool()
        h(c)
        a = QuantumFloat(3)
        h(a)
        with control(c):
            phase_lookup(a, F, k=1, engine=engine)
        h(a)
        return c, a

    want = {(False, 0): 0.5} | {(True, i): 0.125 for i in (1, 2, 4, 7)}
    static = multi_measurement(list(once()))
    assert static.keys() == want.keys()
    assert all(abs(static[k] - p) < 1e-6 for k, p in want.items())
    jasp = {(bool(k[0]), as_int(k[1])): p for k, p in terminal_sampling(once)().items()}
    assert jasp.keys() == want.keys()
    assert all(abs(jasp[k] - p) < 1e-6 for k, p in want.items())


def test_phase_lookup_validation():
    with pytest.raises(ValueError, match="'k'"):
        phase_lookup(QuantumFloat(3), F, k=4)
    with pytest.raises(ValueError, match="at least 3 qubits"):
        phase_lookup(QuantumFloat(2), F)


# ----------------------------------------------------------------------------------------
# select_swap_qrom and qroam
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("engine", "k"), grid([(0,), (1,), (2,), (3,)], [(2,)]))
def test_select_swap_qrom_loads_table(engine, k):
    def load(a, t):
        regs = [QuantumFloat(B) for _ in range(2**k)]
        select_swap_qrom(a, regs, DATA, engine=engine)
        cx(regs[0], t)

    check_loader(load)


@pytest.mark.parametrize("k", [1, 2])
def test_select_swap_qrom_workspace_contents(k):
    # The other registers hold the rest of the block, permuted by the swap network.
    table, _ = _blocks(DATA, k)
    for addr in [0, 3, 5, 6]:
        a = QuantumFloat(N)
        a[:] = addr
        regs = [QuantumFloat(B) for _ in range(2**k)]
        select_swap_qrom(a, regs, DATA)
        got = next(iter(multi_measurement(regs)))
        assert list(got) == [int(v) for v in _swapped_contents(table[addr >> k], addr & ((1 << k) - 1), k)]


@pytest.mark.parametrize(
    ("engine", "k", "k_adj"),
    grid(
        [(1, "unswap"), (2, "unswap"), (3, "unswap"), (2, "auto"), (1, 0), (2, 1), (2, 3), (3, 2)],
        [(2, "unswap")],
    ),
)
def test_select_swap_qrom_mbu_roundtrip(engine, k, k_adj):
    def run():
        a = QuantumFloat(N)
        h(a)
        regs = [QuantumFloat(B) for _ in range(2**k)]
        select_swap_qrom(a, regs, DATA, k_adj=k_adj, engine=engine)
        with invert():
            select_swap_qrom(a, regs, DATA, k_adj=k_adj, engine=engine)
        h(a)
        s = measure(a)
        for r in regs:
            s = s + measure(r)
        return s

    runner = jaspify(run)
    assert {as_int(runner()) for _ in range(SHOTS)} == {0}


def test_select_swap_qrom_auto_erase_choice(monkeypatch):
    # "auto" picks the direct erase (k' = k) only while its classical precomputation is small: Jasp
    # traces the inverse already on the first forward call, even if it is never inverted.
    import importlib

    # the package exports a function named qroam, which shadows the submodule as an attribute
    qroam_module = importlib.import_module("qrisp.alg_primitives.data_loading.qroam")

    chosen = []
    original = qroam_module._select_swap_operation

    def spy(values, k, k_adj, engine, address_width):
        chosen.append(k_adj)
        return original(values, k, k_adj, engine, address_width)

    monkeypatch.setattr(qroam_module, "_select_swap_operation", spy)
    small, large = [1] * 64, [1] * 256
    select_swap_qrom(QuantumFloat(6), [QuantumFloat(1) for _ in range(4)], small)  # 16 * 4 * 4 = 256 terms
    select_swap_qrom(QuantumFloat(8), [QuantumFloat(1) for _ in range(16)], large)  # 16 * 16 * 16 = 4096 terms
    select_swap_qrom(QuantumFloat(8), [QuantumFloat(1) for _ in range(16)], large, k_adj=4)  # explicit: direct
    assert chosen == [2, None, 4]


def test_select_swap_qrom_static_roundtrip():
    a = QuantumFloat(N)
    h(a)
    regs = [QuantumFloat(B) for _ in range(4)]
    select_swap_qrom(a, regs, DATA)
    with invert():
        select_swap_qrom(a, regs, DATA)
    h(a)
    assert multi_measurement([a, *regs]) == {(0,) * 5: 1.0}


@pytest.mark.parametrize(
    ("engine", "k", "k_adj"),
    grid([(None, "auto"), (0, "auto"), (1, "auto"), (3, "auto"), (2, "unswap"), (2, 1)], [(2, "auto")]),
)
def test_qroam(engine, k, k_adj):
    # "auto" un-swaps with 4-T relative-phase swaps; an int measures the workspace directly.
    def load(a, t):
        qroam(a, t, DATA, k=k, k_adj=k_adj, engine=engine)

    check_superposition(load)
    check_coherent(load)


def test_qroam_unitary_uncompute_and_wide_address():
    check_coherent(lambda a, t: qroam(a, t, DATA, k=1, uncompute="unitary"))
    check_superposition(lambda a, t: qroam(a, t, DATA, k=1), n=4)


def test_qroam_cheaper_than_qrom():
    L = 64
    data = tuple(int(v) for v in np.random.default_rng(3).integers(1, 16, L))
    t_qrom = t_of(lambda: qrom(QuantumFloat(6), QuantumFloat(4), data))
    t_qroam = t_of(lambda: qroam(QuantumFloat(6), QuantumFloat(4), data))
    t_load = t_of(lambda: select_swap_qrom(QuantumFloat(6), [QuantumFloat(4) for _ in range(4)], data))
    assert t_qroam < t_qrom  # including the erase of the workspace (208 vs 248 T)
    assert t_load < 0.6 * t_qrom  # the load alone (140 T)


def test_qroam_erase_options_and_peak():
    # Un-swapping ("auto") is cheaper than the direct erase, because both swap networks are 4-T; the
    # workspace is released before the erase's phase lookup, so qroam peaks at the SelectSwap load
    # plus the target.
    from qrisp.jasp import num_qubits

    L = 64
    data = tuple(int(v) for v in np.random.default_rng(3).integers(1, 16, L))
    assert t_of(lambda: qroam(QuantumFloat(6), QuantumFloat(4), data, k=2)) < t_of(
        lambda: qroam(QuantumFloat(6), QuantumFloat(4), data, k=2, k_adj=2)
    )

    def peak(program):
        return num_qubits(meas_behavior="0")(program)()["peak_allocations"]

    load_peak = peak(lambda: select_swap_qrom(QuantumFloat(6), [QuantumFloat(4) for _ in range(4)], data))
    assert peak(lambda: qroam(QuantumFloat(6), QuantumFloat(4), data, k=2)) == load_peak + 4


def test_select_swap_validation():
    a = QuantumFloat(N)
    with pytest.raises(ValueError, match="power of two"):
        select_swap_qrom(a, [QuantumFloat(B) for _ in range(3)], DATA)
    with pytest.raises(ValueError, match="At most"):
        select_swap_qrom(a, [QuantumFloat(B) for _ in range(16)], DATA)
    with pytest.raises(ValueError, match="at least 3 qubits"):
        select_swap_qrom(a, [QuantumFloat(2) for _ in range(2)], DATA)
    with pytest.raises(ValueError, match="k_adj"):
        select_swap_qrom(a, [QuantumFloat(B) for _ in range(2)], DATA, k_adj=5)
    with pytest.raises(ValueError, match="k_adj"):
        select_swap_qrom(a, [QuantumFloat(B) for _ in range(2)], DATA, k_adj=None)
    with pytest.raises(ValueError, match="k_adj"):
        qroam(a, QuantumFloat(B), DATA, k_adj="direct")
    with pytest.raises(TypeError, match="sequence of 2 registers"):
        qroam(a, QuantumFloat(B), [[1, 2], [3, 4]])  # 2D data needs one target per column
    with pytest.raises(ValueError, match="'k'"):
        qroam(a, QuantumFloat(B), DATA, k=4)
    with pytest.raises(ValueError, match="uncompute"):
        qroam(a, QuantumFloat(B), DATA, uncompute="none")


# ----------------------------------------------------------------------------------------
# Dirty-qubit QROMs
# ----------------------------------------------------------------------------------------


def _prepare_dirty(regs, ref, width):
    for row, reg in enumerate(regs):
        for c in range(width):
            ry(0.37 + 0.61 * row + 0.83 * c, reg[c])
            rz(0.29 + 0.47 * row + 0.53 * c, reg[c])
    h(ref[0])
    cx(ref[0], regs[0][0])  # entangle a borrowed qubit with an outside qubit


def _dirty_program(load, nregs, width, roundtrip):
    # load mode: H, prepare borrowed qubits, load, un-prepare -> (a, t, ref, regs...)
    # round trip mode: additionally unload and H again -> everything 0
    def prog():
        a = QuantumFloat(N)
        t = QuantumFloat(B)
        regs = [QuantumVariable(width) for _ in range(nregs)]
        ref = QuantumBool()
        h(a)
        _prepare_dirty(regs, ref, width)
        load(a, t, regs)
        if roundtrip:
            with invert():
                load(a, t, regs)
            h(a)
        with invert():
            _prepare_dirty(regs, ref, width)
        return (a, t, ref, *regs)

    return prog


def check_dirty_loader(load, nregs, width):
    """For every address at once: output correct, borrowed qubits and their entanglement restored; coherent."""
    zeros = ("0" * width,) * nregs
    prog = _dirty_program(load, nregs, width, roundtrip=False)
    assert multi_measurement(list(prog())) == {(i, v, False, *zeros): 2**-N for i, v in enumerate(EXPECTED)}
    got = {tuple(as_int(v) for v in k) for k in terminal_sampling(prog)()}
    assert got == {(i, v, 0, *([0] * nregs)) for i, v in enumerate(EXPECTED)}

    rprog = _dirty_program(load, nregs, width, roundtrip=True)
    assert multi_measurement(list(rprog())) == {(0, 0, False, *zeros): 1.0}
    assert {tuple(as_int(v) for v in k) for k in terminal_sampling(rprog)()} == {(0, 0, 0, *([0] * nregs))}


@pytest.mark.parametrize(("engine", "rows", "mu"), grid([(1, 3), (2, 3), (2, 2), (4, 1)], [(2, 2)]))
def test_dense_qrom(engine, rows, mu):
    # mu < 3 means sequential packets; (2, 2) has a narrower last packet. The packet size is passed
    # explicitly for the Jasp half of the check, where register sizes are traced.
    check_dirty_loader(lambda a, t, regs: dense_qrom(a, t, regs, DATA, engine=engine, packet_size=mu), rows, mu)


def test_dense_qrom_infers_packet_size():
    # In static mode the packet size is read off the dirty rows (here 1 qubit each, i.e. 3 packets).
    a = QuantumFloat(N)
    a[:] = 3
    t = QuantumFloat(B)
    regs = [QuantumVariable(1) for _ in range(2)]
    ry(0.5, regs[1][0])
    dense_qrom(a, t, regs, DATA)
    ry(-0.5, regs[1][0])
    assert multi_measurement([t, *regs]) == {(7, "0", "0"): 1.0}


@pytest.mark.parametrize(("engine", "k"), grid([(0,), (1,), (2,)], [(1,)]))
def test_dirty_select_swap_qrom(engine, k):
    check_dirty_loader(lambda a, t, regs: dirty_select_swap_qrom(a, t, regs, DATA, engine=engine), 2**k, B)


@pytest.mark.parametrize("loader", ["dense", "selectswap"])
def test_dirty_wide_address(loader):
    def load(a, t):
        regs = [QuantumVariable(B) for _ in range(2)]
        ry(0.4, regs[0][1])
        if loader == "dense":
            dense_qrom(a, t, regs, DATA)
        else:
            dirty_select_swap_qrom(a, t, regs, DATA)
        ry(-0.4, regs[0][1])

    check_superposition(load, n=4)


@pytest.mark.parametrize("lam", [1, 2, 4])
def test_dense_qrom_within_paper_bound(lam):
    L, b = 64, 4
    data = tuple(int(v) for v in np.random.default_rng(3).integers(1, 2**b, L))

    def dense():
        dense_qrom(QuantumFloat(6), QuantumFloat(b), [QuantumVariable(b) for _ in range(lam)], data)

    assert toffolis(dense) <= L / lam + (4 * b + 2) * lam - 6  # arXiv:2610.02321, Eq. 6
    if lam == 2:  # where L / lambda dominates, dense encoding beats dirty SelectSwap at the same budget

        def selectswap():
            dirty_select_swap_qrom(QuantumFloat(6), QuantumFloat(b), [QuantumVariable(b) for _ in range(lam)], data)

        assert t_of(dense) < t_of(selectswap)


@pytest.mark.parametrize(("rows", "mu"), [(4, 2), (8, 1)])
def test_dense_qrom_packets_within_paper_bound(rows, mu):
    L, b = 64, 4
    data = tuple(int(v) for v in np.random.default_rng(3).integers(1, 2**b, L))

    def body():
        regs = [QuantumVariable(mu) for _ in range(rows)]
        dense_qrom(QuantumFloat(6), QuantumFloat(b), regs, data, packet_size=mu)

    m, Q = -(-b // mu), -(-L // (2 * rows))
    assert toffolis(body) <= (m + 1) * (Q + rows - 3) + 2 * rows * (b + mu)  # arXiv:2610.02321, Eq. 9


def test_dirty_validation():
    a, t = QuantumFloat(N), QuantumFloat(B)
    with pytest.raises(ValueError, match="power of two"):
        dense_qrom(a, t, [QuantumVariable(B) for _ in range(3)], DATA)
    with pytest.raises(ValueError, match="At most"):
        dense_qrom(a, t, [QuantumVariable(B) for _ in range(8)], DATA)
    with pytest.raises(ValueError, match="packet size"):
        dense_qrom(a, t, [QuantumVariable(B)], DATA, packet_size=4)
    with pytest.raises(ValueError, match="at least 2 qubits"):
        dense_qrom(a, t, [QuantumVariable(1) for _ in range(2)], DATA, packet_size=2)
    with pytest.raises(ValueError, match="power of two"):
        dirty_select_swap_qrom(a, t, [QuantumVariable(B) for _ in range(3)], DATA)


# ----------------------------------------------------------------------------------------
# Controlled use. Every primitive implements custom_control. A generic control() would control every
# gate, which is expensive and, in Jasp mode, also wrong: it controls the X-basis change of the
# measurement-based inverse, and Qrisp's measurement-based Gidney uncompute gives wrong phases under
# control(). The round trips start the control in |+>, so they check the relative phase of both
# branches too.
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
def test_qrom_controlled(engine):
    def program():
        c = QuantumBool()
        h(c)
        a = QuantumFloat(N)
        t = QuantumFloat(B)
        h(a)
        with control(c):
            qrom(a, t, DATA, engine=engine)
        return c, a, t

    want = {(False, i, 0) for i in range(2**N)} | {(True, i, v) for i, v in enumerate(EXPECTED)}
    assert set(multi_measurement(list(program()))) == want
    assert {(bool(k[0]), as_int(k[1]), as_int(k[2])) for k in terminal_sampling(program)()} == want


def _controlled_roundtrip_ok(load, n=N, nregs=0):
    """Controlled load and unload must be the identity, including the phase between the control's branches."""

    def body():
        c = QuantumBool()
        h(c)
        a = QuantumFloat(n)
        t = QuantumFloat(B)
        h(a)
        regs = [QuantumVariable(B) for _ in range(nregs)]
        if nregs:
            ry(0.6, regs[0][0])  # some state the borrowed qubits happen to be in
        with control(c):
            load(a, t, regs)
        with control(c):
            with invert():
                load(a, t, regs)
        if nregs:
            ry(-0.6, regs[0][0])
        h(a)
        h(c)
        return c, a, t, regs

    c, a, t, regs = body()
    static_ok = multi_measurement([c, a, t, *regs]) == {(False, 0, 0, *(["0" * B] * nregs)): 1.0}

    def run():
        c, a, t, regs = body()
        s = measure(t)
        for r in regs:
            s = s + measure(r)
        return measure(c), measure(a), s

    runner = jaspify(run)
    return static_ok and {tuple(as_int(v) for v in runner()) for _ in range(SHOTS)} == {(0, 0, 0)}


def _select_swap_round(a, t, engine):
    ws = [QuantumFloat(B) for _ in range(2)]
    select_swap_qrom(a, ws, DATA, engine=engine)
    cx(ws[0], t)
    with invert():
        select_swap_qrom(a, ws, DATA, engine=engine)
    for w in ws:
        w.delete()


CONTROLLED_LOADERS = {
    "qrom": lambda a, t, regs, engine: qrom(a, t, DATA, engine=engine),
    "qrom_unitary": lambda a, t, regs, engine: qrom(a, t, DATA, engine=engine, uncompute="unitary"),
    "qroam": lambda a, t, regs, engine: qroam(a, t, DATA, k=1, engine=engine),
    "qroam_direct": lambda a, t, regs, engine: qroam(a, t, DATA, k=1, k_adj=1, engine=engine),
    # The 4-T swap networks of the un-swap variant run uncontrolled on both sides, so their phases
    # cancel in both branches of the control; with uncompute="unitary" the inverse repeats them.
    "qroam_unswap_unitary": lambda a, t, regs, engine: qroam(
        a, t, DATA, k=1, k_adj="unswap", uncompute="unitary", engine=engine
    ),
    "select_swap_qrom": lambda a, t, regs, engine: _select_swap_round(a, t, engine),
    "dense_qrom": lambda a, t, regs, engine: dense_qrom(a, t, regs, DATA, engine=engine),
    "dense_qrom_packets": lambda a, t, regs, engine: dense_qrom(a, t, regs, DATA, engine=engine, packet_size=2),
    "dirty_select_swap_qrom": lambda a, t, regs, engine: dirty_select_swap_qrom(a, t, regs, DATA, engine=engine),
}


@pytest.mark.parametrize(("engine", "loader"), grid([(name,) for name in CONTROLLED_LOADERS], [("qroam",)]))
def test_controlled_roundtrip(engine, loader):
    nregs = 2 if loader.startswith(("dense", "dirty")) else 0
    assert _controlled_roundtrip_ok(lambda a, t, regs: CONTROLLED_LOADERS[loader](a, t, regs, engine), nregs=nregs)


def test_controlled_roundtrip_wide_address():
    assert _controlled_roundtrip_ok(lambda a, t, regs: qrom(a, t, DATA, mbu_k=1), n=4)


def test_control_costs_one_elbow():
    # custom_control roots the unary iteration at the control qubit: 4(L - 1) T instead of 4(L - 2).
    L = 64
    data = tuple(int(v) for v in np.random.default_rng(7).integers(1, 16, L))

    def controlled():
        c = QuantumBool()
        a, t = QuantumFloat(6), QuantumFloat(4)
        with control(c):
            qrom(a, t, data)

    assert t_of(controlled) == 4 * (L - 1)


# ----------------------------------------------------------------------------------------
# Signed tables, multi-target qroam and address windows
# ----------------------------------------------------------------------------------------

SIGNED = (-3, 2, -1, 0, 5, -4, 1)
EXPECTED_SIGNED = expected_table(SIGNED, N)


@pytest.mark.parametrize(("engine", "msize"), grid([(3,), (5,)], [(5,)]))
def test_qrom_signed(engine, msize):
    # Two's complement into signed QuantumFloats; msize=5 exercises the sign extension.
    def program():
        a = QuantumFloat(N)
        t = QuantumFloat(msize, signed=True)
        h(a)
        qrom(a, t, SIGNED, engine=engine, mbu_k=1)
        return a, t

    want = set(enumerate(EXPECTED_SIGNED))
    assert set(multi_measurement(list(program()))) == want
    assert {(as_int(k[0]), as_int(k[1])) for k in terminal_sampling(program)()} == want

    def roundtrip():
        a = QuantumFloat(N)
        t = QuantumFloat(msize, signed=True)
        h(a)
        qrom(a, t, SIGNED, engine=engine, mbu_k=1)
        with invert():
            qrom(a, t, SIGNED, engine=engine, mbu_k=1)
        h(a)
        return measure(a), measure(t)

    runner = jaspify(roundtrip)
    assert {tuple(as_int(v) for v in runner()) for _ in range(SHOTS)} == {(0, 0)}


def test_qrom_signed_xors_into_nonzero_target():
    def from_twos(u, n):
        return u - (1 << n) if u >> (n - 1) else u

    @terminal_sampling
    def run():
        a = QuantumFloat(N)
        t = QuantumFloat(4, signed=True)
        h(a)
        t[:] = 3
        qrom(a, t, SIGNED)
        return a, t

    want = {(i, from_twos(3 ^ (v & 31), 5)) for i, v in enumerate(EXPECTED_SIGNED)}
    assert {(as_int(k[0]), as_int(k[1])) for k in run()} == want


def test_qrom_signed_validation():
    a = QuantumFloat(N)
    with pytest.raises(ValueError, match="must be signed"):
        qrom(a, QuantumFloat(4), SIGNED)
    with pytest.raises(ValueError, match="two's complement"):
        qrom(a, QuantumFloat(2, signed=True), SIGNED)  # -4 and 5 need 4 bits
    with pytest.raises(ValueError, match="does not fit"):
        qrom(a, QuantumFloat(2, signed=True), [1, 4])  # 4 would read as negative in 3 qubits


PIECES = ((-1, 2, 0), (3, -2, 1), (0, 0, -3), (-4, 1, 2))


@pytest.mark.parametrize("engine", ENGINES)
def test_qroam_piecewise_coefficients(engine):
    # Piecewise polynomial evaluation: the top 2 bits of x select signed coefficients (c0, c1, c2),
    # loaded with one SelectSwap pass from a window of the register.
    def program():
        x_ = QuantumFloat(5)
        h(x_)
        cs = [QuantumFloat(3, signed=True) for _ in range(3)]
        qroam(x_[-2:], cs, PIECES, address_width=2, engine=engine)
        return x_, *cs

    got = {tuple(as_int(v) for v in k) for k in terminal_sampling(program)()}
    assert got == {(v, *PIECES[v >> 3]) for v in range(32)}

    def roundtrip():
        x_ = QuantumFloat(5)
        h(x_)
        cs = [QuantumFloat(3, signed=True) for _ in range(3)]
        qroam(x_[-2:], cs, PIECES, address_width=2, engine=engine)
        with invert():
            qroam(x_[-2:], cs, PIECES, address_width=2, engine=engine)
        h(x_)
        return measure(x_), measure(cs[0]), measure(cs[1]), measure(cs[2])

    runner = jaspify(roundtrip)
    assert {tuple(as_int(v) for v in runner()) for _ in range(SHOTS)} == {(0, 0, 0, 0)}


def test_qroam_multi_target_static():
    a = QuantumFloat(2)
    h(a)
    cs = [QuantumFloat(3, signed=True) for _ in range(3)]
    qroam(a, cs, PIECES, k=1)
    assert multi_measurement([a, *cs]) == {(i, *PIECES[i]): 0.25 for i in range(4)}


@pytest.mark.parametrize("engine", ENGINES)
def test_address_width_uses_low_qubits(engine):
    # Only the low 3 qubits of a 5-qubit register form the address; the high qubits are ignored.
    def program():
        a = QuantumFloat(5)
        h(a)
        t = QuantumFloat(B)
        qrom(a, t, DATA, engine=engine, address_width=3)
        return a, t

    want = {(v, EXPECTED[v & 7]) for v in range(32)}
    assert set(multi_measurement(list(program()))) == want
    assert {(as_int(k[0]), as_int(k[1])) for k in terminal_sampling(program)()} == want


def test_address_width_shrinks_the_jaspr():
    # Without address_width, Jasp traces the run-time width check and both of its branches.
    def size(width):
        def program():
            qrom(QuantumFloat(3), QuantumFloat(B), DATA, address_width=width)

        return len(str(make_jaspr(program)()))

    assert size(3) < size(None) / 2


@pytest.mark.parametrize("loader", ["dense", "selectswap"])
def test_dirty_address_width(loader):
    @terminal_sampling
    def run():
        a = QuantumFloat(4)
        h(a)
        t = QuantumFloat(B)
        regs = [QuantumVariable(B) for _ in range(2)]
        if loader == "dense":
            dense_qrom(a, t, regs, DATA, address_width=3)
        else:
            dirty_select_swap_qrom(a, t, regs, DATA, address_width=3)
        return a, t

    assert {(as_int(k[0]), as_int(k[1])) for k in run()} == {(v, EXPECTED[v & 7]) for v in range(16)}


def test_address_width_validation():
    with pytest.raises(ValueError, match="only has 3 qubits"):
        qrom(QuantumFloat(3), QuantumFloat(B), DATA, address_width=4)
    with pytest.raises(ValueError, match="at least 3 qubits"):
        qrom(QuantumFloat(5), QuantumFloat(B), DATA, address_width=2)


# ----------------------------------------------------------------------------------------
# Table entries of any size, other target types, exports
# ----------------------------------------------------------------------------------------

BIG = (1 << 100) + 7  # e.g. a constant of windowed modular arithmetic


def _bits(value, width):
    """Measurement label of a QuantumVariable holding ``value``: qubit 0 first."""
    return format(value, f"0{width}b")[::-1]


def test_qrom_entries_beyond_64_bits():
    # The elbow path keeps Python integers, so entries are not limited to int64.
    a = QuantumFloat(1)
    h(a)
    t = QuantumVariable(101)
    qrom(a, t, [5, BIG])
    assert multi_measurement([a, t]) == {(0, _bits(5, 101)): 0.5, (1, _bits(BIG, 101)): 0.5}

    def roundtrip():
        a = QuantumFloat(1)
        h(a)
        t = QuantumVariable(101)
        qrom(a, t, [5, BIG])
        with invert():
            qrom(a, t, [5, BIG])
        h(a)
        return measure(a)

    runner = jaspify(roundtrip)
    assert {as_int(runner()) for _ in range(SHOTS)} == {0}

    a = QuantumFloat(2)
    h(a)
    t1, t2 = QuantumVariable(101), QuantumVariable(3)
    qroam(a, [t1, t2], [(BIG, 5), (3, 2), (1, 1), (0, 7)], k=1)  # packed rows of 104 bits
    want = {(0, _bits(BIG, 101), _bits(5, 3)), (1, _bits(3, 101), _bits(2, 3))}
    assert want <= set(multi_measurement([a, t1, t2]))


def test_tree_engine_rejects_entries_beyond_63_bits():
    # The tree engine stores the table as int64 in Jasp mode; it refuses in both modes alike.
    with pytest.raises(OverflowError, match="engine='elbow'"):
        qrom(QuantumFloat(1), QuantumVariable(101), [5, BIG], engine="tree")

    @jaspify
    def run():
        qrom(QuantumFloat(1), QuantumVariable(101), [5, BIG], engine="tree")
        return measure(QuantumFloat(1))

    with pytest.raises(OverflowError, match="engine='elbow'"):
        run()


def test_qrom_quantum_variable_and_modulus_targets():
    data = [1, 3, 2, 0]

    def program():
        a = QuantumFloat(2)
        h(a)
        qv, qm = QuantumVariable(3), QuantumModulus(5)
        qrom(a, qv, data)
        qrom(a, qm, data)
        return a, qv, qm

    static = multi_measurement(list(program()))
    assert static == {(i, _bits(v, 3), v): 0.25 for i, v in enumerate(data)}
    jasp = {tuple(as_int(v) for v in k) for k in terminal_sampling(program)()}
    assert jasp == {(i, v, v) for i, v in enumerate(data)}


def test_top_level_exports():
    # The canonical path is qrisp.alg_primitives.data_loading; only the two workhorses are top level.
    assert qrisp.qrom is qrom and qrisp.qroam is qroam
    for name in ["select", "phase_lookup", "select_swap_qrom", "dense_qrom", "dirty_select_swap_qrom"]:
        assert not hasattr(qrisp, name)

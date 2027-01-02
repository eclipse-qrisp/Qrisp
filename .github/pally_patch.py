import pathlib

ROOT = pathlib.Path(".")


def replace_once(path, old, new):
    p = ROOT / path
    text = p.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{path}: expected 1 match, found {count}")
    p.write_text(text.replace(old, new), encoding="utf-8")
    print("patched", path)


GAF = "src/qrisp/core/gate_application_functions.py"
BAL = "src/qrisp/alg_primitives/mcx_algs/balauca.py"
TEST = "tests/jax_tests/test_dynamic_mcx.py"

old_mcx = '''    else:
        qubits_0 = controls
        if isinstance(qubits_0, (QuantumVariable, DynamicQubitArray)) and method not in ["balauca", "khattar"]:
            method = "balauca"
        qubits_1 = [target]
    from qrisp.alg_primitives.mcx_algs import (
'''
new_mcx = '''    else:
        qubits_0 = controls
        if isinstance(qubits_0, (QuantumVariable, DynamicQubitArray)) and method not in ["balauca", "khattar"]:
            method = "balauca"
        qubits_1 = [target]
        if isinstance(ctrl_state, str):
            ctrl_amt = jlen(qubits_0)
            if isinstance(ctrl_amt, int) and len(ctrl_state) != ctrl_amt:
                raise Exception(
                    f"Given control state {ctrl_state} does not match control qubit amount {ctrl_amt}"
                )
            ctrl_state = int(ctrl_state[::-1], 2)
    from qrisp.alg_primitives.mcx_algs import (
'''
replace_once(GAF, old_mcx, new_mcx)

replace_once(
    GAF,
    '''        if isinstance(ctrl_state, str):
            ctrl_state = int(ctrl_state, 2)
        return jasp_mcz_inner(qubits, method=method, ctrl_state=ctrl_state)
''',
    '''        if isinstance(ctrl_state, str):
            ctrl_state = int(ctrl_state[::-1], 2)
        return jasp_mcz_inner(qubits, method=method, ctrl_state=ctrl_state)
''',
)

replace_once(
    GAF,
    '''        if isinstance(ctrl_state, str):
            ctrl_state = int(ctrl_state, 2)

    if method == "gray" or method == "gray_pt":
''',
    '''        if isinstance(ctrl_state, str):
            ctrl_state = int(ctrl_state[::-1], 2)

    if method == "gray" or method == "gray_pt":
''',
)

replace_once(
    BAL,
    '''    if not isinstance(ctrl_state, BigInteger):
        ctrl_state = jnp.int64(ctrl_state)
''',
    '''    if isinstance(ctrl_state, str):
        ctrl_state = int(ctrl_state[::-1], 2)
    if not isinstance(ctrl_state, BigInteger):
        ctrl_state = jnp.int64(ctrl_state)
''',
)

replace_once(
    BAL,
    '''    ctrl_state = jnp.int64(ctrl_state)
    ctrl_state = cond(ctrl_state == -1, lambda x: x + 2**N, lambda x: x, ctrl_state)
    target = QuantumBool()
''',
    '''    if isinstance(ctrl_state, str):
        ctrl_state = int(ctrl_state[::-1], 2)
    ctrl_state = jnp.int64(ctrl_state)
    ctrl_state = cond(ctrl_state == -1, lambda x: x + 2**N, lambda x: x, ctrl_state)
    target = QuantumBool()
''',
)

tests = '''


def test_jasp_string_ctrl_state_for_mcx():
    from qrisp import QuantumBool, QuantumVariable, mcx, x
    from qrisp.jasp import terminal_sampling

    # controls as a QuantumVariable: Jasp uses the balauca path
    @terminal_sampling
    def main():
        c = QuantumVariable(4)
        x(c[2])
        t = QuantumBool()
        mcx(c, t[0], ctrl_state="0010")
        return t

    assert main() == {True: 1.0}

    # controls as a list
    @terminal_sampling
    def main_list():
        c = QuantumVariable(3)
        x(c[0])
        t = QuantumBool()
        mcx([c[2], c[1], c[0]], t[0], method="balauca", ctrl_state="001")
        return t

    assert main_list() == {True: 1.0}


def test_jasp_string_ctrl_state_for_mcz():
    from qrisp import QuantumVariable, h, mcz, x
    from qrisp.jasp import terminal_sampling

    @terminal_sampling
    def main():
        qv = QuantumVariable(3)
        h(qv)
        mcz(qv, ctrl_state="011")
        x(qv[0])
        mcz(qv)
        x(qv[0])
        h(qv)
        return qv

    assert main() == {0: 1.0}


def test_jasp_string_ctrl_state_for_mcp():
    import numpy as np

    from qrisp import QuantumVariable, h, mcp, x
    from qrisp.jasp import terminal_sampling

    @terminal_sampling
    def main():
        qv = QuantumVariable(3)
        x(qv[1])
        x(qv[2])
        h(qv[0])
        mcp(np.pi, qv, ctrl_state="011")
        h(qv[0])
        return qv

    assert main() == {7: 1.0}
'''

p = ROOT / TEST
text = p.read_text(encoding="utf-8")
if "test_jasp_string_ctrl_state_for_mcx" in text:
    raise SystemExit("tests already present")
if not text.endswith("\n"):
    text += "\n"
p.write_text(text + tests, encoding="utf-8")
print("tests appended")

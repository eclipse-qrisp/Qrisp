"""********************************************************************************
* Copyright (c) 2026 the Qrisp authors
*
* This program and the accompanying materials are made available under the
* terms of the Eclipse Public License 2.0 which is available at
* http://www.eclipse.org/legal/epl-2.0.
*
* This Source Code may also be made available under the following Secondary
* Licenses when the conditions for such availability set forth in the Eclipse
* Public License, v. 2.0 are satisfied: GNU General Public License, version 2
* with the GNU Classpath Exception which is
* available at https://www.gnu.org/software/classpath/license.html.
*
* SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
********************************************************************************
"""

import pytest

from qrisp import EnumEncoding, QuantumEnum


@pytest.mark.parametrize("encoding", ["OneHot", "Binary"])
def test_encoding_variants(encoding):
    """Test that the correct encoding is used for QuantumEnum"""
    if encoding == "OneHot":
        from qrisp import QuantumEnum, x
        from enum import auto

        class Color(EnumEncoding.OneHot):
            RED = auto()
            YELLOW = auto()
            GREEN = auto()
            BLUE = auto()

        class QuantumColor(QuantumEnum[Color]):
            pass

        q_color = QuantumColor()
        q_color[:] = Color.RED
        x(q_color[0])
        x(q_color[1])
        result = q_color.get_measurement()
        assert Color.BLUE not in result
        assert Color.YELLOW in result

    elif encoding == "Binary":
        from qrisp import QuantumEnum, x
        from enum import auto

        class Color(EnumEncoding.Binary):
            RED = auto()
            YELLOW = auto()
            GREEN = auto()
            BLUE = auto()

        class QuantumColor(QuantumEnum[Color]):
            pass

        q_color = QuantumColor()
        q_color[:] = Color.RED
        x(q_color[0])
        x(q_color[1])
        result = q_color.get_measurement()
        assert Color.BLUE in result
        assert Color.YELLOW not in result

    else:
        pass


def test_OneHot_decoding():
    r"""Test that decoding OneHot encoded enums fail when state is $\ket{000}$"""
    from qrisp import QuantumEnum, x
    from enum import auto

    class Color(EnumEncoding.OneHot):
        RED = auto()
        GREEN = auto()
        BLUE = auto()

    class QuantumColor(QuantumEnum[Color]):
        pass

    q_color = QuantumColor()
    result = q_color.decoder(0)
    assert result is None


def test_Binary_decoding():
    r"""Test that Binary encoded enums fail to decode when $\ket{N}$ is outside of used range"""
    from qrisp import QuantumEnum, x
    from enum import auto

    class Color(EnumEncoding.Binary):
        RED = auto()
        GREEN = auto()
        BLUE = auto()

    class QuantumColor(QuantumEnum[Color]):
        pass

    q_color = QuantumColor()
    result = q_color.decoder(3)
    assert result is None


def test_OneHot_apply_phase_if_eq():
    r"""Test that phases are applied according to the enum encoding if and only if the enum variants are equal"""
    from qrisp import QuantumEnum
    from enum import auto
    import numpy as np

    class Color(EnumEncoding.OneHot):
        RED = auto()
        GREEN = auto()
        BLUE = auto()

    class QuantumColor(QuantumEnum[Color]):
        pass

    # No phase if not equal
    q_color_a = QuantumColor()
    q_color_a[:] = Color.RED

    q_color_b = QuantumColor()
    q_color_b[:] = Color.GREEN

    q_color_a.qs.statevector_array()
    q_color_a.apply_phase_if_eq(q_color_b, 0.5)

    res = q_color_a.qs.statevector_array()

    expected_res = np.zeros(64, dtype=complex)
    expected_res[34] = 1

    assert np.allclose(expected_res, res)

    # Phase if equal
    q_color_c = QuantumColor()
    q_color_c[:] = Color.RED

    q_color_d = QuantumColor()
    q_color_d[:] = Color.RED

    q_color_c.apply_phase_if_eq(q_color_d, 0.5)

    res = q_color_c.qs.statevector_array()

    expected_res = np.zeros(64, dtype=complex)
    expected_res[36] = 0.87758255 + 0.47942555j

    assert np.allclose(expected_res, res)


def test_Binary_apply_phase_if_eq():
    r"""Test that phases are applied according to the enum encoding if and only if the enum variants are equal"""
    from qrisp import QuantumEnum
    from enum import auto
    import numpy as np

    class Color(EnumEncoding.Binary):
        RED = auto()
        GREEN = auto()
        BLUE = auto()

    class QuantumColor(QuantumEnum[Color]):
        pass

    q_color_a = QuantumColor()
    q_color_a[:] = Color.RED

    q_color_b = QuantumColor()
    q_color_b[:] = Color.GREEN

    q_color_a.qs.statevector_array()
    q_color_a.apply_phase_if_eq(q_color_b, 0.5)

    res = q_color_a.qs.statevector_array()

    expected_res = np.zeros(32, dtype=complex)
    expected_res[4] = 1

    assert np.allclose(expected_res, res)

    q_color_c = QuantumColor()
    q_color_c[:] = Color.RED

    q_color_d = QuantumColor()
    q_color_d[:] = Color.RED

    q_color_c.apply_phase_if_eq(q_color_d, 0.5)

    res = q_color_c.qs.statevector_array()

    expected_res = np.zeros(32, dtype=complex)
    expected_res[0] = 0.87758255 + 0.47942555j

    assert np.allclose(expected_res, res)


def test_subscript_inheritance():
    """Test that QuantumEnum[...] yields a reusable, inheritable base class"""
    from enum import auto

    class RiskBucket(EnumEncoding.OneHot):
        A = auto()
        B = auto()
        C = auto()

    class QuantumRiskBucket(QuantumEnum[RiskBucket]):
        pass

    assert QuantumEnum[RiskBucket] is QuantumEnum[RiskBucket]
    assert issubclass(QuantumRiskBucket, QuantumEnum)
    assert QuantumRiskBucket.enum is RiskBucket

    q_bucket = QuantumRiskBucket()
    assert q_bucket.size == 3
    assert q_bucket.encoding == "OneHot"
    q_bucket[:] = RiskBucket.B
    assert q_bucket.get_measurement() == {RiskBucket.B: 1.0}

    q_direct = QuantumEnum[RiskBucket]()
    q_direct[:] = RiskBucket.C
    assert q_direct.get_measurement() == {RiskBucket.C: 1.0}


def test_invalid_usage():
    """Test that misuse of QuantumEnum raises helpful errors"""
    from enum import auto

    with pytest.raises(TypeError):
        QuantumEnum()

    class Color(EnumEncoding.Binary):
        RED = auto()
        GREEN = auto()

    class Other(EnumEncoding.Binary):
        X = auto()
        Y = auto()

    class QuantumColor(QuantumEnum[Color]):
        pass

    with pytest.raises(TypeError):
        QuantumColor[Other]

    class BadBinary(EnumEncoding.Binary):
        A = 0
        B = 5

    with pytest.raises(ValueError):
        QuantumEnum[BadBinary]()


def test_DomainWall_encoding():
    """Test DomainWall values, qubit count, encoding and decoding"""
    from enum import auto
    from qrisp import x

    class Level(EnumEncoding.DomainWall):
        LOW = auto()
        MID = auto()
        HIGH = auto()
        MAX = auto()

    assert [m.value for m in Level] == [0, 1, 3, 7]

    q_level = QuantumEnum[Level]()
    assert q_level.size == 3
    assert q_level.encoding == "DomainWall"

    q_level[:] = Level.MID
    assert q_level.get_measurement() == {Level.MID: 1.0}

    # MID -> HIGH flips a single qubit
    x(q_level[1])
    assert q_level.get_measurement() == {Level.HIGH: 1.0}

    # 101 has two walls and is not a valid state
    assert q_level.decoder(0b101) is None


@pytest.mark.parametrize("a, b, equal", [("MID", "MID", True), ("MID", "HIGH", False), ("LOW", "MAX", False)])
def test_DomainWall_apply_phase_if_eq(a, b, equal):
    """Test that the phase is applied if and only if both registers hold the same member"""
    from enum import auto
    import numpy as np

    class Level(EnumEncoding.DomainWall):
        LOW = auto()
        MID = auto()
        HIGH = auto()
        MAX = auto()

    q_a = QuantumEnum[Level]()
    q_a[:] = Level[a]
    q_b = QuantumEnum[Level]()
    q_b[:] = Level[b]

    q_a.apply_phase_if_eq(q_b, 0.5)
    sv = q_a.qs.statevector_array()

    # Both registers stay in a basis state; only its phase may change.
    amplitudes = sv[np.abs(sv) > 1e-6]
    assert len(amplitudes) == 1
    assert np.isclose(amplitudes[0], np.exp(0.5j) if equal else 1)


def test_DomainWall_validation():
    """Test that values outside the domain-wall pattern are rejected"""

    class Bad(EnumEncoding.DomainWall):
        A = 0
        B = 1
        C = 2

    with pytest.raises(ValueError):
        QuantumEnum[Bad]()


@pytest.mark.parametrize("encoding", ["OneHot", "Binary", "DomainWall"])
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_feasible_superposition(encoding, n):
    """Test that feasible_superposition gives every member equal probability and nothing else"""
    from enum import auto

    namespace = {"base": getattr(EnumEncoding, encoding), "auto": auto}
    exec("class E(base):\n" + "".join(f"    M{i} = auto()\n" for i in range(n)), namespace)
    E = namespace["E"]

    q = QuantumEnum[E]()
    q.feasible_superposition()
    result = q.get_measurement()

    assert set(result) == set(E)
    for prob in result.values():
        assert prob == pytest.approx(1 / n, abs=1e-6)

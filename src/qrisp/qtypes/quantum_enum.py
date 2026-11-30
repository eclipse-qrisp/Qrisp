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
"""Quantum enum types for Qrisp."""

import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import IntEnum
from math import acos, ceil, log2, sqrt
from typing import ClassVar, Generic, Self, TypeVar, cast

import numpy as np

if sys.version_info >= (3, 12):
    from typing import override
else:

    def override(func):
        """No-op fallback for ``typing.override`` on Python < 3.12."""
        return func


from qrisp.core import cp, cx, h, mcp, ry, x
from qrisp.core.quantum_session import QuantumSession
from qrisp.core.quantum_variable import QuantumVariable

__all__ = ["QuantumEnum", "EnumEncoding"]


T = TypeVar("T", bound="EnumEncoding")


class _EncodingRef(Generic[T]):
    """Class attribute that resolves to an encoding defined later in the module.

    The concrete encodings subclass :class:`EnumEncoding`, so they can't be
    created inside its body. Being a descriptor, this is never turned into an
    enum member.
    """

    def __init__(self, resolve: Callable[[], type[T]]):
        self._resolve: Callable[[], type[T]] = resolve

    def __get__(self, instance: object, owner: type | None = None) -> type[T]:
        return self._resolve()


class QuantumEnumMethods(ABC):
    """Encoding-dependent quantum operations of an :class:`EnumEncoding`.

    Defined at module level: before Python 3.13 a class nested in an Enum body
    would become an enum member.
    """

    @abstractmethod
    def validate(self, enum_cls: "type[EnumEncoding]") -> None:
        """Raise ``ValueError`` if the member values do not follow the encoding."""
        ...

    @abstractmethod
    def num_qubits(self, enum_cls: "type[EnumEncoding]") -> int:
        """Number of qubits required to hold one member of ``enum_cls``."""
        ...

    def encode(self, value: "EnumEncoding") -> int:
        """Encode an enum member as the integer stored in the qubits."""
        return value.value

    @abstractmethod
    def decode(self, enum_cls: "type[EnumEncoding]", i: int) -> "EnumEncoding | None":
        """Map a measured integer to a member of ``enum_cls``, or ``None`` if invalid."""
        ...

    @abstractmethod
    def apply_phase_if_eq(self, a: QuantumVariable, b: QuantumVariable, gamma: float) -> None:
        """Apply phase ``gamma`` if ``a`` and ``b`` hold the same member."""
        ...

    @abstractmethod
    def feasible_superposition(self, enum_cls: "type[EnumEncoding]", qv: QuantumVariable) -> None:
        r"""Bring ``qv`` from $\ket{0}$ into the equal superposition of all members of ``enum_cls``."""
        ...


class EnumEncoding(IntEnum):
    """Base class for enum encodings usable with :class:`QuantumEnum`.

    Subclasses define how ``auto()`` assigns values (``_generate_next_value_``)
    and return their quantum operations from :meth:`quantum`.

    The built-in encodings are available as ``EnumEncoding.OneHot``,
    ``EnumEncoding.Binary`` and ``EnumEncoding.DomainWall``.
    """

    OneHot = _EncodingRef(lambda: OneHot)
    Binary = _EncodingRef(lambda: Binary)
    DomainWall = _EncodingRef(lambda: DomainWall)

    @override
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[int]) -> int:
        raise NotImplementedError("EnumEncoding subclasses must define how auto() assigns values")

    @classmethod
    def quantum(cls) -> QuantumEnumMethods:
        """Return the quantum operations of this encoding; must be overridden."""
        raise NotImplementedError(f"{cls.__name__} does not define quantum()")


class _OneHotMethods(QuantumEnumMethods):
    @override
    def validate(self, enum_cls: type[EnumEncoding]) -> None:
        values = sorted(member.value for member in enum_cls)
        if values != [2**x for x in range(len(values))]:
            raise ValueError(f"{enum_cls} Enum values must be unique and follow the one hot encoding.")

    @override
    def num_qubits(self, enum_cls: type[EnumEncoding]) -> int:
        return len(enum_cls.__members__)

    @override
    def decode(self, enum_cls: type[EnumEncoding], i: int) -> EnumEncoding | None:
        if i in [member.value for member in enum_cls]:
            return enum_cls(i)
        return None

    @override
    def apply_phase_if_eq(self, a: QuantumVariable, b: QuantumVariable, gamma: float) -> None:
        for i in range(len(a)):
            cp(gamma, a[i], b[i])

    @override
    def feasible_superposition(self, enum_cls: type[EnumEncoding], qv: QuantumVariable) -> None:
        # The valid states have Hamming weight 1, i.e. the W state |D^n_1>.
        from qrisp.alg_primitives.dicke_state_prep import dicke_state

        x(qv[len(qv) - 1])
        dicke_state(qv, 1)


class OneHot(EnumEncoding):
    r"""One hot encoding for python enums resulting in values as powers of 2

    >>> from qrisp import EnumEncoding
    >>> from enum import auto
    >>> class Color(EnumEncoding.OneHot):
    ...     RED = auto()
    ...     GREEN = auto()
    ...     BLUE = auto()
    ...     PURPLE = auto()
    >>> [member.value for member in Color]
    [1, 2, 4, 8]
    """

    @override
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[int]) -> int:
        return 1 << count

    @override
    @classmethod
    def quantum(cls) -> QuantumEnumMethods:
        """Return the one hot quantum operations."""
        return _OneHotMethods()


class _BinaryMethods(QuantumEnumMethods):
    @override
    def validate(self, enum_cls: type[EnumEncoding]) -> None:
        values = sorted(member.value for member in enum_cls)
        n = len(values)
        if values != list(range(n)):
            raise ValueError(f"{enum_cls} Enum values must be unique and consecutive integers from 0 to {n - 1}.")

    @override
    def num_qubits(self, enum_cls: type[EnumEncoding]) -> int:
        return ceil(log2(len(enum_cls.__members__)))

    @override
    def decode(self, enum_cls: type[EnumEncoding], i: int) -> EnumEncoding | None:
        if i in range(len(enum_cls.__members__)):
            return enum_cls(i)
        return None

    @override
    def apply_phase_if_eq(self, a: QuantumVariable, b: QuantumVariable, gamma: float) -> None:
        cx(a, b)
        mcp(gamma, b, ctrl_state=0)
        cx(a, b)

    @override
    def feasible_superposition(self, enum_cls: type[EnumEncoding], qv: QuantumVariable) -> None:
        n = len(enum_cls.__members__)
        if n & (n - 1) == 0:
            # Every bit string is a member.
            if len(qv):
                h(qv)
            return
        # Only 0..n-1 are members, so prepare the truncated uniform state.
        from qrisp.alg_primitives.state_preparation import prepare

        prepare(qv, np.array([1.0] * n + [0.0] * ((1 << len(qv)) - n)))


class Binary(EnumEncoding):
    r"""Binary encoding for python enums resulting in values in the range of 0 to n-1

    >>> from qrisp import EnumEncoding
    >>> from enum import auto
    >>> class Color(EnumEncoding.Binary):
    ...     RED = auto()
    ...     GREEN = auto()
    ...     BLUE = auto()
    ...     PURPLE = auto()
    >>> [member.value for member in Color]
    [0, 1, 2, 3]
    """

    @override
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[int]) -> int:
        return count

    @override
    @classmethod
    def quantum(cls) -> QuantumEnumMethods:
        """Return the binary quantum operations."""
        return _BinaryMethods()


class _DomainWallMethods(QuantumEnumMethods):
    @override
    def validate(self, enum_cls: type[EnumEncoding]) -> None:
        values = sorted(member.value for member in enum_cls)
        if values != [(1 << k) - 1 for k in range(len(values))]:
            raise ValueError(f"{enum_cls} Enum values must be unique and follow the domain-wall encoding.")

    @override
    def num_qubits(self, enum_cls: type[EnumEncoding]) -> int:
        return len(enum_cls.__members__) - 1

    @override
    def decode(self, enum_cls: type[EnumEncoding], i: int) -> EnumEncoding | None:
        if i in [member.value for member in enum_cls]:
            return enum_cls(i)
        return None

    @override
    def apply_phase_if_eq(self, a: QuantumVariable, b: QuantumVariable, gamma: float) -> None:
        # Every member has a unique bit pattern, so ``b ^= a`` is all zeros
        # exactly when both registers hold the same member.
        cx(a, b)
        mcp(gamma, b, ctrl_state=0)
        cx(a, b)

    @override
    def feasible_superposition(self, enum_cls: type[EnumEncoding], qv: QuantumVariable) -> None:
        # Member k sets qubits 0..k-1. Qubit k is set with probability
        # (n-k-1)/(n-k) given that qubit k-1 is set, which gives every
        # member probability 1/n.
        n = len(enum_cls.__members__)
        for k in range(len(qv)):
            theta = 2 * acos(1 / sqrt(n - k))
            if k == 0:
                ry(theta, qv[0])
            else:
                # Controlled RY on qv[k] with control qv[k-1].
                ry(theta / 2, qv[k])
                cx(qv[k - 1], qv[k])
                ry(-theta / 2, qv[k])
                cx(qv[k - 1], qv[k])


class DomainWall(EnumEncoding):
    r"""Domain-wall encoding for python enums resulting in values of the form $2^k - 1$

    The $k$-th member sets the first $k$ qubits to $\ket{1}$, so the register holds a
    single "wall" between a block of ones and a block of zeros. This uses $N-1$ qubits
    for $N$ members, and neighbouring members differ in a single qubit.

    >>> from qrisp import EnumEncoding
    >>> from enum import auto
    >>> class Color(EnumEncoding.DomainWall):
    ...     RED = auto()
    ...     GREEN = auto()
    ...     BLUE = auto()
    ...     PURPLE = auto()
    >>> [format(member.value, "03b") for member in Color]
    ['000', '001', '011', '111']
    """

    @override
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[int]) -> int:
        return (1 << count) - 1

    @override
    @classmethod
    def quantum(cls) -> QuantumEnumMethods:
        """Return the domain-wall quantum operations."""
        return _DomainWallMethods()


class QuantumEnum(QuantumVariable, Generic[T]):
    r"""
    A quantum meta type for auto encoding python enums in a QuantumVariable

    >>> from qrisp import QuantumEnum, EnumEncoding
    >>> from enum import auto
    >>> class Color(EnumEncoding.OneHot):
    ...     RED = auto()
    ...     GREEN = auto()
    ...     BLUE = auto()
    >>> class QuantumColor(QuantumEnum[Color]):
    ...     pass
    >>> q_color = QuantumColor()
    >>> q_color[:] = Color.RED
    >>> q_color.size
    3

    :class:`OneHot` encoding uses one qubit per enum value,
    depending on the usecase :class:`Binary` encoding might be beneficial,
    only requiring $\lceil\log_2{N}\rceil$ qubits instead of $N$.
    :class:`DomainWall` encoding uses $N-1$ qubits.

    ``QuantumEnum[Color]`` returns a base class bound to ``Color``. It can be
    subclassed (as above) or instantiated directly.
    """

    # Set on classes returned by ``QuantumEnum[...]``; absent on the unbound base.
    enum: type[T]  # pyright: ignore[reportUninitializedInstanceVariable]
    _specializations: ClassVar[dict[type[EnumEncoding], type[QuantumVariable]]] = {}

    @override
    def __init__(self, qs: QuantumSession | None = None, name: str | None = None):
        """Initialize a QuantumEnum variable.

        Parameters
        ----------
        qs :
            Optional underlying quantum state.
        name : str, optional
            Human-readable name of this QuantumEnum variable.

        """
        if getattr(type(self), "enum", None) is None:
            raise TypeError(
                "QuantumEnum must be bound to an enum class before instantiation, e.g. QuantumEnum[Color]()"
            )
        if len(self.enum.__members__) == 0:
            raise ValueError(f"{self.enum} must define at least one member.")
        self.enum.quantum().validate(self.enum)

        self.encoding: str = next(base for base in self.enum.__mro__ if base.__base__ is EnumEncoding).__name__
        super().__init__(self.enum.quantum().num_qubits(self.enum), qs=qs, name=name)

    def __class_getitem__(cls, enum_cls: type[EnumEncoding] | TypeVar) -> type[Self]:
        """Return the QuantumEnum base class bound to ``enum_cls``."""
        # Type parameters are erased at runtime, so the enum is stored on a
        # specialized class. Non-concrete arguments (e.g. TypeVars in
        # annotations) use the regular typing machinery.
        if not isinstance(enum_cls, type):
            return super().__class_getitem__(enum_cls)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]

        bound: type[EnumEncoding] | None = getattr(cls, "enum", None)
        if bound is not None:
            raise TypeError(f"{cls.__name__} is already bound to {bound.__name__} and can not be subscripted again.")

        if enum_cls in QuantumEnum._specializations:
            return cast(type[Self], QuantumEnum._specializations[enum_cls])

        # ``type(...)`` builds a subclass of ``cls``, which pyright can't infer.
        specialized = cast(
            type[Self],
            type(
                f"QuantumEnum[{enum_cls.__name__}]",
                (cls,),
                {
                    "enum": enum_cls,
                    "__module__": enum_cls.__module__,
                    "__qualname__": f"QuantumEnum[{enum_cls.__qualname__}]",
                },
            ),
        )
        QuantumEnum._specializations[enum_cls] = specialized
        return specialized

    @override
    def encoder(self, value: T) -> int:
        """Encode an enum member as the integer stored in the qubits."""
        if not isinstance(value, self.enum):
            raise ValueError(f"Can only encode values of type {self.enum}")
        return self.enum.quantum().encode(value)

    @override
    def decoder(self, i: int) -> T | None:  # pyright: ignore[reportIncompatibleMethodOverride]  # base return type is inferred as str
        """Decode a measured integer into an enum member, or ``None`` if invalid."""
        return cast("T | None", self.enum.quantum().decode(self.enum, i))

    def apply_phase_if_eq(self, other: "QuantumEnum[T]", gamma: float) -> None:
        """Apply phase ``gamma`` if ``self`` and ``other`` hold the same enum member."""
        self.enum.quantum().apply_phase_if_eq(self, other, gamma)

    def feasible_superposition(self) -> None:
        r"""Bring ``self`` from $\ket{0}$ into the equal superposition of all enum members.

        Unlike applying ``h`` to every qubit, only bit strings that decode to a
        member get a nonzero amplitude.

        >>> from qrisp import QuantumEnum, EnumEncoding
        >>> from enum import auto
        >>> class Color(EnumEncoding.OneHot):
        ...     RED = auto()
        ...     GREEN = auto()
        ...     BLUE = auto()
        >>> q_color = QuantumEnum[Color]()
        >>> q_color.feasible_superposition()
        >>> sorted(member.name for member in q_color.get_measurement())  # doctest: +ELLIPSIS
        [...'BLUE', 'GREEN', 'RED']
        """
        self.enum.quantum().feasible_superposition(self.enum, self)

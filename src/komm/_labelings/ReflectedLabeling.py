import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.bit_operations import bits_to_int, int_to_bits
from .._util.decorators import cache
from .._util.validators import (
    validate_binary_array,
    validate_integer_array,
    validate_positive_integer,
)
from ..types import Array2D


class ReflectedLabeling(abc.Labeling):
    r"""
    Reflected (Gray) binary labeling. It is a [binary labeling](/ref/Labeling) in which integer $i \in [0 : 2^m)$ is mapped to its Gray code representation, that is, the base-$2$ representation (MSB-first) of $i \oplus \lfloor i / 2 \rfloor$, where $\oplus$ denotes the bitwise XOR. For more details, see <cite>AA11, Sec. II-B</cite>.

    Parameters:
        num_bits: The number $m$ of bits of each label. Must satisfy $m \geq 1$.
    """

    def __init__(self, num_bits: int, _pre_cache: bool = True) -> None:
        self._num_bits = validate_positive_integer(num_bits)
        if _pre_cache:
            self.matrix

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self._num_bits})"

    @property
    @cache
    def matrix(self) -> Array2D[np.integer]:
        r"""
        Examples:
            >>> labeling = komm.ReflectedLabeling(3)
            >>> labeling.matrix
            array([[0, 0, 0],
                   [0, 0, 1],
                   [0, 1, 1],
                   [0, 1, 0],
                   [1, 1, 0],
                   [1, 1, 1],
                   [1, 0, 1],
                   [1, 0, 0]])
        """
        m = self._num_bits
        ints = np.arange(1 << m)
        gray = ints ^ (ints >> 1)
        return int_to_bits(gray, width=m, bit_order="MSB-first").reshape(-1, m)

    @property
    def num_bits(self) -> int:
        r"""
        Examples:
            >>> labeling = komm.ReflectedLabeling(3)
            >>> labeling.num_bits
            3
        """
        return self._num_bits

    @property
    def cardinality(self) -> int:
        r"""
        Examples:
            >>> labeling = komm.ReflectedLabeling(3)
            >>> labeling.cardinality
            8
        """
        m = self._num_bits
        return 2**m

    @property
    @cache
    def inverse_mapping(self) -> dict[tuple[int, ...], int]:
        r"""
        Examples:
            >>> labeling = komm.ReflectedLabeling(3)
            >>> labeling.inverse_mapping
            {(0, 0, 0): 0,
             (0, 0, 1): 1,
             (0, 1, 1): 2,
             (0, 1, 0): 3,
             (1, 1, 0): 4,
             (1, 1, 1): 5,
             (1, 0, 1): 6,
             (1, 0, 0): 7}
        """
        return super().inverse_mapping

    def indices_to_bits(self, indices: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> labeling = komm.ReflectedLabeling(3)
            >>> labeling.indices_to_bits([5, 0])
            array([1, 1, 1, 0, 0, 0])
            >>> labeling.indices_to_bits([[5, 0], [7, 7]])
            array([[1, 1, 1, 0, 0, 0],
                   [1, 0, 0, 1, 0, 0]])
        """
        m = self._num_bits
        indices = validate_integer_array(indices, low=0, high=2**m)
        gray = indices ^ indices >> 1
        return int_to_bits(gray, width=m, bit_order="MSB-first")

    def bits_to_indices(self, bits: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> labeling = komm.ReflectedLabeling(3)
            >>> labeling.bits_to_indices([1, 1, 1, 0, 0, 0])
            array([5, 0])
            >>> labeling.bits_to_indices([[1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0]])
            array([[5, 0],
                   [7, 7]])
        """
        m = self._num_bits
        bits = validate_binary_array(bits)
        nat_indices = bits_to_int(bits, width=m, bit_order="MSB-first")
        indices = np.zeros_like(nat_indices)
        for shift in range(m):
            indices ^= nat_indices >> shift
        return indices

    def marginalize(self, metrics: npt.ArrayLike) -> npt.NDArray[np.floating]:
        r"""
        Examples:
            >>> labeling = komm.ReflectedLabeling(3)
            >>> labeling.marginalize([0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.1, 0.1])
            array([-0.40546511, -0.40546511, -0.40546511])
        """
        return super().marginalize(metrics)

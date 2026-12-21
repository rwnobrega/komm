from functools import cache, cached_property
from math import log2

import numpy as np
import numpy.typing as npt

from .._util.matrices import rank
from .._util.progress import tqdm_iter
from .._util.validators import validate_binary_array
from ..types import Array1D, Array2D


class Codebook:
    r"""
    General binary codebook. A *codebook* of *length* $n$ and *size* $M$ is a set of $M$ distinct words in $\mathbb{B}^n$, called *codewords*. It need not be [linear](./#is_linear) and, unlike a [block code](/ref/BlockCode), it has no encoding mapping. For more details, see <cite>MS77, Ch. 2</cite>.

    Parameters:
        codewords: The codewords of the codebook. Must be an $M \times n$ binary matrix whose rows are all distinct, with $M \geq 2$.

    Examples:
        >>> code = komm.Codebook([
        ...     [0, 0, 0, 0, 0],
        ...     [1, 1, 1, 0, 0],
        ...     [0, 0, 1, 1, 1],
        ... ])
    """

    def __init__(self, codewords: npt.ArrayLike) -> None:
        codewords = validate_binary_array(codewords, ndim=2)
        M = len(codewords)
        if not M >= 2:
            raise ValueError(f"'codewords' must have at least 2 rows (got {M})")
        if not len(np.unique(codewords, axis=0)) == M:
            raise ValueError("rows of 'codewords' must be distinct")
        self._codewords = codewords

    def __repr__(self) -> str:
        args = f"codewords={self._codewords.tolist()}"
        return f"{self.__class__.__name__}({args})"

    @cached_property
    def length(self) -> int:
        r"""
        The length $n$ of the codebook.

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.length
            5
        """
        return self._codewords.shape[1]

    @cached_property
    def size(self) -> int:
        r"""
        The size $M$ of the codebook. It is the number of codewords.

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.size
            3
        """
        return self._codewords.shape[0]

    @cached_property
    def rate(self) -> float:
        r"""
        The rate $R = (\log_2 M) / n$ of the codebook.

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.rate  # doctest: +FLOAT_CMP
            0.31699250014423125
        """
        return log2(self.size) / self.length

    def codewords(self) -> Array2D[np.integer]:
        r"""
        Returns the codewords of the codebook. This is an $M \times n$ matrix whose rows are the codewords, in the given order.

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.codewords()
            array([[0, 0, 0, 0, 0],
                   [1, 1, 1, 0, 0],
                   [0, 0, 1, 1, 1]])
        """
        return self._codewords

    @cache
    def is_linear(self) -> bool:
        r"""
        Returns whether the codebook is linear. A codebook is *linear* if the modulo-$2$ sum of any two codewords is also a codeword. In particular, a linear codebook contains the all-zero word.

        Examples:
            >>> code = komm.Codebook([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
            >>> code.is_linear()
            True

            >>> code = komm.Codebook([[0, 0, 0], [0, 1, 1], [1, 0, 1]])
            >>> code.is_linear()
            False
        """
        return 2 ** rank(self._codewords) == self.size

    @cached_property
    def _distance_counts(self) -> Array2D[np.integer]:
        # Row i: distances from codeword i
        C, M, n = self._codewords, self.size, self.length
        return np.array([
            np.bincount(np.count_nonzero(C != C[i], axis=1), minlength=n + 1)
            for i in tqdm_iter(range(M), "Computing codeword distances")
        ])

    @cache
    def is_distance_invariant(self) -> bool:
        r"""
        Returns whether the codebook is distance invariant. A codebook is *distance invariant* if the number of codewords at each Hamming distance from a codeword is the same for all codewords. Every [linear](./#is_linear) codebook is distance invariant, but the converse does not hold.

        Examples:
            >>> code = komm.Codebook([[0, 0, 0], [0, 1, 1], [1, 0, 1]])
            >>> code.is_distance_invariant()
            True

            >>> code = komm.Codebook([[0, 0, 0], [0, 0, 1], [1, 1, 1]])
            >>> code.is_distance_invariant()
            False
        """
        counts = self._distance_counts
        return bool(np.all(counts == counts[0]))

    @cache
    def codeword_distance_distribution(self) -> Array1D[np.floating]:
        r"""
        Returns the codeword distance distribution of the codebook. It is given by $A_0, A_1, \ldots, A_n$, in which $A_i$ is the number of codewords at Hamming distance $i$ from a codeword, averaged over all codewords. For a linear codebook, it is equal to the [codeword weight distribution](/ref/BlockCode#codeword_weight_distribution).

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.codeword_distance_distribution().round(2)
            array([1.  , 0.  , 0.  , 1.33, 0.67, 0.  ])
        """
        return np.mean(self._distance_counts, axis=0)

    @cache
    def minimum_distance(self) -> int:
        r"""
        Returns the minimum distance $d$ of the codebook. This is equal to the minimum Hamming distance between two distinct codewords.

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.minimum_distance()
            3
        """
        return int(np.flatnonzero(self.codeword_distance_distribution())[1])

    @cache
    def received_distance_distribution(self) -> Array1D[np.floating]:
        r"""
        Returns the received distance distribution of the codebook. It is given by $\alpha_0, \alpha_1, \ldots, \alpha_n$, in which $\alpha_i$ is the number of words in $\mathbb{B}^n$ at Hamming distance $i$ from the closest codeword, divided by $M$. For a linear codebook, it is equal to the [coset leader weight distribution](/ref/BlockCode#coset_leader_weight_distribution).

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.received_distance_distribution().round(2)
            array([1.  , 5.  , 4.33, 0.33, 0.  , 0.  ])
        """
        n = self.length
        distances = np.full((2,) * n, n, dtype=np.uint8)
        distances[tuple(self._codewords.T)] = 0
        # Keep or flip each bit
        for axis in tqdm_iter(range(n), "Computing received distances"):
            distances = np.minimum(distances, np.flip(distances, axis) + 1)
        return np.bincount(distances.ravel(), minlength=n + 1) / self.size

    @cache
    def packing_radius(self) -> int:
        r"""
        Returns the packing radius of the codebook. This is also called the *error-correcting capability* of the codebook, and is equal to $\lfloor (d - 1) / 2 \rfloor$.

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.packing_radius()
            1
        """
        return (self.minimum_distance() - 1) // 2

    @cache
    def covering_radius(self) -> int:
        r"""
        Returns the covering radius of the codebook. This is equal to the maximum Hamming distance from a word in $\mathbb{B}^n$ to the closest codeword.

        Examples:
            >>> code = komm.Codebook([
            ...     [0, 0, 0, 0, 0],
            ...     [1, 1, 1, 0, 0],
            ...     [0, 0, 1, 1, 1],
            ... ])
            >>> code.covering_radius()
            3
        """
        return int(np.flatnonzero(self.received_distance_distribution())[-1])

from functools import cached_property
from math import log2, prod

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.decorators import cache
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

    @staticmethod
    def is_equivalent(
        code1: "Codebook | abc.BlockCode", code2: "Codebook | abc.BlockCode"
    ) -> bool:
        r"""
        Returns whether two codebooks are equivalent. Two codebooks $\mathcal{C}\_1$ and $\mathcal{C}\_2$ of length $n$ are *equivalent* if there are a permutation $\pi$ of $[0 : n)$ and a word $w \in \mathbb{B}^n$ such that
        $$
            \mathcal{C}\_2 = \\{ (v_{\pi(0)}, v_{\pi(1)}, \ldots, v_{\pi(n-1)}) + w : v \in \mathcal{C}\_1 \\}.
        $$
        Two [linear](./#is_linear) codebooks are equivalent if and only if this holds with $w = 0$. Equivalent codebooks have the same [codeword distance distribution](./#codeword_distance_distribution) and [received distance distribution](./#received_distance_distribution), but the converse does not hold.

        This method also accepts [block codes](/ref/BlockCode), taken as their sets of codewords.

        Parameters:
            code1: The first codebook or block code.
            code2: The second codebook or block code.

        Returns:
            result: `True`, if the codebooks are equivalent; `False`, otherwise.

        Examples:
            >>> code1 = komm.Codebook([[0, 0, 0], [0, 1, 1], [1, 1, 0]])
            >>> code2 = komm.Codebook([[0, 0, 0], [1, 0, 1], [1, 1, 0]])
            >>> komm.Codebook.is_equivalent(code1, code2)  # Swap bits 0 and 1
            True

            >>> code1 = komm.Codebook([[0, 0, 0], [0, 1, 1], [1, 1, 0]])
            >>> code2 = komm.Codebook([[1, 0, 0], [1, 1, 1], [0, 1, 0]])
            >>> komm.Codebook.is_equivalent(code1, code2)  # Add [1, 0, 0]
            True

            >>> code1 = komm.Codebook([[0, 0, 0], [0, 1, 1], [1, 1, 0]])
            >>> code2 = komm.Codebook([[0, 0, 0], [0, 1, 1], [1, 1, 1]])
            >>> komm.Codebook.is_equivalent(code1, code2)
            False

            >>> code1, code2 = komm.HammingCode(3), komm.BCHCode(3, 3)
            >>> komm.Codebook.is_equivalent(code1, code2)
            True
        """
        words1, words2 = code1.codewords(), code2.codewords()
        if not words1.shape == words2.shape:
            return False
        M, n = words1.shape
        affine = 2 ** rank(words1 ^ words1[0]) == M
        if not (2 ** rank(words2 ^ words2[0]) == M) == affine:
            return False
        rows = np.zeros((2, M), dtype=int)
        cols = np.zeros((2, n), dtype=int)
        # An affine codebook needs a single translation
        return any(
            are_permuted(np.stack([words1 ^ words1[0], words2 ^ word]), rows, cols)
            for word in (words2[:1] if affine else words2)
        )


# Arrays below stack the two codebooks


def count_ones(
    words: npt.NDArray[np.integer], labels: npt.NDArray[np.integer]
) -> npt.NDArray[np.integer]:
    # Ones of each row per column label
    shape = (*words.shape[:2], int(labels.max()) + 1)
    s, i, j = np.nonzero(words)
    index = np.ravel_multi_index((s, i, labels[s, j]), shape)
    return np.bincount(index, minlength=prod(shape)).reshape(shape)


def relabel(keys: npt.NDArray[np.integer]) -> npt.NDArray[np.integer]:
    # Same key, same label
    _, labels = np.unique(keys.reshape(-1, keys.shape[-1]), axis=0, return_inverse=True)
    return labels.reshape(keys.shape[:-1])


def same_counts(labels: npt.NDArray[np.integer]) -> bool:
    return np.array_equal(np.sort(labels[0]), np.sort(labels[1]))


def refine(
    words: npt.NDArray[np.integer],
    rows: npt.NDArray[np.integer],
    cols: npt.NDArray[np.integer],
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]] | None:
    # Split rows and columns until stable
    while True:
        before = rows.max() + cols.max()
        rows = relabel(np.dstack([rows, count_ones(words, cols)]))
        cols = relabel(np.dstack([cols, count_ones(words.transpose(0, 2, 1), rows)]))
        if not (same_counts(rows) and same_counts(cols)):
            return None
        if rows.max() + cols.max() == before:
            return rows, cols


def are_permuted(
    words: npt.NDArray[np.integer],
    rows: npt.NDArray[np.integer],
    cols: npt.NDArray[np.integer],
) -> bool:
    refined = refine(words, rows, cols)
    if refined is None:
        return False
    rows, cols = refined
    # Match columns in order of label
    perm = np.empty_like(cols[0])
    perm[np.argsort(cols[0], kind="stable")] = np.argsort(cols[1], kind="stable")
    if np.array_equal(
        np.unique(words[0], axis=0), np.unique(words[1][:, perm], axis=0)
    ):
        return True  # Always, if labels are distinct
    # Fix a column of the largest class
    sizes = np.bincount(cols[0])
    label = np.argmax(sizes)
    cols = cols.copy()
    cols[0, np.flatnonzero(cols[0] == label)[0]] = len(sizes)
    for i in np.flatnonzero(cols[1] == label):
        fixed = cols.copy()
        fixed[1, i] = len(sizes)
        if are_permuted(words, rows, fixed):
            return True
    return False

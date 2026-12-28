from functools import cached_property
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from .. import abc
from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._util.bit_operations import from_binary, to_binary
from .._util.validators import (
    validate_choice,
    validate_integer,
    validate_positive_integer,
)
from ..types import Array1D


class WalshHadamardSequence(abc.BinarySequence):
    r"""
    Walsh–Hadamard sequence. The Walsh–Hadamard sequence of *length* $L$ and *index* $i \in [0 : L)$ is a [binary sequence](/ref/BinarySequence) given by the $i$-th row of $H_L$, $H_L^{\mathrm{d}}$, or $H_L^{\mathrm{s}}$, for natural, dyadic, or sequency *ordering*, respectively. These are $L \times L$ matrices with the same rows, in different orders. The rows are mutually [orthogonal](./#cyclic_cross_correlation).

    In *natural ordering* (also known as *Hadamard ordering*), the matrix $H_L$ is defined recursively by
    $$
        H_1 =
        \begin{bmatrix}
            +1
        \end{bmatrix}, \qquad
        H_{2^m} =
        \begin{bmatrix}
            H_{2^{m-1}} & H_{2^{m-1}} \\\\
            H_{2^{m-1}} & -H_{2^{m-1}}
        \end{bmatrix},
    $$
    for $m = 1, 2, \ldots$. This recursion is the *Sylvester construction* of Hadamard matrices. In *dyadic ordering* (also known as *Paley ordering*), the matrix $H_L^{\mathrm{d}}$ is obtained by applying the bit-reversal permutation to the rows of $H_L$. In *sequency ordering* (also known as *Walsh ordering*), the matrix $H_L^{\mathrm{s}}$ is obtained by applying the Gray-code permutation to the rows of $H_L^{\mathrm{d}}$; its row $i$ has exactly $i$ sign changes. For example, for $L = 8$,
    $$
        H_8 =
        \begin{bmatrix}
            +1 & +1 & +1 & +1 & +1 & +1 & +1 & +1 \\\\
            +1 & -1 & +1 & -1 & +1 & -1 & +1 & -1 \\\\
            +1 & +1 & -1 & -1 & +1 & +1 & -1 & -1 \\\\
            +1 & -1 & -1 & +1 & +1 & -1 & -1 & +1 \\\\
            +1 & +1 & +1 & +1 & -1 & -1 & -1 & -1 \\\\
            +1 & -1 & +1 & -1 & -1 & +1 & -1 & +1 \\\\
            +1 & +1 & -1 & -1 & -1 & -1 & +1 & +1 \\\\
            +1 & -1 & -1 & +1 & -1 & +1 & +1 & -1 \\\\
        \end{bmatrix},
    $$
    $$
        H_8^{\mathrm{d}} =
        \begin{bmatrix}
            +1 & +1 & +1 & +1 & +1 & +1 & +1 & +1 \\\\
            +1 & +1 & +1 & +1 & -1 & -1 & -1 & -1 \\\\
            +1 & +1 & -1 & -1 & +1 & +1 & -1 & -1 \\\\
            +1 & +1 & -1 & -1 & -1 & -1 & +1 & +1 \\\\
            +1 & -1 & +1 & -1 & +1 & -1 & +1 & -1 \\\\
            +1 & -1 & +1 & -1 & -1 & +1 & -1 & +1 \\\\
            +1 & -1 & -1 & +1 & +1 & -1 & -1 & +1 \\\\
            +1 & -1 & -1 & +1 & -1 & +1 & +1 & -1 \\\\
        \end{bmatrix},
    $$
    $$
        H_8^{\mathrm{s}} =
        \begin{bmatrix}
            +1 & +1 & +1 & +1 & +1 & +1 & +1 & +1 \\\\
            +1 & +1 & +1 & +1 & -1 & -1 & -1 & -1 \\\\
            +1 & +1 & -1 & -1 & -1 & -1 & +1 & +1 \\\\
            +1 & +1 & -1 & -1 & +1 & +1 & -1 & -1 \\\\
            +1 & -1 & -1 & +1 & +1 & -1 & -1 & +1 \\\\
            +1 & -1 & -1 & +1 & -1 & +1 & +1 & -1 \\\\
            +1 & -1 & +1 & -1 & -1 & +1 & -1 & +1 \\\\
            +1 & -1 & +1 & -1 & +1 & -1 & +1 & -1 \\\\
        \end{bmatrix}.
    $$

    For more details, see <cite>Gol05, Sec. 13.4.1</cite>, [Wikipedia: Hadamard matrix](https://en.wikipedia.org/wiki/Hadamard_matrix), and [Wikipedia: Walsh matrix](https://en.wikipedia.org/wiki/Walsh_matrix).

    Parameters:
        length: Length $L$ of the Walsh–Hadamard sequence. Must be a power of two.

        ordering: Ordering to be assumed. Should be one of `'natural'`, `'sequency'`, or `'dyadic'`. The default value is `'natural'`.

        index: Index of the Walsh–Hadamard sequence, with respect to the ordering assumed. Must be in the set $[0 : L)$. The default value is `0`.
    """

    def __init__(
        self,
        length: int,
        ordering: Literal["natural", "sequency", "dyadic"] = "natural",
        index: int = 0,
    ) -> None:
        length = validate_positive_integer(length)
        if length & (length - 1):
            raise ValueError("'length' must be a power of two")
        index = validate_integer(index, low=0, high=length, rule="0 <= index < length")
        ordering = validate_choice(ordering, ("natural", "sequency", "dyadic"))

        width = (length - 1).bit_length()
        if ordering == "natural":
            natural_index = index
        elif ordering == "sequency":
            index_gray = index ^ (index >> 1)
            natural_index = from_binary(to_binary(index_gray, width, "MSB-first"))
        elif ordering == "dyadic":
            natural_index = from_binary(to_binary(index, width, "MSB-first"))

        self.index = index
        self.ordering = ordering
        self._length = length
        self._natural_index = natural_index

    def __repr__(self) -> str:
        args = f"length={self.length}, ordering={self.ordering!r}, index={self.index}"
        return f"{self.__class__.__name__}({args})"

    @cached_property
    def bits(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> walsh_hadamard = komm.WalshHadamardSequence(8, index=6)
            >>> walsh_hadamard.bits
            array([0, 0, 1, 1, 1, 1, 0, 0])
        """
        # H[i, n] = (-1)^popcount(i & n)
        n = np.arange(self._length)
        return np.bitwise_count(self._natural_index & n).astype(int) % 2

    @cached_property
    def sequence(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> walsh_hadamard = komm.WalshHadamardSequence(8, "natural", index=6)
            >>> walsh_hadamard.sequence
            array([ 1,  1, -1, -1, -1, -1,  1,  1])

            >>> walsh_hadamard = komm.WalshHadamardSequence(8, "sequency", index=6)
            >>> walsh_hadamard.sequence
            array([ 1, -1,  1, -1, -1,  1, -1,  1])

            >>> walsh_hadamard = komm.WalshHadamardSequence(8, "dyadic", index=6)
            >>> walsh_hadamard.sequence
            array([ 1, -1, -1,  1,  1, -1, -1,  1])
        """
        return super().sequence

    @cached_property
    def length(self) -> int:
        r"""
        Examples:
            >>> walsh_hadamard = komm.WalshHadamardSequence(8, index=6)
            >>> walsh_hadamard.length
            8
        """
        return self._length

    def cyclic_cross_correlation(
        self,
        other: abc.Sequence[Any],
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        For two distinct Walsh–Hadamard sequences of the same length, it is zero at $\ell = 0$; that is, the sequences are orthogonal. At other shifts, its magnitude can be as large as $L$.

        Examples:
            >>> walsh_hadamard2 = komm.WalshHadamardSequence(8, index=2)
            >>> walsh_hadamard3 = komm.WalshHadamardSequence(8, index=3)
            >>> walsh_hadamard2.cyclic_cross_correlation(walsh_hadamard3)
            array([ 0,  8,  0, -8,  0,  8,  0, -8])
        """
        return super().cyclic_cross_correlation(other, shifts, normalized)

    def minimal_polynomial(self) -> BinaryPolynomial:
        r"""
        For Walsh–Hadamard sequences, it is given by
        $$
            p(X) = (X + 1)^{2^{\lfloor \log_2 i \rfloor} + 1},
        $$
        where $i \neq 0$ is the index of the sequence in natural ordering. For $i = 0$, it is given by $p(X) = 1$.

        Examples:
            >>> walsh_hadamard = komm.WalshHadamardSequence(8, index=6)
            >>> walsh_hadamard.minimal_polynomial()  # (X + 1)^5
            BinaryPolynomial(0b110011)
        """
        i = self._natural_index
        if i == 0:
            return BinaryPolynomial(1)
        return BinaryPolynomial(0b11) ** (2 ** (i.bit_length() - 1) + 1)

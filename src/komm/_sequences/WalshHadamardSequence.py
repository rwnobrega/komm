from typing import Literal

import numpy as np

from .._util.bit_operations import from_binary, to_binary
from .._util.validators import (
    validate_choice,
    validate_integer,
    validate_positive_integer,
)
from ..types import Array2D
from .BinarySequence import BinarySequence


class WalshHadamardSequence(BinarySequence):
    r"""
    Walsh–Hadamard sequence. The Walsh–Hadamard sequence of *length* $L$ and *index* $i \in [0 : L)$ is a [binary sequence](/ref/BinarySequence) given by the $i$-th row of $H_L$, $H_L^{\mathrm{d}}$, or $H_L^{\mathrm{s}}$, for natural, dyadic, or sequency *ordering*, respectively. These are $L \times L$ matrices with the same rows, in different orders.

    In *natural ordering* (also known as *Hadamard ordering*), the matrix $H_L$ is defined recursively by
    $$
        H_1 =
        \begin{bmatrix}
            +1
        \end{bmatrix}, \qquad
        H_{2^n} =
        \begin{bmatrix}
            H_{2^{n-1}} & H_{2^{n-1}} \\\\
            H_{2^{n-1}} & -H_{2^{n-1}}
        \end{bmatrix},
    $$
    for $n = 1, 2, \ldots$. In *dyadic ordering* (also known as *Paley ordering*), the matrix $H_L^{\mathrm{d}}$ is obtained by applying the bit-reversal permutation to the rows of $H_L$. In *sequency ordering* (also known as *Walsh ordering*), the matrix $H_L^{\mathrm{s}}$ is obtained by applying the Gray-code permutation to the rows of $H_L^{\mathrm{d}}$; its row $i$ has exactly $i$ sign changes. For example, for $L = 8$,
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
        \end{bmatrix}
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
        \end{bmatrix}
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
        \end{bmatrix}
    $$

    For more details, see <cite>Gol05, Sec. 13.4.1</cite>, [Wikipedia: Hadamard matrix](https://en.wikipedia.org/wiki/Hadamard_matrix), and [Wikipedia: Walsh matrix](https://en.wikipedia.org/wiki/Walsh_matrix).

    Parameters:
        length: Length $L$ of the Walsh–Hadamard sequence. Must be a power of two.

        ordering: Ordering to be assumed. Should be one of `'natural'`, `'sequency'`, or `'dyadic'`. The default value is `'natural'`.

        index: Index of the Walsh–Hadamard sequence, with respect to the ordering assumed. Must be in the set $[0 : L)$. The default value is `0`.

    Examples:
        >>> walsh_hadamard = komm.WalshHadamardSequence(8, ordering='natural', index=6)
        >>> walsh_hadamard.sequence
        array([ 1,  1, -1, -1, -1, -1,  1,  1])

        >>> walsh_hadamard = komm.WalshHadamardSequence(8, ordering='sequency', index=6)
        >>> walsh_hadamard.sequence
        array([ 1, -1,  1, -1, -1,  1, -1,  1])

        >>> walsh_hadamard = komm.WalshHadamardSequence(8, ordering='dyadic', index=6)
        >>> walsh_hadamard.sequence
        array([ 1, -1, -1,  1,  1, -1, -1,  1])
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
        super().__init__(hadamard_matrix(length)[natural_index] < 0)

    def __repr__(self) -> str:
        args = f"length={self.length}, ordering={self.ordering!r}, index={self.index}"
        return f"{self.__class__.__name__}({args})"


def hadamard_matrix(length: int) -> Array2D[np.integer]:
    h = np.array([[1]])
    g = np.array([[1, 1], [1, -1]])
    for _ in range(length.bit_length() - 1):
        h = np.kron(h, g).astype(int)
    return h

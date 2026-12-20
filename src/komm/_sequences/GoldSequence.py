from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import abc
from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._util.validators import validate_integer
from ..types import Array1D
from .LFSRSequence import LFSRSequence


class GoldSequence(abc.BinarySequence):
    r"""
    Gold sequence. Let $u[n]$ and $v[n]$ be the bits of two [LFSR sequences](/ref/LFSRSequence) that form a [preferred pair](/ref/LFSRSequence/#is_preferred_pair). The Gold sequence with *shift* $k \in [0 : L)$ is the [binary sequence](/ref/BinarySequence) with bits
    $$
        b[n] = u[n] \oplus v[(n - k) \bmod L], \quad n \in [0 : L),
    $$
    where $L = 2^m - 1$ is the length of the LFSR sequences.

    The $L$ Gold sequences of a preferred pair, together with the pair itself, form a family of $2^m + 1$ sequences with low [cyclic cross-correlation](./#cyclic_cross_correlation). For more details, see <cite>PS08, Sec. 12.2–5</cite>, <cite>Gol05, Sec. 13.4.1</cite>, and [Wikipedia: Gold code](https://en.wikipedia.org/wiki/Gold_code).

    Parameters:
        lfsr1: The first LFSR sequence, with bits $u[n]$.
        lfsr2: The second LFSR sequence, with bits $v[n]$.
        shift: The shift $k$. Must be in $[0 : L)$. The default value is `0`.

    **Tables:**

    - [Table of preferred pairs.](/tables/gold-sequences/#preferred-pairs)
    - [C/A codes of GPS.](/tables/gold-sequences/#gps)
    """

    def __init__(
        self,
        lfsr1: LFSRSequence,
        lfsr2: LFSRSequence,
        shift: int = 0,
    ) -> None:
        if not LFSRSequence.is_preferred_pair(lfsr1, lfsr2):
            raise ValueError("'lfsr1' and 'lfsr2' must form a preferred pair")
        self.lfsr1 = lfsr1
        self.lfsr2 = lfsr2
        self.shift = validate_integer(shift, low=0, high=lfsr1.length)

    def __repr__(self) -> str:
        args = ", ".join([
            f"lfsr1={self.lfsr1}",
            f"lfsr2={self.lfsr2}",
            f"shift={self.shift}",
        ])
        return f"{self.__class__.__name__}({args})"

    @cached_property
    def bits(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lfsr1 = komm.LFSRSequence(0b100101)
            >>> lfsr2 = komm.LFSRSequence(0b111101)
            >>> gold = komm.GoldSequence(lfsr1, lfsr2, shift=0)
            >>> gold.bits
            array([0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0,
                   1, 1, 1, 1, 1, 1, 0, 1, 0])
        """
        return self.lfsr1.bits ^ np.roll(self.lfsr2.bits, self.shift)

    @cached_property
    def sequence(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lfsr1 = komm.LFSRSequence(0b100101)
            >>> lfsr2 = komm.LFSRSequence(0b111101)
            >>> gold = komm.GoldSequence(lfsr1, lfsr2, shift=0)
            >>> gold.sequence
            array([ 1,  1,  1,  1,  1,  1,  1, -1, -1,  1, -1, -1, -1, -1,  1, -1, -1,
                    1, -1,  1,  1,  1, -1, -1, -1, -1, -1, -1,  1, -1,  1])
        """
        return super().sequence

    @cached_property
    def length(self) -> int:
        r"""
        For Gold sequences, it is given by $L = 2^m - 1$, where $m$ is the degree of the LFSR sequences.

        Examples:
            >>> lfsr1 = komm.LFSRSequence(0b100101)
            >>> lfsr2 = komm.LFSRSequence(0b111101)
            >>> gold = komm.GoldSequence(lfsr1, lfsr2, shift=0)
            >>> gold.length
            31
        """
        return self.lfsr1.length

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.integer | np.floating]:
        r"""
        For Gold sequences, it takes values in $\\{ -1, -1 \pm 2^{\lfloor (m + 2) / 2 \rfloor} \\}$ when $\ell$ is not a multiple of $L$.

        Examples:
            >>> lfsr1 = komm.LFSRSequence(0b100101)
            >>> lfsr2 = komm.LFSRSequence(0b111101)
            >>> gold = komm.GoldSequence(lfsr1, lfsr2, shift=0)
            >>> gold.cyclic_autocorrelation()
            array([31,  7,  7,  7, -1, -1, -9, -9, -9, -9, -9, -1, -1, -1,  7,  7,  7,
                    7, -1, -1, -1, -9, -9, -9, -9, -9, -1, -1,  7,  7,  7])
        """
        return super().cyclic_autocorrelation(shifts, normalized)

    def cyclic_cross_correlation(
        self,
        other: abc.Sequence[Any],
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        For two sequences of the same Gold family, it takes values in $\\{ -1, -1 \pm 2^{\lfloor (m + 2) / 2 \rfloor} \\}$.

        Examples:
            >>> lfsr1 = komm.LFSRSequence(0b100101)
            >>> lfsr2 = komm.LFSRSequence(0b111101)
            >>> gold0 = komm.GoldSequence(lfsr1, lfsr2, shift=0)
            >>> gold1 = komm.GoldSequence(lfsr1, lfsr2, shift=1)
            >>> np.unique(gold0.cyclic_cross_correlation(gold1))
            array([-9, -1,  7])
        """
        return super().cyclic_cross_correlation(other, shifts, normalized)

    def minimal_polynomial(self) -> BinaryPolynomial:
        r"""
        For Gold sequences, it is given by
        $$
            p(X) = p_1(X) \, p_2(X),
        $$
        where $p_1(X)$ and $p_2(X)$ are the feedback polynomials of the two LFSR sequences. For more details, see <cite>Hay04, Sec. 7.8</cite>.

        Examples:
            >>> lfsr1 = komm.LFSRSequence(0b100101)
            >>> lfsr2 = komm.LFSRSequence(0b111101)
            >>> gold = komm.GoldSequence(lfsr1, lfsr2, shift=0)
            >>> gold.minimal_polynomial()
            BinaryPolynomial(0b11101101001)
        """
        return self.lfsr1.feedback_polynomial * self.lfsr2.feedback_polynomial

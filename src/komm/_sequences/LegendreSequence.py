from functools import cached_property

import numpy as np
import numpy.typing as npt

from .. import abc
from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._algebra.Integers import prime_factors
from .._util.validators import validate_integer
from ..types import Array1D


class LegendreSequence(abc.BinarySequence):
    r"""
    Legendre sequence. The Legendre sequence of *length* $L$, where $L$ is an odd prime, is the [binary sequence](/ref/BinarySequence) with bits
    $$
        b[n] = \begin{cases}
            0, & \text{if $n$ is a square modulo $L$}, \\\\
            1, & \text{otherwise},
        \end{cases}
        \quad n \in [0 : L).
    $$
    That is, $x[0] = 1$ and $x[n] = \left( \frac{n}{L} \right)$ for $n \neq 0$, where $\left( \frac{n}{L} \right)$ is the *Legendre symbol*.

    If $L \equiv 3 \pmod 4$, its [cyclic autocorrelation](./#cyclic_autocorrelation) is $-1$ except at multiples of $L$, as in [maximum-length sequences](/ref/LFSRSequence/#is_maximum_length). In this case, the *Paley construction* gives a Hadamard matrix of order $L + 1$ from the shifts of the sequence <cite>MS77, Ch. 2, §3</cite>. For more details, see <cite>Ipa05, Sec. 6.9</cite>.

    Parameters:
        length: The length $L$ of the Legendre sequence. Must be an odd prime.
    """

    def __init__(self, length: int) -> None:
        length = validate_integer(length, low=3)
        if not prime_factors(length) == [length]:
            raise ValueError(f"'length' must be an odd prime (got {length})")
        self._length = length

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(length={self.length})"

    @cached_property
    def bits(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> legendre = komm.LegendreSequence(11)
            >>> legendre.bits
            array([0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1])
        """
        return legendre_sequence(self._length)

    @cached_property
    def sequence(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> legendre = komm.LegendreSequence(11)
            >>> legendre.sequence
            array([ 1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1])
        """
        return super().sequence

    @cached_property
    def length(self) -> int:
        r"""
        Examples:
            >>> legendre = komm.LegendreSequence(11)
            >>> legendre.length
            11
        """
        return self._length

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.integer | np.floating]:
        r"""
        For Legendre sequences with $L \equiv 3 \pmod 4$, it is given by
        $$
            \tilde{R}[\ell] = \begin{cases}
                L, & \ell \bmod L = 0, \\\\
                -1, & \text{otherwise}.
            \end{cases}
        $$
        For $L \equiv 1 \pmod 4$, it takes values in $\\{ -3, 1 \\}$ when $\ell$ is not a multiple of $L$.

        Examples:
            >>> legendre = komm.LegendreSequence(11)
            >>> legendre.cyclic_autocorrelation()
            array([11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1])

            >>> legendre = komm.LegendreSequence(13)
            >>> legendre.cyclic_autocorrelation()
            array([13,  1, -3,  1,  1, -3, -3, -3, -3,  1,  1, -3,  1])
        """
        return super().cyclic_autocorrelation(shifts, normalized)

    def minimal_polynomial(self) -> BinaryPolynomial:
        r"""
        For Legendre sequences, its degree is given by
        $$
            \deg p(X) = \begin{cases}
                (L - 1) / 2, & L \equiv 1 \pmod 8, \\\\
                L, & L \equiv 3 \pmod 8, \\\\
                L - 1, & L \equiv 5 \pmod 8, \\\\
                (L + 1) / 2, & L \equiv 7 \pmod 8.
            \end{cases}
        $$
        For more details, see <cite>Tur64</cite>.

        Examples:
            >>> legendre = komm.LegendreSequence(11)
            >>> legendre.minimal_polynomial()
            BinaryPolynomial(0b100000000001)

            >>> legendre = komm.LegendreSequence(23)
            >>> legendre.minimal_polynomial()
            BinaryPolynomial(0b1111100100101)
        """
        return super().minimal_polynomial()


def legendre_sequence(length: int) -> Array1D[np.integer]:
    bits = np.ones(length, dtype=int)
    bits[np.arange(length) ** 2 % length] = 0
    return bits

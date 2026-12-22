from functools import cached_property

import numpy as np
import numpy.typing as npt

from .. import abc
from .._algebra.BinaryPolynomial import BinaryPolynomial
from ..types import Array1D


class LFSRSequence(abc.BinarySequence):
    r"""
    Linear-feedback shift register (LFSR) sequence. It is a [binary sequence](/ref/BinarySequence) obtained from the output of an LFSR. The LFSR feedback taps are specified as a [binary polynomial](/ref/BinaryPolynomial) $p(X)$ of degree $m$, called the *feedback polynomial*. More specifically: if bit $i$ of the LFSR is tapped, for $i \in [1 : m]$, then the coefficient of $X^i$ in $p(X)$ is $1$; otherwise, it is $0$; moreover, the coefficient of $X^0$ in $p(X)$ is always $1$. For example, the feedback polynomial corresponding to the LFSR in the figure below is $p(X) = X^5 + X^2 + 1$, whose integer representation is `0b100101`.

    <figure markdown>
      ![Linear-feedback shift register example.](/fig/lfsr_5_2.svg)
    </figure>

    The start state of the machine is specified by the so-called *start state polynomial*. More specifically, the coefficient of $X^i$ in the start state polynomial is equal to the initial value of bit $i$ of the LFSR.

    The output of the LFSR is periodic, and this class takes exactly one period. The sequence is a [maximum-length sequence](./#is_maximum_length) if and only if $p(X)$ is primitive. For more details, see <cite>Gol67, Ch. III, Sec. 2</cite> and [Wikipedia: Linear-feedback shift register](https://en.wikipedia.org/wiki/Linear-feedback_shift_register).

    Parameters:
        feedback_polynomial: The feedback polynomial $p(X)$ of the LFSR, specified either as a [binary polynomial](/ref/BinaryPolynomial) or as an integer to be converted to the former. Must have degree $m \geq 1$ and constant term $1$.

        start_state_polynomial: The start state polynomial of the LFSR, specified either as a [binary polynomial](/ref/BinaryPolynomial) or as an integer to be converted to the former. Must be nonzero and have degree less than $m$. The default value is `0b1`.

    **Tables:**

    - [Tables of primitive polynomials.](/tables/primitive-polynomials)
    - [Table of preferred pairs.](/tables/gold-sequences/#preferred-pairs)
    """

    def __init__(
        self,
        feedback_polynomial: BinaryPolynomial | int,
        start_state_polynomial: BinaryPolynomial | int = 0b1,
    ) -> None:
        self.feedback_polynomial = BinaryPolynomial(feedback_polynomial)
        self.start_state_polynomial = BinaryPolynomial(start_state_polynomial)
        m = self.feedback_polynomial.degree
        if not m >= 1:
            raise ValueError(
                "'feedback_polynomial' must have degree at least 1"
                f" (got {self.feedback_polynomial})"
            )
        if not self.feedback_polynomial.value % 2 == 1:
            raise ValueError(
                "'feedback_polynomial' must have constant term 1"
                f" (got {self.feedback_polynomial})"
            )
        if not self.start_state_polynomial.value > 0:
            raise ValueError("'start_state_polynomial' must be nonzero")
        if not self.start_state_polynomial.degree < m:
            raise ValueError(
                f"'start_state_polynomial' must have degree less than {m}"
                f" (got {self.start_state_polynomial})"
            )

    def __repr__(self) -> str:
        args = (
            f"feedback_polynomial={self.feedback_polynomial}, "
            f"start_state_polynomial={self.start_state_polynomial}"
        )
        return f"{self.__class__.__name__}({args})"

    @cached_property
    def bits(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lfsr = komm.LFSRSequence(feedback_polynomial=0b100101)
            >>> lfsr.bits
            array([0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1,
                   0, 0, 1, 1, 0, 1, 0, 0, 1])

            >>> lfsr = komm.LFSRSequence(feedback_polynomial=0b10101)  # Not primitive
            >>> lfsr.bits
            array([0, 0, 0, 1, 0, 1])

            >>> lfsr = komm.LFSRSequence(0b10101, start_state_polynomial=0b110)
            >>> lfsr.bits
            array([0, 1, 1])
        """
        return lfsr_sequence(
            self.feedback_polynomial, self.start_state_polynomial, self.length
        )

    @cached_property
    def sequence(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lfsr = komm.LFSRSequence(0b100101)
            >>> lfsr.sequence
            array([ 1,  1,  1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1, -1,  1,  1,  1,
                   -1, -1, -1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1])
        """
        return super().sequence

    @cached_property
    def length(self) -> int:
        r"""
        For LFSR sequences, it is equal to the [order](/ref/BinaryPolynomial/#order) of the [minimal polynomial](./#minimal_polynomial). It is at most $2^m - 1$, with equality for [maximum-length sequences](./#is_maximum_length). Otherwise, it may also depend on the start state.

        Raises:
            NotImplementedError: If the minimal polynomial has an irreducible factor of degree greater than $128$.

        Examples:
            >>> lfsr = komm.LFSRSequence(0b100101)
            >>> lfsr.length
            31

            >>> lfsr = komm.LFSRSequence(0b10101)  # Not primitive
            >>> lfsr.length
            6

            >>> lfsr = komm.LFSRSequence(0b10101, start_state_polynomial=0b110)
            >>> lfsr.length
            3
        """
        return self.minimal_polynomial().order()

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.integer | np.floating]:
        r"""
        For [maximum-length sequences](./#is_maximum_length), it is given by
        $$
            \tilde{R}[\ell] = \begin{cases}
                L, & \ell = 0, \, \pm L, \, \pm 2L, \ldots, \\\\
                -1, & \text{otherwise}.
            \end{cases}
        $$

        Examples:
            >>> lfsr = komm.LFSRSequence(0b100101)
            >>> lfsr.cyclic_autocorrelation()
            array([31, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                   -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1])
        """
        return super().cyclic_autocorrelation(shifts, normalized)

    def minimal_polynomial(self) -> BinaryPolynomial:
        r"""
        For LFSR sequences, it is a divisor of the given feedback polynomial. For [maximum-length sequences](./#is_maximum_length), the two are equal.

        Examples:
            >>> lfsr = komm.LFSRSequence(0b100101)
            >>> lfsr.minimal_polynomial()
            BinaryPolynomial(0b100101)

            >>> lfsr = komm.LFSRSequence(0b10101, start_state_polynomial=0b110)
            >>> lfsr.minimal_polynomial()
            BinaryPolynomial(0b111)
        """
        # Generating function of the bits: g(X) / p(X)
        p = self.feedback_polynomial
        m = p.degree
        state = self.start_state_polynomial.reciprocal(width=m)
        g = (p * state) % BinaryPolynomial(1 << m)
        return p // BinaryPolynomial.gcd(p, g)

    def is_maximum_length(self) -> bool:
        r"""
        Returns whether the sequence is a maximum-length sequence (MLS). An LFSR sequence is a *maximum-length sequence* (or *m-sequence*) if its length is $L = 2^m - 1$, where $m$ is the degree of the feedback polynomial. For more details, see <cite>Gol67, Ch. III, Sec. 2.8</cite> and [Wikipedia: Maximum-length sequence](https://en.wikipedia.org/wiki/Maximum_length_sequence).

        Returns:
            result: `True`, if the sequence is a maximum-length sequence; `False`, otherwise.

        Examples:
            >>> lfsr = komm.LFSRSequence(0b10011)
            >>> lfsr.length
            15
            >>> lfsr.is_maximum_length()
            True

            >>> lfsr = komm.LFSRSequence(0b11111)
            >>> lfsr.length
            5
            >>> lfsr.is_maximum_length()
            False
        """
        return self.length == 2**self.feedback_polynomial.degree - 1

    @staticmethod
    def is_preferred_pair(lfsr1: "LFSRSequence", lfsr2: "LFSRSequence") -> bool:
        r"""
        Returns whether two LFSR sequences form a preferred pair. Two [maximum-length sequences](./#is_maximum_length) of the same degree $m$ form a *preferred pair* if their [cyclic cross-correlation](/ref/Sequence/#cyclic_cross_correlation) takes exactly the values $-1$ and $-1 \pm 2^{\lfloor (m + 2) / 2 \rfloor}$. There are no preferred pairs if $m$ is a multiple of $4$. For more details, see <cite>PS08, Sec. 12.2–5</cite>.

        Parameters:
            lfsr1: The first LFSR sequence.
            lfsr2: The second LFSR sequence.

        Returns:
            result: `True`, if the sequences form a preferred pair; `False`, otherwise.

        Examples:
            >>> lfsr1 = komm.LFSRSequence(0b100101)
            >>> lfsr2 = komm.LFSRSequence(0b111101)
            >>> np.unique(lfsr1.cyclic_cross_correlation(lfsr2))
            array([-9, -1,  7])
            >>> komm.LFSRSequence.is_preferred_pair(lfsr1, lfsr2)
            True

            >>> lfsr1 = komm.LFSRSequence(0b100101)
            >>> lfsr2 = komm.LFSRSequence(0b101001)
            >>> np.unique(lfsr1.cyclic_cross_correlation(lfsr2))
            array([-9, -5, -1,  3,  7, 11])
            >>> komm.LFSRSequence.is_preferred_pair(lfsr1, lfsr2)
            False
        """
        if not (lfsr1.is_maximum_length() and lfsr2.is_maximum_length()):
            return False
        if not lfsr1.length == lfsr2.length:
            return False
        m = lfsr1.feedback_polynomial.degree
        s = 2 ** ((m + 2) // 2)
        values = np.unique(lfsr1.cyclic_cross_correlation(lfsr2))
        return values.tolist() == [-1 - s, -1, -1 + s]


def lfsr_sequence(
    feedback_polynomial: BinaryPolynomial,
    start_state_polynomial: BinaryPolynomial,
    length: int,
) -> Array1D[np.integer]:
    m = feedback_polynomial.degree
    taps = (feedback_polynomial + BinaryPolynomial(1)).exponents()
    sequence = np.empty(max(length, m), dtype=int)
    sequence[:m] = start_state_polynomial.coefficients(width=m)[::-1]
    # Since p(X)^2 = p(X^2), tap positions can be doubled
    k, s = m, 1
    while k < length:
        if k >= 2 * m * s:
            s *= 2
        stop = min(k + taps[0] * s, length)
        sequence[k:stop] = sum(sequence[k - s * i : stop - s * i] for i in taps) % 2
        k = stop
    return sequence[:length]

from functools import cached_property

import numpy as np
import numpy.typing as npt

from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._util.validators import validate_binary_array


class CyclicRedundancyCheck:
    r"""
    Cyclic redundancy check (CRC). It is an error-detecting code that appends $m$ parity bits to a message of any length $k$. It is characterized by its *generator polynomial* $g(X)$, a [binary polynomial](/ref/BinaryPolynomial) of degree $m$. The polynomial of the parity bits is given by
    $$
        b(X) = X^m u(X) \bmod g(X),
    $$
    where $u(X)$ is the polynomial of the message. Hence, the polynomial of the codeword, $v(X) = X^m u(X) + b(X)$, is a multiple of $g(X)$.

    In these polynomials, the first bit of the word is the coefficient of the highest degree term. For example, the message `[1, 1, 0, 1]` corresponds to $u(X) = X^3 + X^2 + 1$. This is the usual order for CRCs, and the opposite of that for [cyclic codes](/ref/CyclicCode).

    Many standards also use an *initial state* $I(X)$ and a *final XOR* $F(X)$, binary polynomials of degree less than $m$. The polynomial of the parity bits is then given by
    $$
        b(X) = \left[ \left( X^m u(X) + X^k I(X) \right) \bmod g(X) \right] + F(X).
    $$
    With $I(X) = 0$, the CRC does not detect zeros added before the codeword; with $F(X) = 0$, zeros added after it.

    A CRC detects all error bursts of length up to $m$. If the codeword length $n = k + m$ is at most the [order](/ref/BinaryPolynomial/#order) of $g(X)$, it detects all double errors. If $g(X)$ is a multiple of $X + 1$, it detects all errors of odd weight. For more details, see <cite>LC04, Sec. 5.10</cite> and [EC Zoo: Cyclic redundancy check code](https://errorcorrectionzoo.org/c/crc).

    Notes:
        - For $g(X) = X + 1$ and $I(X) = F(X) = 0$ it reduces to the [single parity-check code](/ref/SingleParityCheckCode).
        - For a fixed $k$ and $I(X) = F(X) = 0$ it is equivalent to a shortened [cyclic code](/ref/CyclicCode).

    Parameters:
        generator_polynomial: The generator polynomial $g(X)$ of the CRC, specified either as a [binary polynomial](/ref/BinaryPolynomial) or as an integer to be converted to the former. Must have degree $m \geq 1$ and constant term $1$.

        initial_state: The initial state $I(X)$ of the CRC, specified either as a [binary polynomial](/ref/BinaryPolynomial) or as an integer to be converted to the former. Must have degree less than $m$. The default value is `0b0`.

        final_xor: The final XOR $F(X)$ of the CRC, specified either as a [binary polynomial](/ref/BinaryPolynomial) or as an integer to be converted to the former. Must have degree less than $m$. The default value is `0b0`.

    **Tables:**

    - [Table of standard CRCs.](/tables/cyclic-redundancy-checks/#standard)
    - [CRCs for 5G.](/tables/cyclic-redundancy-checks/#5g)

    Examples:
        >>> crc32 = komm.CyclicRedundancyCheck(
        ...     0x104C11DB7, initial_state=0xFFFFFFFF, final_xor=0xFFFFFFFF
        ... )
        >>> u = komm.int_to_bits(list(b"123456789"), width=8, bit_order="LSB-first")
        >>> v = crc32.encode(u)
        >>> hex(komm.from_binary(v[-32:], bit_order="LSB-first"))
        '0xcbf43926'
    """

    def __init__(
        self,
        generator_polynomial: BinaryPolynomial | int,
        initial_state: BinaryPolynomial | int = 0b0,
        final_xor: BinaryPolynomial | int = 0b0,
    ) -> None:
        self.generator_polynomial = BinaryPolynomial(generator_polynomial)
        self.initial_state = BinaryPolynomial(initial_state)
        self.final_xor = BinaryPolynomial(final_xor)
        m = self.generator_polynomial.degree
        if not m >= 1:
            raise ValueError(
                "'generator_polynomial' must have degree at least 1"
                f" (got {self.generator_polynomial})"
            )
        if not self.generator_polynomial.value % 2 == 1:
            raise ValueError(
                "'generator_polynomial' must have constant term 1"
                f" (got {self.generator_polynomial})"
            )
        if not self.initial_state.degree < m:
            raise ValueError(
                f"'initial_state' must have degree less than {m}"
                f" (got {self.initial_state})"
            )
        if not self.final_xor.degree < m:
            raise ValueError(
                f"'final_xor' must have degree less than {m} (got {self.final_xor})"
            )

    def __repr__(self) -> str:
        args = (
            f"generator_polynomial={self.generator_polynomial}, "
            f"initial_state={self.initial_state}, "
            f"final_xor={self.final_xor}"
        )
        return f"{self.__class__.__name__}({args})"

    @cached_property
    def redundancy(self) -> int:
        r"""
        The redundancy $m$ of the CRC. It is the number of parity bits.

        Examples:
            >>> crc = komm.CyclicRedundancyCheck(0b1011)
            >>> crc.redundancy
            3
        """
        return self.generator_polynomial.degree

    def encode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Applies the encoding mapping $\Enc : \mathbb{B}^k \to \mathbb{B}^{k + m}$ of the CRC. This method takes one or more messages of the same length and returns their corresponding codewords, each of which is the message followed by its parity bits.

        Parameters:
            input: The message(s). Can be either a single message of length $k$, or a multidimensional array where the last dimension is $k$.

        Returns:
            output: The codeword(s). Has the same shape as the input, with the last dimension expanded from $k$ to $k + m$.

        Examples:
            >>> crc = komm.CyclicRedundancyCheck(0b1011)
            >>> crc.encode([1, 1, 0, 1])  # One message
            array([1, 1, 0, 1, 0, 0, 1])
            >>> crc.encode([[1, 1, 0, 1, 0],  # One per row
            ...             [0, 1, 1, 0, 1]])
            array([[1, 1, 0, 1, 0, 0, 1, 0],
                   [0, 1, 1, 0, 1, 0, 0, 1]])

            >>> crc = komm.CyclicRedundancyCheck(
            ...     0b1011, initial_state=0b111, final_xor=0b111
            ... )
            >>> crc.encode([1, 1, 0, 1])
            array([1, 1, 0, 1, 0, 1, 0])
        """
        u = validate_binary_array(input)
        k, m = u.shape[-1], self.redundancy
        v = np.zeros((*u.shape[:-1], k + m), dtype=int)
        v[..., :k] = u
        v[..., k:] = self.check(v)
        return v

    def check(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Applies the check mapping $\mathrm{Chk} : \mathbb{B}^n \to \mathbb{B}^m$ of the CRC. This method takes one or more received words of the same length and returns their corresponding syndromes. The polynomial of the syndrome is given by
        $$
            s(X) = \left[ \left( r(X) + X^{n - m} I(X) \right) \bmod g(X) \right] + F(X),
        $$
        where $r(X)$ is the polynomial of the received word. An error is detected if and only if the syndrome is nonzero.

        Parameters:
            input: The received word(s). Can be either a single word of length $n$, or a multidimensional array where the last dimension is $n$. Must satisfy $n \geq m$.

        Returns:
            output: The syndrome(s). Has the same shape as the input, with the last dimension contracted from $n$ to $m$.

        Examples:
            >>> crc = komm.CyclicRedundancyCheck(0b1011)
            >>> crc.check([1, 1, 0, 1, 0, 0, 1])  # No errors
            array([0, 0, 0])
            >>> crc.check([1, 1, 1, 1, 0, 0, 1])  # Third bit flipped
            array([1, 1, 0])
        """
        # One row per bit
        r = np.moveaxis(validate_binary_array(input), -1, 0).astype(int, order="C")
        n, m = len(r), self.redundancy
        if not n >= m:
            raise ValueError(
                f"last dimension of 'input' must be at least {m} (got {n})"
            )
        r[m - 1 - self.initial_state.exponents()] ^= 1
        taps = m - self.generator_polynomial.exponents()
        for i in range(n - m):  # Long division
            r[i + taps] ^= r[i]
        r[n - 1 - self.final_xor.exponents()] ^= 1
        return np.moveaxis(r[n - m :], 0, -1)

from functools import reduce
from math import lcm
from typing import Self, SupportsInt, TypeVar

import numpy as np
import numpy.typing as npt

from .._util.bit_operations import from_binary, to_binary
from .._util.validators import validate_integer
from ..types import Array1D
from . import domain, ring
from .Integers import mersenne_prime_factors, prime_factors

T = TypeVar("T", bound=ring.RingElement)


class BinaryPolynomial:
    r"""
    Binary polynomial. A *binary polynomial* is a polynomial whose coefficients are elements in the finite field $\mathbb{F}_2 = \\{ 0, 1 \\}$.

    The default constructor of the class expects the following:

    Parameters:
        value: A non-negative integer whose binary digits represent the coefficients of the polynomial—the leftmost bit standing for the highest degree term. For example, the binary polynomial $X^4 + X^3 + X$ is represented by the integer `0b11010` = `0o32` = `26`.

    Examples:
        >>> komm.BinaryPolynomial(0b11010)  # X^4 + X^3 + X
        BinaryPolynomial(0b11010)

    See also the class methods [`from_coefficients`](./#from_coefficients) and [`from_exponents`](./#from_exponents) for alternative ways to construct a binary polynomial.

    <h2>Algebraic structure</h2>

    The binary polynomials form an *Euclidean domain*. The following operations are supported: addition (`+`), subtraction (`-`), multiplication (`*`), euclidean division (`//`), modulo (`%`), and exponentiation (`**`).

    Examples:
        >>> poly1 = komm.BinaryPolynomial(0b10111)  # X^4 + X^2 + X + 1
        >>> poly2 = komm.BinaryPolynomial(0b101)  # X^2 + 1
        >>> poly1 + poly2  # X^4 + X
        BinaryPolynomial(0b10010)
        >>> poly1 - poly2  # X^4 + X
        BinaryPolynomial(0b10010)
        >>> poly1 * poly2  # X^6 + X^3 + X + 1
        BinaryPolynomial(0b1001011)
        >>> poly1 // poly2  # X^2
        BinaryPolynomial(0b100)
        >>> poly1 % poly2  # X + 1
        BinaryPolynomial(0b11)
        >>> poly1 ** 2  # X^8 + X^4 + X^2 + 1
        BinaryPolynomial(0b100010101)
    """

    def __init__(self, value: SupportsInt) -> None:
        self.value = int(value)
        if not self.value >= 0:
            raise ValueError(
                f"'value' must be a non-negative integer (got {self.value})"
            )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.value:#b})"

    def __str__(self) -> str:
        return bin(self.value)

    def __int__(self) -> int:
        return self.value

    def __hash__(self) -> int:
        return self.value

    @property
    def ambient(self):
        return BinaryPolynomials()

    @classmethod
    def from_coefficients(cls, coefficients: npt.ArrayLike) -> Self:
        r"""
        Constructs a binary polynomial from its coefficients.

        Parameters:
            coefficients: The coefficients of the binary polynomial—the $i$-th element of the array standing for the coefficient of $X^i$. For example, `[0, 1, 0, 1, 1]` represents the binary polynomial $X^4 + X^3 + X$.

        Examples:
            >>> komm.BinaryPolynomial.from_coefficients([0, 1, 0, 1, 1])  # X^4 + X^3 + X
            BinaryPolynomial(0b11010)
        """
        coefficients = np.asarray(coefficients, dtype=int)
        return cls(from_binary(coefficients))

    @classmethod
    def from_exponents(cls, exponents: npt.ArrayLike) -> Self:
        r"""
        Constructs a binary polynomial from its exponents.

        Parameters:
            exponents: The exponents of the nonzero terms of the binary polynomial. For example, `[1, 3, 4]` represents the binary polynomial $X^4 + X^3 + X$.

        Examples:
            >>> komm.BinaryPolynomial.from_exponents([1, 3, 4])  # X^4 + X^3 + X
            BinaryPolynomial(0b11010)
        """
        exponents = np.asarray(exponents, dtype=int)
        return cls(from_binary(np.bincount(exponents)))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, int):
            return self.value == other
        if isinstance(other, self.__class__):
            return self.value == other.value
        return NotImplemented

    def __lshift__(self, n: int) -> Self:
        return self.__class__(self.value << n)

    def __rshift__(self, n: int) -> Self:
        return self.__class__(self.value >> n)

    def __add__(self, other: Self) -> Self:
        return self.__class__(self.value ^ other.value)

    def __sub__(self, other: Self) -> Self:
        return self.__class__(self.value ^ other.value)

    def __neg__(self) -> Self:
        return self

    def __mul__(self, other: Self) -> Self:
        value = 0
        a, b = self.value, other.value
        while b:
            if b & 1:
                value ^= a
            a <<= 1
            b >>= 1
        return self.__class__(value)

    def __rmul__(self, other: int) -> Self:
        if other % 2 == 0:
            return self.__class__(0)
        else:
            return self

    def __pow__(self, exponent: int) -> Self:
        return ring.power(self, exponent)

    def __divmod__(self, den: Self) -> tuple[Self, Self]:
        if den.value == 0:
            raise ZeroDivisionError("division by zero polynomial")
        div, mod = 0, self.value
        d = mod.bit_length() - den.value.bit_length()
        while d >= 0:
            div ^= 1 << d
            mod ^= den.value << d
            d = mod.bit_length() - den.value.bit_length()
        return self.__class__(div), self.__class__(mod)

    def __floordiv__(self, other: Self) -> Self:
        return self.__divmod__(other)[0]

    def __mod__(self, other: Self) -> Self:
        return self.__divmod__(other)[1]

    @property
    def degree(self) -> int:
        r"""
        The degree of the binary polynomial.

        Examples:
            >>> poly = komm.BinaryPolynomial(0b11010)  # X^4 + X^3 + X
            >>> poly.degree
            4
        """
        return self.value.bit_length() - 1

    def coefficients(self, width: int | None = None) -> Array1D[np.integer]:
        r"""
        Returns the coefficients of the binary polynomial.

        Parameters:
            width: If this parameter is specified, the output will be filled with zeros on the right so that its length will be the specified value. Must be greater than the degree of the polynomial.

        Returns:
            coefficients: Coefficients of the binary polynomial. The $i$-th element of the array stands for the coefficient of $X^i$.

        Examples:
            >>> poly = komm.BinaryPolynomial(0b11010)  # X^4 + X^3 + X
            >>> poly.coefficients()
            array([0, 1, 0, 1, 1])
            >>> poly.coefficients(width=8)
            array([0, 1, 0, 1, 1, 0, 0, 0])
        """
        if width is None:
            width = max(self.degree + 1, 1)
        width = validate_integer(width)
        if not width > self.degree:
            raise ValueError(f"'width' must be greater than the degree (got {width})")
        return np.array(to_binary(self.value, width), dtype=int)

    def exponents(self) -> Array1D[np.integer]:
        r"""
        Returns the exponents of the binary polynomial.

        Returns:
            exponents: Exponents of the nonzero terms of the binary polynomial. The exponents are returned in ascending order.

        Examples:
            >>> poly = komm.BinaryPolynomial(0b11010)  # X^4 + X^3 + X
            >>> poly.exponents()
            array([1, 3, 4])
        """
        return np.flatnonzero(self.coefficients())

    def reciprocal(self, width: int | None = None) -> Self:
        r"""
        Returns the reciprocal (reflexion) of the binary polynomial. The reciprocal of a binary polynomial is the polynomial with the coefficients in reversed order, that is, the coefficient of $X^i$ becomes the coefficient of $X^{n-i}$, where $n$ is the degree of the polynomial, or $w - 1$ if a width $w$ is specified.

        Parameters:
            width: The number $w$ of coefficients to reverse. Must be greater than the degree of the polynomial. The default value is the degree plus one.

        Returns:
            result (BinaryPolynomial): The binary polynomial with the reversed coefficients.

        Examples:
            >>> poly = komm.BinaryPolynomial(0b11010)  # X^4 + X^3 + X
            >>> poly.reciprocal()  # X^3 + X + 1
            BinaryPolynomial(0b1011)
            >>> poly.reciprocal(width=8)  # X^6 + X^4 + X^3
            BinaryPolynomial(0b1011000)
        """
        return self.__class__(from_binary(self.coefficients(width)[::-1]))

    def evaluate(self, point: T) -> T:
        r"""
        Evaluates the binary polynomial at a given point. Uses Horner's method.

        Parameters:
            point (RingElement): The point at which the polynomial is evaluated. It must be an element of a ring in which multiplication by integers is defined.

        Returns:
            result (RingElement): The result of evaluating the binary polynomial at `point`. It has the same type as `point`.

        Examples:
            >>> poly = komm.BinaryPolynomial(0b11010)  # X^4 + X^3 + X
            >>> poly.evaluate(komm.Integer(7))  # same as 7**4 + 7**3 + 7
            Integer(2751)
        """
        return ring.binary_horner(self.coefficients(), point)

    def is_irreducible(self) -> bool:
        r"""
        Returns whether the binary polynomial is irreducible. A binary polynomial is *irreducible* if it is not divisible by any other nonconstant binary polynomial of smaller degree.

        This method checks the irreducibility using [Rabin's irreducibility test](https://en.wikipedia.org/wiki/Factorization_of_polynomials_over_finite_fields#Rabin's_test_of_irreducibility).

        Returns:
            result: `True`, if the binary polynomial is irreducible; `False`, otherwise.

        Examples:
            >>> komm.BinaryPolynomial(0b11011).is_irreducible()
            False
            >>> komm.BinaryPolynomial(0b11111).is_irreducible()
            True
            >>> komm.BinaryPolynomial(0b10011).is_irreducible()
            True
        """
        degree = self.degree
        if degree <= 0:  # p(X) = 0 or p(X) = 1
            return False
        X = BinaryPolynomial(0b10)  # The polynomial X
        for q in set(prime_factors(degree)):
            h = power_mod(X, 2 ** (degree // q), self) + X % self
            if BinaryPolynomial.gcd(self, h) != BinaryPolynomial(1):
                return False
        h = power_mod(X, 2**degree, self) + X % self
        return h == BinaryPolynomial(0)

    def is_primitive(self) -> bool:
        r"""
        Returns whether the binary polynomial is primitive. A binary polynomial of degree $m$ is *primitive* if it is irreducible and if the smallest positive integer $n$ such that the polynomial divides $X^n + 1$ is $n = 2^m - 1$.

        Returns:
            result: `True`, if the binary polynomial is primitive; `False`, otherwise.

        Raises:
            NotImplementedError: If the binary polynomial is irreducible and has degree greater than $128$.

        Examples:
            >>> komm.BinaryPolynomial(0b11011).is_primitive()
            False
            >>> komm.BinaryPolynomial(0b11111).is_primitive()
            False
            >>> komm.BinaryPolynomial(0b10011).is_primitive()
            True
        """
        if not self.is_irreducible():
            return False
        X = BinaryPolynomial(0b10)  # The polynomial X
        if self == X:
            return False
        order = 2**self.degree - 1
        for q in set(mersenne_prime_factors(self.degree)):
            if power_mod(X, order // q, self) == BinaryPolynomial(1):
                return False
        return True

    def order(self) -> int:
        r"""
        Returns the order of the binary polynomial. The *order* (or *period*, or *exponent*) of a binary polynomial with constant term $1$ is the smallest positive integer $n$ such that the polynomial divides $X^n + 1$.

        Returns:
            result: The order of the binary polynomial.

        Raises:
            ValueError: If the binary polynomial does not have constant term $1$.
            NotImplementedError: If the binary polynomial has an irreducible factor of degree greater than $128$.

        Examples:
            >>> poly = komm.BinaryPolynomial(0b10011)  # Primitive
            >>> poly.order()
            15

            >>> poly = komm.BinaryPolynomial(0b11111)  # Irreducible, not primitive
            >>> poly.order()
            5

            >>> poly = komm.BinaryPolynomial(0b11011)  # (X + 1)^2 (X^2 + X + 1)
            >>> poly.order()
            6
        """
        if not self.value % 2 == 1:
            raise ValueError(f"polynomial must have constant term 1 (got {self})")
        X = BinaryPolynomial(0b10)  # The polynomial X
        one = BinaryPolynomial(1)
        # Degrees and maximum multiplicity of irreducible factors
        degrees: list[int] = []
        max_multiplicity = 1
        rest, h, d = BinaryPolynomial(self), X, 0
        while rest.degree > 0:
            d += 1
            h = (h * h) % self  # X^(2^d)
            g = BinaryPolynomial.gcd(rest, h + X)
            multiplicity = 0
            while g != one:
                rest //= g
                g = BinaryPolynomial.gcd(rest, g)
                multiplicity += 1
            if multiplicity > 0:
                degrees.append(d)
                max_multiplicity = max(max_multiplicity, multiplicity)
        # An odd multiple of the order
        order = lcm(*(2**d - 1 for d in degrees))
        order <<= (max_multiplicity - 1).bit_length()
        for q in {q for d in degrees for q in mersenne_prime_factors(d)}:
            while order % q == 0 and power_mod(X, order // q, self) == one:
                order //= q
        return order

    @staticmethod
    def xgcd(
        poly1: "BinaryPolynomial", poly2: "BinaryPolynomial"
    ) -> "tuple[BinaryPolynomial, BinaryPolynomial, BinaryPolynomial]":
        r"""
        Returns the greatest common divisor (gcd) of two binary polynomials, together with their Bézout coefficients. If $d(X)$ is the gcd of $a(X)$ and $b(X)$, the *Bézout coefficients* are two binary polynomials $s(X)$ and $t(X)$ such that
        $$
            s(X) a(X) + t(X) b(X) = d(X).
        $$
        For more details, see [Wikipedia: Extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm).

        Of all such pairs, this method returns the one of lowest degree.

        Parameters:
            poly1: The first binary polynomial $a(X)$.
            poly2: The second binary polynomial $b(X)$.

        Returns:
            d: The greatest common divisor $d(X)$.
            s: The Bézout coefficient $s(X)$ of `poly1`.
            t: The Bézout coefficient $t(X)$ of `poly2`.

        Examples:
            >>> poly1 = komm.BinaryPolynomial(0b1001)  # (X + 1) (X^2 + X + 1)
            >>> poly2 = komm.BinaryPolynomial(0b11101)  # (X + 1) (X^3 + X + 1)
            >>> d, s, t = komm.BinaryPolynomial.xgcd(poly1, poly2)
            >>> d  # X + 1
            BinaryPolynomial(0b11)
            >>> s  # X^2
            BinaryPolynomial(0b100)
            >>> t  # X + 1
            BinaryPolynomial(0b11)
            >>> s * poly1 + t * poly2 == d
            True
        """
        return domain.xgcd(poly1, poly2)

    @staticmethod
    def gcd(*poly_list: "BinaryPolynomial") -> "BinaryPolynomial":
        r"""
        Returns the greatest common divisor (gcd) of the given binary polynomials, that is, the binary polynomial of highest degree that divides all of them.

        Parameters:
            *poly_list: The binary polynomials. At least one polynomial is required.

        Returns:
            result: The greatest common divisor.

        Examples:
            >>> poly1 = komm.BinaryPolynomial(0b1001)  # (X + 1) (X^2 + X + 1)
            >>> poly2 = komm.BinaryPolynomial(0b11101)  # (X + 1) (X^3 + X + 1)
            >>> komm.BinaryPolynomial.gcd(poly1, poly2)  # X + 1
            BinaryPolynomial(0b11)
        """
        return reduce(domain.gcd, poly_list)

    @staticmethod
    def lcm(*poly_list: "BinaryPolynomial") -> "BinaryPolynomial":
        r"""
        Returns the least common multiple (lcm) of the given binary polynomials, that is, the nonzero binary polynomial of lowest degree that is a multiple of all of them.

        Parameters:
            *poly_list: The binary polynomials. At least one polynomial is required.

        Returns:
            result: The least common multiple.

        Examples:
            >>> poly1 = komm.BinaryPolynomial(0b1001)  # (X + 1) (X^2 + X + 1)
            >>> poly2 = komm.BinaryPolynomial(0b11101)  # (X + 1) (X^3 + X + 1)
            >>> komm.BinaryPolynomial.lcm(poly1, poly2)  # X^6 + X^4 + X + 1
            BinaryPolynomial(0b1010011)
        """
        return reduce(domain.lcm, poly_list)


class BinaryPolynomials:
    def __call__(self, value: int) -> BinaryPolynomial:
        return BinaryPolynomial(value)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, self.__class__):
            return NotImplemented
        return True

    @property
    def zero(self) -> BinaryPolynomial:
        return BinaryPolynomial(0)

    @property
    def one(self) -> BinaryPolynomial:
        return BinaryPolynomial(1)


def default_primitive_polynomial(degree: int) -> BinaryPolynomial:
    # [LC04, Table 2.7, p. 42]
    if not 1 <= degree <= 24:
        raise ValueError("only degrees in the range [1 : 24] are implemented")
    return BinaryPolynomial(
        {
            1: 0b11,
            2: 0b111,
            3: 0b1011,
            4: 0b10011,
            5: 0b100101,
            6: 0b1000011,
            7: 0b10001001,
            8: 0b100011101,
            9: 0b1000010001,
            10: 0b10000001001,
            11: 0b100000000101,
            12: 0b1000001010011,
            13: 0b10000000011011,
            14: 0b100010001000011,
            15: 0b1000000000000011,
            16: 0b10001000000001011,
            17: 0b100000000000001001,
            18: 0b1000000000010000001,
            19: 0b10000000000000100111,
            20: 0b100000000000000001001,
            21: 0b1000000000000000000101,
            22: 0b10000000000000000000011,
            23: 0b100000000000000000100001,
            24: 0b1000000000000000010000111,
        }[degree]
    )


def power_mod(
    base: BinaryPolynomial, exponent: int, modulus: BinaryPolynomial
) -> BinaryPolynomial:
    # Computes (base ** exponent) % modulus using binary exponentiation.
    result = BinaryPolynomial(1)
    current = base
    while exponent > 0:
        if exponent & 1:
            result = (result * current) % modulus
        current = (current * current) % modulus
        exponent >>= 1
    return result

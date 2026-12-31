from itertools import permutations
from math import gcd
from re import escape

import numpy as np
import pytest

import komm
from komm._algebra.BinaryPolynomial import (
    BinaryPolynomials,
    default_primitive_polynomial,
)
from komm._algebra.domain import DomainElement
from komm._algebra.ring import Ring, RingElement


def test_binary_polynomial_protocol():
    assert isinstance(BinaryPolynomials, Ring)

    poly = komm.BinaryPolynomial(0b10100110111)
    assert isinstance(poly.ambient, BinaryPolynomials)
    assert isinstance(poly, RingElement)
    assert isinstance(poly, DomainElement)


def test_binary_polynomial_hash_and_equality():
    poly0 = komm.BinaryPolynomial(0b10100110111)
    poly1 = komm.BinaryPolynomial(0b10100110111)
    poly2 = komm.BinaryPolynomial(0b101001101110)
    assert poly0 == poly1
    assert poly0 != poly2
    assert hash(poly0) == hash(poly1)
    assert hash(poly0) != hash(poly2)
    assert poly0 == 0b10100110111
    assert poly0 != 0b101001101110
    assert poly0 != "0b10100110111"


def test_binary_polynomial_degree():
    assert komm.BinaryPolynomial(0b10100110111).degree == 10
    assert komm.BinaryPolynomial(0).degree == -1
    assert komm.BinaryPolynomial(1).degree == 0


def test_binary_polynomial_alternative_constructors():
    poly0 = komm.BinaryPolynomial(0b10100110111)
    poly1 = komm.BinaryPolynomial.from_coefficients([1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1])
    poly2 = komm.BinaryPolynomial.from_exponents([0, 1, 2, 4, 5, 8, 10])
    assert poly0 == poly1
    assert poly0 == poly2


def test_binary_polynomial_invalid_value():
    message = "'value' must be a non-negative integer (got -11)"
    with pytest.raises(ValueError, match=escape(message)):
        komm.BinaryPolynomial(-0b1011)


def test_binary_polynomial_coefficients_and_exponents():
    poly = komm.BinaryPolynomial(0b10100110111)
    assert np.array_equal(poly.coefficients(), [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1])
    assert np.array_equal(poly.exponents(), [0, 1, 2, 4, 5, 8, 10])

    poly = komm.BinaryPolynomial(0b1101)
    assert np.array_equal(poly.coefficients(width=6), [1, 0, 1, 1, 0, 0])

    zero = komm.BinaryPolynomial(0)
    assert np.array_equal(zero.coefficients(), [0])
    assert np.array_equal(zero.coefficients(width=0), [])
    assert np.array_equal(zero.exponents(), [])


@pytest.mark.parametrize("method", ["coefficients", "reciprocal"])
@pytest.mark.parametrize("width", [0, 3])
def test_binary_polynomial_short_width(method, width):
    poly = komm.BinaryPolynomial(0b1101)
    with pytest.raises(ValueError, match="'width' must be greater than the degree"):
        getattr(poly, method)(width)


def test_binary_polynomial_shifts():
    poly = komm.BinaryPolynomial(0b10100110111)
    assert poly >> 2 == komm.BinaryPolynomial(0b101001101)
    assert poly << 2 == komm.BinaryPolynomial(0b1010011011100)
    assert poly << 0 == poly
    assert poly >> 0 == poly

    # shifts that eliminate all terms
    assert poly >> poly.degree == komm.BinaryPolynomial(1)
    assert poly >> (poly.degree + 1) == komm.BinaryPolynomial(0)


def test_binary_polynomial_power():
    poly = komm.BinaryPolynomial(0b10100110111)
    with pytest.raises(ValueError, match="'exponent' must be a non-negative integer"):
        _ = poly ** (-1)
    with pytest.raises(TypeError, match=r"'exponent' must be an integer \(got float\)"):
        _ = poly**1.5  # type: ignore
    assert poly**0 == komm.BinaryPolynomial(1)
    assert poly**1 == komm.BinaryPolynomial(0b10100110111)
    assert poly**2 == komm.BinaryPolynomial(0b100010000010100010101)


def test_binary_polynomial_evaluation():
    poly = komm.BinaryPolynomial(0b10100110111)
    assert poly.evaluate(komm.Integer(0)) == komm.Integer(1)
    assert poly.evaluate(komm.Integer(2)) == komm.Integer(0b10100110111)
    assert poly.evaluate(komm.Integer(10)) == komm.Integer(10100110111)
    assert poly.evaluate(komm.Integer(16)) == komm.Integer(0x10100110111)

    # evaluation of zero polynomial
    zero_poly = komm.BinaryPolynomial(0)
    assert zero_poly.evaluate(komm.Integer(42)) == komm.Integer(0)

    # evaluation of constant polynomial
    one_poly = komm.BinaryPolynomial(1)
    assert one_poly.evaluate(komm.Integer(42)) == komm.Integer(1)


def test_binary_polynomial_reciprocal():
    poly = komm.BinaryPolynomial(0b10100110111)
    assert poly.reciprocal() == komm.BinaryPolynomial(0b11101100101)
    np.testing.assert_equal(
        poly.reciprocal().coefficients(),
        poly.coefficients()[::-1],
    )


def test_binary_polynomial_arithmetic():
    poly0 = komm.BinaryPolynomial(0b101011)
    poly1 = komm.BinaryPolynomial(0b10011101)
    assert poly0 + poly1 == komm.BinaryPolynomial(0b10110110)
    assert poly0 - poly1 == komm.BinaryPolynomial(0b10110110)
    assert poly0 * poly1 == komm.BinaryPolynomial(0b1011011101111)


def test_binary_polynomial_arithmetic_properties():
    poly = komm.BinaryPolynomial(0b1011)
    zero = komm.BinaryPolynomial(0)
    one = komm.BinaryPolynomial(1)

    assert poly + zero == poly
    assert poly * one == poly
    assert poly + poly == zero  # characteristic 2
    assert -poly == poly  # characteristic 2

    # commutativity
    poly1 = komm.BinaryPolynomial(0b101)
    poly2 = komm.BinaryPolynomial(0b111)
    assert poly1 + poly2 == poly2 + poly1
    assert poly1 * poly2 == poly2 * poly1


def test_binary_polynomial_division():
    poly_dividend = komm.BinaryPolynomial(0b1110011)
    poly_divisor = komm.BinaryPolynomial(0b1011)
    poly_quotient = komm.BinaryPolynomial(0b1100)
    poly_remainder = komm.BinaryPolynomial(0b111)
    assert poly_quotient * poly_divisor + poly_remainder == poly_dividend
    assert divmod(poly_dividend, poly_divisor) == (poly_quotient, poly_remainder)
    assert poly_dividend // poly_divisor == poly_quotient
    assert poly_dividend % poly_divisor == poly_remainder


def test_binary_polynomial_division_by_zero():
    poly = komm.BinaryPolynomial(0b1011)
    zero = komm.BinaryPolynomial(0)
    with pytest.raises(ZeroDivisionError, match="division by zero polynomial"):
        _ = divmod(poly, zero)
    with pytest.raises(ZeroDivisionError, match="division by zero polynomial"):
        _ = poly // zero
    with pytest.raises(ZeroDivisionError, match="division by zero polynomial"):
        _ = poly % zero


def test_binary_polynomial_division_properties():
    poly = komm.BinaryPolynomial(0b1011)
    assert poly // komm.BinaryPolynomial(1) == poly
    assert poly % komm.BinaryPolynomial(1) == komm.BinaryPolynomial(0)
    assert komm.BinaryPolynomial(0) // poly == komm.BinaryPolynomial(0)
    assert komm.BinaryPolynomial(0) % poly == komm.BinaryPolynomial(0)


def test_binary_polynomial_gcd_lcm():
    poly0 = komm.BinaryPolynomial(0b1101011)
    poly1 = komm.BinaryPolynomial(0b11011)
    poly_gcd = komm.BinaryPolynomial(0b111)
    poly_lcm = komm.BinaryPolynomial(0b111000111)
    assert komm.BinaryPolynomial.gcd(poly0, poly1) == poly_gcd
    assert komm.BinaryPolynomial.lcm(poly0, poly1) == poly_lcm


def test_binary_polynomial_gcd_lcm_multiple():
    poly1 = komm.BinaryPolynomial(0b1100)
    poly2 = komm.BinaryPolynomial(0b1010)
    poly3 = komm.BinaryPolynomial(0b1001)
    gcd = komm.BinaryPolynomial(0b11)
    lcm = komm.BinaryPolynomial(0b1101100)
    assert komm.BinaryPolynomial.gcd(poly1, poly2, poly3) == gcd
    assert komm.BinaryPolynomial.lcm(poly1, poly2, poly3) == lcm


def test_binary_polynomial_gcd_lcm_properties():
    poly = komm.BinaryPolynomial(0b1011)
    zero = komm.BinaryPolynomial(0)
    one = komm.BinaryPolynomial(1)
    assert komm.BinaryPolynomial.gcd(poly, zero) == poly
    assert komm.BinaryPolynomial.gcd(zero, poly) == poly
    assert komm.BinaryPolynomial.gcd(poly, one) == one
    assert komm.BinaryPolynomial.lcm(poly, zero) == zero


def test_binary_polynomial_xgcd():
    polys = [komm.BinaryPolynomial(value) for value in range(1, 64)]
    for poly1, poly2 in permutations(polys, 2):
        d, s, t = komm.BinaryPolynomial.xgcd(poly1, poly2)
        assert s * poly1 + t * poly2 == d  # Bézout's identity
        assert d == komm.BinaryPolynomial.gcd(poly1, poly2)
        # Lowest degree
        assert s == s % (poly2 // d)
        assert t == t % (poly1 // d)


def test_binary_polynomial_string_representations():
    poly = komm.BinaryPolynomial(0b101)
    assert str(poly) == "0b101"
    assert repr(poly) == "BinaryPolynomial(0b101)"


def test_binary_polynomial_rabin_irreducibility_test():
    # https://www.ece.unb.ca/tervo/ee4253/polyprime.shtml
    # https://oeis.org/A014580
    # fmt: off
    irreducible = [2, 3, 7, 11, 13, 19, 25, 31, 37, 41, 47, 55, 59, 61, 67, 73, 87, 91, 97, 103, 109, 115, 117, 131, 137, 143, 145, 157, 167, 171, 185, 191, 193, 203, 211, 213, 229, 239, 241, 247, 253, 283, 285, 299, 301, 313, 319, 333, 351, 355, 357, 361, 369, 375, 379, 391, 395, 397, 415, 419, 425, 433, 445, 451, 463, 471, 477, 487, 499, 501, 505]
    # fmt: on
    for value in range(513):
        assert komm.BinaryPolynomial(value).is_irreducible() == (value in irreducible)


def test_binary_polynomial_primitive_element():
    # https://www.ece.unb.ca/tervo/ee4253/polyprime.shtml
    # https://oeis.org/A091250
    # fmt: off
    primitive = [3, 7, 11, 13, 19, 25, 37, 41, 47, 55, 59, 61, 67, 91, 97, 103, 109, 115, 131, 137, 143, 145, 157, 167, 171, 185, 191, 193, 203, 211, 213, 229, 239, 241, 247, 253, 285, 299, 301, 333, 351, 355, 357, 361, 369, 391, 397, 425, 451, 463, 487, 501]
    # fmt: on
    for value in range(513):
        assert komm.BinaryPolynomial(value).is_primitive() == (value in primitive)


def test_binary_polynomial_count_by_degree():
    irreducible = {}
    for m in range(1, 14):
        polys = [komm.BinaryPolynomial(value) for value in range(2**m, 2 ** (m + 1))]
        irreducible[m] = sum(poly.is_irreducible() for poly in polys)
        primitive = sum(poly.is_primitive() for poly in polys)
        # Irreducible factors of X^(2^m) + X
        assert sum(d * irreducible[d] for d in irreducible if m % d == 0) == 2**m
        # Primitive elements of the field
        n = 2**m - 1
        assert m * primitive == sum(gcd(i, n) == 1 for i in range(n))


def test_binary_polynomial_is_primitive_high_degree():
    poly = komm.BinaryPolynomial.from_exponents([129, 5, 0])
    assert poly.is_irreducible()
    with pytest.raises(NotImplementedError, match="only degrees in the range"):
        poly.is_primitive()


def test_binary_polynomial_default_primitive_polynomial():
    for degree in range(1, 25):
        primitive_polynomial = default_primitive_polynomial(degree)
        assert primitive_polynomial.degree == degree
        assert primitive_polynomial.is_irreducible()
        assert primitive_polynomial.is_primitive()


def test_binary_polynomial_order():
    X = komm.BinaryPolynomial(0b10)
    for value in range(3, 1024, 2):
        poly = komm.BinaryPolynomial(value)
        power, n = X % poly, 1
        while power != 1:
            power, n = (power * X) % poly, n + 1
        assert poly.order() == n


def test_binary_polynomial_order_binomial():
    for n in range(1, 101):
        assert komm.BinaryPolynomial(2**n + 1).order() == n


def test_binary_polynomial_order_primitive():
    for value in range(3, 1024, 2):
        poly = komm.BinaryPolynomial(value)
        assert (poly.order() == 2**poly.degree - 1) == poly.is_primitive()


def test_binary_polynomial_order_constant():
    assert komm.BinaryPolynomial(1).order() == 1


@pytest.mark.parametrize("value", [0b0, 0b10, 0b110])
def test_binary_polynomial_order_invalid(value):
    with pytest.raises(ValueError, match="must have constant term 1"):
        komm.BinaryPolynomial(value).order()


def test_binary_polynomial_order_high_degree():
    poly = komm.BinaryPolynomial.from_exponents([129, 5, 0])
    with pytest.raises(NotImplementedError, match="only degrees in the range"):
        poly.order()

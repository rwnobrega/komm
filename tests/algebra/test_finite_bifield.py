import pytest

import komm
from komm._algebra.field import FieldElement
from komm._algebra.ring import Ring, RingElement


def test_finite_bifield_protocol():
    field = komm.FiniteBifield(4)
    assert isinstance(field, Ring)

    x = field(0b1011)
    assert isinstance(x.ambient, komm.FiniteBifield)
    assert isinstance(x, RingElement)
    assert isinstance(x, FieldElement)


def test_finite_bifield_constructor():
    field = komm.FiniteBifield(4)
    assert field.degree == 4
    assert field.modulus == komm.BinaryPolynomial(0b10011)  # default modulus

    field = komm.FiniteBifield(4, 0b11001)
    assert field.degree == 4
    assert field.modulus == komm.BinaryPolynomial(0b11001)


def test_finite_bifield_invalid_degree():
    with pytest.raises(ValueError, match="'degree' must be a positive integer"):
        komm.FiniteBifield(0)
    with pytest.raises(ValueError, match="'degree' must be a positive integer"):
        komm.FiniteBifield(-1)
    with pytest.raises(TypeError, match="'degree' must be an integer"):
        komm.FiniteBifield(2.0)  # type: ignore


def test_finite_bifield_invalid_modulus():
    komm.FiniteBifield(2, 0b111)  # OK  (irreducible and primitive)
    with pytest.raises(ValueError, match="'modulus' must have the same degree"):
        komm.FiniteBifield(3, 0b111)
    with pytest.raises(ValueError, match="'modulus' must be an irreducible polynomial"):
        komm.FiniteBifield(2, 0b101)
    with pytest.raises(ValueError, match="'modulus' must have the same degree"):
        komm.FiniteBifield(3, 0b101)  # also reducible

    komm.FiniteBifield(4, 0b11111)  # OK  (irreducible but not primitive)
    with pytest.raises(ValueError, match="'modulus' must have the same degree"):
        komm.FiniteBifield(3, 0b11111)
    with pytest.raises(ValueError, match="'modulus' must be an irreducible polynomial"):
        komm.FiniteBifield(4, 0b10001)
    with pytest.raises(ValueError, match="'modulus' must have the same degree"):
        komm.FiniteBifield(3, 0b10001)  # also reducible


def test_finite_bifield_hash():
    field1 = komm.FiniteBifield(4)
    field2 = komm.FiniteBifield(4)
    field3 = komm.FiniteBifield(4, 0b11001)
    assert hash(field1) == hash(field2)
    assert len({field1, field2, field3}) == 2


def test_finite_bifield_element_construction():
    field = komm.FiniteBifield(4)
    x1 = field(0b1011)
    x2 = field(komm.BinaryPolynomial(0b1011))
    assert x1 == x2


def test_finite_bifield_different_fields():
    field1 = komm.FiniteBifield(4)
    field2 = komm.FiniteBifield(4, 0b11001)
    x1 = field1(0b1011)
    x2 = field2(0b1011)
    assert x1 != x2
    with pytest.raises(ValueError, match="elements must belong to the same finite"):
        _ = x1 + x2
    with pytest.raises(ValueError, match="elements must belong to the same finite"):
        _ = x1 - x2
    with pytest.raises(ValueError, match="elements must belong to the same finite"):
        _ = x1 * x2
    with pytest.raises(ValueError, match="elements must belong to the same finite"):
        _ = x1 / x2


def test_finite_bifield_same_field():
    field1 = komm.FiniteBifield(4)
    field2 = komm.FiniteBifield(4)
    field3 = komm.FiniteBifield(4)
    x1 = field1(0b1011)
    x2 = field2(0b1011)
    assert x1 == x2
    assert x1 + x2 == field3(0b0)
    assert x1 - x2 == field3(0b0)
    assert x1 * x2 == field3(0b1001)
    assert x1 / x2 == field3(0b1)


@pytest.mark.parametrize("k", list(range(2, 8)))
def test_finite_bifield_properties(k):
    field = komm.FiniteBifield(k)
    assert field.characteristic == 2
    assert field.order == 2**k
    zero = field.zero
    one = field.one
    assert zero + zero == zero
    assert one * one == one
    assert zero * one == zero


@pytest.mark.parametrize("m", range(2, 8))
def test_finite_bifield_integer_multiplication(m):
    field = komm.FiniteBifield(m)
    for value in range(field.order):
        x = field(value)
        zero = field.zero
        assert 0 * x == zero
        assert 1 * x == x
        assert 2 * x == zero
        assert 3 * x == x
        assert 4 * x == zero
        assert 5 * x == x


@pytest.mark.parametrize("m", range(2, 8))
def test_finite_bifield_element_properties(m):
    field = komm.FiniteBifield(m)
    for value in range(field.order):
        x = field(value)
        zero = field.zero
        one = field.one
        assert x + zero == x
        assert x + x == zero
        assert x - x == zero
        assert x == -x
        assert x * zero == zero
        assert x * one == x


@pytest.mark.parametrize("m", range(2, 8))
def test_finite_bifield_element_field_properties(m, rng):
    field = komm.FiniteBifield(m)
    x = field(int(rng.integers(field.order)))
    y = field(int(rng.integers(field.order)))
    z = field(int(rng.integers(field.order)))

    # Associativity
    assert (x + y) + z == x + (y + z)
    assert (x * y) * z == x * (y * z)

    # Commutativity
    assert x + y == y + x
    assert x * y == y * x

    # Distributivity
    assert x * (y + z) == x * y + x * z

    # Frobenius automorphism in characteristic 2
    assert (x + y) ** 2 == x**2 + y**2


@pytest.mark.parametrize("m", range(2, 8))
def test_finite_bifield_division_and_inverse(m):
    field = komm.FiniteBifield(m)
    for value in range(field.order):
        x = field(value)
        if x != field.zero:
            assert field.zero / x == field.zero
            assert x / x == field.one
            assert x * x.inverse() == field.one
        else:
            with pytest.raises(ZeroDivisionError, match="element does not have a"):
                _ = x / x
            with pytest.raises(ZeroDivisionError, match="element does not have a"):
                _ = x.inverse()


@pytest.mark.parametrize("m", range(2, 8))
def test_finite_bifield_power(m):
    field = komm.FiniteBifield(m)
    for value in range(field.order):
        x = field(value)
        assert x**1 == x
        assert x**2 == x * x
        assert x**3 == x * x * x
        assert x**field.order == x
        if x != field.zero:
            assert x**0 == field.one
            assert x**-1 == x.inverse()
            assert x**-2 == (x * x).inverse()
            assert x ** (field.order - 1) == field.one
            for exponent in [1.5, -1.5]:
                with pytest.raises(TypeError, match="'exponent' must be an integer"):
                    _ = x**exponent  # type: ignore


@pytest.mark.parametrize("k", list(range(2, 8)))
def test_finite_bifield_logarithm(k):
    field = komm.FiniteBifield(k)
    alpha = field(0b10)
    for i in range(field.order - 1):
        assert (alpha**i).logarithm(alpha) == i


def test_finite_bifield_logarithm_invalid_base():
    field = komm.FiniteBifield(4)
    x = field(0b1011)
    with pytest.raises(ValueError, match="element is not a power of the base"):
        x.logarithm(field.zero)
    with pytest.raises(ValueError, match="element is not a power of the base"):
        x.logarithm(field.one)


@pytest.mark.parametrize("k", range(1, 25))
def test_finite_bifield_primitive_element_default_modulus(k):
    field = komm.FiniteBifield(k)
    assert field.primitive_element == (field.one if k == 1 else field(0b10))


@pytest.mark.parametrize(
    "k, modulus",
    [(4, 0b11111), (6, 0b1001001), (8, 0b100011011)],
)
def test_finite_bifield_primitive_element_non_primitive_modulus(k, modulus):
    field = komm.FiniteBifield(k, modulus)
    alpha = field.primitive_element
    assert alpha == field(0b11)
    assert len({alpha**i for i in range(field.order - 1)}) == field.order - 1


def test_finite_bifield_primitive_element_high_degree():
    modulus = komm.BinaryPolynomial.from_exponents([129, 5, 0])
    field = komm.FiniteBifield(129, modulus)
    with pytest.raises(NotImplementedError, match="only degrees in the range"):
        _ = field.primitive_element


def test_finite_bifield_LC_example_2_7():
    """
    Lin--Costello, Example 2.7, p. 46.
    """
    field = komm.FiniteBifield(4, 0b10011)
    alpha = field(0b10)
    one = field.one

    assert alpha**4 == one + alpha == field(0b0011)
    assert alpha**5 == alpha + alpha**2 == field(0b0110)
    assert alpha**6 == alpha**2 + alpha**3 == field(0b1100)
    assert (
        alpha**7
        == one + alpha + alpha**3
        == alpha**4 / alpha**12
        == alpha**12 / alpha**5
        == field(0b1011)
    )
    assert alpha**13 == alpha**5 + alpha**7 == field(0b1101)
    assert one + alpha**5 + alpha**10 == field.zero


def test_finite_bifield_LC_table_2_9():
    r"""
    Lin--Costello, Table 2.9,  p. 52.
    """
    field = komm.FiniteBifield(4, 0b10011)
    alpha = field(0b10)

    assert set(field.zero.conjugates()) == {field.zero}
    assert set(field.one.conjugates()) == {field.one}
    assert set(alpha.conjugates()) == {alpha, alpha**2, alpha**4, alpha**8}
    assert set((alpha**3).conjugates()) == {alpha**3, alpha**6, alpha**9, alpha**12}
    assert set((alpha**5).conjugates()) == {alpha**5, alpha**10}
    assert set((alpha**7).conjugates()) == {alpha**7, alpha**11, alpha**13, alpha**14}

    assert field.zero.minimal_polynomial() == komm.BinaryPolynomial(0b10)
    assert field.one.minimal_polynomial() == komm.BinaryPolynomial(0b11)
    assert alpha.minimal_polynomial() == komm.BinaryPolynomial(0b10011)
    assert (alpha**3).minimal_polynomial() == komm.BinaryPolynomial(0b11111)
    assert (alpha**5).minimal_polynomial() == komm.BinaryPolynomial(0b111)
    assert (alpha**7).minimal_polynomial() == komm.BinaryPolynomial(0b11001)


def test_finite_bifield_string_representation():
    field1 = komm.FiniteBifield(4)  # Default modulus
    assert repr(field1) == "FiniteBifield(4)"
    field2 = komm.FiniteBifield(4, 0b11001)  # Custom modulus
    assert repr(field2) == "FiniteBifield(4, modulus=0b11001)"
    field3 = komm.FiniteBifield(24)  # Last default modulus
    assert repr(field3) == "FiniteBifield(24)"
    field4 = komm.FiniteBifield(25, 0b10000000000000000000001001)  # No default modulus
    assert repr(field4) == "FiniteBifield(25, modulus=0b10000000000000000000001001)"


def test_finite_bifield_element_string_representation():
    field = komm.FiniteBifield(4)
    assert str(field.zero) == "0b0"
    assert str(field.one) == "0b1"
    x = field(0b1011)
    assert str(x) == "0b1011"
    assert repr(x) == "0b1011"


def test_finite_bifield_element_int():
    field = komm.FiniteBifield(4)
    for value in range(field.order):
        assert int(field(value)) == value

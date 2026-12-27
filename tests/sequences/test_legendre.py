from re import escape

import pytest

import komm

PRIMES = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]


def test_legendre_ipatov():
    # [Ipa05, Table 6.4]
    legendre = komm.LegendreSequence(7)
    assert legendre.sequence.tolist() == [1, 1, 1, -1, 1, -1, -1]


@pytest.mark.parametrize("length", PRIMES)
def test_legendre_euler_criterion(length):
    legendre = komm.LegendreSequence(length)
    symbols = [pow(n, (length - 1) // 2, length) for n in range(length)]
    assert legendre.bits.tolist() == [int(s == length - 1) for s in symbols]


@pytest.mark.parametrize("length", PRIMES)
def test_legendre_cyclic_acorr(length):
    acorr = komm.LegendreSequence(length).cyclic_autocorrelation()
    assert acorr[0] == length
    assert set(acorr[1:].tolist()) == ({-1} if length % 4 == 3 else {-3, 1})


@pytest.mark.parametrize("length", PRIMES)
def test_legendre_linear_complexity(length):
    # [Tur64, p. 116], with ℓ_0 = 0
    L = length
    expected = {
        1: (L - 1) // 2,
        3: L,
        5: L - 1,
        7: (L + 1) // 2,
    }
    poly = komm.LegendreSequence(L).minimal_polynomial()
    assert poly.degree == expected[L % 8]


def test_legendre_repr():
    assert repr(komm.LegendreSequence(11)) == "LegendreSequence(length=11)"


@pytest.mark.parametrize(
    "length, message",
    [
        (-7, "'length' must be at least 3 (got -7)"),
        (2, "'length' must be at least 3 (got 2)"),
        (4, "'length' must be an odd prime (got 4)"),
        (9, "'length' must be an odd prime (got 9)"),
        (15, "'length' must be an odd prime (got 15)"),
    ],
)
def test_legendre_invalid(length, message):
    with pytest.raises(ValueError, match=escape(message)):
        komm.LegendreSequence(length)


def test_legendre_not_integer():
    with pytest.raises(TypeError, match="'length' must be an integer"):
        komm.LegendreSequence(11.0)  # type: ignore

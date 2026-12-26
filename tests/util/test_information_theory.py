from math import log
from re import escape

import numpy as np
import pytest

import komm


def test_entropy_default_base():
    assert np.allclose(komm.entropy([0.5, 0.5]), 1.0)
    assert np.allclose(komm.entropy([1.0, 0.0]), 0.0)
    assert np.allclose(komm.entropy([0.25, 0.75]), 0.8112781245)
    assert np.allclose(komm.entropy([1 / 3, 1 / 3, 1 / 3]), 1.584962501)


def test_entropy_base_e():
    assert np.allclose(komm.entropy([0.5, 0.5], base="e"), 0.6931471806)
    assert np.allclose(komm.entropy([1.0, 0.0], base="e"), 0.0)
    assert np.allclose(komm.entropy([0.25, 0.75], base="e"), 0.5623351446)
    assert np.allclose(komm.entropy([1 / 3, 1 / 3, 1 / 3], base="e"), 1.098612289)


def test_entropy_base_3():
    assert np.allclose(komm.entropy([0.5, 0.5], base=3.0), 0.6309297536)
    assert np.allclose(komm.entropy([1.0, 0.0], base=3.0), 0.0)
    assert np.allclose(komm.entropy([0.25, 0.75], base=3.0), 0.5118595071)
    assert np.allclose(komm.entropy([1 / 3, 1 / 3, 1 / 3], base=3.0), 1.0)


def test_entropy_accepts_integer_base():
    komm.entropy([0.5, 0.5], base=2)
    komm.entropy([0.5, 0.5], base=3)
    komm.entropy([0.5, 0.5], base=10)


def test_entropy_invalid_pmf():
    with pytest.raises(ValueError, match="'pmf' must sum to 1.0"):
        komm.entropy([0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="'pmf' must sum to 1.0"):
        komm.entropy([0.5, 0.5, 0.5], base=3.0)
    with pytest.raises(ValueError, match="'pmf' must sum to 1.0"):
        komm.entropy([0.5, 0.5, 0.5], base="e")


@pytest.mark.parametrize(
    "invalid_base",
    [0.0, 0, -1.0, -1, -2.0, -2, 1.0, 1, "f", "2", ""],
)
def test_entropy_invalid_base(invalid_base):
    with pytest.raises(ValueError, match="'base' must be 'e' or"):
        komm.entropy([0.5, 0.5], base=invalid_base)


def test_relative_entropy_wikipedia():
    assert np.allclose(
        komm.relative_entropy(
            [9 / 25, 12 / 25, 4 / 25],
            [1 / 3, 1 / 3, 1 / 3],
            base="e",
        ),
        0.0852996,
    )
    assert np.allclose(
        komm.relative_entropy(
            [1 / 3, 1 / 3, 1 / 3],
            [9 / 25, 12 / 25, 4 / 25],
            base="e",
        ),
        0.097455,
    )


@pytest.mark.parametrize(
    "pmf, qmf, expected",
    [
        ([0.0, 1.0], [0.5, 0.5], 1.0),
        ([0.0, 1.0], [0.0, 1.0], 0.0),
        ([0.0, 0.25, 0.75], [0.2, 0.3, 0.5], 0.3729632741),
        ([0.5, 0.5], [0.0, 1.0], np.inf),
    ],
)
def test_relative_entropy_with_zero_in_pmf(pmf, qmf, expected):
    result = komm.relative_entropy(pmf, qmf)
    np.testing.assert_allclose(result, expected)


def test_relative_entropy_never_nan(rng):
    for _ in range(100):
        pmf = rng.random(5)
        qpm = rng.random(5)
        pmf[rng.integers(5)] = 0.0
        pmf /= pmf.sum()
        qpm /= qpm.sum()
        assert not np.isnan(komm.relative_entropy(pmf, qpm))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "base, expected",
    [(2.0, 536), (4.0, 268), ("e", 536 * log(2))],
)
def test_relative_entropy_tiny_probability(base, expected):
    result = komm.relative_entropy([0.5, 0.5], [1.0, 2.0**-1074], base=base)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "invalid_pmf, message",
    [
        ([0.5, 0.5, 0.5], "must sum to 1.0"),
        ([0.1, 0.1, 0.1], "must sum to 1.0"),
        ([0.5, -0.5, 1.0], "must be non-negative"),
    ],
)
def test_relative_entropy_invalid_pmf(invalid_pmf, message):
    valid_pmf = [0.25, 0.25, 0.5]
    with pytest.raises(ValueError, match=f"'pmf' {message}"):
        komm.relative_entropy(invalid_pmf, valid_pmf)
    with pytest.raises(ValueError, match=f"'qmf' {message}"):
        komm.relative_entropy(valid_pmf, invalid_pmf)


def test_relative_entropy_different_size():
    pmf1 = [0.25, 0.25, 0.5]
    pmf2 = [0.25, 0.75]
    komm.relative_entropy(pmf1, pmf1)
    komm.relative_entropy(pmf2, pmf2)
    with pytest.raises(ValueError, match="inputs must have the same shape"):
        komm.relative_entropy(pmf1, pmf2)
    with pytest.raises(ValueError, match="inputs must have the same shape"):
        komm.relative_entropy(pmf2, pmf1)


def test_relative_entropy_invalid_base():
    pmf1 = [0.25, 0.25, 0.5]
    pmf2 = [0.1, 0.1, 0.8]
    komm.relative_entropy(pmf1, pmf2, base=2.0)
    with pytest.raises(ValueError, match="'base' must be 'e' or"):
        komm.relative_entropy(pmf1, pmf2, base=0.0)
    with pytest.raises(ValueError, match="'base' must be 'e' or"):
        komm.relative_entropy(pmf1, pmf2, base=-1.0)
    with pytest.raises(ValueError, match="'base' must be 'e' or"):
        komm.relative_entropy(pmf1, pmf2, base="f")  # type: ignore


def test_binary_entropy():
    with pytest.raises(ValueError, match=r"'p' must be in \[0, 1\] \(got -1\)"):
        komm.binary_entropy(-1)
    with pytest.raises(ValueError, match=r"'p' must be in \[0, 1\] \(got 2\)"):
        komm.binary_entropy(2)
    for p in np.linspace(0, 0.5, 1000):
        np.testing.assert_allclose(
            komm.binary_entropy(p),
            komm.binary_entropy(1 - p),
        )


def test_binary_entropy_inv():
    with pytest.raises(ValueError, match=r"'h' must be in \[0, 1\] \(got -1\)"):
        komm.binary_entropy_inv(-1)
    with pytest.raises(ValueError, match=r"'h' must be in \[0, 1\] \(got 2\)"):
        komm.binary_entropy_inv(2)
    with pytest.raises(TypeError, match=r"'h' must be a real number \(got str\)"):
        komm.binary_entropy_inv("0.5")  # type: ignore
    for p in np.linspace(0, 0.5, 1000):
        np.testing.assert_allclose(
            p,
            komm.binary_entropy_inv(komm.binary_entropy(p)),
        )
    for h in np.linspace(0, 1, 1000):
        np.testing.assert_allclose(
            h,
            komm.binary_entropy(komm.binary_entropy_inv(h)),
        )


@pytest.mark.parametrize("tol", [0.0, 1e-20])
def test_binary_entropy_inv_small_tol(tol):
    p = komm.binary_entropy_inv(0.5, tol=tol)
    np.testing.assert_allclose(komm.binary_entropy(p), 0.5)


def test_binary_entropy_inv_invalid_tol():
    message = "'tol' must be a non-negative real number (got -1.0)"
    with pytest.raises(ValueError, match=escape(message)):
        komm.binary_entropy_inv(0.5, tol=-1.0)


def test_binary_entropy_inv_tol_not_real():
    with pytest.raises(TypeError, match=r"'tol' must be a real number \(got str\)"):
        komm.binary_entropy_inv(0.5, tol="1e-12")  # type: ignore


@pytest.mark.parametrize("base", [2.0, 3.0, "e"])
def test_entropy_deterministic_no_negative_zero(base):
    h = komm.entropy([1.0, 0.0], base=base)
    assert h == 0.0
    assert not np.signbit(h)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("base", [2.0, 3.0, "e"])
def test_entropy_tiny_probability(base):
    assert 0.0 < komm.entropy([1.0, 1e-310], base=base) < 1e-300

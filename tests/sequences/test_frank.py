from itertools import combinations
from re import escape

import numpy as np
import pytest

import komm


def test_frank_levanon_mozeson():
    # [LM04, p. 116], with a positive exponent
    phases = np.array([0, 0, 0, 0, 0, 1, 2, 3, 0, 2, 0, 2, 0, 3, 2, 1])
    np.testing.assert_allclose(
        komm.FrankSequence(16).sequence.conj(),
        np.exp(1j * np.pi * phases / 2),
        atol=1e-12,
    )


@pytest.mark.parametrize("N", range(2, 12))
def test_frank_dft(N):
    dft = np.fft.fft(np.eye(N))
    for q in range(1, N):
        frank = komm.FrankSequence(N**2, root_index=q)
        np.testing.assert_allclose(frank.sequence, dft.ravel() ** q, atol=1e-12)


@pytest.mark.parametrize("N", range(2, 30))
def test_frank_largest_sidelobe(N):
    # [LM04, p. 116]
    expected = 1 / np.sin(np.pi / N) if N % 2 == 0 else 0.5 / np.sin(np.pi / (2 * N))
    frank = komm.FrankSequence(N**2)
    sidelobes = frank.autocorrelation(np.arange(1, N**2))
    np.testing.assert_allclose(np.abs(sidelobes).max(), expected)


@pytest.mark.parametrize("N", range(2, 12))
def test_frank_zero_cyclic_acorr(N):
    for q in range(1, N):
        if np.gcd(q, N) != 1:
            continue
        frank = komm.FrankSequence(N**2, root_index=q)
        expected_acorr = np.zeros(N**2)
        expected_acorr[0] = 1.0
        np.testing.assert_allclose(
            frank.cyclic_autocorrelation(normalized=True),
            expected_acorr,
            atol=1e-12,
        )


@pytest.mark.parametrize("N", range(2, 12))
def test_frank_constant_cyclic_xcorr(N):
    for q1, q2 in combinations(range(1, N), 2):
        if np.gcd(abs(q1 - q2), N) != 1:
            continue
        frank1 = komm.FrankSequence(N**2, root_index=q1)
        frank2 = komm.FrankSequence(N**2, root_index=q2)
        np.testing.assert_allclose(
            np.abs(frank1.cyclic_cross_correlation(frank2)),
            N,
        )


def test_frank_repr():
    frank = komm.FrankSequence(9)
    assert repr(frank) == "FrankSequence(length=9, root_index=1)"
    frank = komm.FrankSequence(9, root_index=2)
    assert repr(frank) == "FrankSequence(length=9, root_index=2)"


@pytest.mark.parametrize(
    "args, message",
    [
        ((0,), "'length' must be at least 4 (got 0)"),
        ((1,), "'length' must be at least 4 (got 1)"),
        ((8,), "'length' must be a perfect square (got 8)"),
        ((9, 0), "'root_index' must satisfy 1 <= root_index < sqrt(length) (got 0)"),
        ((9, 3), "'root_index' must satisfy 1 <= root_index < sqrt(length) (got 3)"),
    ],
)
def test_frank_invalid(args, message):
    with pytest.raises(ValueError, match=escape(message)):
        komm.FrankSequence(*args)


@pytest.mark.parametrize(
    "args, message",
    [
        ((9.0,), "'length' must be an integer (got float)"),
        ((9, 1.0), "'root_index' must be an integer (got float)"),
    ],
)
def test_frank_not_integer(args, message):
    with pytest.raises(TypeError, match=escape(message)):
        komm.FrankSequence(*args)

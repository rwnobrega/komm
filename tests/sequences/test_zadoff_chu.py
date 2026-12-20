from itertools import combinations
from re import escape

import numpy as np
import pytest

import komm


def test_zadoff_chu_andrews():
    # [And22, Sec. III, Example 1]
    s_1 = komm.ZadoffChuSequence(5, root_index=1).sequence
    np.testing.assert_allclose(
        s_1,
        # fmt: off
        [1.0, np.exp(-2j * np.pi / 5), np.exp(-6j * np.pi / 5), np.exp(-2j * np.pi / 5), 1.0],
        # fmt: on
    )
    np.testing.assert_allclose(
        np.roll(s_1, -2),
        # fmt: off
        [np.exp(-6j * np.pi / 5), np.exp(-2j * np.pi / 5), 1.0, 1.0, np.exp(-2j * np.pi / 5)],
        # fmt: on
    )
    np.testing.assert_allclose(
        np.vdot(s_1, np.roll(s_1, -2)),
        0.0,
        atol=1e-12,
    )

    s_4 = komm.ZadoffChuSequence(5, root_index=4).sequence
    np.testing.assert_allclose(
        s_4,
        # fmt: off
        [1.0, np.exp(2j * np.pi / 5), np.exp(-4j * np.pi / 5), np.exp(2j * np.pi / 5), 1.0],
        # fmt: on
    )

    for shift in range(5):
        np.testing.assert_allclose(
            np.abs(np.vdot(s_1, np.roll(s_4, shift))),
            np.sqrt(5),
        )


def test_zadoff_chu_levanon_mozeson():
    # [LM04, p. 123], shifted by one sample
    phases = np.array([0, 3, 8, 15, 24, 3, 16, 31, 16, 3, 24, 15, 8, 3, 0, 31])
    x = komm.ZadoffChuSequence(16, root_index=1).sequence
    np.testing.assert_allclose(
        np.roll(x, -1) / x[1],
        np.exp(-1j * np.pi * phases / 16),
        atol=1e-12,
    )


@pytest.mark.parametrize("length", range(2, 40))
def test_zadoff_chu_constant_amplitude(length):
    for q in range(1, length):
        zc = komm.ZadoffChuSequence(length, root_index=q)
        np.testing.assert_allclose(np.abs(zc.sequence), 1.0)


@pytest.mark.parametrize("length", range(2, 40))
def test_zadoff_chu_acorr_magnitude(length):
    shifts = np.arange(1, length)
    for q in range(1, length):
        if np.gcd(q, length) != 1:
            continue
        zc = komm.ZadoffChuSequence(length, root_index=q)
        np.testing.assert_allclose(
            np.abs(zc.autocorrelation(shifts)),
            np.abs(
                np.sin(np.pi * q * shifts**2 / length)
                / np.sin(np.pi * q * shifts / length)
            ),
            atol=1e-10,
        )


@pytest.mark.parametrize("length", range(2, 40))
def test_zadoff_chu_zero_cyclic_acorr(length):
    for q in range(1, length):
        if np.gcd(q, length) != 1:
            continue
        zc = komm.ZadoffChuSequence(length, root_index=q)
        expected_acorr = np.zeros(length)
        expected_acorr[0] = 1.0
        np.testing.assert_allclose(
            zc.cyclic_autocorrelation(normalized=True),
            expected_acorr,
            atol=1e-12,
        )


@pytest.mark.parametrize("length", range(2, 20))
def test_zadoff_chu_constant_cyclic_xcorr(length):
    for q1, q2 in combinations(range(1, length), 2):
        if np.gcd(abs(q1 - q2), length) != 1:
            continue
        zc1 = komm.ZadoffChuSequence(length, root_index=q1)
        zc2 = komm.ZadoffChuSequence(length, root_index=q2)
        np.testing.assert_allclose(
            np.abs(zc1.cyclic_cross_correlation(zc2)),
            np.sqrt(length),
        )


def test_zadoff_chu_repr():
    zc = komm.ZadoffChuSequence(5)
    assert repr(zc) == "ZadoffChuSequence(length=5, root_index=1)"
    zc = komm.ZadoffChuSequence(5, root_index=2)
    assert repr(zc) == "ZadoffChuSequence(length=5, root_index=2)"


@pytest.mark.parametrize(
    "args, message",
    [
        ((0,), "'length' must be at least 2 (got 0)"),
        ((1,), "'length' must be at least 2 (got 1)"),
        ((5, 0), "'root_index' must satisfy 1 <= root_index < length (got 0)"),
        ((5, 5), "'root_index' must satisfy 1 <= root_index < length (got 5)"),
    ],
)
def test_zadoff_chu_invalid(args, message):
    with pytest.raises(ValueError, match=escape(message)):
        komm.ZadoffChuSequence(*args)


@pytest.mark.parametrize(
    "args, message",
    [
        ((5.0,), "'length' must be an integer (got float)"),
        ((5, 1.0), "'root_index' must be an integer (got float)"),
    ],
)
def test_zadoff_chu_not_integer(args, message):
    with pytest.raises(TypeError, match=escape(message)):
        komm.ZadoffChuSequence(*args)

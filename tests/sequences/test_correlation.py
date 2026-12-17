import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "seq, answer",
    [
        (
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [5.0, 14.0, 26.0, 40.0, 55.0, 40.0, 26.0, 14.0, 5.0],
        ),
        (
            [1.0, 1.0j, -1.0, -1.0j],
            [1.0j, -2.0, -3.0j, 4.0, 3.0j, -2.0, -1.0j],
        ),
    ],
)
def test_autocorrelation_general(seq, answer):
    L = len(seq)
    assert np.allclose(np.correlate(seq, seq, mode="full"), answer)
    for max_lag in range(1, 2 * L):
        shifts = np.arange(-max_lag, max_lag + 1)
        if max_lag < L:
            expected = answer[L - max_lag - 1 : L + max_lag]
        else:
            extra = max_lag - L + 1
            expected = np.concatenate((np.zeros(extra), answer, np.zeros(extra)))
        assert np.allclose(komm.Sequence(seq).autocorrelation(shifts), expected)


@pytest.mark.parametrize(
    "function",
    [komm.Sequence.autocorrelation, komm.Sequence.cyclic_autocorrelation],
)
def test_autocorrelation_normalized_not_bool(function):
    seq = komm.Sequence([2, 3, -1])
    with pytest.raises(TypeError, match=r"'normalized' must be a boolean \(got int\)"):
        function(seq, normalized=1)


@pytest.mark.parametrize(
    "function",
    [komm.Sequence.autocorrelation, komm.Sequence.cyclic_autocorrelation],
)
def test_autocorrelation_invalid_shifts(function):
    seq = komm.Sequence([2, 3, -1])
    with pytest.raises(TypeError, match="'shifts' must contain only integers"):
        function(seq, shifts=[0.5])
    with pytest.raises(ValueError, match="'shifts' must be a 1D-array"):
        function(seq, shifts=[[0, 1]])


@pytest.mark.parametrize(
    "function",
    [komm.Sequence.autocorrelation, komm.Sequence.cyclic_autocorrelation],
)
def test_autocorrelation_unsigned_shifts(function):
    seq = komm.Sequence([2, 3, -1])
    shifts = np.array([0, 1, 2], dtype=np.uint8)
    expected = function(seq, [0, 1, 2])
    np.testing.assert_allclose(function(seq, shifts), expected)


@pytest.mark.parametrize(
    "function",
    [komm.Sequence.autocorrelation, komm.Sequence.cyclic_autocorrelation],
)
@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_autocorrelation_small_dtype_shifts(function, dtype):
    # Length does not fit in 8 bits
    seq = komm.Sequence(np.arange(300))
    shifts = np.array([0, 1, 2], dtype=dtype)
    np.testing.assert_equal(function(seq, shifts), function(seq, [0, 1, 2]))


def test_autocorrelation_wikipedia():
    seq = komm.Sequence([2, 3, -1])
    assert np.allclose(
        seq.autocorrelation(),
        [14, 3, -2],
    )
    assert np.allclose(
        seq.autocorrelation(normalized=True),
        [1, 3 / 14, -1 / 7],
    )
    assert np.allclose(
        seq.autocorrelation(shifts=[-1, 0, 1]),
        [3, 14, 3],
    )
    assert np.allclose(
        seq.autocorrelation(shifts=[-11, 2, 0, 6]),
        [0, -2, 14, 0],
    )


@pytest.mark.parametrize(
    "shifts, answer",
    [
        ([0], [0.69]),
        ([-1, 0, 1], [0.22, 0.69, 0.22]),
        ([-2, -1, 0, 1, 2], [0.28, 0.22, 0.69, 0.22, 0.28]),
        ([-3, -2, -1, 0, 1, 2, 3], [0.00, 0.28, 0.22, 0.69, 0.22, 0.28, 0.00]),
        ([0, 2, 4, 6], [0.69, 0.28, 0.00, 0.00]),
    ],
)
def test_autocorrelation_shifts(shifts, answer):
    seq = komm.Sequence([0.7, 0.2, 0.4])
    assert np.allclose(seq.autocorrelation(shifts), answer)


@pytest.mark.parametrize(
    "seq, answer",
    [
        (
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [45.0, 40.0, 40.0, 45.0, 55.0, 45.0, 40.0, 40.0, 45.0],
        ),
        (
            [1.0, 1.0j, -1.0, -1.0j],
            [4.0j, -4.0, -4.0j, 4.0, 4.0j, -4.0, -4.0j],
        ),
    ],
)
def test_cyclic_autocorrelation_general(seq, answer):
    L = len(seq)
    assert np.allclose(
        np.fft.ifft(np.fft.fft(seq) * np.conj(np.fft.fft(seq))), answer[L - 1 :]
    )
    for max_lag in range(1, 2 * L):
        shifts = np.arange(-max_lag, max_lag + 1)
        if max_lag < L:
            expected = answer[L - max_lag - 1 : L + max_lag]
        else:
            extra = max_lag - L + 1
            expected = np.concatenate(
                (answer[L - extra : L], answer, answer[L - 1 : L - 1 + extra])
            )
        assert np.allclose(komm.Sequence(seq).cyclic_autocorrelation(shifts), expected)


def test_cyclic_autocorrelation_wikipedia():
    seq = komm.Sequence([2, 3, -1])
    assert np.allclose(
        seq.cyclic_autocorrelation(),
        [14, 1, 1],
    )
    assert np.allclose(
        seq.cyclic_autocorrelation(normalized=True),
        [1, 1 / 14, 1 / 14],
    )
    assert np.allclose(
        seq.cyclic_autocorrelation(shifts=[-1, 0, 1]),
        [1, 14, 1],
    )
    assert np.allclose(
        seq.cyclic_autocorrelation(shifts=[-11, 2, 0, 6]),
        [1, 1, 14, 14],
    )


@pytest.mark.parametrize(
    "shifts, answer",
    [
        ([0], [0.69]),
        ([-1, 0, 1], [0.50, 0.69, 0.50]),
        ([-2, -1, 0, 1, 2], [0.50, 0.50, 0.69, 0.50, 0.50]),
        ([-3, -2, -1, 0, 1, 2, 3], [0.69, 0.50, 0.50, 0.69, 0.50, 0.50, 0.69]),
        ([0, 2, 4, 6], [0.69, 0.50, 0.50, 0.69]),
    ],
)
def test_cyclic_autocorrelation_shifts(shifts, answer):
    seq = komm.Sequence([0.7, 0.2, 0.4])
    assert np.allclose(seq.cyclic_autocorrelation(shifts), answer)


def test_cyclic_autocorrelation_empty():
    seq = komm.Sequence([])
    with pytest.raises(ValueError, match="'sequence' must be non-empty"):
        seq.cyclic_autocorrelation()


@pytest.mark.parametrize("L, M", [(1, 1), (1, 6), (7, 4), (8, 8)])
@pytest.mark.parametrize("unit", [0, 1j])
def test_cross_correlation(rng, L, M, unit):
    x = rng.normal(size=L) + unit * rng.normal(size=L)
    y = rng.normal(size=M) + unit * rng.normal(size=M)
    shifts = np.arange(-M - 1, L + 2)
    expected = np.pad(np.correlate(x, y, mode="full"), 2)
    seq1, seq2 = komm.Sequence(x), komm.Sequence(y)
    np.testing.assert_allclose(
        seq1.cross_correlation(seq2, shifts),
        expected,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        seq1.cross_correlation(seq2, shifts, normalized=True),
        expected / (np.linalg.norm(x) * np.linalg.norm(y)),
        atol=1e-12,
    )


@pytest.mark.parametrize("L", [1, 2, 7, 8])
@pytest.mark.parametrize("unit", [0, 1j])
def test_cyclic_cross_correlation(rng, L, unit):
    x = rng.normal(size=L) + unit * rng.normal(size=L)
    y = rng.normal(size=L) + unit * rng.normal(size=L)
    shifts = np.arange(-2 * L, 2 * L)
    expected = np.array([np.vdot(np.roll(y, shift), x) for shift in shifts])
    seq1, seq2 = komm.Sequence(x), komm.Sequence(y)
    np.testing.assert_allclose(
        seq1.cyclic_cross_correlation(seq2, shifts),
        expected,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        seq1.cyclic_cross_correlation(seq2, shifts, normalized=True),
        expected / (np.linalg.norm(x) * np.linalg.norm(y)),
        atol=1e-12,
    )


def test_cyclic_cross_correlation_different_lengths():
    seq1, seq2 = komm.Sequence([2, 3, -1]), komm.Sequence([2, 3])
    with pytest.raises(ValueError, match=r"'other' must have length 3 \(got 2\)"):
        seq1.cyclic_cross_correlation(seq2)

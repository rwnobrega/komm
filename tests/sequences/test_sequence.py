import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "sequence, dtype",
    [
        ([1, -1, 2], int),
        (np.array([1, -1, 2], dtype=np.int8), int),
        ([1.0, -1.0, 0.5], float),
        ([1, 1j, -1], complex),
    ],
)
def test_sequence_dtype(sequence, dtype):
    seq = komm.Sequence(sequence)
    assert seq.sequence.dtype == dtype
    assert seq.autocorrelation().dtype == dtype
    assert seq.cyclic_autocorrelation().dtype == dtype


def test_sequence_invalid_construction():
    with pytest.raises(ValueError, match="'sequence' must be a 1D-array"):
        komm.Sequence([[1, 1j], [-1, -1j]])


def test_sequence_cross_correlation():
    seq1 = komm.Sequence([1, 1j, -1, -1j])
    seq2 = komm.Sequence([1, 1j])
    np.testing.assert_allclose(
        seq1.cross_correlation(seq2, shifts=np.arange(-3, 6)),
        [0, 0, -1j, 2, 2j, -2, -1j, 0, 0],
        atol=1e-12,
    )


def test_sequence_cyclic_cross_correlation():
    seq1 = komm.Sequence([1, 1j, -1, -1j])
    seq2 = komm.Sequence([1, 1, -1, -1])
    np.testing.assert_allclose(
        seq1.cyclic_cross_correlation(seq2, shifts=np.arange(-1, 5)),
        [2 - 2j, 2 + 2j, -2 + 2j, -2 - 2j, 2 - 2j, 2 + 2j],
        atol=1e-12,
    )


def test_sequence_cross_correlation_preamble():
    barker = komm.BarkerSequence(13)
    received = np.zeros(40, dtype=complex)
    received[20:33] = 1j * barker.sequence
    corr = komm.Sequence(received).cross_correlation(barker)
    assert np.argmax(np.abs(corr)) == 20
    np.testing.assert_allclose(corr[20], 13j)

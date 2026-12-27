from typing import Any

import numpy as np
import pytest

import komm
import komm.abc

lfsr1 = komm.LFSRSequence(0b100101)
lfsr2 = komm.LFSRSequence(0b111101)
lfsr3 = komm.LFSRSequence(0b10011)

BINARY_SEQUENCES = [
    komm.BarkerSequence(4),
    komm.BarkerSequence(13),
    komm.GoldSequence(lfsr1, lfsr2),
    komm.GoldSequence(lfsr1, lfsr2, shift=5),
    komm.KasamiSequence(lfsr3),
    komm.KasamiSequence(lfsr3, shift=2),
    komm.LFSRSequence(0b10011),
    komm.LFSRSequence(0b10101),
    komm.LegendreSequence(11),
    komm.LegendreSequence(13),
    komm.WalshHadamardSequence(16),
    komm.WalshHadamardSequence(16, index=5),
]

SEQUENCES = [
    *BINARY_SEQUENCES,
    komm.FrankSequence(16),
    komm.FrankSequence(16, root_index=3),
    komm.ZadoffChuSequence(13),
    komm.ZadoffChuSequence(13, root_index=5),
]


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("seq", SEQUENCES, ids=repr)
def test_sequence_equivalence(seq: komm.abc.Sequence[Any], normalized: bool):
    ref = komm.Sequence(seq.sequence)
    other = komm.Sequence(np.arange(seq.length))
    shifts = np.arange(-2 * seq.length, 2 * seq.length)
    assert seq.length == ref.length
    np.testing.assert_allclose(
        seq.autocorrelation(shifts, normalized),
        ref.autocorrelation(shifts, normalized),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        seq.cyclic_autocorrelation(shifts, normalized),
        ref.cyclic_autocorrelation(shifts, normalized),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        seq.cross_correlation(other, shifts, normalized),
        ref.cross_correlation(other, shifts, normalized),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        seq.cyclic_cross_correlation(other, shifts, normalized),
        ref.cyclic_cross_correlation(other, shifts, normalized),
        atol=1e-12,
    )


@pytest.mark.parametrize("seq", BINARY_SEQUENCES, ids=repr)
def test_binary_sequence_equivalence(seq: komm.abc.BinarySequence):
    ref = komm.BinarySequence(seq.bits)
    np.testing.assert_equal(seq.sequence, ref.sequence)
    assert seq.minimal_polynomial() == ref.minimal_polynomial()

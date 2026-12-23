from itertools import combinations_with_replacement
from math import sqrt
from re import escape

import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "initial_state, w",
    [
        (0b1, [0, 1, 1]),
        (0b10, [0, 1, 1]),  # Every fifth bit is zero
    ],
)
@pytest.mark.parametrize("shift", range(3))
def test_kasami_sequence_bits(initial_state, w, shift):
    lfsr = komm.LFSRSequence(0b10011, initial_state)
    kasami = komm.KasamiSequence(lfsr, shift)
    expected = [u ^ w[(i - shift) % 3] for i, u in enumerate(lfsr.bits)]
    assert kasami.bits.tolist() == expected


@pytest.mark.parametrize("polynomial", [0b10011, 0b1000011, 0b1011011, 0b100011101])
def test_kasami_sequence_family(polynomial):
    lfsr = komm.LFSRSequence(polynomial)
    m = lfsr.feedback_polynomial.degree
    s = 2 ** (m // 2)
    family = [lfsr, *(komm.KasamiSequence(lfsr, k) for k in range(s - 1))]
    peak = 0
    for seq1, seq2 in combinations_with_replacement(family, 2):
        corr = seq1.cyclic_cross_correlation(seq2)
        if seq1 is seq2:
            corr = corr[1:]
        assert set(corr.tolist()) <= {-1, -1 - s, -1 + s}
        peak = max(peak, np.abs(corr).max())
    # Welch bound [PS08, Sec. 12.2–5]
    size, length = len(family), lfsr.length
    bound = length * sqrt((size - 1) / (size * length - 1))
    assert peak - 2 < bound <= peak  # Correlations are odd


@pytest.mark.parametrize("polynomial", [0b10011, 0b1000011, 0b1011011, 0b100011101])
def test_kasami_sequence_minimal_polynomial(polynomial):
    lfsr = komm.LFSRSequence(polynomial)
    m = lfsr.feedback_polynomial.degree
    for k in range(2 ** (m // 2) - 1):
        kasami = komm.KasamiSequence(lfsr, k)
        poly = kasami.minimal_polynomial()
        assert poly == komm.BinarySequence(kasami.bits).minimal_polynomial()
        factor, remainder = divmod(poly, lfsr.feedback_polynomial)
        assert remainder == 0
        assert factor.degree == m // 2
        assert factor.is_primitive()


def test_kasami_sequence_initial_states():
    for initial_state in range(1, 2**6):
        lfsr = komm.LFSRSequence(0b1000011, initial_state)
        kasami = komm.KasamiSequence(lfsr)
        corr = lfsr.cyclic_cross_correlation(kasami)
        assert np.unique(corr).tolist() == [-9, 7]


@pytest.mark.parametrize(
    "polynomial, shift, message",
    [
        (0b100101, 0, "'lfsr' must be a maximum-length sequence of even degree"),
        (0b10101, 0, "'lfsr' must be a maximum-length sequence of even degree"),
        (0b10011, -1, "'shift' must be in [0:3) (got -1)"),
        (0b10011, 3, "'shift' must be in [0:3) (got 3)"),
    ],
)
def test_kasami_sequence_invalid(polynomial, shift, message):
    lfsr = komm.LFSRSequence(polynomial)
    with pytest.raises(ValueError, match=escape(message)):
        komm.KasamiSequence(lfsr, shift)


def test_kasami_sequence_repr():
    lfsr = komm.LFSRSequence(0b10011)
    kasami = komm.KasamiSequence(lfsr, shift=2)
    assert repr(kasami) == f"KasamiSequence(lfsr={lfsr}, shift=2)"

from itertools import combinations_with_replacement
from re import escape

import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "polynomial1, polynomial2",
    [
        (0b1011, 0b1101),
        (0b100101, 0b111101),
        (0b1000011, 0b1100111),
        (0b10010001, 0b11110001),  # [Hay04, p. 507]
    ],
)
def test_gold_sequence_family(polynomial1, polynomial2):
    lfsr1 = komm.LFSRSequence(polynomial1)
    lfsr2 = komm.LFSRSequence(polynomial2)
    m = lfsr1.feedback_polynomial.degree
    golds = [komm.GoldSequence(lfsr1, lfsr2, k) for k in range(2**m - 1)]
    s = 2 ** ((m + 2) // 2)
    for seq1, seq2 in combinations_with_replacement([lfsr1, lfsr2, *golds], 2):
        corr = seq1.cyclic_cross_correlation(seq2)
        if seq1 is seq2:
            corr = corr[1:]
        assert set(corr.tolist()) <= {-1, -1 - s, -1 + s}


@pytest.mark.parametrize(
    "polynomial1, polynomial2",
    [(0b1011, 0b1101), (0b100101, 0b111101)],
)
def test_gold_sequence_product_polynomial(polynomial1, polynomial2):
    # [Hay04, p. 505], Gold's theorem
    lfsr1 = komm.LFSRSequence(polynomial1)
    lfsr2 = komm.LFSRSequence(polynomial2)
    product = lfsr1.feedback_polynomial * lfsr2.feedback_polynomial
    golds = [komm.GoldSequence(lfsr1, lfsr2, k) for k in range(lfsr1.length)]
    for gold in golds:
        ref = komm.BinarySequence(gold.bits)
        assert gold.minimal_polynomial() == ref.minimal_polynomial() == product
    states = range(1, 2**product.degree)
    lfsrs = [komm.LFSRSequence(product, state) for state in states]

    def shifts(seq):
        return {tuple(np.roll(seq.bits, k).tolist()) for k in range(seq.length)}

    family = set().union(*(shifts(seq) for seq in [lfsr1, lfsr2, *golds]))
    assert family == {tuple(lfsr.bits.tolist()) for lfsr in lfsrs}


def test_gold_sequence_gps():
    # [GPS22, Table 3-Ia, pp. 6–7]
    # fmt: off
    delays = [
        5, 6, 7, 8, 17, 18, 139, 140, 141, 251, 252, 254, 255, 256, 257, 258,
        469, 470, 471, 472, 473, 474, 509, 512, 513, 514, 515, 516, 859, 860, 861, 862,
    ]
    first_chips = [
        0o1440, 0o1620, 0o1710, 0o1744, 0o1133, 0o1455, 0o1131, 0o1454,
        0o1626, 0o1504, 0o1642, 0o1750, 0o1764, 0o1772, 0o1775, 0o1776,
        0o1156, 0o1467, 0o1633, 0o1715, 0o1746, 0o1763, 0o1063, 0o1706,
        0o1743, 0o1761, 0o1770, 0o1774, 0o1127, 0o1453, 0o1625, 0o1712,
    ]
    # fmt: on
    lfsr1 = komm.LFSRSequence(0b10000001001, 0b1111111111)
    lfsr2 = komm.LFSRSequence(0b11101001101, 0b1111111111)
    for delay, chips in zip(delays, first_chips):
        gold = komm.GoldSequence(lfsr1, lfsr2, delay)
        assert "".join(map(str, gold.bits[:10])) == f"{chips:010b}"


@pytest.mark.parametrize(
    "polynomial2, shift, message",
    [
        (0b101001, 0, "'lfsr1' and 'lfsr2' must form a preferred pair"),
        (0b111101, -1, "'shift' must be in [0:31) (got -1)"),
        (0b111101, 31, "'shift' must be in [0:31) (got 31)"),
    ],
)
def test_gold_sequence_invalid(polynomial2, shift, message):
    lfsr1 = komm.LFSRSequence(0b100101)
    lfsr2 = komm.LFSRSequence(polynomial2)
    with pytest.raises(ValueError, match=escape(message)):
        komm.GoldSequence(lfsr1, lfsr2, shift)


def test_gold_sequence_repr():
    lfsr1 = komm.LFSRSequence(0b100101)
    lfsr2 = komm.LFSRSequence(0b111101)
    gold = komm.GoldSequence(lfsr1, lfsr2, shift=3)
    assert repr(gold) == f"GoldSequence(lfsr1={lfsr1}, lfsr2={lfsr2}, shift=3)"

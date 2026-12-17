from itertools import product
from re import escape

import numpy as np
import pytest

import komm


def test_lfsr_sequence():
    lfsr = komm.LFSRSequence(
        feedback_polynomial=komm.BinaryPolynomial.from_exponents([5, 2, 0])
    )
    np.testing.assert_equal(
        lfsr.bits,
        # fmt: off
        [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1],
        # fmt: on
    )
    lfsr = komm.LFSRSequence(feedback_polynomial=0b10000001001)
    np.testing.assert_equal(
        lfsr.bits[:200],
        komm.to_binary(0xCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 200),
    )


@pytest.mark.parametrize(
    "args, length",
    [
        ((0b11111,), 5),
        ((0b10101,), 6),
        ((0b10101, 0b110), 3),
        ((0b11101101001,), 31),  # Product of 0b100101 and 0b111101
    ],
)
def test_lfsr_sequence_length(args, length):
    assert komm.LFSRSequence(*args).length == length


@pytest.mark.parametrize("degree", range(1, 6))
def test_lfsr_sequence_one_period(degree):
    feedback_polynomials = range(2**degree + 1, 2 ** (degree + 1), 2)
    start_states = range(1, 2**degree)
    for args in product(feedback_polynomials, start_states):
        lfsr = komm.LFSRSequence(*args)
        x = lfsr.bits
        # The recurrence holds cyclically
        taps = lfsr.feedback_polynomial.exponents()[1:]
        np.testing.assert_equal(x, sum(np.roll(x, i) for i in taps) % 2)
        # No shorter period
        assert np.all(lfsr.cyclic_autocorrelation()[1:] < lfsr.length)


@pytest.mark.parametrize("degree", range(1, 9))
def test_lfsr_sequence_is_maximum_length(degree):
    for value in range(2**degree + 1, 2 ** (degree + 1), 2):
        lfsr = komm.LFSRSequence(value)
        assert lfsr.is_maximum_length() == lfsr.feedback_polynomial.is_primitive()


def test_lfsr_sequence_preferred_pair():
    lfsr1 = komm.LFSRSequence(0b100101)
    lfsr2 = komm.LFSRSequence(0b111101)
    assert set(lfsr1.cyclic_cross_correlation(lfsr2)) == {-9, -1, 7}


@pytest.mark.parametrize(
    "args, message",
    [
        ((0b0,), "'feedback_polynomial' must have degree at least 1 (got 0b0)"),
        ((0b1,), "'feedback_polynomial' must have degree at least 1 (got 0b1)"),
        ((0b10,), "'feedback_polynomial' must have constant term 1 (got 0b10)"),
        ((0b100100,), "'feedback_polynomial' must have constant term 1"),
        ((0b100101, 0b0), "'start_state_polynomial' must be nonzero"),
        ((0b100101, 0b100000), "'start_state_polynomial' must have degree less than 5"),
    ],
)
def test_lfsr_sequence_invalid(args, message):
    with pytest.raises(ValueError, match=escape(message)):
        komm.LFSRSequence(*args)

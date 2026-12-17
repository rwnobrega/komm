from collections import Counter
from itertools import groupby, product
from re import escape

import numpy as np
import pytest

import komm
from komm._algebra.BinaryPolynomial import default_primitive_polynomial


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


@pytest.mark.parametrize("degree", range(2, 21))
def test_lfsr_sequence_mls_autocorrelation(degree):
    mls = komm.LFSRSequence(default_primitive_polynomial(degree))
    expected = np.full(2**degree - 1, fill_value=-1)
    expected[0] = 2**degree - 1
    np.testing.assert_equal(mls.cyclic_autocorrelation(), expected)


@pytest.mark.parametrize("degree", range(2, 21))
def test_lfsr_sequence_mls_runs(degree):
    # [Hay04, pp. 482–483]
    x = komm.LFSRSequence(default_primitive_polynomial(degree)).bits
    runs = Counter((bit, len(list(run))) for bit, run in groupby(x.tolist()))
    expected = {(0, degree - 1): 1, (1, degree): 1}
    for k in range(1, degree - 1):
        expected[0, k] = expected[1, k] = 2 ** (degree - 2 - k)
    assert runs == expected


@pytest.mark.parametrize("degree", range(1, 21))
def test_lfsr_sequence_mls_recurrence(degree):
    mls = komm.LFSRSequence(default_primitive_polynomial(degree))
    taps = mls.feedback_polynomial.exponents()[1:]
    x = mls.bits
    np.testing.assert_equal(x[:degree], [0] * (degree - 1) + [1])
    feedback = sum(x[degree - i : x.size - i] for i in taps) % 2
    np.testing.assert_equal(x[degree:], feedback)


def test_lfsr_sequence_mls_start_state():
    x = komm.LFSRSequence(0b10011).bits
    shifts = {tuple(np.roll(x, i)) for i in range(15)}
    sequences = [komm.LFSRSequence(0b10011, i) for i in range(1, 16)]
    assert {tuple(mls.bits) for mls in sequences} == shifts


def test_lfsr_sequence_preferred_pair():
    lfsr1 = komm.LFSRSequence(0b100101)
    lfsr2 = komm.LFSRSequence(0b111101)
    assert set(lfsr1.cyclic_cross_correlation(lfsr2)) == {-9, -1, 7}


def test_lfsr_sequence_repr():
    lfsr = komm.LFSRSequence(0b10011, 0b11)
    assert (
        repr(lfsr)
        == "LFSRSequence(feedback_polynomial=0b10011, start_state_polynomial=0b11)"
    )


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

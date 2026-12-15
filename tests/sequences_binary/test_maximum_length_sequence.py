import numpy as np
import pytest

import komm


@pytest.mark.parametrize("degree", range(2, 21))
def test_mls(degree):
    mls = komm.MaximumLengthSequence(degree)
    assert mls.feedback_polynomial.degree == degree
    assert mls.length == 2**degree - 1
    cyclic_autocorrelation = np.full(mls.length, fill_value=-1, dtype=int)
    cyclic_autocorrelation[0] = mls.length
    np.testing.assert_equal(mls.cyclic_autocorrelation(), cyclic_autocorrelation)


@pytest.mark.parametrize("degree", range(1, 21))
def test_mls_recurrence(degree):
    mls = komm.MaximumLengthSequence(degree)
    taps = mls.feedback_polynomial.exponents()[1:]
    x = mls.bit_sequence
    np.testing.assert_equal(x[:degree], [0] * (degree - 1) + [1])
    feedback = sum(x[degree - i : x.size - i] for i in taps) % 2
    np.testing.assert_equal(x[degree:], feedback)


def test_mls_start_state():
    x = komm.MaximumLengthSequence(4).bit_sequence
    shifts = {tuple(np.roll(x, i)) for i in range(15)}
    sequences = [komm.MaximumLengthSequence(4, i) for i in range(1, 16)]
    assert {tuple(mls.bit_sequence) for mls in sequences} == shifts


def test_mls_repr():
    mls = komm.MaximumLengthSequence(4)
    assert repr(mls) == "MaximumLengthSequence(degree=4, start_state_polynomial=0b1)"
    mls = komm.MaximumLengthSequence(4, start_state_polynomial=0b11)
    assert repr(mls) == "MaximumLengthSequence(degree=4, start_state_polynomial=0b11)"


@pytest.mark.parametrize("degree", [-10, 0, 25])
def test_mls_invalid(degree):
    with pytest.raises(ValueError, match=r"only degrees in the range \[1 : 24\]"):
        komm.MaximumLengthSequence(degree)


def test_mls_degree_not_integer():
    with pytest.raises(TypeError, match=r"'degree' must be an integer \(got float\)"):
        komm.MaximumLengthSequence(4.0)  # type: ignore

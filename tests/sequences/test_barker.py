import numpy as np
import pytest

import komm


@pytest.mark.parametrize("length", [2, 3, 4, 5, 7, 11, 13])
def test_barker(length):
    barker = komm.BarkerSequence(length)
    assert barker.length == length
    acorr = barker.autocorrelation()
    assert acorr[0] == length
    assert np.all(np.abs(acorr[1:]) <= 1)


@pytest.mark.parametrize("length", [3, 5, 7, 11, 13])
def test_barker_odd_length(length):
    sign = (-1) ** ((length - 1) // 2)
    expected = np.zeros(length)
    expected[0] = length
    expected[2::2] = sign
    barker = komm.BarkerSequence(length)
    np.testing.assert_equal(barker.autocorrelation(), expected)
    expected[1:] = sign
    np.testing.assert_equal(barker.cyclic_autocorrelation(), expected)


@pytest.mark.parametrize("length", [-10, 0, 1, 6, 8, 9, 10, 12, 14])
def test_barker_invalid_length(length):
    with pytest.raises(ValueError, match="'length' must be 2, 3, 4, 5, 7, 11 or 13"):
        komm.BarkerSequence(length)

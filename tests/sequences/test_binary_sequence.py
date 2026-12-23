from itertools import product

import numpy as np
import pytest

import komm


def test_binary_sequence_construction():
    sequence = komm.BinarySequence([0, 1, 1, 0])
    np.testing.assert_equal(sequence.bits, [0, 1, 1, 0])
    np.testing.assert_equal(sequence.sequence, [1, -1, -1, 1])
    assert sequence.length == 4


def test_binary_sequence_invalid_construction():
    with pytest.raises(ValueError, match="'bits' must be a 1D-array"):
        komm.BinarySequence([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="elements of 'bits' must be 0 or 1"):
        komm.BinarySequence([1, -1])


def test_binary_sequence_autocorrelation():
    sequence = komm.BinarySequence([0, 1, 1, 0])
    np.testing.assert_equal(
        sequence.autocorrelation(),
        [4, -1, -2, 1],
    )
    np.testing.assert_equal(
        sequence.autocorrelation(normalized=True),
        [1, -0.25, -0.5, 0.25],
    )
    np.testing.assert_equal(
        sequence.autocorrelation(shifts=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]),
        [0, 0, 1, -2, -1, 4, -1, -2, 1, 0, 0],
    )
    np.testing.assert_equal(
        sequence.autocorrelation(shifts=np.arange(-5, 6)),
        [0, 0, 1, -2, -1, 4, -1, -2, 1, 0, 0],
    )
    np.testing.assert_equal(
        sequence.autocorrelation(shifts=np.arange(-5, 6), normalized=True),
        [0, 0, 0.25, -0.5, -0.25, 1, -0.25, -0.5, 0.25, 0, 0],
    )


def test_binary_sequence_cyclic_autocorrelation():
    sequence = komm.BinarySequence([0, 1, 1, 0])
    np.testing.assert_equal(
        sequence.cyclic_autocorrelation(),
        [4, 0, -4, 0],
    )
    np.testing.assert_equal(
        sequence.cyclic_autocorrelation(normalized=True),
        [1, 0, -1, 0],
    )
    np.testing.assert_equal(
        sequence.cyclic_autocorrelation(shifts=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]),
        [0, 4, 0, -4, 0, 4, 0, -4, 0, 4, 0],
    )
    np.testing.assert_equal(
        sequence.cyclic_autocorrelation(shifts=np.arange(-5, 6)),
        [0, 4, 0, -4, 0, 4, 0, -4, 0, 4, 0],
    )
    np.testing.assert_equal(
        sequence.cyclic_autocorrelation(shifts=np.arange(-5, 6), normalized=True),
        [0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0],
    )


@pytest.mark.parametrize("length", range(1, 7))
def test_binary_sequence_minimal_polynomial(length):
    def generates(poly, bits):
        return not np.any(sum(np.roll(bits, i) for i in poly.exponents()) % 2)

    polys = [komm.BinaryPolynomial(value) for value in range(1, 2 ** (length + 1), 2)]
    for bits in product([0, 1], repeat=length):
        expected = next(poly for poly in polys if generates(poly, bits))
        assert komm.BinarySequence(bits).minimal_polynomial() == expected


@pytest.mark.parametrize("length", range(1, 9))
def test_binary_sequence_minimal_polynomial_lfsr(length):
    for value in range(1, 2**length):
        seq = komm.BinarySequence(komm.int_to_bits(value, length))
        poly = seq.minimal_polynomial()
        start_bits = seq.bits[: poly.degree]
        initial_state = komm.BinaryPolynomial.from_coefficients(start_bits[::-1])
        lfsr = komm.LFSRSequence(poly, initial_state)
        periods = length // lfsr.length
        np.testing.assert_equal(np.tile(lfsr.sequence, periods), seq.sequence)

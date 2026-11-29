import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "degree, h_row, free_distance",
    [
        # Table 12.1(d): (3, 2) codes
        (2, [0o7, 0o5, 0o3], 3),
        (3, [0o13, 0o15, 0o17], 4),
        (4, [0o27, 0o31, 0o23], 5),
        (5, [0o73, 0o57, 0o71], 6),
        (6, [0o121, 0o147, 0o123], 7),
        (7, [0o241, 0o227, 0o313], 8),
        (8, [0o477, 0o631, 0o555], 8),
        (9, [0o1327, 0o1423, 0o1051], 9),
        (10, [0o3013, 0o2137, 0o2621], 10),
        # Table 12.1(e): (4, 3) codes
        (2, [0o6, 0o7, 0o5, 0o1], 3),
        (3, [0o12, 0o15, 0o13, 0o11], 4),
        (4, [0o31, 0o37, 0o25, 0o33], 4),
        (5, [0o75, 0o57, 0o73, 0o47], 5),
        (6, [0o141, 0o133, 0o135, 0o107], 6),
        (7, [0o267, 0o315, 0o341, 0o211], 6),
        (8, [0o661, 0o733, 0o757, 0o535], 7),
        (9, [0o1371, 0o1157, 0o1723, 0o1475], 8),
    ],
)
def test_high_rate_convolutional_code_lin_costello(degree, h_row, free_distance, rng):
    # [LC04, p. 540]
    # Note that the book displays the columns in reverse order.
    code = komm.HighRateConvolutionalCode(h_row)
    n = len(h_row)
    assert code.num_input_bits == n - 1
    assert code.num_output_bits == n
    assert code.degree == degree
    assert code.is_catastrophic() is False
    assert code.free_distance() == free_distance
    counts = code.path_weight_distribution(free_distance).sum(axis=0)
    assert np.flatnonzero(counts)[0] == free_distance

    # Test against general class
    feedforward_polynomials = np.zeros((n - 1, n), dtype=int)
    feedback_polynomials = np.zeros(n - 1, dtype=int)
    q = komm.BinaryPolynomial(h_row[-1])
    for i in range(n - 1):
        p = komm.BinaryPolynomial(h_row[i])
        g = komm.BinaryPolynomial.gcd(p, q)
        feedforward_polynomials[i, i] = int(q // g)
        feedforward_polynomials[i, n - 1] = int(p // g)
        feedback_polynomials[i] = int(q // g)
    code1 = komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)
    np.testing.assert_equal(code.generator_matrix, code1.generator_matrix)
    np.testing.assert_equal(code.constraint_lengths, code1.constraint_lengths)
    if code1.degree <= 15:  # Larger degrees take too long
        assert code1.free_distance() == free_distance
        np.testing.assert_equal(
            code1.path_weight_distribution(free_distance + 1),
            code.path_weight_distribution(free_distance + 1),
        )
    for _ in range(100):
        input = rng.integers(0, 2, size=50 * (n - 1))
        np.testing.assert_equal(code.encode(input), code1.encode(input))


@pytest.mark.parametrize(
    "h_row, free_distance",
    [
        ([0b1, 0b1], 2),
        ([0b0, 0b1], 1),
        ([0b1, 0b1, 0b1], 2),
        ([0b1, 0b0, 0b1, 0b1], 1),
    ],
)
def test_high_rate_convolutional_code_memoryless(h_row, free_distance, rng):
    code = komm.HighRateConvolutionalCode(h_row)
    n = len(h_row)
    assert code.degree == 0
    assert code.finite_state_machine().num_states == 1
    assert code.free_distance() == free_distance

    # Test against general class
    feedforward_polynomials = np.zeros((n - 1, n), dtype=int)
    for i in range(n - 1):
        feedforward_polynomials[i, i] = 1
        feedforward_polynomials[i, n - 1] = h_row[i]
    code1 = komm.ConvolutionalCode(feedforward_polynomials)
    for _ in range(100):
        input = rng.integers(0, 2, size=50 * (n - 1))
        np.testing.assert_equal(code.encode(input), code1.encode(input))


def test_high_rate_convolutional_code_memory_order_below_degree():
    # Entries share factors with the last one
    code = komm.HighRateConvolutionalCode([0b11, 0b111, 0b1001])
    np.testing.assert_equal(code.constraint_lengths, [2, 1])
    assert code.memory_order == 2
    assert code.degree == 3
    code1 = komm.TerminatedConvolutionalCode(code, 5, "zero-termination")
    assert code1.length == 21


@pytest.mark.parametrize(
    "h_row, message",
    [
        ([0o5], "'h_row' must have at least two entries"),
        ([0b11, 0], "last entry of 'h_row' must have constant term 1"),
        ([0b111, 0b101, 0], "last entry of 'h_row' must have constant term 1"),
        ([0, 0], "last entry of 'h_row' must have constant term 1"),
        ([0b11, 0b10], "last entry of 'h_row' must have constant term 1"),
        ([0b111, 0b101, 0b110], "last entry of 'h_row' must have constant term 1"),
        ([0b11, 0b11], "entries of 'h_row' must be coprime"),
        ([0b101, 0b11], "entries of 'h_row' must be coprime"),
        ([0b110, 0b11], "entries of 'h_row' must be coprime"),
        ([0b11, 0b101, 0b1001], "entries of 'h_row' must be coprime"),
    ],
)
def test_high_rate_convolutional_code_degenerate_h_row(h_row, message):
    with pytest.raises(ValueError, match=message):
        komm.HighRateConvolutionalCode(h_row)


def test_high_rate_convolutional_code_binary_polynomials():
    code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
    assert repr(komm.HighRateConvolutionalCode(code.h_row)) == repr(code)


def test_high_rate_convolutional_code_invalid_h_row():
    with pytest.raises(TypeError, match="'h_row' must contain only integers"):
        komm.HighRateConvolutionalCode([0o117, 109.7])
    with pytest.raises(ValueError, match="elements of 'h_row' must be at least 0"):
        komm.HighRateConvolutionalCode([0o117, -3])
    with pytest.raises(ValueError, match="'h_row' must be a 1D-array"):
        komm.HighRateConvolutionalCode([[0o117, 0o155]])

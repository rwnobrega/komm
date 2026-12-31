from functools import reduce
from itertools import combinations
from math import prod

import numpy as np
import pytest

import komm
from komm._algebra.domain import gcd
from komm._algebra.ring import determinant
from komm._util.bit_operations import int_to_bits
from komm._util.matrices import (
    boolean_matmul,
    invariant_factors,
    matmul,
    matrix_power,
    null_matrix,
    polynomial_rank,
    pseudo_inverse,
    rank,
    row_span,
    rref,
    solution_set,
    trellis_oriented_form,
    xrref,
)


@pytest.mark.parametrize(
    "x_shape, y_shape",
    [
        ((7,), (7, 3)),
        ((4, 7), (7, 3)),
        ((2, 3, 300), (300, 5)),
        ((4, 0), (0, 3)),
        ((4, 3), (3, 0)),
    ],
)
def test_matmul(x_shape, y_shape, rng):
    x = rng.integers(0, 2, x_shape)
    y = rng.integers(0, 2, y_shape)
    np.testing.assert_equal(matmul(x, y), x @ y % 2)
    np.testing.assert_equal(boolean_matmul(x, y), x @ y > 0)


@pytest.mark.parametrize("size", range(1, 6))
@pytest.mark.parametrize("exponent", [0, 1, 2, 3, 10, 101])
def test_matrix_power(size, exponent, rng):
    matrix = rng.integers(0, 2, (size, size))
    expected = np.eye(size, dtype=int)
    for _ in range(exponent):
        expected = expected @ matrix % 2
    np.testing.assert_equal(matrix_power(matrix, exponent), expected)


def test_matrix_power_invalid_exponent():
    with pytest.raises(ValueError, match="'exponent' must be a non-negative integer"):
        matrix_power([[1, 1], [1, 0]], -1)
    with pytest.raises(TypeError, match="'exponent' must be an integer"):
        matrix_power([[1, 1], [1, 0]], 2.0)  # type: ignore


@pytest.mark.parametrize(
    "shape",
    [(0, 4), (1, 4), (5, 3), (6, 10)],
)
def test_row_span(shape, rng):
    matrix = rng.integers(0, 2, shape)
    r = shape[0]
    messages = int_to_bits(np.arange(2**r), width=r).reshape(2**r, r)
    np.testing.assert_equal(row_span(matrix), matmul(messages, matrix))


@pytest.mark.parametrize(
    "matrix, expected",
    [
        (
            [[1, 0], [1, 1]],
            [[1, 0], [0, 1]],
        ),
        (
            [[1, 1], [1, 0]],
            [[1, 0], [0, 1]],
        ),
        (
            [[1, 1], [1, 1]],
            [[1, 1], [0, 0]],
        ),
        (
            [[1, 1, 0], [1, 0, 1], [0, 1, 1]],
            [[1, 0, 1], [0, 1, 1], [0, 0, 0]],
        ),
        (
            [[1, 0], [1, 1], [0, 1]],
            [[1, 0], [0, 1], [0, 0]],
        ),
        (
            [[1, 0, 1, 1], [0, 1, 1, 0]],
            [[1, 0, 1, 1], [0, 1, 1, 0]],
        ),
        (
            [[0, 1, 1, 0], [1, 0, 1, 1]],
            [[1, 0, 1, 1], [0, 1, 1, 0]],
        ),
        (
            [[0, 1, 1], [1, 1, 0], [1, 0, 1]],
            [[1, 0, 1], [0, 1, 1], [0, 0, 0]],
        ),
    ],
)
def test_rref_basic(matrix, expected):
    np.testing.assert_equal(rref(matrix), expected)


@pytest.mark.parametrize("size", range(1, 11))
def test_rref_zero_matrix(size):
    matrix = np.zeros((size, size), dtype=int)
    expected = np.zeros((size, size), dtype=int)
    np.testing.assert_equal(rref(matrix), expected)


@pytest.mark.parametrize("size", range(1, 11))
def test_rref_identity(size):
    matrix = np.eye(size, dtype=int)
    expected = np.eye(size, dtype=int)
    np.testing.assert_equal(rref(matrix), expected)


@pytest.mark.parametrize("size", range(1, 11))
def test_rref_properties(size, rng):
    for _ in range(10):
        matrix = rng.integers(0, 2, size=(size, size))
        result = rref(matrix)

        # Check that the result has the same shape
        assert result.shape == matrix.shape

        # Check that the result is binary
        assert np.all(np.logical_or(result == 0, result == 1))

        # Leading coefficient of a nonzero row is 1
        for i in range(result.shape[0]):
            leading_ones = np.flatnonzero(result[i] == 1)
            if leading_ones.size > 0:
                lead_col = leading_ones[0]
                assert result[i, lead_col] == 1

        # All entries above and below a leading 1 are 0
        for i in range(result.shape[0]):
            leading_ones = np.flatnonzero(result[i] == 1)
            if leading_ones.size > 0:
                lead_col = leading_ones[0]
                assert np.all(result[:i, lead_col] == 0)  # above
                assert np.all(result[i + 1 :, lead_col] == 0)  # below

        # The leading 1 in each row is to the right of the leading 1 in the previous row
        for i in range(1, result.shape[0]):
            leading_ones = np.flatnonzero(result[i] == 1)
            prev_leading_ones = np.flatnonzero(result[i - 1] == 1)
            if leading_ones.size > 0 and prev_leading_ones.size > 0:
                assert leading_ones[0] > prev_leading_ones[0]

        # The rank is maintained
        assert rank(matrix) == rank(result)


@pytest.mark.parametrize("n_rows", range(1, 6))
@pytest.mark.parametrize("n_cols", range(1, 6))
def test_xrref_random(n_rows, n_cols, rng):
    for _ in range(100):
        matrix = rng.integers(0, 2, size=(n_rows, n_cols))
        row_transform, reduced, _ = xrref(matrix)
        np.testing.assert_equal(np.dot(row_transform, matrix) % 2, reduced)


@pytest.mark.parametrize("n_rows", range(1, 6))
@pytest.mark.parametrize("n_cols", range(1, 6))
def test_pseudo_inverse_random(n_rows, n_cols, rng):
    for _ in range(100):
        matrix = rng.integers(0, 2, size=(n_rows, n_cols))
        p_inv = pseudo_inverse(matrix)
        assert p_inv.shape == (n_cols, n_rows)
        assert rank(matrix) == rank(p_inv)
        np.testing.assert_equal((matrix @ p_inv @ matrix) % 2, matrix)
        np.testing.assert_equal((p_inv @ matrix @ p_inv) % 2, p_inv)
        if rank(matrix) == n_rows:
            eye = np.eye(n_rows, dtype=int)
            np.testing.assert_equal((matrix @ p_inv) % 2, eye)
        if rank(matrix) == n_cols:
            eye = np.eye(n_cols, dtype=int)
            np.testing.assert_equal((p_inv @ matrix) % 2, eye)


@pytest.mark.parametrize("n_rows", range(6))
@pytest.mark.parametrize("n_cols", range(6))
def test_solution_set_random(n_rows, n_cols, rng):
    for _ in range(100):
        matrix = rng.integers(0, 2, size=(n_rows, n_cols))
        vector = rng.integers(0, 2, size=n_cols)
        if rank(np.vstack([matrix, vector])) > rank(matrix):
            with pytest.raises(ValueError, match="system has no solution"):
                solution_set(matrix, vector)
            continue
        particular, kernel = solution_set(matrix, vector)
        np.testing.assert_equal(particular @ matrix % 2, vector)
        np.testing.assert_equal(kernel @ matrix % 2, 0)
        assert rank(kernel) == kernel.shape[0] == n_rows - rank(matrix)


def spans(matrix):
    n_cols = matrix.shape[1]
    leading = np.argmax(matrix, axis=1)
    trailing = n_cols - 1 - np.argmax(matrix[:, ::-1], axis=1)
    return leading, trailing


def state_profile(matrix):
    leading, trailing = spans(matrix)
    n_cols = matrix.shape[1]
    active = [(leading < t) & (trailing >= t) for t in range(n_cols + 1)]
    return [int(np.count_nonzero(a)) for a in active]


@pytest.mark.parametrize(
    "matrix, expected, profile",
    [
        (  # [LC04, Examples 9.1 and 9.4]
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 0, 1, 1, 1, 1],
                [0, 0, 1, 1, 0, 0, 1, 1],
                [0, 1, 0, 1, 0, 1, 0, 1],
            ],
            [
                [1, 1, 1, 1, 0, 0, 0, 0],
                [0, 1, 0, 1, 1, 0, 1, 0],
                [0, 0, 1, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 1, 1, 1, 1],
            ],
            [0, 1, 2, 3, 2, 3, 2, 1, 0],
        ),
        (  # [LC04, Example 9.10]
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
                [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
                [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1],
                [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1],
                [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],
                [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
            ],
            [
                [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
            ],
            [0, 1, 2, 3, 3, 4, 4, 4, 3, 4, 4, 4, 3, 3, 2, 1, 0],
        ),
        (  # [MacK03, Sec. 25.4]
            [
                [1, 0, 0, 0, 1, 0, 1],
                [0, 1, 0, 0, 1, 1, 0],
                [0, 0, 1, 0, 1, 1, 1],
                [0, 0, 0, 1, 0, 1, 1],
            ],
            [
                [1, 1, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 1, 1, 0],
                [0, 0, 1, 1, 1, 0, 0],
                [0, 0, 0, 1, 0, 1, 1],
            ],
            [0, 1, 2, 3, 3, 2, 1, 0],
        ),
    ],
)
def test_trellis_oriented_form_books(matrix, expected, profile):
    # The form is not unique: check row space and spans
    tof = trellis_oriented_form(matrix)
    expected = np.asarray(expected)
    assert rank(np.vstack([tof, expected])) == tof.shape[0]
    np.testing.assert_equal(spans(tof), spans(expected))
    assert state_profile(tof) == profile


@pytest.mark.parametrize("n_rows", range(1, 7))
@pytest.mark.parametrize("n_cols", range(1, 9))
def test_trellis_oriented_form_random(n_rows, n_cols, rng):
    for _ in range(20):
        matrix = rng.integers(0, 2, size=(n_rows, n_cols))
        tof = trellis_oriented_form(matrix)
        r = rank(matrix)
        assert tof.shape == (r, n_cols)
        assert rank(np.vstack([matrix, tof])) == r
        leading, trailing = spans(tof)
        assert np.unique(leading).size == r
        assert np.unique(trailing).size == r
        # Active rows give the minimal state profile
        for t, active in enumerate(state_profile(tof)):
            assert active == rank(matrix[:, :t]) + rank(matrix[:, t:]) - r


@pytest.mark.parametrize(
    "matrix, factors",
    [
        (  # [McE98, pp. 1128–1129]
            [
                [0b1, 0b111, 0b101, 0b11],
                [0b10, 0b111, 0b100, 0b1],
            ],
            [0b1, 0b111],
        ),
        (  # [JZ15, pp. 63–65]
            [
                [0b11, 0b10, 0b1],
                [0b100, 0b1, 0b111],
            ],
            [0b1, 0b1],
        ),
        (
            [
                [0b1, 0b0, 0b0],
                [0b0, 0b1, 0b0],
            ],
            [0b1, 0b1],
        ),
        (
            [
                [0b1001, 0b0, 0b0, 0b1010],
                [0b0, 0b1001, 0b0, 0b1101],
                [0b0, 0b0, 0b1001, 0b1011],
            ],
            [0b1, 0b1001, 0b1001],
        ),
        (
            [
                [0b11, 0b101, 0b1111],
                [0b0, 0b1010, 0b100],
            ],
            [0b1, 0b110],
        ),
    ],
)
def test_invariant_factors(matrix, factors):
    assert invariant_factors(matrix) == [komm.BinaryPolynomial(f) for f in factors]


def test_invariant_factors_minors(rng):
    # First i factors multiply to gcd of i x i minors
    for _ in range(200):
        k = int(rng.integers(1, 4))
        n = int(rng.integers(k, k + 3))
        matrix = rng.integers(0, 16, size=(k, n))
        factors = invariant_factors(matrix)
        poly = [[komm.BinaryPolynomial(int(a)) for a in row] for row in matrix]
        for i in range(1, k + 1):
            minors = [
                determinant([[poly[r][c] for c in cols] for r in rows])
                for rows in combinations(range(k), i)
                for cols in combinations(range(n), i)
            ]
            one, zero = komm.BinaryPolynomial(1), komm.BinaryPolynomial(0)
            expected = prod(factors[:i], start=one) if i <= len(factors) else zero
            assert reduce(gcd, minors) == expected


def test_polynomial_rank(rng):
    # Rank is the number of invariant factors
    for _ in range(200):
        k = int(rng.integers(1, 4))
        n = int(rng.integers(k, k + 3))
        matrix = rng.integers(0, 16, size=(k, n))
        assert polynomial_rank(matrix) == len(invariant_factors(matrix))
        assert polynomial_rank(matrix.T) == len(invariant_factors(matrix))


def test_null_matrix(rng):
    for _ in range(200):
        r, n = rng.integers(1, 8, size=2)
        matrix = rng.integers(0, 2, size=(r, n))
        null = null_matrix(matrix)
        np.testing.assert_equal(matrix @ null.T % 2, 0)
        assert rank(null) == null.shape[0] == n - rank(matrix)

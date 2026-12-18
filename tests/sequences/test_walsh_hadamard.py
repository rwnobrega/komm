from itertools import combinations

import numpy as np
import pytest

import komm


@pytest.mark.parametrize("length", [2, 4, 8, 16, 32, 64])
def test_walsh_hadamard_index_0(length):
    walsh_hadamard = komm.WalshHadamardSequence(length, index=0)
    np.testing.assert_equal(
        walsh_hadamard.sequence,
        [1] * length,
    )


@pytest.mark.parametrize("length", [2, 4, 8, 16, 32, 64])
def test_walsh_hadamard_index_1(length):
    walsh_hadamard = komm.WalshHadamardSequence(length, index=1)
    np.testing.assert_equal(
        walsh_hadamard.sequence,
        [1, -1] * (length // 2),
    )


@pytest.mark.parametrize("length", [4, 8, 16, 32, 64])
def test_walsh_hadamard_index_2(length):
    walsh_hadamard = komm.WalshHadamardSequence(length, index=2)
    np.testing.assert_equal(
        walsh_hadamard.sequence,
        [1, 1, -1, -1] * (length // 4),
    )


@pytest.mark.parametrize("m", range(7))
def test_walsh_hadamard_recursion(m):
    matrix = np.array([[1]])
    for _ in range(m):
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    for index, row in enumerate(matrix):
        walsh_hadamard = komm.WalshHadamardSequence(2**m, index=index)
        np.testing.assert_equal(walsh_hadamard.sequence, row)


@pytest.mark.parametrize("length", [2, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("ordering", ["natural", "sequency", "dyadic"])
def test_walsh_hadamard_orthogonality(length, ordering):
    walsh_hadamard = []
    for i in range(length):
        walsh_hadamard.append(komm.WalshHadamardSequence(length, ordering, index=i))
    for i1, i2 in combinations(range(length), 2):
        seq1 = walsh_hadamard[i1].sequence
        seq2 = walsh_hadamard[i2].sequence
        assert np.correlate(seq1, seq2) == (length if i1 == i2 else 0)


@pytest.mark.parametrize("length", [2, 4, 8, 16, 32, 64])
def test_walsh_hadamard_sequency_sign_changes(length):
    # Row $i$ must have exactly $i$ sign changes
    for index in range(length):
        walsh_hadamard = komm.WalshHadamardSequence(length, "sequency", index=index)
        assert np.sum(np.abs(np.diff(walsh_hadamard.bits))) == index


@pytest.mark.parametrize("length", [2, 4, 8, 16, 32, 64])
def test_walsh_hadamard_dyadic_sign_changes(length):
    # Row $i \oplus (i \gg 1)$ must have exactly $i$ sign changes
    for i in range(length):
        index = i ^ (i >> 1)
        walsh_hadamard = komm.WalshHadamardSequence(length, "dyadic", index=index)
        assert np.sum(np.abs(np.diff(walsh_hadamard.bits))) == i


@pytest.mark.parametrize(
    "ordering, matrix",
    [
        (
            "sequency",
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, -1, -1, -1, -1],
                [1, 1, -1, -1, -1, -1, 1, 1],
                [1, 1, -1, -1, 1, 1, -1, -1],
                [1, -1, -1, 1, 1, -1, -1, 1],
                [1, -1, -1, 1, -1, 1, 1, -1],
                [1, -1, 1, -1, -1, 1, -1, 1],
                [1, -1, 1, -1, 1, -1, 1, -1],
            ],
        ),
        (
            "dyadic",
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, -1, -1, -1, -1],
                [1, 1, -1, -1, 1, 1, -1, -1],
                [1, 1, -1, -1, -1, -1, 1, 1],
                [1, -1, 1, -1, 1, -1, 1, -1],
                [1, -1, 1, -1, -1, 1, -1, 1],
                [1, -1, -1, 1, 1, -1, -1, 1],
                [1, -1, -1, 1, -1, 1, 1, -1],
            ],
        ),
        (
            "natural",
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, -1, 1, -1, 1, -1, 1, -1],
                [1, 1, -1, -1, 1, 1, -1, -1],
                [1, -1, -1, 1, 1, -1, -1, 1],
                [1, 1, 1, 1, -1, -1, -1, -1],
                [1, -1, 1, -1, -1, 1, -1, 1],
                [1, 1, -1, -1, -1, -1, 1, 1],
                [1, -1, -1, 1, -1, 1, 1, -1],
            ],
        ),
    ],
)
def test_walsh_hadamard_wikipedia(ordering, matrix):
    # [https://en.wikipedia.org/wiki/Walsh_matrix]
    for index, row in enumerate(matrix):
        walsh_hadamard = komm.WalshHadamardSequence(8, ordering, index=index)
        np.testing.assert_equal(walsh_hadamard.sequence, row)


@pytest.mark.parametrize("length", [1, 2, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("ordering", ["natural", "sequency", "dyadic"])
def test_walsh_hadamard_minimal_polynomial(length, ordering):
    for index in range(length):
        walsh_hadamard = komm.WalshHadamardSequence(length, ordering, index=index)
        ref = komm.BinarySequence(walsh_hadamard.bits)
        assert walsh_hadamard.minimal_polynomial() == ref.minimal_polynomial()


def test_walsh_hadamard_invalid():
    with pytest.raises(ValueError, match="'length' must be a positive integer"):
        komm.WalshHadamardSequence(0)
    with pytest.raises(ValueError, match="'length' must be a power of two"):
        komm.WalshHadamardSequence(3)
    with pytest.raises(ValueError, match="'index' must satisfy 0 <= index < length"):
        komm.WalshHadamardSequence(4, index=4)
    with pytest.raises(TypeError, match="'index' must be an integer"):
        komm.WalshHadamardSequence(4, index=1.0)  # type: ignore
    with pytest.raises(ValueError, match="'ordering' must be 'natural', 'sequency'"):
        komm.WalshHadamardSequence(4, ordering="invalid")  # type: ignore

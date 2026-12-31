from math import comb

import numpy as np
import pytest

import komm
from komm._util.matrices import rref


def test_reed_muller_code_4_2_parameters():
    code = komm.ReedMullerCode(4, 2)
    assert (code.length, code.dimension, code.redundancy) == (16, 11, 5)
    assert code.minimum_distance() == 4


@pytest.mark.parametrize("mu", range(1, 7))
def test_reed_muller_code_parameters(mu):
    for rho in range(mu):
        code = komm.ReedMullerCode(mu, rho)
        assert code.length == 2**mu
        assert code.dimension == sum(comb(mu, i) for i in range(rho + 1))
        weights = np.flatnonzero(code.codeword_weight_distribution())
        assert code.minimum_distance() == weights[1]


def test_reed_muller_code_4_2_generator_matrix():
    code = komm.ReedMullerCode(4, 2)
    np.testing.assert_equal(
        code.generator_matrix,
        # fmt: off
        komm.int_to_bits(
            [0x8888, 0xA0A0, 0xAA00, 0xC0C0, 0xCC00, 0xF000, 0xAAAA, 0xCCCC, 0xF0F0, 0xFF00, 0xFFFF],
            width=16,
        ).reshape(-1, 16)
        # fmt: on
    )


def test_reed_muller_code_4_2_weight_distributions():
    code = komm.ReedMullerCode(4, 2)
    np.testing.assert_equal(
        code.codeword_weight_distribution(),
        [1, 0, 0, 0, 140, 0, 448, 0, 870, 0, 448, 0, 140, 0, 0, 0, 1],
    )
    np.testing.assert_equal(
        code.coset_leader_weight_distribution(),
        [1, 16, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    )


@pytest.mark.parametrize("mu", range(1, 7))
def test_reed_muller_code_weight_distribution(mu):
    for rho in range(mu):
        code1 = komm.ReedMullerCode(mu, rho)
        code2 = komm.BlockCode(generator_matrix=code1.generator_matrix)
        distribution = code1.codeword_weight_distribution()
        assert distribution == code2.codeword_weight_distribution()


@pytest.mark.parametrize("mu", range(2, 7))
def test_reed_muller_simplex_equivalence(mu):
    reed_muller = komm.ReedMullerCode(mu, 1)
    simplex = komm.SimplexCode(mu, lengthened=True)
    assert komm.Codebook.is_equivalent(reed_muller, simplex)


@pytest.mark.parametrize("mu", range(2, 5))
def test_reed_muller_hamming_equivalence(mu):
    reed_muller = komm.ReedMullerCode(mu, mu - 2)
    hamming = komm.HammingCode(mu, extended=True)
    assert komm.Codebook.is_equivalent(reed_muller, hamming)


@pytest.mark.parametrize("mu", range(3, 7))
def test_reed_muller_u_u_plus_v(mu):
    for rho in range(1, mu - 1):
        G = komm.ReedMullerCode(mu, rho).generator_matrix
        G1 = komm.ReedMullerCode(mu - 1, rho).generator_matrix
        G2 = komm.ReedMullerCode(mu - 1, rho - 1).generator_matrix
        blocks = [[G1, G1], [np.zeros_like(G2), G2]]
        np.testing.assert_equal(rref(G), rref(np.block(blocks)))


def test_reed_muller_code_4_2_GH_orthogonality():
    code = komm.ReedMullerCode(4, 2)
    np.testing.assert_equal(
        np.dot(code.generator_matrix, code.check_matrix.T) % 2,
        np.zeros((code.dimension, code.redundancy), dtype=int),
    )


def test_reed_muller_code_4_2_reed_partitions():
    code = komm.ReedMullerCode(4, 2)
    reed_partitions = code.reed_partitions()
    np.testing.assert_equal(
        reed_partitions[0],
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
    )
    np.testing.assert_equal(
        reed_partitions[1],
        [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]],
    )
    np.testing.assert_equal(
        reed_partitions[8],
        [[0, 4], [1, 5], [2, 6], [3, 7], [8, 12], [9, 13], [10, 14], [11, 15]],
    )


def test_reed_muller_code_5_1_encoder():
    code = komm.ReedMullerCode(5, 1)
    np.testing.assert_equal(
        code.encode([0, 0, 0, 0, 0, 1]),
        np.ones(32, dtype=int),
    )


def test_reed_muller_code_invalid_init():
    with pytest.raises(ValueError, match="'rho' must satisfy 0 <= rho < mu"):
        komm.ReedMullerCode(2, 2)
    with pytest.raises(ValueError, match="'rho' must satisfy 0 <= rho < mu"):
        komm.ReedMullerCode(3, -1)
    with pytest.raises(ValueError, match="'rho' must satisfy 0 <= rho < mu"):
        komm.ReedMullerCode(2, 3)
    with pytest.raises(TypeError, match="'rho' must be an integer"):
        komm.ReedMullerCode(3, 1.5)  # type: ignore

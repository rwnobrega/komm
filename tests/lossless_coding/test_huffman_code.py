from itertools import product

import numpy as np
import pytest

import komm

from .util import extended_pmf


@pytest.mark.parametrize(
    "counts, policy, codewords, average_length",
    [
        # [Say06, p. 47]
        ([2, 4, 2, 1, 1], "high", "10 00 11 010 011", 2.2),
        # [Say06, p. 44]
        ([2, 4, 2, 1, 1], "low", "01 1 000 0010 0011", 2.2),
        # [Hay04, p. 579]
        ([4, 2, 2, 1, 1], "high", "00 10 11 010 011", 2.2),
        # [Hay04, p. 620, Problem 9.11]
        ([1, 1, 2, 1, 1, 2, 1, 1], "high", "010 011 000 100 101 001 110 111", 3.0),
        ([1, 1, 2, 1, 1, 2, 1, 1], "low", "110 111 01 100 101 000 0010 0011", 3.0),
        # [CT06, p. 118, Example 5.6.1]
        ([25, 25, 20, 15, 15], "high", "01 10 11 000 001", 2.3),
    ],
)
def test_huffman_code_books(counts, policy, codewords, average_length):
    pmf = np.array(counts) / np.sum(counts)
    code = komm.HuffmanCode(pmf, policy=policy)
    assert code.codewords == [tuple(map(int, word)) for word in codewords.split()]
    assert np.isclose(code.average_length(pmf), average_length)


def test_huffman_code_original_paper():
    # [Huf52, p. 1100, Table II]
    pmf = np.array([20, 18, 10, 10, 10, 6, 6, 4, 4, 4, 4, 3, 1]) / 100
    code = komm.HuffmanCode(pmf, policy="low")
    codewords = "10 000 011 110 111 0101 00100 00101 01000 01001 00110 001110 001111"
    assert code.codewords == [tuple(map(int, word)) for word in codewords.split()]
    assert np.isclose(code.average_length(pmf), 3.42)


@pytest.mark.parametrize(
    "counts, policy, codewords",
    [
        ([4, 2, 2, 1, 1], "high", "00 01 10 110 111"),
        ([1, 1, 2, 1, 1, 2, 1, 1], "high", "000 001 010 011 100 101 110 111"),
        ([1, 1, 2, 1, 1, 2, 1, 1], "low", "010 011 00 100 101 110 1110 1111"),
    ],
)
def test_huffman_code_canonical(counts, policy, codewords):
    pmf = np.array(counts) / np.sum(counts)
    code = komm.HuffmanCode(pmf, policy=policy, assignment="canonical")
    assert code.codewords == [tuple(map(int, word)) for word in codewords.split()]


def test_huffman_code_extended():
    # [Hay04, p. 620, Problem 9.13]
    pmf1 = [0.7, 0.15, 0.15]
    code1 = komm.HuffmanCode(pmf1)
    assert np.isclose(code1.average_length(pmf1), 1.3)
    pmf2 = extended_pmf(pmf1, 2)
    code2 = komm.HuffmanCode(pmf2)
    assert np.isclose(code2.average_length(pmf2) / 2, 1.1975)


@pytest.mark.parametrize("policy", ["high", "low"])
@pytest.mark.parametrize("source_cardinality", range(2, 7))
def test_huffman_code_optimal(policy, source_cardinality, rng):
    # All lengths that satisfy Kraft inequality
    S = source_cardinality
    lengths = np.array(list(product(range(1, S), repeat=S)))
    lengths = lengths[np.sum(0.5**lengths, axis=1) <= 1]
    for _ in range(10):
        pmf = rng.dirichlet(np.ones(S))
        code = komm.HuffmanCode(pmf, policy=policy)
        assert np.isclose(code.average_length(pmf), np.min(lengths @ pmf))


@pytest.mark.parametrize("source_cardinality", range(2, 7))
@pytest.mark.parametrize("order", range(1, 4))
def test_huffman_code_policy(source_cardinality, order, rng):
    counts = rng.integers(1, 6, source_cardinality)  # Small, for ties
    pmf = extended_pmf(counts / counts.sum(), order)
    code_high = komm.HuffmanCode(pmf, policy="high")
    code_low = komm.HuffmanCode(pmf, policy="low")
    assert np.isclose(code_high.average_length(pmf), code_low.average_length(pmf))


@pytest.mark.parametrize("policy", ["high", "low"])
@pytest.mark.parametrize("source_cardinality", range(2, 7))
@pytest.mark.parametrize("order", range(1, 4))
def test_huffman_code_complete(policy, source_cardinality, order, rng):
    # Full binary tree, so Kraft equality holds.
    pmf = extended_pmf(rng.dirichlet(np.ones(source_cardinality)), order)
    code = komm.HuffmanCode(pmf, policy=policy)
    assert code.kraft_parameter() == 1


@pytest.mark.parametrize("policy", ["high", "low"])
@pytest.mark.parametrize("source_cardinality", range(2, 7))
@pytest.mark.parametrize("order", range(1, 4))
def test_huffman_code_assignment(policy, source_cardinality, order, rng):
    # Assignment preserves the lengths, and 'canonical' agrees with 'from_lengths'.
    counts = rng.integers(1, 6, source_cardinality)  # Small, for ties
    pmf = extended_pmf(counts / counts.sum(), order)
    code_tree = komm.HuffmanCode(pmf, policy=policy)
    code_canonical = komm.HuffmanCode(pmf, policy=policy, assignment="canonical")
    assert code_canonical.lengths == code_tree.lengths
    assert np.isclose(code_canonical.average_length(pmf), code_tree.average_length(pmf))
    expected = komm.SymbolCode.from_lengths(code_tree.lengths)
    assert code_canonical.enc_mapping == expected.enc_mapping


@pytest.mark.parametrize(
    "pmf, message",
    [
        ([0.5, 0.5, 0.1], "'pmf' must sum to 1.0"),
        ([[0.5], [0.5]], "'pmf' must be a 1D-array"),
        ([1.0], "'pmf' must have size at least 2"),
    ],
)
def test_huffman_code_invalid_pmf(pmf, message):
    with pytest.raises(ValueError, match=message):
        komm.HuffmanCode(pmf)


def test_huffman_code_invalid_policy():
    with pytest.raises(ValueError, match="'policy' must be 'high' or 'low'"):
        komm.HuffmanCode([0.5, 0.5], policy="unknown")  # type: ignore


def test_huffman_code_invalid_assignment():
    with pytest.raises(ValueError, match="'assignment' must be 'tree' or 'canonical'"):
        komm.HuffmanCode([0.5, 0.5], assignment="unknown")  # type: ignore

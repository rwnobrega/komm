import numpy as np
import pytest

import komm
from komm._lossless_coding.util import is_prefix_free


@pytest.mark.parametrize(
    "pmf, codewords, average_length",
    [
        (
            [0.25, 0.5, 0.125, 0.125],
            [(0, 0, 1), (1, 0), (1, 1, 0, 1), (1, 1, 1, 1)],
            2.75,
        ),
        (
            [0.25, 0.25, 0.2, 0.15, 0.15],
            [(0, 0, 1), (0, 1, 1), (1, 0, 0, 1), (1, 1, 0, 0), (1, 1, 1, 0)],
            3.5,
        ),
    ],
)
def test_shannon_fano_elias_code_cover_thomas(pmf, codewords, average_length):
    # [CT06, Sec. 5.9]
    code = komm.ShannonFanoEliasCode(pmf)
    assert code.codewords == codewords
    np.testing.assert_allclose(code.average_length(pmf), average_length)


def test_shannon_fano_elias_code_wikipedia():
    pmf = [1 / 3, 1 / 4, 1 / 6, 1 / 4]
    code = komm.ShannonFanoEliasCode(pmf)
    assert code.codewords == [(0, 0, 1), (0, 1, 1), (1, 0, 1, 0), (1, 1, 1)]


@pytest.mark.parametrize(
    "counts, codewords",
    [
        ([1, 1, 1], [(0, 0, 1), (1, 0, 0), (1, 1, 0)]),
        ([7, 1, 2], [(0, 1), (1, 1, 0, 0, 0), (1, 1, 1, 0)]),
    ],
)
def test_shannon_fano_elias_code_binary_boundary(counts, codewords):
    # Sums of the floats fall below 1/2 and 3/4.
    pmf = np.array(counts) / np.sum(counts)
    code = komm.ShannonFanoEliasCode(pmf)
    assert code.codewords == codewords


@pytest.mark.parametrize(
    "pmf, message",
    [
        ([0.5, 0.5, 0.1], "'pmf' must sum to 1.0"),
        ([0.5, 0.5, 1e-6], "'pmf' must sum to 1.0"),
        ([1.0, 1e-17], "'pmf' must sum to 1.0"),
        ([[0.5], [0.5]], "'pmf' must be a 1D-array"),
        ([1.0], "'pmf' must have size at least 2"),
    ],
)
def test_shannon_fano_elias_code_invalid_pmf(pmf, message):
    with pytest.raises(ValueError, match=message):
        komm.ShannonFanoEliasCode(pmf)


@pytest.mark.parametrize("pmf", [[0.5, 0.5, 0.0], [1.0, 0.0], [0.0, 0.4, 0.6]])
def test_shannon_fano_elias_code_zero_probability(pmf):
    with pytest.raises(ValueError, match="'pmf' must be positive"):
        komm.ShannonFanoEliasCode(pmf)


@pytest.mark.parametrize("S", range(2, 7))
def test_shannon_fano_elias_code_kraft(S, rng):
    # Each 2^-l(x) lies in (p(x) / 4, p(x) / 2].
    for _ in range(10):
        pmf = rng.dirichlet(np.ones(S))
        code = komm.ShannonFanoEliasCode(pmf)
        assert 0.25 < code.kraft_parameter() <= 0.5


def test_shannon_fano_elias_code_almost_deterministic():
    code = komm.ShannonFanoEliasCode([1e-17, 1.0])
    assert code.lengths == [58, 1]
    assert is_prefix_free(code.codewords)

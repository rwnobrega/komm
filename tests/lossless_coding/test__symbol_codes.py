from functools import partial
from itertools import chain

import numpy as np
import pytest

import komm
import komm.abc
from komm._lossless_coding.util import is_prefix_free

from .util import extended_pmf


@pytest.fixture(
    params=[
        komm.SymbolCode.from_codewords([(0,), (1, 0), (1, 1)]),
        komm.HuffmanCode([0.2, 0.4, 0.2, 0.1, 0.1]),
        komm.FanoCode([0.2, 0.4, 0.2, 0.1, 0.1]),
        komm.ShannonCode([0.2, 0.4, 0.2, 0.1, 0.1]),
        komm.ShannonFanoEliasCode([0.2, 0.4, 0.2, 0.1, 0.1]),
        komm.TruncatedBinaryCode(5),
    ],
    ids=lambda code: type(code).__name__,
)
def code(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture(
    params=[
        partial(komm.HuffmanCode, policy="high", assignment="tree"),
        partial(komm.HuffmanCode, policy="low", assignment="tree"),
        partial(komm.HuffmanCode, policy="high", assignment="canonical"),
        partial(komm.HuffmanCode, policy="low", assignment="canonical"),
        partial(komm.FanoCode, assignment="tree"),
        partial(komm.FanoCode, assignment="canonical"),
        partial(komm.ShannonCode, assignment="cumulative"),
        partial(komm.ShannonCode, assignment="canonical"),
        partial(komm.ShannonFanoEliasCode),
    ],
    ids=[
        "HuffmanCode-high-tree",
        "HuffmanCode-low-tree",
        "HuffmanCode-high-canonical",
        "HuffmanCode-low-canonical",
        "FanoCode-tree",
        "FanoCode-canonical",
        "ShannonCode-cumulative",
        "ShannonCode-canonical",
        "ShannonFanoEliasCode",
    ],
)
def constructor(request: pytest.FixtureRequest):
    return request.param


def test_symbol_codes_instance(code: komm.abc.SymbolCode):
    assert isinstance(code, komm.abc.SymbolCode)


def test_symbol_codes_encode_decode(code: komm.abc.SymbolCode, rng):
    x = rng.integers(0, code.source_cardinality, 1000)
    np.testing.assert_equal(code.decode(code.encode(x)), x)


@pytest.mark.parametrize("S", range(2, 7))
@pytest.mark.parametrize("k", range(1, 4))
def test_symbol_codes_random_pmf(constructor, S, k, rng):
    # Shannon–Fano–Elias spends one bit more
    excess = 2 if constructor.func is komm.ShannonFanoEliasCode else 1
    # Extended source of order k
    for _ in range(10):
        pmf = rng.dirichlet(np.ones(S))
        entropy = komm.entropy(pmf)
        pmf_k = extended_pmf(pmf, k)
        code: komm.abc.SymbolCode = constructor(pmf_k)
        rate = code.average_length(pmf_k) / k
        assert is_prefix_free(code.codewords)
        assert code.kraft_parameter() <= 1
        assert entropy <= rate <= entropy + excess / k
        pmf1_k = extended_pmf(rng.permutation(pmf), k)
        code1: komm.abc.SymbolCode = constructor(pmf1_k)
        np.testing.assert_allclose(rate, code1.average_length(pmf1_k) / k)


@pytest.mark.parametrize("S", range(2, 7))
@pytest.mark.parametrize("k", range(1, 4))
def test_symbol_codes_random_encode_decode(constructor, S, k, rng):
    pmf = extended_pmf(rng.dirichlet(np.ones(S)), k)
    dms = komm.DiscreteMemorylessSource(pmf)
    code: komm.abc.SymbolCode = constructor(pmf)
    x = dms.emit(1000)
    np.testing.assert_equal(x, code.decode(code.encode(x)))


@pytest.mark.parametrize("S", range(2, 7))
@pytest.mark.parametrize("k", range(1, 4))
def test_symbol_codes_random_single(constructor, S, k, rng):
    pmf = extended_pmf(rng.dirichlet(np.ones(S)), k)
    dms = komm.DiscreteMemorylessSource(pmf)
    code: komm.abc.SymbolCode = constructor(pmf)
    x = dms.emit(1000)
    y = code.encode(x)
    assert list(chain.from_iterable(map(code.encode_single, x))) == y.tolist()
    symbols = iter(y)
    assert [code.decode_single(symbols) for _ in x] == x.tolist()
    assert list(symbols) == []


@pytest.mark.parametrize("S", range(2, 7))
def test_symbol_codes_deterministic(constructor, S):
    if constructor.func in (komm.ShannonCode, komm.ShannonFanoEliasCode):
        return
    for i in range(S):
        pmf = np.eye(S)[i]
        code: komm.abc.SymbolCode = constructor(pmf)
        np.testing.assert_allclose(code.average_length(pmf), 1)
        message = np.full(10, i)
        np.testing.assert_equal(code.decode(code.encode(message)), message)


@pytest.mark.parametrize("cls", [komm.HuffmanCode, komm.FanoCode, komm.ShannonCode])
def test_symbol_codes_keyword_only(cls):
    with pytest.raises(TypeError, match="takes 2 positional arguments"):
        cls([0.5, 0.5], "canonical")


def test_symbol_codes_incomplete(code: komm.abc.SymbolCode):
    codeword = max(code.codewords, key=len)
    with pytest.raises(ValueError, match="input contains an incomplete codeword"):
        code.decode_single(iter(codeword[:-1]))
    with pytest.raises(ValueError, match="input contains an incomplete codeword"):
        code.decode(codeword[:-1])

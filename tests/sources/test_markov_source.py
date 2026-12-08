from re import escape, fullmatch

import numpy as np
import pytest

import komm

T2 = [[0, 1], [1, 0]]
P2 = [[0.5, 0.5], [0.5, 0.5]]


def test_markov_source_gallager():
    # [Gal08, Sec. 2.8]
    source = komm.MarkovSource(
        transitions=[[0, 1], [2, 3], [0, 1], [2, 3]],
        pmfs=[[0.9, 0.1], [0.5, 0.5], [0.5, 0.5], [0.1, 0.9]],
    )
    pi = source.chain.stationary_distribution()
    np.testing.assert_allclose(pi, [5 / 12, 1 / 12, 1 / 12, 5 / 12])
    entropy_rate = (10 * komm.binary_entropy(0.1) + 2) / 12
    np.testing.assert_allclose(source.entropy_rate(), entropy_rate)


def test_markov_source_frequencies():
    source = komm.MarkovSource(
        transitions=[[0, 1], [2, 3], [0, 1], [2, 3]],
        pmfs=[[0.9, 0.1], [0.5, 0.5], [0.5, 0.5], [0.1, 0.9]],
    )
    x = source.emit(100_000)
    states = 2 * x[:-2] + x[1:-1]  # Last two symbols
    counts = np.zeros((4, 2))
    np.add.at(counts, (states, x[2:]), 1)
    state_freqs = counts.sum(axis=1) / counts.sum()
    pi = source.chain.stationary_distribution()
    np.testing.assert_allclose(state_freqs, pi, atol=0.02)
    symbol_freqs = counts / counts.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(symbol_freqs, source.pmfs, atol=0.02)


@pytest.mark.parametrize(
    "initial_state, pattern",
    [
        (0, "(0|11)*1?"),
        (1, "1(0|11)*1?"),
    ],
)
def test_markov_source_even_process(initial_state, pattern):
    # Runs of ones between zeros have even length
    source = komm.MarkovSource(
        transitions=[[0, 1], [0, 0]],
        pmfs=[[0.5, 0.5], [0, 1]],
    )
    x = source.emit(1000, initial_state=initial_state)
    assert fullmatch(pattern, "".join(map(str, x)))
    np.testing.assert_allclose(source.entropy_rate(), 2 / 3)


def test_markov_source_one_state():
    pmf = [1 / 2, 1 / 4, 1 / 8, 1 / 8]
    source = komm.MarkovSource(transitions=[[0, 0, 0, 0]], pmfs=[pmf])
    dms = komm.DiscreteMemorylessSource(pmf)
    np.testing.assert_allclose(source.entropy_rate(), dms.entropy_rate())


@pytest.mark.parametrize(
    "transitions, pmfs, message",
    [
        ([0, 1], P2, "'transitions' must be a 2D-array"),
        ([[0, 2], [1, 0]], P2, "elements of 'transitions' must be in [0:2)"),
        (T2, [[0.5, 0.5]], "'pmfs' must have shape (2, 2) (got (1, 2))"),
        (T2, [[1.5, -0.5], [0.5, 0.5]], "'pmfs' must be non-negative"),
        (T2, [[0.5, 0.6], [0.5, 0.5]], "rows of 'pmfs' must sum to 1.0"),
    ],
)
def test_markov_source_invalid(transitions, pmfs, message):
    with pytest.raises(ValueError, match=escape(message)):
        komm.MarkovSource(transitions, pmfs)


@pytest.mark.parametrize(
    "initial_state, error, message",
    [
        (2, ValueError, "'initial_state' must be in [0:2) (got 2)"),
        (-1, ValueError, "'initial_state' must be in [0:2) (got -1)"),
        (1.0, TypeError, "'initial_state' must be an integer (got float)"),
    ],
)
def test_markov_source_invalid_initial_state(initial_state, error, message):
    source = komm.MarkovSource(T2, P2)
    with pytest.raises(error, match=escape(message)):
        source.emit(1, initial_state=initial_state)


@pytest.mark.parametrize(
    "steps, error, message",
    [
        (-1, ValueError, "'steps' must be a non-negative integer"),
        (1.0, TypeError, "'steps' must be an integer"),
    ],
)
def test_markov_source_invalid_steps(steps, error, message):
    source = komm.MarkovSource(T2, P2)
    with pytest.raises(error, match=message):
        source.emit(steps)


def test_markov_source_emit_empty():
    symbols = komm.MarkovSource(T2, P2).emit(0)
    assert symbols.shape == (0,)
    assert np.issubdtype(symbols.dtype, np.integer)


def test_markov_source_entropy_rate_reducible():
    source = komm.MarkovSource([[0, 0], [1, 1]], P2)
    assert source.emit(5).shape == (5,)
    with pytest.raises(NotImplementedError, match="irreducible chains"):
        source.entropy_rate()


def test_markov_source_repr():
    source = komm.MarkovSource([[0, 0]], [[0.5, 0.5]])
    assert repr(source) == "MarkovSource(transitions=[[0, 0]], pmfs=[[0.5, 0.5]])"


def test_markov_source_follows_global_rng():
    source = komm.MarkovSource(T2, P2)
    komm.global_rng.set(np.random.default_rng(1))
    x = source.emit(100)
    komm.global_rng.set(np.random.default_rng(1))
    np.testing.assert_equal(source.emit(100), x)

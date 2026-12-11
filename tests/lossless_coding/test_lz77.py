from re import escape

import numpy as np
import pytest

import komm


def test_lz77_original_paper():
    code = komm.LempelZiv77Code(
        search_size=9,
        lookahead_size=9,
        source_cardinality=3,
        target_cardinality=3,
    )
    source = [0, 0, 1, 0, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 2, 0, 2, 1, 0, 2, 1, 2, 0, 0]
    # Unlike the paper, pointers count backward
    tokens = [(1, 2, 1), (2, 3, 2), (3, 7, 2), (7, 8, 0)]
    target = [0, 0, 0, 2, 1, 0, 1, 1, 0, 2, 0, 2, 2, 1, 2, 2, 0, 2, 2, 0]
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_target(tokens), target)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.target_to_tokens(target), tokens)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


def test_lz77_abrantes():
    # [Abr00, p. 16]
    code = komm.LempelZiv77Code(
        search_size=8,
        lookahead_size=4,
        source_cardinality=3,
        search_buffer=[255] * 8,
    )
    alphabet = "ABC"
    source = [alphabet.index(x) for x in "AAAABABCCAABACCAAAABC"]
    expected = [
        (1, 0, "A"),
        (1, 3, "B"),
        (2, 2, "C"),
        (1, 1, "A"),
        (7, 3, "C"),
        (6, 3, "A"),
        (8, 2, "C"),
    ]
    tokens = [(p, l, alphabet.index(x)) for p, l, x in expected]
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


def test_lz77_sayood():
    # [Say06, p. 122]
    code = komm.LempelZiv77Code(
        search_size=7,
        lookahead_size=6,
        source_cardinality=256,
        search_buffer=[ord(x) for x in "cabraca"],
    )
    source = [ord(x) for x in "dabrarrarrad"]
    expected = [(1, 0, "d"), (7, 4, "r"), (3, 5, "d")]
    tokens = [(p, l, ord(x)) for p, l, x in expected]
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


def test_lz77_wikipedia():
    # [https://pt.wikipedia.org/wiki/LZ77]
    code = komm.LempelZiv77Code(search_size=8, lookahead_size=4, source_cardinality=256)
    expected = [
        (1, 0, "A"),
        (1, 0, "_"),
        (2, 1, "S"),
        (4, 2, "D"),
        (3, 2, "C"),
        (8, 3, "."),
    ]
    source = [ord(x) for x in "A_ASA_DA_CASA."]
    tokens = [(p, l, ord(x)) for p, l, x in expected]
    target = code.encode(source)
    # Wikipedia considers 4 + 3 + 8 = 15 bits instead of 3 + 2 + 8 = 13 bits per codeword
    assert target.size == 13 * len(expected)
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.decode(target), source)


@pytest.mark.parametrize(
    "source",
    [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, 0, 1, 2, 0, 0],
    ],
)
def test_lz77_special_input(source):
    code = komm.LempelZiv77Code(search_size=4, lookahead_size=3, source_cardinality=3)
    tokens = code.source_to_tokens(source)
    target = code.tokens_to_target(tokens)
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_target(tokens), target)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.target_to_tokens(target), tokens)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


@pytest.mark.parametrize("parameters", [(4, 8), (8, 4), (7, 8), (8, 8), (1, 8)])
@pytest.mark.parametrize("source_cardinality", [2, 4, 8])
@pytest.mark.parametrize("target_cardinality", [2, 4, 8])
def test_lz77_general(parameters, source_cardinality, target_cardinality, rng):
    search_size, lookahead_size = parameters
    code = komm.LempelZiv77Code(
        search_size=search_size,
        lookahead_size=lookahead_size,
        source_cardinality=source_cardinality,
        target_cardinality=target_cardinality,
    )

    # Check code parameters
    assert code.window_size == search_size + lookahead_size
    assert code.search_size == search_size
    assert code.lookahead_size == lookahead_size
    assert code.source_cardinality == source_cardinality
    assert code.target_cardinality == target_cardinality

    # Encode and decode empty input
    np.testing.assert_equal(code.encode([]), [])
    np.testing.assert_equal(code.decode([]), [])

    # Single-symbol message
    for symbol in range(source_cardinality):
        np.testing.assert_equal(code.decode(code.encode([symbol])), [symbol])

    # Random message
    source = rng.integers(0, source_cardinality, 1000)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


@pytest.mark.parametrize("k", range(100))
def test_lz77_zeros(k):
    code = komm.LempelZiv77Code(search_size=24, lookahead_size=8, source_cardinality=2)
    source = np.zeros(k, dtype=int)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


def test_lz77_invalid_input():
    code = komm.LempelZiv77Code(search_size=24, lookahead_size=8, source_cardinality=27)
    code.encode([0, 10, 26])
    with pytest.raises(ValueError, match=r"elements of 'source' must be in \[0:27\)"):
        code.encode([0, 10, 27])
    with pytest.raises(ValueError, match=r"elements of 'source' must be in \[0:27\)"):
        code.encode([-1, 10, 26])


@pytest.mark.parametrize("method", ["tokens_to_source", "tokens_to_target"])
@pytest.mark.parametrize(
    "token", [(5, 0, 0), (0, 0, 0), (1, 4, 0), (1, -1, 0), (1, 0, 3), (1, 0, -1)]
)
def test_lz77_invalid_tokens(method, token):
    code = komm.LempelZiv77Code(search_size=4, lookahead_size=4, source_cardinality=3)
    with pytest.raises(ValueError, match=escape(f"invalid token: {token}")):
        getattr(code, method)([token])


def test_lz77_invalid_construction():
    with pytest.raises(ValueError, match="'search_size' must be a positive integer"):
        komm.LempelZiv77Code(
            search_size=0,
            lookahead_size=4,
            source_cardinality=2,
        )

    with pytest.raises(ValueError, match="'lookahead_size' must be a positive integer"):
        komm.LempelZiv77Code(
            search_size=4,
            lookahead_size=0,
            source_cardinality=2,
        )

    with pytest.raises(ValueError, match="'target_cardinality' must be at least 2"):
        komm.LempelZiv77Code(
            search_size=4,
            lookahead_size=4,
            source_cardinality=2,
            target_cardinality=1,
        )


@pytest.mark.parametrize("source_cardinality", [1, 257])
def test_lz77_invalid_source_cardinality(source_cardinality):
    message = "'source_cardinality' must satisfy 2 <= source_cardinality <= 256"
    with pytest.raises(ValueError, match=message):
        komm.LempelZiv77Code(
            search_size=4,
            lookahead_size=4,
            source_cardinality=source_cardinality,
        )


@pytest.mark.parametrize(
    "search_buffer, error, message",
    [
        (
            [0, 0, 0],
            ValueError,
            "'search_buffer' must have shape (4,) (got (3,))",
        ),
        (
            [[0], [0], [0], [0]],
            ValueError,
            "'search_buffer' must have shape (4,) (got (4, 1))",
        ),
        (
            [0, 0, 0, 256],
            ValueError,
            "elements of 'search_buffer' must be in [0:256)",
        ),
        (
            [0, 0, 0, -1],
            ValueError,
            "elements of 'search_buffer' must be in [0:256)",
        ),
        (
            [0.0, 0.0, 0.0, 1.0],
            TypeError,
            "'search_buffer' must contain only integers",
        ),
    ],
)
def test_lz77_invalid_search_buffer(search_buffer, error, message):
    with pytest.raises(error, match=escape(message)):
        komm.LempelZiv77Code(
            search_size=4,
            lookahead_size=3,
            source_cardinality=2,
            search_buffer=search_buffer,
        )

from itertools import product
from math import ceil, log2

import numpy as np
import pytest

import komm


# Helper function for target_cardinality = 2 only
def len_compressed(dict_size, source_cardinality, incomplete=False):
    M = ceil(log2(source_cardinality))
    length = sum(ceil(log2(i)) + M for i in range(1, dict_size + 1))
    return length - M if incomplete else length


ASCII = [chr(n) for n in range(256)]


@pytest.mark.parametrize(
    "alphabet, message, dict_size, incomplete",
    [
        # Prof. Saquib Razak - Lempel–Ziv Compression Techniques - ICS202
        # https://faculty.kfupm.edu.sa/ICS/saquib/ICS202/Unit31_LZ78.pdf
        (ASCII, "ABBCBCABABCAABCAAB", 7, False),
        (ASCII, "BABAABRRRA", 7, True),
        (ASCII, "AAAAAAAAA", 4, True),
        # [Say06, Example 5.4.2]
        (" abow", "wabba wabba wabba wabba woo woo woo", 17, False),
    ],
)
def test_lz78_literature(alphabet, message, dict_size, incomplete):
    code = komm.LempelZiv78Code(len(alphabet))
    message = [alphabet.index(char) for char in message]
    compressed = code.encode(message)
    assert len(compressed) == len_compressed(dict_size, len(alphabet), incomplete)
    np.testing.assert_equal(code.decode(compressed), message)


def test_lz78_cover():
    # [CT06, pp. 442–443]
    code = komm.LempelZiv78Code(2)
    alphabet = "AB"
    source = [alphabet.index(x) for x in "ABBABBABBBAABABAA"]
    tokens = [(0, 0), (0, 1), (2, 0), (2, 1), (1, 1), (4, 0), (5, 0), (3, 0)]
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


def test_lz78_abrantes():
    # [Abr00, pp. 22–23]
    code = komm.LempelZiv78Code(3, preloaded=True)
    alphabet = "ABC"
    source = [alphabet.index(x) for x in "AAAABABCCAABACCAAAABC"]
    expected = [
        (1, "A"),
        (4, "B"),
        (1, "B"),
        (3, "C"),
        (5, "A"),
        (7, "A"),
        (4, "A"),
        (2, "C"),
    ]
    tokens = [(p, alphabet.index(x)) for p, x in expected]
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


def test_lz78_haykin():
    # [Hay04, Fig. 9.6, p. 580]
    code = komm.LempelZiv78Code(2, preloaded=True)
    source = [int(x) for x in "000101110010100101"]
    tokens = [(1, 0), (1, 1), (4, 1), (2, 0), (4, 0), (6, 0), (6, 1)]
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.decode(code.encode(source)), source)


#
def test_lz78_shor():
    # Prof. Peter Shor: Lempel–Ziv Notes - 18.310C, Spring 2010
    # https://math.mit.edu/~shor/18.310/lempel_ziv_notes.pdf
    code = komm.LempelZiv78Code(2)
    source = [ord(char) - ord("A") for char in "AABABBBABAABABBBABBABB"]
    tokens = [(0, 0), (1, 1), (2, 1), (0, 1), (2, 0), (5, 1), (4, 1), (3, 0), (7, -1)]
    target = [int(char) for char in "01110100101001011100101100111"]
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.tokens_to_target(tokens), target)
    np.testing.assert_equal(code.target_to_tokens(target), tokens)
    np.testing.assert_equal(code.encode(source), target)
    np.testing.assert_equal(code.decode(target), source)


def test_lz78_wikipedia():
    # [https://pt.wikipedia.org/wiki/LZ78]
    code = komm.LempelZiv78Code(256)
    expected = [
        (0, "A"),
        (0, "_"),
        (1, "S"),
        (1, "_"),
        (0, "D"),
        (4, "C"),
        (3, "A"),
    ]
    source = [ord(x) for x in "A_ASA_DA_CASA"]
    tokens = []
    for pointer, symbol in expected:
        tokens.append((pointer, ord(symbol)))
    target = code.encode(source)
    np.testing.assert_equal(code.source_to_tokens(source), tokens)
    np.testing.assert_equal(code.tokens_to_source(tokens), source)
    np.testing.assert_equal(code.decode(target), source)


@pytest.mark.parametrize(
    "message, compressed",
    [
        (  # Sec. 6.4, p. 119
            "1011010100010",
            "100011101100001000010",
        ),
        (  # Exercise 6.5, p. 120 / 128
            "000000000000100000000000",
            "010100110010110001100",
        ),
        (  # Exercise 6.6, p. 120 / 128
            "0100001000100010101000001",
            "00101011101100100100011010101000011",
        ),
    ],
)
def test_lz78_mackay(message, compressed):
    # [MacK03, Sec. 6.4]
    code = komm.LempelZiv78Code(2)
    message = [int(char) for char in message]
    compressed = [int(char) for char in compressed]
    np.testing.assert_equal(code.encode(message), compressed)
    np.testing.assert_equal(code.decode(compressed), message)


@pytest.mark.parametrize("source_cardinality", range(2, 21))
@pytest.mark.parametrize("target_cardinality", range(2, 21))
@pytest.mark.parametrize("preloaded", [False, True])
def test_lz78_general(source_cardinality, target_cardinality, preloaded, rng):
    code = komm.LempelZiv78Code(
        source_cardinality, target_cardinality, preloaded=preloaded
    )

    # Check code parameters
    assert code.source_cardinality == source_cardinality
    assert code.target_cardinality == target_cardinality
    assert code.preloaded == preloaded

    # Encode and decode empty input
    np.testing.assert_equal(code.encode([]), [])
    np.testing.assert_equal(code.decode([]), [])

    # Single-symbol message
    for symbol in range(source_cardinality):
        np.testing.assert_equal(code.decode(code.encode([symbol])), [symbol])

    # Random message
    message = rng.integers(0, source_cardinality, 1000)
    np.testing.assert_equal(code.decode(code.encode(message)), message)


@pytest.mark.parametrize("source_cardinality", [2, 3, 5, 256])
@pytest.mark.parametrize("target_cardinality", [2, 3, 8])
def test_lz78_preloaded_prefix(source_cardinality, target_cardinality, rng):
    # Same as encoding the alphabet first
    code = komm.LempelZiv78Code(source_cardinality, target_cardinality)
    preloaded = komm.LempelZiv78Code(
        source_cardinality, target_cardinality, preloaded=True
    )
    alphabet = list(range(source_cardinality))
    source = rng.integers(0, source_cardinality, 1000).tolist()
    tokens = code.source_to_tokens(alphabet + source)
    assert preloaded.source_to_tokens(source) == tokens[source_cardinality:]
    offset = code.encode(alphabet).size
    target = code.encode(alphabet + source)[offset:]
    np.testing.assert_equal(preloaded.encode(source), target)


@pytest.mark.parametrize("k", range(2, 13))
def test_lz78_zero_message(k):
    # All zero message: 0|00|000|0000...
    code = komm.LempelZiv78Code(2)
    message = []
    for r in range(1, k + 1):
        message.extend([0] * r)
    compressed = code.encode(message)
    assert len(message) == k * (k + 1) // 2
    assert len(compressed) == len_compressed(k, 2)
    np.testing.assert_equal(code.decode(compressed), message)


@pytest.mark.parametrize("k", range(2, 13))
def test_lz78_worst_case(k):
    # Worst case message: 0|1|00|01|10|11|000|001...
    # Prof. Peter Shor: Lempel–Ziv Notes - 18.310C, Spring 2010
    # https://math.mit.edu/~shor/18.310/lempel_ziv_notes.pdf
    code = komm.LempelZiv78Code(2)
    message = []
    for r in range(1, k + 1):
        for bits in product([0, 1], repeat=r):
            message.extend(bits)
    compressed = code.encode(message)
    assert len(message) == (k - 1) * 2 ** (k + 1) + 2
    assert len(compressed) == len_compressed(2 ** (k + 1) - 2, 2)
    np.testing.assert_equal(code.decode(compressed), message)


def test_lz78_invalid_input():
    code = komm.LempelZiv78Code(source_cardinality=27)
    code.encode([0, 10, 26])
    with pytest.raises(ValueError, match=r"elements of 'source' must be in \[0:27\)"):
        code.encode([0, 10, 27])
    with pytest.raises(ValueError, match=r"elements of 'source' must be in \[0:27\)"):
        code.encode([-1, 10, 26])
    with pytest.raises(TypeError, match="'source' must contain only integers"):
        code.encode([0, 10.5, 26])


@pytest.mark.parametrize("method", ["tokens_to_source", "tokens_to_target"])
@pytest.mark.parametrize(
    "tokens",
    [
        [(1, 0)],
        [(0, 1), (2, 0)],
        [(0, 3)],
        [(0, -1), (1, 0)],
        [(0, 1), (0, -1)],
    ],
)
def test_lz78_invalid_tokens(method, tokens):
    code = komm.LempelZiv78Code(source_cardinality=3)
    with pytest.raises(ValueError, match="invalid token"):
        getattr(code, method)(tokens)


@pytest.mark.parametrize("method", ["tokens_to_source", "tokens_to_target"])
@pytest.mark.parametrize("tokens", [[(4, 0)], [(1, 1), (5, 0)]])
def test_lz78_preloaded_invalid_tokens(method, tokens):
    code = komm.LempelZiv78Code(source_cardinality=3, preloaded=True)
    with pytest.raises(ValueError, match="invalid token"):
        getattr(code, method)(tokens)

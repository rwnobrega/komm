from itertools import permutations

import numpy as np
import pytest

import komm
import komm.abc


def test_codebook_nadler():
    # [Nad62, Table I]
    table = """
        000001100010 000000011101 100011000101 100010111010
        010010001011 010011110100 110110010110 110111101001
        000110101100 000111010011 110001011000 110000100111
        010100110001 010101001110 100101111111 100100000000
        001010000110 001011111001 101000010011 101001101100
        011001000001 011000111110 111100001101 111101110010
        001101010100 001100101011 111010100000 111011011111
        011110011000 011111100111 101111001010 101110110101
    """
    codewords = np.array([[int(bit) for bit in word] for word in table.split()])
    code = komm.Codebook(codewords)
    assert (code.length, code.size, code.minimum_distance()) == (12, 32, 5)
    assert code.rate == 5 / 12
    assert not code.is_linear()
    assert not komm.Codebook(codewords ^ codewords[0]).is_linear()
    assert code.is_distance_invariant()
    np.testing.assert_equal(
        code.codeword_distance_distribution(),
        [1, 0, 0, 0, 0, 11, 13, 2, 1, 3, 1, 0, 0],
    )
    np.testing.assert_equal(
        code.received_distance_distribution(),
        [1, 12, 66, 46, 3, 0, 0, 0, 0, 0, 0, 0, 0],
    )
    assert code.packing_radius() == 2
    assert code.covering_radius() == 4
    assert komm.Codebook.is_equivalent(code, komm.Codebook(codewords ^ codewords[0]))
    extended = np.hstack([codewords, codewords.sum(axis=1, keepdims=True) % 2])
    # Puncturing at 2 gives van Lint's code
    for i in range(13):
        punctured = komm.Codebook(np.delete(extended, i, axis=1))
        assert komm.Codebook.is_equivalent(code, punctured) == (i != 2)


@pytest.mark.parametrize(
    "linear",
    [
        komm.HammingCode(3),
        komm.HammingCode(3, extended=True),
        komm.SimplexCode(4),
        komm.ReedMullerCode(mu=4, rho=1),
        komm.BCHCode(mu=4, delta=5),
        komm.RepetitionCode(5),
        komm.SingleParityCheckCode(6),
        komm.CordaroWagnerCode(7),
    ],
)
def test_codebook_linear(linear: komm.abc.BlockCode):
    codewords = linear.codewords()
    word = np.eye(1, linear.length, dtype=int)  # Not a codeword
    code, translate = komm.Codebook(codewords), komm.Codebook(codewords ^ word)
    assert code.is_linear()
    assert not translate.is_linear()
    assert komm.Codebook.is_equivalent(linear, translate)
    for book in [code, translate]:
        np.testing.assert_equal(book.length, linear.length)
        np.testing.assert_equal(book.size, 2**linear.dimension)
        np.testing.assert_equal(book.rate, linear.rate)
        np.testing.assert_equal(book.minimum_distance(), linear.minimum_distance())
        np.testing.assert_equal(book.packing_radius(), linear.packing_radius())
        np.testing.assert_equal(book.covering_radius(), linear.covering_radius())
        np.testing.assert_equal(book.is_distance_invariant(), True)
        np.testing.assert_equal(
            book.codeword_distance_distribution(),
            linear.codeword_weight_distribution(),
        )
        np.testing.assert_equal(
            book.received_distance_distribution(),
            linear.coset_leader_weight_distribution(),
        )


@pytest.mark.repeat(50)
def test_codebook_definitions(rng):
    n, M = 5, int(rng.integers(2, 9))
    words = komm.int_to_bits(range(2**n), width=n).reshape(-1, n)
    codewords = words[rng.choice(2**n, size=M, replace=False)]
    code = komm.Codebook(codewords)
    np.testing.assert_equal(code.codewords(), codewords)

    members = {tuple(v) for v in codewords}
    sums = {tuple(v ^ w) for v in codewords for w in codewords}
    assert code.is_linear() == (sums == members)

    distances = np.array([[np.sum(v ^ w) for w in codewords] for v in codewords])
    rows = {tuple(sorted(row)) for row in distances}
    assert code.is_distance_invariant() == (len(rows) == 1)
    assert code.minimum_distance() == np.min(distances[distances > 0])
    np.testing.assert_allclose(
        code.codeword_distance_distribution(),
        [np.sum(distances == i) / M for i in range(n + 1)],
    )

    closest = [min(np.sum(r ^ v) for v in codewords) for r in words]
    assert code.covering_radius() == max(closest)
    np.testing.assert_allclose(
        code.received_distance_distribution(),
        [closest.count(i) / M for i in range(n + 1)],
    )


@pytest.mark.repeat(50)
def test_codebook_is_equivalent_definition(rng):
    n, M = 5, int(rng.integers(2, 9))
    words = komm.int_to_bits(range(2**n), width=n).reshape(-1, n)
    codewords1 = words[rng.choice(2**n, size=M, replace=False)]
    codewords2 = words[rng.choice(2**n, size=M, replace=False)]
    code1, code2 = komm.Codebook(codewords1), komm.Codebook(codewords2)
    members = {tuple(v) for v in codewords2}
    images = (
        {tuple(v[list(perm)] ^ w) for v in codewords1}
        for perm in permutations(range(n))
        for w in words
    )
    assert komm.Codebook.is_equivalent(code1, code2) == any(
        image == members for image in images
    )

    perm, word = rng.permutation(n), words[rng.integers(2**n)]
    code3 = komm.Codebook(codewords1[rng.permutation(M)][:, perm] ^ word)
    assert komm.Codebook.is_equivalent(code1, code3)


def test_codebook_is_equivalent_same_distributions():
    code1 = komm.Codebook([
        [0, 0, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 1, 0],
        [1, 0, 1, 1],
        [1, 1, 0, 1],
    ])
    code2 = komm.Codebook([
        [0, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 1, 0, 0],
    ])
    np.testing.assert_equal(
        code1.codeword_distance_distribution(),
        code2.codeword_distance_distribution(),
    )
    np.testing.assert_equal(
        code1.received_distance_distribution(),
        code2.received_distance_distribution(),
    )
    assert not komm.Codebook.is_equivalent(code1, code2)


def test_codebook_is_equivalent_self_dual():
    # Codes e8 + e8 and d16+: same weights
    G = komm.HammingCode(3, extended=True).generator_matrix
    e8e8 = komm.BlockCode(generator_matrix=np.block([[G, 0 * G], [0 * G, G]]))
    tetrads = [np.roll([1, 1, 1, 1] + [0] * 12, 2 * i) for i in range(7)]
    d16 = komm.BlockCode(generator_matrix=np.vstack([*tetrads, [0, 1] * 8]))
    code1, code2 = komm.Codebook(e8e8.codewords()), komm.Codebook(d16.codewords())
    np.testing.assert_equal(
        code1.codeword_distance_distribution(),
        code2.codeword_distance_distribution(),
    )
    assert not komm.Codebook.is_equivalent(code1, code2)


def test_codebook_is_equivalent_reversed():
    # The search backtracks here
    codewords = komm.BCHCode(mu=5, delta=11).codewords()
    code1, code2 = komm.Codebook(codewords), komm.Codebook(codewords[:, ::-1])
    assert komm.Codebook.is_equivalent(code1, code2)


@pytest.mark.parametrize(
    "code",
    [
        komm.RepetitionCode(2000),
        komm.SingleParityCheckCode(1),  # Only the zero word
    ],
)
def test_codebook_is_equivalent_extreme(code):
    assert komm.Codebook.is_equivalent(code, code)


@pytest.mark.parametrize(
    "codewords1, codewords2",
    [
        ([[0, 0], [1, 1]], [[0, 0, 0], [1, 1, 1]]),
        ([[0, 0], [1, 1]], [[0, 0], [0, 1], [1, 1]]),
        (
            [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]],
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]],
        ),
    ],
)
def test_codebook_is_equivalent_false(codewords1, codewords2):
    code1, code2 = komm.Codebook(codewords1), komm.Codebook(codewords2)
    assert not komm.Codebook.is_equivalent(code1, code2)


@pytest.mark.parametrize(
    "codewords, message",
    [
        ([0, 1, 1], "'codewords' must be a 2D-array"),
        ([[0, 0], [1, 2]], "elements of 'codewords' must be 0 or 1"),
        ([[0, 1, 1]], "'codewords' must have at least 2 rows"),
        ([[0, 1], [1, 0], [0, 1]], "rows of 'codewords' must be distinct"),
    ],
)
def test_codebook_invalid_codewords(codewords, message):
    with pytest.raises(ValueError, match=message):
        komm.Codebook(codewords)


def test_codebook_codewords_not_integer():
    with pytest.raises(TypeError, match="'codewords' must contain only integers"):
        komm.Codebook([[0, 0], [1, 0.5]])


def test_codebook_repr():
    code = komm.Codebook([[0, 0], [1, 1]])
    assert repr(code) == "Codebook(codewords=[[0, 0], [1, 1]])"

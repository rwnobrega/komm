import numpy as np
import pytest

import komm


def test_lexicode_hamming74():
    code = komm.Lexicode(7, 3)
    assert code.length == 7
    assert code.dimension == 4
    assert code.redundancy == 3
    assert code.minimum_distance() == 3
    generator_matrix = [
        [0, 0, 0, 0, 1, 1, 1],
        [0, 0, 1, 1, 0, 0, 1],
        [0, 1, 0, 1, 0, 1, 0],
        [1, 0, 0, 1, 0, 1, 1],
    ]
    np.testing.assert_equal(code.generator_matrix, generator_matrix)
    check_matrix = [
        [1, 1, 1, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 1, 0],
        [1, 0, 1, 0, 1, 0, 1],
    ]
    np.testing.assert_equal(code.check_matrix, check_matrix)


def test_lexicode_wikipedia():
    # From [https://en.wikipedia.org/wiki/Lexicographic_code].
    wikipedia_lexicodes_parameters = {
        1: [1],
        2: [2, 1],
        3: [3, 2, 1],
        4: [4, 3, 1, 1],
        5: [5, 4, 2, 1, 1],
        6: [6, 5, 3, 2, 1, 1],
        7: [7, 6, 4, 3, 1, 1, 1],
        8: [8, 7, 4, 4, 2, 1, 1, 1],
        9: [9, 8, 5, 4, 2, 2, 1, 1, 1],
        10: [10, 9, 6, 5, 3, 2, 1, 1, 1, 1],
        11: [11, 10, 7, 6, 4, 3, 2, 1, 1, 1, 1],
        12: [12, 11, 8, 7, 4, 4, 2, 2, 1, 1, 1, 1],
        13: [13, 12, 9, 8, 5, 4, 3, 2, 1, 1, 1, 1, 1],
        14: [14, 13, 10, 9, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1],
        15: [15, 14, 11, 10, 7, 6, 5, 4, 2, 2, 1, 1, 1, 1, 1],
        16: [16, 15, 11, 11, 8, 7, 5, 5, 2, 2, 1, 1, 1, 1, 1, 1],
        17: [17, 16, 12, 11, 9, 8, 6, 5, 3, 2, 2, 1, 1, 1, 1, 1, 1],
        18: [18, 17, 13, 12, 9, 9, 7, 6, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1],
    }

    for n, lst in wikipedia_lexicodes_parameters.items():
        for d, k in enumerate(lst, start=1):
            code = komm.Lexicode(n, d)
            assert code.length == n
            assert code.dimension == k
            assert code.redundancy == n - k
            assert code.minimum_distance() == d


@pytest.mark.parametrize(
    "n, d, code",
    [
        (7, 3, komm.HammingCode(3)),
        (8, 4, komm.HammingCode(3, extended=True)),
        (15, 3, komm.HammingCode(4)),
        (16, 4, komm.HammingCode(4, extended=True)),
        (23, 7, komm.GolayCode()),
        (24, 8, komm.GolayCode(extended=True)),
    ],
)
def test_lexicode_equivalence(n, d, code):
    code1 = komm.Codebook(komm.Lexicode(n, d).codewords())
    code2 = komm.Codebook(code.codewords())
    assert komm.Codebook.is_equivalent(code1, code2)


def test_lexicode_invalid_init():
    with pytest.raises(ValueError, match=r"'d' must satisfy 1 <= d <= n \(got 4\)"):
        komm.Lexicode(3, 4)
    with pytest.raises(TypeError, match="'d' must be an integer"):
        komm.Lexicode(7, 3.5)  # type: ignore

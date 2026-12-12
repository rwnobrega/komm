import numpy as np
import pytest

import komm


def test_exhaustive_codeword_hard():
    code = komm.HammingCode(3, extended=True)
    decoder = komm.ExhaustiveCodewordDecoder(code, input_type="hard")
    np.testing.assert_equal(
        decoder.decode([
            [1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 0, 1],
            [1, 0, 1, 1, 1, 1, 0, 0],
        ]),
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 0, 1, 1],
        ],
    )

    code = komm.SimplexCode(3)
    decoder = komm.ExhaustiveCodewordDecoder(code, input_type="hard")
    np.testing.assert_equal(
        decoder.decode([
            [1, 0, 1, 1, 1, 1, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ]),
        [
            [1, 0, 1],
            [0, 0, 0],
        ],
    )


def test_exhaustive_codeword_soft():
    code = komm.HammingCode(3)
    decoder = komm.ExhaustiveCodewordDecoder(code, input_type="soft")
    np.testing.assert_equal(
        decoder.decode([
            [-0.98, -0.85, 1.07, -0.78, 1.11, -0.95, -1.16],
            [-0.87, 1.11, -0.83, -0.95, 0.94, 1.07, 0.91],
        ]),
        [
            [1, 1, 0, 0],
            [1, 0, 1, 1],
        ],
    )


def test_exhaustive_codeword_hard_golay(rng):
    code = komm.GolayCode()
    decoder = komm.ExhaustiveCodewordDecoder(code, input_type="hard")
    for w in range(code.length + 1):
        for _ in range(10):
            r = np.zeros(23, dtype=int)
            error_locations = rng.choice(23, w, replace=False)
            r[error_locations] ^= 1
            u_hat = decoder.decode(r)
            if w <= 3:  # Golay code can correct up to 3 errors.
                assert np.array_equal(u_hat, np.zeros(12, dtype=int))
            else:  # Golay code cannot correct more than 3 errors.
                assert not np.array_equal(u_hat, np.zeros(12, dtype=int))


@pytest.mark.parametrize(
    "code", [komm.HammingCode(3, extended=True), komm.ReedMullerCode(4, 1)]
)
@pytest.mark.parametrize("input_type", ["hard", "soft"])
def test_exhaustive_codeword_shift(code, input_type, rng):
    # Adding a codeword adds its message
    decoder = komm.ExhaustiveCodewordDecoder(code, input_type=input_type)
    u = rng.integers(2, size=(1000, code.dimension))
    r = rng.integers(2, size=(1000, code.length))
    r_shift = (r + code.encode(u)) % 2
    if input_type == "soft":  # Equal magnitudes, as in the BSC
        r, r_shift = (-1.0) ** r, (-1.0) ** r_shift
    np.testing.assert_equal(decoder.decode(r_shift), (decoder.decode(r) + u) % 2)

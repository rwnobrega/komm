import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "code",
    [
        komm.HammingCode(3),
        komm.HammingCode(3, extended=True),
        komm.GolayCode(),
        komm.ReedMullerCode(4, 1),
        komm.ReedMullerCode(4, 2),
        komm.BCHCode(4, 3),
        komm.CyclicCode(7, generator_polynomial=0b1011, systematic=False),
        komm.PolarCode(4, [0, 1, 2, 3, 4, 5, 6, 8, 9]),
        komm.SingleParityCheckCode(5),
        komm.RepetitionCode(5),
        komm.BlockCode(generator_matrix=[[1, 0, 0, 1, 1], [0, 1, 1, 1, 0]]),
    ],
)
def test_trellis_codeword_exhaustive(code, rng):
    # Soft: no ties, so compare messages
    decoder = komm.TrellisCodewordDecoder(code, input_type="soft")
    exhaustive = komm.ExhaustiveCodewordDecoder(code, input_type="soft")
    r = rng.standard_normal((100, code.length))
    np.testing.assert_equal(decoder.decode(r), exhaustive.decode(r))
    np.testing.assert_equal(
        decoder.decode_to_codeword(r),
        exhaustive.decode_to_codeword(r),
    )
    # Hard: ties are common, so compare distances
    decoder = komm.TrellisCodewordDecoder(code, input_type="hard")
    exhaustive = komm.ExhaustiveCodewordDecoder(code, input_type="hard")
    r = rng.integers(0, 2, (100, code.length))
    v_hat = decoder.decode_to_codeword(r)
    v_ml = exhaustive.decode_to_codeword(r)
    np.testing.assert_equal(
        np.count_nonzero(v_hat != r, axis=-1),
        np.count_nonzero(v_ml != r, axis=-1),
    )


@pytest.mark.parametrize(
    "code", [komm.HammingCode(3, extended=True), komm.ReedMullerCode(4, 1)]
)
@pytest.mark.parametrize("input_type", ["hard", "soft"])
def test_trellis_codeword_shift(code, input_type, rng):
    # Adding a codeword adds its message
    decoder = komm.TrellisCodewordDecoder(code, input_type=input_type)
    u = rng.integers(2, size=(1000, code.dimension))
    r = rng.integers(2, size=(1000, code.length))
    r_shift = (r + code.encode(u)) % 2
    if input_type == "soft":  # Equal magnitudes, as in the BSC
        r, r_shift = (-1.0) ** r, (-1.0) ** r_shift
    np.testing.assert_equal(decoder.decode(r_shift), (decoder.decode(r) + u) % 2)

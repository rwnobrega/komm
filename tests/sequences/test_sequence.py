import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "sequence, dtype",
    [
        ([1, -1, 2], int),
        (np.array([1, -1, 2], dtype=np.int8), int),
        ([1.0, -1.0, 0.5], float),
        ([1, 1j, -1], complex),
    ],
)
def test_sequence_dtype(sequence, dtype):
    seq = komm.Sequence(sequence)
    assert seq.sequence.dtype == dtype
    assert seq.autocorrelation().dtype == dtype
    assert seq.cyclic_autocorrelation().dtype == dtype


def test_sequence_invalid_construction():
    with pytest.raises(ValueError, match="'sequence' must be a 1D-array"):
        komm.Sequence([[1, 1j], [-1, -1j]])

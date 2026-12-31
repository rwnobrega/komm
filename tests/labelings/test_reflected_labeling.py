import numpy as np
import pytest

import komm


def test_labeling_reflected():
    lab = komm.ReflectedLabeling(1)
    assert np.array_equal(
        lab.matrix,
        [
            [0],
            [1],
        ],
    )
    lab = komm.ReflectedLabeling(2)
    assert np.array_equal(
        lab.matrix,
        [
            [0, 0],
            [0, 1],
            [1, 1],
            [1, 0],
        ],
    )
    lab = komm.ReflectedLabeling(3)
    # [SA15, Fig. 2.13]
    assert np.array_equal(
        lab.matrix,
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 1],
            [0, 1, 0],
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 1],
            [1, 0, 0],
        ],
    )


@pytest.mark.parametrize("num_bits", range(1, 9))
def test_labeling_reflected_is_gray(num_bits):
    # Neighbors differ in one bit, cyclically
    matrix = komm.ReflectedLabeling(num_bits).matrix
    distances = np.sum(matrix != np.roll(matrix, 1, axis=0), axis=1)
    np.testing.assert_equal(distances, 1)

import numpy as np
import pytest

import komm


def test_labeling_reflected_rectangular_tuple():
    assert np.array_equal(
        komm.ReflectedRectangularLabeling((1, 1)).matrix,
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ],
    )
    assert np.array_equal(
        komm.ReflectedRectangularLabeling((1, 2)).matrix,
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 1],
            [0, 1, 0],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 1],
            [1, 1, 0],
        ],
    )
    assert np.array_equal(
        komm.ReflectedRectangularLabeling((2, 1)).matrix,
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
        ],
    )
    assert np.array_equal(
        komm.ReflectedRectangularLabeling((2, 2)).matrix,
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 0, 1],
            [0, 1, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 1, 0, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 1],
            [1, 0, 1, 1],
            [1, 0, 1, 0],
        ],
    )


def test_labeling_reflected_rectangular_int():
    assert np.array_equal(
        komm.ReflectedRectangularLabeling(2).matrix,
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ],
    )
    assert np.array_equal(
        komm.ReflectedRectangularLabeling(4).matrix,
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 0, 1],
            [0, 1, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 1, 0, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 1],
            [1, 0, 1, 1],
            [1, 0, 1, 0],
        ],
    )


@pytest.mark.parametrize("num_bits", [(1, 3), (3, 1), (3, 3), (3, 4), (4, 4), (5, 5)])
def test_labeling_reflected_rectangular_is_gray(num_bits):
    # Neighbors in the grid differ in one bit
    m0, m1 = num_bits
    matrix = komm.ReflectedRectangularLabeling(num_bits).matrix
    grid = matrix.reshape(2**m0, 2**m1, m0 + m1)
    for axis in [0, 1]:
        distances = np.sum(np.diff(grid, axis=axis) != 0, axis=-1)
        np.testing.assert_equal(distances, 1)


def test_labeling_reflected_rectangular_invalid():
    with pytest.raises(ValueError, match="elements of 'num_bits' must be at least 1"):
        komm.ReflectedRectangularLabeling((-1, 2))
    with pytest.raises(TypeError, match="'num_bits' must contain only integers"):
        komm.ReflectedRectangularLabeling((2.0, 2))  # type: ignore
    with pytest.raises(ValueError, match=r"'num_bits' must have shape \(2,\)"):
        komm.ReflectedRectangularLabeling((1, 2, 3))  # type: ignore
    with pytest.raises(ValueError, match=r"'num_bits' must be at least 2 \(got -4\)"):
        komm.ReflectedRectangularLabeling(-4)
    with pytest.raises(ValueError, match="must be an even number"):
        komm.ReflectedRectangularLabeling(5)

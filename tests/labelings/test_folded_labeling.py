import numpy as np
import pytest

import komm


def test_labeling_folded():
    lab = komm.FoldedLabeling(1)
    assert np.array_equal(
        lab.matrix,
        [
            [0],
            [1],
        ],
    )
    lab = komm.FoldedLabeling(2)
    assert np.array_equal(
        lab.matrix,
        [
            [0, 0],
            [0, 1],
            [1, 1],
            [1, 0],
        ],
    )
    lab = komm.FoldedLabeling(3)
    # [SA15, Fig. 2.13]
    assert np.array_equal(
        lab.matrix,
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 1, 1],
            [1, 1, 0],
            [1, 0, 1],
            [1, 0, 0],
        ],
    )


@pytest.mark.parametrize("m", range(2, 9))
def test_labeling_folded_mirror(m):
    natural = komm.NaturalLabeling(m - 1).matrix
    matrix = komm.FoldedLabeling(m).matrix
    assert np.array_equal(matrix[:, 0], np.repeat([0, 1], 2 ** (m - 1)))
    assert np.array_equal(matrix[:, 1:], np.vstack([natural, natural[::-1]]))

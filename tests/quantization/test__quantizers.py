from functools import partial

import numpy as np
import pytest

import komm
import komm.abc

from .util import (
    chi_squared_pdf,
    exponential_pdf,
    sinusoid_pdf,
    student_pdf,
    uniform_pdf,
)


@pytest.mark.parametrize(
    "quantizer",
    [
        komm.ScalarQuantizer(
            levels=[-7, -5, -3, -1, 1, 3, 5, 7],
            thresholds=[-6, -4, -2, 0, 2, 4, 6],
        ),
        komm.UniformQuantizer.mid_riser(num_levels=8, step=2.0),
    ],
)
def test_quantizers_on_threshold(quantizer: komm.abc.ScalarQuantizer):
    x = [-1e-10, 0.0, 1e-10]
    np.testing.assert_array_equal(quantizer.digitize(x), [3, 4, 4])
    np.testing.assert_array_equal(quantizer.quantize(x), [-1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "quantizer",
    [
        komm.ScalarQuantizer(levels=[-1.0, 0.5, 2.0], thresholds=[-0.25, 1.25]),
        komm.UniformQuantizer(num_levels=8, step=1.0),
    ],
)
def test_quantizers_mse_thresholds_out_of_support(quantizer: komm.abc.ScalarQuantizer):
    # All of [0, 1] goes to 0.5
    mse = quantizer.mean_squared_error(partial(uniform_pdf, low=0, high=1))
    np.testing.assert_allclose(mse, 1 / 12, rtol=1e-6)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "pdf, first, second",
    [
        (exponential_pdf, 1 / np.sqrt(2), 1),
        (sinusoid_pdf, 2 / np.pi, 1 / 2),
        (chi_squared_pdf, 1, 3),
        (student_pdf, 2 * np.sqrt(3) / np.pi, 3),
    ],
)
def test_quantizers_mse_absolute_moments(pdf, first, second):
    quantizer = komm.ScalarQuantizer(levels=[-1.0, 1.0], thresholds=[0.0])
    mse = second - 2 * first + 1  # E[(|X| - 1)^2]
    np.testing.assert_allclose(quantizer.mean_squared_error(pdf), mse, rtol=1e-5)

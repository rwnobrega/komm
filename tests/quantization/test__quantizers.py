from functools import partial

import numpy as np
import pytest

import komm
import komm.abc

from .util import (
    chi_squared_pdf,
    exponential_pdf,
    gaussian_pdf,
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
def test_quantizers_thresholds_out_of_support(quantizer: komm.abc.ScalarQuantizer):
    # All of [0, 1] goes to 0.5
    pdf = partial(uniform_pdf, low=0, high=1)
    np.testing.assert_allclose(quantizer.mean_squared_error(pdf), 1 / 12, rtol=1e-6)
    np.testing.assert_allclose(quantizer.output_pmf(pdf), quantizer.levels == 0.5)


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


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "pdf, quantile",
    [
        (partial(uniform_pdf, low=0, high=1), lambda u: u),
        (gaussian_pdf, lambda u: komm.gaussian_q_inv(1 - u)),
        (exponential_pdf, lambda u: -np.log(1 - u) / np.sqrt(2)),
        (sinusoid_pdf, lambda u: -np.cos(np.pi * u)),
        (chi_squared_pdf, lambda u: komm.gaussian_q_inv((1 - u) / 2) ** 2),
    ],
)
def test_quantizers_output_pmf(pdf, quantile):
    quantizer = komm.ScalarQuantizer(
        levels=quantile(np.array([0.05, 0.2, 0.45, 0.8])),
        thresholds=quantile(np.array([0.1, 0.3, 0.6])),
    )
    pmf = quantizer.output_pmf(pdf)
    np.testing.assert_allclose(pmf, [0.1, 0.2, 0.3, 0.4], rtol=1e-5)


def test_quantizers_output_pmf_sum():
    # Pole inside the middle interval
    quantizer = komm.UniformQuantizer(num_levels=3, step=1.0)
    pmf = quantizer.output_pmf(lambda x: chi_squared_pdf(np.abs(x)) / 2)
    np.testing.assert_allclose(pmf.sum(), 1.0)

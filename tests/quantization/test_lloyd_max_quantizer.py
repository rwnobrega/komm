from functools import partial
from re import escape

import numpy as np
import pytest

import komm

from .util import (
    exponential_pdf,
    gamma_pdf,
    gaussian_pdf,
    laplacian_pdf,
    pam_pdf,
    sinusoid_pdf,
    uniform_pdf,
)


@pytest.mark.parametrize("num_levels", range(2, 21))
@pytest.mark.parametrize("peak", [1, 2, 3, 4, 5])
def test_lloyd_max_quantizer_uniform(num_levels, peak):
    pdf = partial(uniform_pdf, low=-peak, high=peak)
    quantizer1 = komm.LloydMaxQuantizer(num_levels, pdf)
    quantizer2 = komm.UniformQuantizer(num_levels, step=2 * peak / num_levels)
    assert np.allclose(quantizer1.levels, quantizer2.levels, atol=1e-5)
    assert np.allclose(quantizer1.thresholds, quantizer2.thresholds, atol=1e-5)


test_cases = [
    {
        "input_pdf": gaussian_pdf,
        "num_levels": 4,
        "levels": [-1.510, -0.4528, 0.4528, 1.510],
        "thresholds": [-0.9816, 0.0, 0.9816],
        "snr_db": 9.3,
    },
    {
        "input_pdf": gaussian_pdf,
        "num_levels": 6,
        "levels": [-1.894, -1.0, -0.3177, 0.3177, 1.0, 1.894],
        "thresholds": [-1.447, -0.6589, 0.0, 0.6589, 1.447],
        "snr_db": 12.37,  # 12.41 in the book
    },
    {
        # In the book, level "0.7560" is "0.6812" and threshold "0.5006" is "0.7560".
        "input_pdf": gaussian_pdf,
        "num_levels": 8,
        "levels": [-2.152, -1.344, -0.7560, -0.2451, 0.2451, 0.7560, 1.344, 2.152],
        "thresholds": [-1.748, -1.050, -0.5006, 0.0, 0.5006, 1.050, 1.748],
        "snr_db": 14.62,
    },
    {
        "input_pdf": laplacian_pdf,
        "num_levels": 4,
        "levels": [-1.8340, -0.4196, 0.4196, 1.8340],
        "thresholds": [-1.1269, 0.0, 1.1269],
        "snr_db": 7.54,
    },
    {
        "input_pdf": laplacian_pdf,
        "num_levels": 6,
        "levels": [-2.5535, -1.1393, -0.2998, 0.2998, 1.1393, 2.5535],
        "thresholds": [-1.8464, -0.7195, 0.0, 0.7195, 1.8464],
        "snr_db": 10.46,  # 10.51 in the book
    },
    {
        "input_pdf": laplacian_pdf,
        "num_levels": 8,
        "levels": [-3.0867, -1.6725, -0.8330, -0.2334, 0.2334, 0.8330, 1.6725, 3.0867],
        "thresholds": [-2.3796, -1.2527, -0.5332, 0.0, 0.5332, 1.2527, 2.3796],
        "snr_db": 12.64,
    },
]


@pytest.mark.parametrize(
    "input_pdf, num_levels, levels, thresholds, snr_db",
    [
        (
            case["input_pdf"],
            case["num_levels"],
            case["levels"],
            case["thresholds"],
            case["snr_db"],
        )
        for case in test_cases
    ],
)
def test_lloyd_max_quantizer_sayood_table_9_6(
    input_pdf, num_levels, levels, thresholds, snr_db
):
    # [Say06, Sec. 9.6.1, Table 9.6]
    quantizer = komm.LloydMaxQuantizer(num_levels, input_pdf)
    assert np.allclose(quantizer.levels, levels, atol=0.0005)
    assert np.allclose(quantizer.thresholds, thresholds, atol=0.0005)
    signal_power = 1.0
    noise_power = quantizer.mean_squared_error(input_pdf)
    assert np.isclose(10 * np.log10(signal_power / noise_power), snr_db, atol=0.005)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("case", test_cases[3:])
def test_lloyd_max_quantizer_exponential(case):
    # Absolute value of the Laplacian
    num_levels = case["num_levels"] // 2
    quantizer = komm.LloydMaxQuantizer(num_levels, exponential_pdf)
    assert np.allclose(quantizer.levels, case["levels"][num_levels:], atol=0.0005)


def test_lloyd_max_quantizer_two_levels():
    quantizer = komm.LloydMaxQuantizer(2, gaussian_pdf)
    level = np.sqrt(2 / np.pi)
    assert np.allclose(quantizer.levels, [-level, level])
    assert np.isclose(quantizer.mean_squared_error(gaussian_pdf), 1 - 2 / np.pi)


def test_lloyd_max_quantizer_infinite_pdf():
    quantizer = komm.LloydMaxQuantizer(2, sinusoid_pdf)
    assert np.allclose(quantizer.levels, [-2 / np.pi, 2 / np.pi])


@pytest.mark.parametrize("mean, std", [(0, 1e-8), (1000, 1)])
def test_lloyd_max_quantizer_mean_and_std(mean, std):
    quantizer1 = komm.LloydMaxQuantizer(8, gaussian_pdf)
    quantizer2 = komm.LloydMaxQuantizer(
        8, lambda x: gaussian_pdf((x - mean) / std) / std
    )
    levels = (quantizer2.levels - mean) / std
    assert np.allclose(levels, quantizer1.levels, atol=1e-5)


def test_lloyd_max_quantizer_many_levels():
    quantizer = komm.LloydMaxQuantizer(128, gaussian_pdf)
    mse = quantizer.mean_squared_error(gaussian_pdf)
    # Panter–Dite formula
    assert np.isclose(mse, np.sqrt(3) * np.pi / 2 / 128**2, rtol=0.02)


@pytest.mark.parametrize("extra_levels", range(5))
def test_lloyd_max_quantizer_multimodal(extra_levels):
    quantizer = komm.LloydMaxQuantizer(4 + extra_levels, pam_pdf)
    mse = quantizer.mean_squared_error(pam_pdf)
    # Each extra level splits one peak
    assert np.isclose(mse, 0.01 * (1 - extra_levels / (2 * np.pi)), rtol=1e-4)


def test_lloyd_max_quantizer_saddle_point():
    quantizer = komm.LloydMaxQuantizer(2, gamma_pdf)
    # The saddle point, at ±1, gives 2.0
    assert quantizer.mean_squared_error(gamma_pdf) < 1.9


@pytest.mark.parametrize(
    "num_levels, pdf, error, message",
    [
        (1, gaussian_pdf, ValueError, "'num_levels' must be at least 2 (got 1)"),
        (2.0, gaussian_pdf, TypeError, "'num_levels' must be an integer"),
        (2, np.zeros_like, ValueError, "'input_pdf' must integrate to 1 (got 0)"),
    ],
)
def test_lloyd_max_quantizer_invalid(num_levels, pdf, error, message):
    with pytest.raises(error, match=escape(message)):
        komm.LloydMaxQuantizer(num_levels, pdf)

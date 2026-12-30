from functools import partial
from re import escape

import numpy as np
import pytest

import komm

from .util import (
    chi_squared_pdf,
    exponential_pdf,
    gaussian_pdf,
    laplacian_pdf,
    pam_pdf,
    sinusoid_pdf,
    uniform_pdf,
)


def test_uniform_quantizer_repr():
    quantizer = komm.UniformQuantizer(4, 0.5, offset=2.0)
    assert repr(quantizer) == "UniformQuantizer(num_levels=4, step=0.5, offset=2.0)"


def test_uniform_quantizer_mid_riser():
    quantizer = komm.UniformQuantizer.mid_riser(num_levels=8, step=1.0)
    assert np.allclose(quantizer.levels, [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
    assert np.allclose(quantizer.thresholds, [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])


def test_uniform_quantizer_mid_tread():
    quantizer = komm.UniformQuantizer.mid_tread(num_levels=8, step=1.0)
    assert np.allclose(quantizer.levels, [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    assert np.allclose(quantizer.thresholds, [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5])


def test_uniform_quantizer_positive():
    quantizer = komm.UniformQuantizer(num_levels=8, step=0.5, offset=4.0)
    assert np.allclose(
        quantizer.levels,
        [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75],
    )
    assert np.allclose(
        quantizer.thresholds,
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    )

    quantizer = komm.UniformQuantizer(num_levels=8, step=0.5, offset=3.5)
    assert np.allclose(
        quantizer.levels,
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    )
    assert np.allclose(
        quantizer.thresholds,
        [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25],
    )


def test_uniform_quantizer_range():
    quantizer = komm.UniformQuantizer(num_levels=8, step=1 / 4)
    x = np.linspace(-0.5, 0.4, num=10)
    y = [-0.375, -0.375, -0.375, -0.125, -0.125, 0.125, 0.125, 0.125, 0.375, 0.375]
    assert np.allclose(quantizer.quantize(x), y)


@pytest.mark.parametrize("peak", [0.3, 0.5, 1.0, 2.0, 3.0, 10.0])
@pytest.mark.parametrize("num_levels", [2, 4, 8, 16, 32])
def test_uniform_quantizer_mid_riser_scalar_equivalent(num_levels, peak):
    quantizer_1 = komm.UniformQuantizer.mid_riser(num_levels, peak)
    quantizer_2 = komm.ScalarQuantizer(quantizer_1.levels, quantizer_1.thresholds)
    x = np.linspace(-20.0, 20.0, num=10000)
    assert np.allclose(quantizer_1.quantize(x), quantizer_2.quantize(x))


@pytest.mark.parametrize("peak", [0.3, 0.5, 1.0, 2.0, 3.0, 10.0])
@pytest.mark.parametrize("num_levels", [2, 4, 8, 16, 32])
def test_uniform_quantizer_mid_tread_scalar_equivalent(num_levels, peak):
    quantizer_1 = komm.UniformQuantizer.mid_tread(num_levels, peak)
    quantizer_2 = komm.ScalarQuantizer(quantizer_1.levels, quantizer_1.thresholds)
    x = np.linspace(-20.0, 20.0, num=10000)
    assert np.allclose(quantizer_1.quantize(x), quantizer_2.quantize(x))


def test_uniform_quantizer_invalid_constructions():
    with pytest.raises(ValueError, match=r"'num_levels' must be at least 2 \(got 1\)"):
        komm.UniformQuantizer(num_levels=1, step=1.0)
    with pytest.raises(TypeError, match="'num_levels' must be an integer"):
        komm.UniformQuantizer(num_levels=4.0, step=1.0)  # type: ignore
    with pytest.raises(ValueError, match="'step' must be a positive real number"):
        komm.UniformQuantizer(num_levels=8, step=0.0)
    with pytest.raises(TypeError, match="'step' must be a real number"):
        komm.UniformQuantizer(num_levels=8, step="1.0")  # type: ignore
    assert type(komm.UniformQuantizer(num_levels=8, step=1).step) is float
    with pytest.raises(TypeError, match="'offset' must be a real number"):
        komm.UniformQuantizer(num_levels=8, step=1.0, offset="0.5")  # type: ignore
    assert type(komm.UniformQuantizer(num_levels=8, step=1.0, offset=1).offset) is float


@pytest.mark.parametrize("n_bits", [2, 3, 4, 5])
@pytest.mark.parametrize("peak", [0.5, 1.0, 1.5, 2.0])
def test_uniform_quantizer_snr(n_bits, peak):
    num_levels = 2**n_bits
    step = 2 * peak / num_levels
    quantizer = komm.UniformQuantizer.mid_riser(num_levels, step)
    pdf = partial(uniform_pdf, low=-peak, high=peak)
    noise_power = quantizer.mean_squared_error(pdf)
    assert np.isclose(noise_power, quantizer.step**2 / 12)
    signal_power = (2 * peak) ** 2 / 12
    snr_db = 10 * np.log10(signal_power / noise_power)
    assert np.isclose(snr_db, 6.02059991328 * n_bits)


# Joel Max (1960):
# Quantizing for Minimum Distortion.
# Table II.
gaussian_table = [
    (2, 1.596, 0.3634, 1.000),
    (3, 1.224, 0.1902, 1.536),
    (4, 0.9957, 0.1188, 1.904),
    (5, 0.8430, 0.08218, 2.183),
    (6, 0.7334, 0.06065, 2.409),
    (7, 0.6508, 0.04686, 2.598),
    (8, 0.5860, 0.03744, 2.761),
    (9, 0.5338, 0.03069, 2.904),
    (10, 0.4908, 0.02568, 3.032),
    (11, 0.4546, 0.02185, 3.148),
    (12, 0.4238, 0.01885, 3.253),
    (13, 0.3972, 0.01645, 3.350),
    (14, 0.3739, 0.01450, 3.440),
    (15, 0.3534, 0.01289, 3.524),
    (16, 0.3352, 0.01154, 3.602),
    (17, 0.3189, 0.01040, 3.676),
    (18, 0.3042, 0.009430, 3.746),
    (19, 0.2909, 0.008594, 3.811),
    (20, 0.2788, 0.007869, 3.874),
    (21, 0.2678, 0.007235, 3.933),
    (22, 0.2576, 0.006678, 3.990),
    (23, 0.2482, 0.006185, 4.045),
    (24, 0.2396, 0.005747, 4.097),
    (25, 0.2315, 0.005355, 4.146),
    (26, 0.2240, 0.005004, 4.194),
    (27, 0.2171, 0.004687, 4.241),
    (28, 0.2105, 0.004401, 4.285),
    (29, 0.2044, 0.004141, 4.328),
    (30, 0.1987, 0.003905, 4.370),
    (31, 0.1932, 0.003688, 4.410),
    (32, 0.1881, 0.003490, 4.449),
    (33, 0.1833, 0.003308, 4.487),
    (34, 0.1787, 0.003141, 4.524),
    (35, 0.1744, 0.002986, 4.560),
    (36, 0.1703, 0.002843, 4.594),
]


@pytest.mark.parametrize("num_levels, step, mse, entropy", gaussian_table)
def test_uniform_quantizer_gaussian(num_levels, step, mse, entropy):
    quantizer = komm.UniformQuantizer(num_levels=num_levels, step=step)
    assert np.isclose(quantizer.mean_squared_error(gaussian_pdf), mse, atol=5e-5)
    pmf = quantizer.output_pmf(gaussian_pdf)
    assert np.isclose(komm.entropy(pmf), entropy, atol=8e-4)


@pytest.mark.parametrize("num_levels, step, mse, entropy", gaussian_table[:7])
def test_uniform_quantizer_optimal_gaussian(num_levels, step, mse, entropy):
    quantizer = komm.UniformQuantizer.optimal(num_levels, gaussian_pdf)
    assert np.isclose(quantizer.step, step, atol=3e-4)


# W. C. Adams, Jr. & C. E. Giesler (1978):
# Quantizing Characteristics for Signals Having Laplacian Amplitude Probability Density Function.
# Table 1.
laplacian_table = [
    (2, 1.4142, 0.5000, 1.0000),
    (3, 1.4142, 0.2642, 1.3169),
    (4, 1.0874, 0.1963, 1.7507),  # 0.1936 in the paper
    (5, 1.0245, 0.1330, 1.8649),
    (6, 0.8707, 0.1095, 2.1255),
    (7, 0.8218, 0.0831, 2.2073),
    (8, 0.7309, 0.0717, 2.3919),
    (9, 0.6940, 0.0580, 2.4607),  # 0.6490 in the paper
    (10, 0.6335, 0.0515, 2.6028),
    (11, 0.6048, 0.0433, 2.6636),
    (12, 0.5613, 0.0392, 2.7788),
    (13, 0.5385, 0.0339, 2.8336),
    (14, 0.5056, 0.0310, 2.9303),
    (15, 0.4869, 0.0274, 2.9802),
    (16, 0.4610, 0.0254, 3.0634),
    (17, 0.4454, 0.0227, 3.1093),
    (18, 0.4245, 0.0212, 3.1822),  # 0.0210 in the paper
    (19, 0.4113, 0.0192, 3.2249),
    (20, 0.3940, 0.0180, 3.2897),
    (21, 0.3826, 0.0165, 3.3293),
    (22, 0.3680, 0.0156, 3.3878),
    (23, 0.3581, 0.0144, 3.4249),
    (24, 0.3456, 0.0136, 3.4781),
    (25, 0.3369, 0.0127, 3.5130),
    (26, 0.3261, 0.0120, 3.5619),
    (27, 0.3184, 0.0112, 3.5947),
    (28, 0.3089, 0.0107, 3.6398),
    (29, 0.3020, 0.0101, 3.6708),
    (30, 0.2937, 0.0096, 3.7128),
    (31, 0.2875, 0.0091, 3.7423),
    (32, 0.2800, 0.0087, 3.7813),
]


@pytest.mark.parametrize("num_levels, step, mse, entropy", laplacian_table)
def test_uniform_quantizer_laplacian(num_levels, step, mse, entropy):
    quantizer = komm.UniformQuantizer(num_levels=num_levels, step=step)
    assert np.isclose(quantizer.mean_squared_error(laplacian_pdf), mse, atol=1e-4)
    pmf = quantizer.output_pmf(laplacian_pdf)
    assert np.isclose(komm.entropy(pmf), entropy, atol=4e-4)


@pytest.mark.parametrize("num_levels, step, mse, entropy", laplacian_table[:7])
def test_uniform_quantizer_optimal_laplacian(num_levels, step, mse, entropy):
    quantizer = komm.UniformQuantizer.optimal(num_levels, laplacian_pdf)
    assert np.isclose(quantizer.step, step, atol=3e-4)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("num_levels, step, mse, entropy", laplacian_table[2:7:2])
def test_uniform_quantizer_optimal_exponential(num_levels, step, mse, entropy):
    quantizer = komm.UniformQuantizer.optimal(
        num_levels // 2, exponential_pdf, num_levels / 4
    )
    assert np.isclose(quantizer.step, step, atol=3e-4)


# Optimal step for two levels: 2 E[|X|]
@pytest.mark.parametrize(
    "pdf, step",
    [
        (lambda x: gaussian_pdf(x / 1e6) / 1e6, 2e6 * np.sqrt(2 / np.pi)),
        (lambda x: gaussian_pdf(x * 1e6) * 1e6, 2e-6 * np.sqrt(2 / np.pi)),
        (lambda x: gaussian_pdf(x - 1000), 2000),
        (sinusoid_pdf, 4 / np.pi),
        (lambda x: chi_squared_pdf(x / 2) / 2, 4),
    ],
)
def test_uniform_quantizer_optimal_two_levels(pdf, step):
    quantizer = komm.UniformQuantizer.optimal(2, pdf)
    assert np.isclose(quantizer.step, step, atol=0.0)


@pytest.mark.parametrize(
    "num_levels, offset, step",
    [
        (3, 0.25, 4 / (5 + np.sqrt(3.4))),  # Zero of the MSE derivative
        (8, 0.0, 1 / 4),
        (8, 4.0, 1 / 8),
    ],
)
def test_uniform_quantizer_optimal_offset(num_levels, offset, step):
    pdf = partial(uniform_pdf, low=0, high=1)
    quantizer = komm.UniformQuantizer.optimal(num_levels, pdf, offset)
    assert np.isclose(quantizer.step, step)
    assert quantizer.offset == offset


def test_uniform_quantizer_optimal_multimodal():
    quantizer = komm.UniformQuantizer.optimal(8, pam_pdf)
    assert np.isclose(quantizer.step, 2.0)


@pytest.mark.parametrize(
    "num_levels, pdf, message",
    [
        (0, gaussian_pdf, "'num_levels' must be at least 2 (got 0)"),
        (8, np.zeros_like, "'input_pdf' must integrate to 1 (got 0)"),
        (8, np.ones_like, "'input_pdf' must integrate to 1 (got 2e+09)"),
    ],
)
def test_uniform_quantizer_optimal_invalid(num_levels, pdf, message):
    with pytest.raises(ValueError, match=escape(message)):
        komm.UniformQuantizer.optimal(num_levels, pdf)

from re import escape

import numpy as np
import pytest

import komm

w8 = (1 + 1j) / np.sqrt(2)
w8c = np.conj(w8)


@pytest.mark.parametrize(
    "params, expected",
    [
        (
            {"order": 2, "amplitude": 1, "phase_offset": 0},
            {
                "matrix": [1, -1],
                "mean_energy": 1,
                "minimum_distance": 2,
            },
        ),
        (
            {"order": 2, "amplitude": 0.5, "phase_offset": 1 / 4},
            {
                "matrix": [0.5j, -0.5j],
                "mean_energy": 0.25,
                "minimum_distance": 1,
            },
        ),
        (
            {"order": 4, "amplitude": 1, "phase_offset": 0},
            {
                "matrix": [1, 1j, -1, -1j],
                "mean_energy": 1,
                "minimum_distance": np.sqrt(2),
            },
        ),
        (
            {"order": 4, "amplitude": 2, "phase_offset": 1 / 4},
            {
                "matrix": [2j, -2, -2j, 2],
                "mean_energy": 4,
                "minimum_distance": 2 * np.sqrt(2),
            },
        ),
        (
            {"order": 4, "amplitude": 3, "phase_offset": 1 / 8},
            {
                "matrix": [3 * w8, -3 * w8c, -3 * w8, 3 * w8c],
                "mean_energy": 9,
                "minimum_distance": 3 * np.sqrt(2),
            },
        ),
        (
            {"order": 8, "amplitude": 1, "phase_offset": 0},
            {
                "matrix": [1, w8, 1j, -w8c, -1, -w8, -1j, w8c],
                "mean_energy": 1,
                "minimum_distance": np.sqrt(2 - np.sqrt(2)),
            },
        ),
    ],
)
def test_psk_parameters(params, expected):
    psk = komm.PSKConstellation(**params)
    np.testing.assert_allclose(psk.matrix.ravel(), expected["matrix"])
    assert psk.order == params["order"]
    assert psk.dimension == 1
    np.testing.assert_allclose(psk.mean_energy(), expected["mean_energy"])
    np.testing.assert_allclose(psk.mean(), 0)
    np.testing.assert_allclose(psk.minimum_distance(), expected["minimum_distance"])


@pytest.mark.parametrize(
    "noise_power, expected",
    [
        (2.0, [0.13076298, 0.28903088, 0.26295913, 0.31724702]),
        (0.2, [0.15341041, 0.83402547, 0.00842943, 0.00413468]),
        (20.0, [0.10301434, 0.20809930, 0.29692527, 0.39196109]),
    ],
)
def test_psk_posteriors(noise_power, expected):
    const = komm.PSKConstellation(4)
    posteriors = const.posteriors(
        received=[0.2 + 0.3j],
        noise_power=noise_power,
        priors=[0.1, 0.2, 0.3, 0.4],
    )
    np.testing.assert_allclose(posteriors, expected, atol=1e-8)


@pytest.mark.parametrize("phase_offset", [0.0, 1 / 8, 1 / 6])
@pytest.mark.parametrize("noise_power", [0.1, 1.0, 10.0])
def test_psk_mutual_information_qpsk(phase_offset, noise_power):
    # QPSK is two BPSK, one per axis
    const = komm.PSKConstellation(4, phase_offset=phase_offset)
    bpsk = komm.PAMConstellation(2)
    expected = 2 * bpsk.mutual_information(noise_power)
    np.testing.assert_allclose(
        const.mutual_information(noise_power), expected, atol=1e-10
    )


def test_psk_invalid_order():
    with pytest.raises(ValueError, match=r"'order' must be at least 2 \(got 1\)"):
        komm.PSKConstellation(1)
    with pytest.raises(TypeError, match="'order' must be an integer"):
        komm.PSKConstellation(4.0)  # type: ignore


@pytest.mark.parametrize("amplitude", [0.0, -1.0])
def test_psk_invalid_amplitude(amplitude):
    message = f"'amplitude' must be a positive real number (got {amplitude})"
    with pytest.raises(ValueError, match=escape(message)):
        komm.PSKConstellation(4, amplitude=amplitude)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"amplitude": "1"}, r"'amplitude' must be a real number \(got str\)"),
        ({"phase_offset": "0"}, r"'phase_offset' must be a real number \(got str\)"),
    ],
)
def test_psk_not_real(kwargs, message):
    with pytest.raises(TypeError, match=message):
        komm.PSKConstellation(4, **kwargs)

from re import escape

import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "params, expected",
    [
        (
            {"order": 2, "delta": 2.0},
            {
                "matrix": [-1, 1],
                "mean_energy": 1.0,
            },
        ),
        (
            {"order": 4, "delta": 2.0},
            {
                "matrix": [-3, -1, 1, 3],
                "mean_energy": 5.0,
            },
        ),
        (
            {"order": 8, "delta": 2.0},
            {
                "matrix": [-7, -5, -3, -1, 1, 3, 5, 7],
                "mean_energy": 21.0,
            },
        ),
        (
            {"order": 8, "delta": 4.0},
            {
                "matrix": [-14, -10, -6, -2, 2, 6, 10, 14],
                "mean_energy": 84.0,
            },
        ),
        (
            {"order": 8, "delta": 1.0},
            {
                "matrix": [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5],
                "mean_energy": 5.25,
            },
        ),
    ],
)
def test_pam_parameters(params, expected):
    pam = komm.PAMConstellation(**params)
    np.testing.assert_allclose(pam.matrix.ravel(), expected["matrix"])
    assert pam.order == params["order"]
    assert pam.dimension == 1
    np.testing.assert_allclose(pam.mean(), 0.0)
    np.testing.assert_allclose(pam.mean_energy(), expected["mean_energy"])
    np.testing.assert_allclose(pam.minimum_distance(), params["delta"])


@pytest.mark.parametrize(
    "order, indices, symbols",
    [
        (2, [0, 0, 1, 1, 0, 0], [-1, -1, +1, +1, -1, -1]),
        (4, [0, 2, 0, 3, 3, 1], [-3, +1, -3, +3, +3, -1]),
        (8, [1, 5, 7, 1, 2, 4], [-5, +3, +7, -5, -3, +1]),
    ],
)
def test_pam_indices_to_symbols(order, indices, symbols):
    pam = komm.PAMConstellation(order)
    np.testing.assert_equal(pam.indices_to_symbols(indices), symbols)


@pytest.mark.parametrize(
    "order, indices",
    [
        (2, [0, 0, 0, 1, 1, 1]),
        (4, [0, 0, 1, 2, 3, 3]),
        (8, [0, 0, 3, 4, 7, 7]),
    ],
)
def test_pam_closest_indices(order, indices):
    pam = komm.PAMConstellation(order)
    received = [-20.0, -7.1, -0.5, 1.5, 6.2, 100.0]
    np.testing.assert_allclose(pam.closest_indices(received), indices)


@pytest.mark.parametrize(
    "noise_power, expected",
    [
        (2.0, [0.00114608, 0.07590596, 0.51028037, 0.41266759]),
        (0.2, [0.00000000, 0.00000020, 0.99109586, 0.00890394]),
        (20.0, [0.06641188, 0.18848588, 0.32848402, 0.41661822]),
    ],
)
def test_pam_posteriors(noise_power, expected):
    const = komm.PAMConstellation(4)
    posteriors = const.posteriors(
        received=[1.5],
        noise_power=noise_power,
        priors=[0.1, 0.2, 0.3, 0.4],
    )
    np.testing.assert_allclose(posteriors, expected, atol=1e-8)


@pytest.mark.parametrize(
    "rate, ebn0_db",
    [
        (0.01, -1.548),
        (0.1, -1.285),
        (0.25, -0.793),
        (0.5, 0.188),
        (0.75, 1.628),
        (0.9, 3.205),
        (0.99, 6.023),
        (0.999, 7.864),
    ],
)
def test_pam_mutual_information_shannon_limits(rate, ebn0_db):
    # [LC04, Table 1.2]
    const = komm.PAMConstellation(2)
    noise_power = 1 / (2 * rate * 10 ** (ebn0_db / 10))
    np.testing.assert_allclose(const.mutual_information(noise_power), rate, atol=5e-4)


def test_pam_invalid_order():
    with pytest.raises(ValueError, match=r"'order' must be at least 2 \(got 1\)"):
        komm.PAMConstellation(1)
    with pytest.raises(TypeError, match="'order' must be an integer"):
        komm.PAMConstellation(4.0)  # type: ignore


@pytest.mark.parametrize("delta", [0.0, -2.0])
def test_pam_invalid_delta(delta):
    message = f"'delta' must be a positive real number (got {delta})"
    with pytest.raises(ValueError, match=escape(message)):
        komm.PAMConstellation(4, delta=delta)


def test_pam_delta_not_real():
    with pytest.raises(TypeError, match=r"'delta' must be a real number \(got str\)"):
        komm.PAMConstellation(4, delta="2")  # type: ignore

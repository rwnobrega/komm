from itertools import product
from re import escape

import numpy as np
import pytest

import komm
import komm.abc

params = []

# PAM
order = [2, 3, 4, 5, 6]
delta = [0.5, 1.0, 2.0]
for args in product(order, delta):
    params.append(komm.PAMConstellation(*args))

# QAM
orders = [4, 16, (2, 4), (8, 2), (1, 4)]
deltas = [0.5, 2.0, (0.5, 1.0)]
phase_offset = [0.0, 1 / 8]
for args in product(orders, deltas, phase_offset):
    params.append(komm.QAMConstellation(*args))

# Cross-QAM
order = [32, 128, 512]
delta = [0.5, 2.0, 1.0]
phase_offset = [0.0, 1 / 8]
for args in product(order, delta, phase_offset):
    params.append(komm.CrossQAMConstellation(*args))


# PSK
order = [2, 3, 4, 5, 6]
amplitude = [0.5, 1.0, 2.0]
phase_offset = [0.0, 1 / 8, 1 / 6]
for args in product(order, amplitude, phase_offset):
    params.append(komm.PSKConstellation(*args))

# ASK
order = [2, 3, 4, 5, 6]
base_amplitude = [0.5, 1.0, 2.0]
phase_offset = [0.0, np.pi / 4, np.pi / 3]
for args in product(order, base_amplitude, phase_offset):
    params.append(komm.ASKConstellation(*args))

# Orthogonal
order = [2, 3, 4, 5, 6]
amplitude = [0.5, 1.0, 2.0]
for args in product(order, amplitude):
    params.append(komm.OrthogonalConstellation(*args))

# Biorthogonal
order = [2, 4, 6, 8, 10]
amplitude = [0.5, 1.0, 2.0]
for args in product(order, amplitude):
    params.append(komm.BiorthogonalConstellation(*args))

# Simplex
order = [2, 3, 4, 5, 6]
base_amplitude = [0.5, 1.0, 2.0]
for args in product(order, base_amplitude):
    params.append(komm.SimplexConstellation(*args))


@pytest.fixture(params=params)
def const(request: pytest.FixtureRequest):
    return request.param


def test_constellation_priors_size(const: komm.abc.Constellation):
    M = const.order
    priors = np.ones(M + 1) / (M + 1)
    message = f"'priors' must have size {M} (got {M + 1})"
    with pytest.raises(ValueError, match=escape(message)):
        const.mean(priors)
    with pytest.raises(ValueError, match=escape(message)):
        const.mean_energy(priors)
    with pytest.raises(ValueError, match=escape(message)):
        const.posteriors(np.zeros(const.dimension), 1.0, priors)
    with pytest.raises(ValueError, match=escape(message)):
        const.mutual_information(1.0, priors)


@pytest.mark.parametrize("side", ["below", "above"])
def test_constellation_indices_out_of_range(const: komm.abc.Constellation, side):
    M = const.order
    index = {"below": -1, "above": M}[side]
    message = f"elements of 'indices' must be in [0:{M})"
    with pytest.raises(ValueError, match=escape(message)):
        const.indices_to_symbols([0, index])


def test_constellation_indices_not_integer(const: komm.abc.Constellation):
    with pytest.raises(TypeError, match="'indices' must contain only integers"):
        const.indices_to_symbols([0.0, 1.7])


@pytest.mark.parametrize("noise_power", [0.0, -1.0])
def test_constellation_invalid_noise_power(const: komm.abc.Constellation, noise_power):
    message = f"'noise_power' must be a positive real number (got {noise_power})"
    with pytest.raises(ValueError, match=escape(message)):
        const.posteriors(np.zeros(const.dimension), noise_power)
    with pytest.raises(ValueError, match=escape(message)):
        const.mutual_information(noise_power)


def test_constellation_noise_power_not_real(const: komm.abc.Constellation):
    with pytest.raises(TypeError, match="'noise_power' must be a real number"):
        const.posteriors(np.zeros(const.dimension), "1.0")  # type: ignore
    with pytest.raises(TypeError, match="'noise_power' must be a real number"):
        const.mutual_information("1.0")  # type: ignore


def test_constellation_equivalence_properties(const: komm.abc.Constellation):
    ref = komm.Constellation(const.matrix)
    np.testing.assert_allclose(ref.matrix, const.matrix)
    np.testing.assert_equal(ref.order, const.order)
    np.testing.assert_equal(ref.dimension, const.dimension)
    np.testing.assert_allclose(ref.mean(), const.mean(), atol=1e-12)
    np.testing.assert_allclose(ref.mean_energy(), const.mean_energy())
    np.testing.assert_allclose(ref.minimum_distance(), const.minimum_distance())


@pytest.mark.parametrize("noise_power", [0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
def test_constellation_equivalence_mod_demod(
    const: komm.abc.Constellation, noise_power, rng
):
    ref = komm.Constellation(const.matrix)
    channel = komm.GaussianChannel(noise_power=noise_power)
    indices = rng.integers(0, const.order, size=100)
    received = channel.transmit(const.indices_to_symbols(indices))
    np.testing.assert_allclose(
        const.indices_to_symbols(indices),
        ref.indices_to_symbols(indices),
    )
    np.testing.assert_allclose(
        const.closest_indices(received),
        ref.closest_indices(received),
    )
    np.testing.assert_allclose(
        const.posteriors(received, noise_power),
        ref.posteriors(received, noise_power),
        atol=1e-12,
    )


def test_constellation_equivalence_high_snr(const: komm.abc.Constellation, rng):
    ref = komm.Constellation(const.matrix)
    indices = rng.integers(0, const.order, size=100)
    symbols = const.indices_to_symbols(indices)
    np.testing.assert_equal(const.closest_indices(symbols), indices)
    np.testing.assert_equal(ref.closest_indices(symbols), indices)
    np.testing.assert_equal(
        np.argmax(
            const.posteriors(symbols, noise_power=1e-4).reshape(-1, const.order),
            axis=-1,
        ),
        indices,
    )
    np.testing.assert_equal(
        np.argmax(
            ref.posteriors(symbols, noise_power=1e-4).reshape(-1, ref.order),
            axis=-1,
        ),
        indices,
    )


@pytest.mark.parametrize(
    "const",
    [
        komm.PAMConstellation(4),
        komm.PSKConstellation(8),
        komm.QAMConstellation(16),
        komm.CrossQAMConstellation(32),
        komm.ASKConstellation(4),
        komm.OrthogonalConstellation(4),
        komm.BiorthogonalConstellation(8),
        komm.SimplexConstellation(4),
    ],
)
def test_posteriors_calibration_monte_carlo(const: komm.abc.Constellation):
    # Calibration property: using exactly the GaussianChannel's noise_power,
    # the mean confidence of the MAP decision should match the actual accuracy rate.
    noise_power = 0.8
    M = const.order
    source = komm.DiscreteMemorylessSource(M)
    channel = komm.GaussianChannel(noise_power)
    n = 100_000
    indices = source.emit(n)
    symbols = const.indices_to_symbols(indices)
    received = channel.transmit(symbols)
    posteriors = const.posteriors(received, noise_power).reshape(n, M)
    confidence = posteriors.max(axis=-1).mean()
    accuracy = np.mean(posteriors.argmax(axis=-1) == indices)
    assert abs(confidence - accuracy) < 0.01


@pytest.mark.filterwarnings("error")
def test_constellation_posteriors_zero_priors(const: komm.abc.Constellation):
    priors = np.eye(const.order)[0]
    posteriors = const.posteriors(np.zeros(const.dimension), 1.0, priors)
    np.testing.assert_array_equal(posteriors, priors)


supported = [
    komm.PAMConstellation(4),
    komm.QAMConstellation(16),
    komm.QAMConstellation((2, 4), (0.5, 1.0), 1 / 8),
    komm.QAMConstellation((4, 1)),
    komm.CrossQAMConstellation(32),
    komm.PSKConstellation(8),
    komm.ASKConstellation(4),
    komm.APSKConstellation((4, 4), (1.0, 2.0)),
    komm.OrthogonalConstellation(2),
    komm.BiorthogonalConstellation(4),
    komm.SimplexConstellation(2),
    komm.Constellation([[0, 4], [-2, 2], [2, 2], [1, 1], [0, -2]]),
]


@pytest.mark.parametrize("const", supported)
def test_constellation_equivalence_mutual_information(const: komm.abc.Constellation):
    ref = komm.Constellation(const.matrix)
    np.testing.assert_allclose(
        const.mutual_information(1.0),
        ref.mutual_information(1.0),
        atol=1e-10,
    )


@pytest.mark.parametrize("const", supported)
def test_constellation_mutual_information_limits(const: komm.abc.Constellation, rng):
    priors = rng.dirichlet(np.ones(const.order))
    noiseless = const.mutual_information(const.minimum_distance() ** 2 / 1000, priors)
    np.testing.assert_allclose(noiseless, komm.entropy(priors), atol=1e-9)
    noisy = const.mutual_information(const.mean_energy() * 1e6, priors)
    np.testing.assert_allclose(noisy, 0.0, atol=1e-5)
    single = const.mutual_information(1.0, np.eye(const.order)[0])
    np.testing.assert_allclose(single, 0.0, atol=1e-12)


@pytest.mark.parametrize("const", supported)
def test_constellation_mutual_information_base(const: komm.abc.Constellation):
    bits = const.mutual_information(1.0)
    np.testing.assert_allclose(
        const.mutual_information(1.0, base="e"),
        bits * np.log(2),
    )
    np.testing.assert_allclose(
        const.mutual_information(1.0, base=4.0),
        bits / 2,
    )


@pytest.mark.parametrize("const", supported)
def test_constellation_mutual_information_monte_carlo(
    const: komm.abc.Constellation, rng
):
    # I(X; Y) = H(X) + E[log P(X | Y)]
    M, n = const.order, 100_000
    noise_power = const.mean_energy() / 4
    channel = komm.GaussianChannel(noise_power)
    indices = rng.integers(0, M, size=n)
    received = channel.transmit(const.indices_to_symbols(indices))
    posteriors = const.posteriors(received, noise_power).reshape(n, M)
    estimate = np.log2(M) + np.mean(np.log2(posteriors[np.arange(n), indices]))
    np.testing.assert_allclose(
        const.mutual_information(noise_power), estimate, atol=0.02
    )


@pytest.mark.parametrize(
    "const, num_dims",
    [
        (komm.OrthogonalConstellation(3), 3),
        (komm.BiorthogonalConstellation(6), 3),
        (komm.SimplexConstellation(4), 4),
        (komm.Constellation([[1j, 0], [0, 1j]]), 4),
    ],
)
def test_constellation_mutual_information_dimension(
    const: komm.abc.Constellation, num_dims
):
    message = f"only implemented for at most two real dimensions (got {num_dims})"
    with pytest.raises(NotImplementedError, match=escape(message)):
        const.mutual_information(1.0)

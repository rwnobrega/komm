import numpy as np
import pytest

import komm


@pytest.mark.parametrize(
    "known, support, atol",
    [
        (komm.RectangularPulse(), (0, 1), 1e-12),
        (komm.RectangularPulse(0.25), (0, 1), 1e-12),
        (komm.ManchesterPulse(), (0, 1), 1e-12),
        (komm.GaussianPulse(), (-1, 1), 1e-6),
    ],
    ids=repr,
)
def test_pulse_from_waveform(known, support, atol):
    pulse = komm.Pulse.from_waveform(known.waveform, support)
    x = np.linspace(-2.0, 2.0, 101)
    for method in ["waveform", "spectrum", "autocorrelation"]:
        np.testing.assert_allclose(
            getattr(pulse, method)(x),
            getattr(known, method)(x),
            atol=atol,
        )


@pytest.mark.parametrize(
    "known, bandwidth",
    [
        (komm.SincPulse(), 0.5),
        (komm.RaisedCosinePulse(rolloff=0.25), 0.625),
        (komm.RaisedCosinePulse(rolloff=0.25).root(), 0.625),
        (komm.BeaulieuPulse(rolloff=0.25), 0.625),
    ],
    ids=repr,
)
def test_pulse_from_spectrum(known, bandwidth):
    pulse = komm.Pulse.from_spectrum(known.spectrum, bandwidth)
    x = np.linspace(-2.0, 2.0, 101)
    for method in ["waveform", "spectrum", "autocorrelation"]:
        np.testing.assert_allclose(
            getattr(pulse, method)(x),
            getattr(known, method)(x),
            atol=1e-6,
        )


def test_pulse_from_spectrum_complex():
    known = komm.RaisedCosinePulse(rolloff=0.25)
    pulse = komm.Pulse.from_spectrum(  # Delayed by 1/2
        spectrum=lambda f: known.spectrum(f) * np.exp(-1j * np.pi * f),
        bandwidth=0.625,
    )
    x = np.linspace(-2.0, 2.0, 101)
    np.testing.assert_allclose(pulse.waveform(x), known.waveform(x - 0.5), atol=1e-6)
    np.testing.assert_allclose(pulse.spectrum(-x), pulse.spectrum(x).conj())


def test_pulse_repr():
    pulse = komm.Pulse.from_waveform(np.sin, support=(0, 1))
    assert (
        repr(pulse) == "Pulse.from_waveform(waveform=<ufunc 'sin'>, support=(0.0, 1.0))"
    )
    pulse = komm.Pulse.from_spectrum(np.cos, bandwidth=1)
    assert repr(pulse) == "Pulse.from_spectrum(spectrum=<ufunc 'cos'>, bandwidth=1.0)"


def test_pulse_no_constructor():
    with pytest.raises(TypeError, match="use 'from_waveform' or 'from_spectrum'"):
        komm.Pulse()


@pytest.mark.parametrize(
    "support, message",
    [
        ((0, 1, 2), r"'support' must have shape \(2,\)"),
        ((0, np.inf), "'support' must be finite"),
        ((1, 1), "'support' must satisfy a < b"),
    ],
)
def test_pulse_from_waveform_invalid_support(support, message):
    with pytest.raises(ValueError, match=message):
        komm.Pulse.from_waveform(np.sin, support)


@pytest.mark.parametrize(
    "bandwidth, message",
    [
        (0.0, "'bandwidth' must be a positive real number"),
        (np.inf, "'bandwidth' must be finite"),
    ],
)
def test_pulse_from_spectrum_invalid_bandwidth(bandwidth, message):
    with pytest.raises(ValueError, match=message):
        komm.Pulse.from_spectrum(np.cos, bandwidth)

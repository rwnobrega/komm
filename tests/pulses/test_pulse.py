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


def test_pulse_repr():
    pulse = komm.Pulse.from_waveform(np.sin, support=(0, 1))
    assert (
        repr(pulse) == "Pulse.from_waveform(waveform=<ufunc 'sin'>, support=(0.0, 1.0))"
    )


def test_pulse_no_constructor():
    with pytest.raises(TypeError, match="use 'from_waveform'"):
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

import numpy as np
import pytest

import komm


def test_raised_cosine_pulse_repr():
    pulse = komm.RaisedCosinePulse(rolloff=0.25)
    assert repr(pulse) == "RaisedCosinePulse(rolloff=0.25)"
    pulse = komm.RaisedCosinePulse(rolloff=0.25).root()
    assert repr(pulse) == "RaisedCosinePulse(rolloff=0.25).root()"


@pytest.mark.parametrize("rolloff", [0.0, 0.25, 0.35, 0.5, 0.75, 1.0])
def test_raised_cosine_pulse_is_nyquist(rolloff):
    pulse = komm.RaisedCosinePulse(rolloff)
    ns = np.arange(-8, 9)
    np.testing.assert_allclose(pulse.waveform(ns), ns == 0, atol=1e-12)


@pytest.mark.parametrize("rolloff, t", [(0.25, 6.0), (0.75, 2.0), (1.0, 1.5)])
def test_raised_cosine_pulse_no_negative_zero(rolloff, t):
    pulse = komm.RaisedCosinePulse(rolloff=rolloff)
    y = pulse.waveform([-t, t])
    assert np.all(y == 0.0)
    assert not np.any(np.signbit(y))


@pytest.mark.parametrize("rolloff", [0.25, 0.35, 0.5, 0.75, 1.0])
def test_raised_cosine_pulse_singularities(rolloff):
    pulse = komm.RaisedCosinePulse(rolloff)
    root = pulse.root()
    for function, t in [
        (pulse.waveform, 1 / (2 * rolloff)),
        (pulse.autocorrelation, 1 / (2 * rolloff)),
        (pulse.autocorrelation, 1 / rolloff),
        (root.waveform, 0.0),
        (root.waveform, 1 / (4 * rolloff)),
    ]:
        left, value, right = function([t - 1e-4, t, t + 1e-4])
        np.testing.assert_allclose(value, (left + right) / 2, atol=1e-6)


def test_raised_cosine_pulse_autocorrelation_scalar():
    β = 0.25
    pulse = komm.RaisedCosinePulse(rolloff=β)
    assert np.isclose(pulse.autocorrelation(1 / β), pulse.autocorrelation([1 / β])[0])
    pulse = komm.RaisedCosinePulse(rolloff=β).root()
    assert np.isclose(pulse.waveform(0.0), 1 + β * (4 / np.pi - 1))


@pytest.mark.parametrize("rolloff", [-0.1, 1.5, 2.0])
def test_raised_cosine_pulse_invalid_rolloff(rolloff):
    with pytest.raises(ValueError, match=r"'rolloff' must be in \[0, 1\]"):
        komm.RaisedCosinePulse(rolloff=rolloff)
    with pytest.raises(ValueError, match=r"'rolloff' must be in \[0, 1\]"):
        komm.RaisedCosinePulse(rolloff=rolloff).root()


def test_raised_cosine_pulse_rolloff_not_real():
    with pytest.raises(TypeError, match=r"'rolloff' must be a real number \(got str\)"):
        komm.RaisedCosinePulse(rolloff="0.5")  # type: ignore
    assert type(komm.RaisedCosinePulse(rolloff=1).rolloff) is float

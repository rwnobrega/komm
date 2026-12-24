from collections.abc import Callable
from functools import cached_property
from typing import Any, NoReturn, Self

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.decorators import ArrayFunction
from .._util.validators import validate_float_array, validate_positive_float
from ..types import Array1D
from .util import staircase_transform

NUM_STEPS = 4096


class Pulse(abc.Pulse):
    r"""
    General pulse. A *pulse* is a real signal of finite energy, characterized by its *waveform* $p(t)$ or, equivalently, by its *spectrum* $\hat{p}(f)$, which are related by
    $$
        \hat{p}(f) = \int_{-\infty}^{\infty} p(t) \mathrm{e}^{-\mathrm{j} 2 \pi f t} \, dt
        \quad \text{and} \quad
        p(t) = \int_{-\infty}^{\infty} \hat{p}(f) \mathrm{e}^{\mathrm{j} 2 \pi f t} \, df.
    $$
    Here, time is normalized by the symbol period, and frequency, by the symbol rate.

    It can be constructed either [from its waveform](./#from_waveform), if time-limited, or [from its spectrum](./#from_spectrum), if band-limited.
    """

    _waveform: ArrayFunction[np.floating, np.floating]
    _spectrum: ArrayFunction[np.floating, np.complexfloating]
    _autocorrelation: ArrayFunction[np.floating, np.floating]
    _support: tuple[float, float]
    _repr: str

    def __init__(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError("use 'from_waveform' or 'from_spectrum'")

    def __repr__(self) -> str:
        return self._repr

    @classmethod
    def from_waveform(
        cls,
        waveform: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
        support: tuple[float, float],
    ) -> Self:
        r"""
        Constructs a pulse from its waveform $p(t)$.

        Parameters:
            waveform: The waveform $p(t)$ of the pulse. It is evaluated only for $a \leq t < b$.

            support: The support $[a, b)$ of the pulse, outside which the waveform is zero. Must be finite and satisfy $a < b$.

        Notes:
            The spectrum, the energy, and the autocorrelation function are those of a staircase approximation of the waveform, with $4096$ steps in $[a, b)$.

        Examples:
            >>> pulse = komm.Pulse.from_waveform(  # Half-sine pulse
            ...     waveform=lambda t: np.sin(np.pi * t),
            ...     support=(0, 1),
            ... )
            >>> pulse.waveform([0.0, 0.25, 0.5, 0.75, 1.0]).round(3)
            array([0.   , 0.707, 1.   , 0.707, 0.   ])
        """
        a, b = map(float, validate_float_array(support, shape=(2,)))
        if not np.isfinite([a, b]).all():
            raise ValueError(f"'support' must be finite (got {(a, b)})")
        if not a < b:
            raise ValueError(f"'support' must satisfy a < b (got {(a, b)})")

        def p(t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
            return np.piecewise(t, [(a <= t) & (t < b)], [waveform])

        step = (b - a) / NUM_STEPS
        samples = p(a + step * (np.arange(NUM_STEPS) + 0.5))

        def p_hat(f: npt.NDArray[np.floating]) -> npt.NDArray[np.complexfloating]:
            return staircase_transform(samples, a, step, f)

        def r(tau: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
            lags = step * np.arange(-NUM_STEPS, NUM_STEPS + 1)
            values = step * np.pad(np.correlate(samples, samples, mode="full"), 1)
            return np.interp(tau, lags, values)

        pulse = cls.__new__(cls)
        pulse._waveform = p
        pulse._spectrum = p_hat
        pulse._autocorrelation = r
        pulse._support = (a, b)
        pulse._repr = f"Pulse.from_waveform(waveform={waveform}, support={(a, b)})"
        return pulse

    @classmethod
    def from_spectrum(
        cls,
        spectrum: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.inexact]],
        bandwidth: float,
    ) -> Self:
        r"""
        Constructs a pulse from its spectrum $\hat{p}(f)$.

        Parameters:
            spectrum: The spectrum $\hat{p}(f)$ of the pulse. It is evaluated only for $0 \leq f < W$, since $\hat{p}(-f) = \hat{p}^*(f)$.

            bandwidth: The bandwidth $W$ of the pulse, beyond which the spectrum is zero. Must be positive and finite.

        Notes:
            The waveform, the energy, and the autocorrelation function are those of a staircase approximation of the spectrum, with $4096$ steps in $[0, W)$.

        Examples:
            >>> pulse = komm.Pulse.from_spectrum(  # Trapezoidal spectrum
            ...     spectrum=lambda f: np.clip((0.75 - f) / 0.5, 0, 1),
            ...     bandwidth=0.75,
            ... )
            >>> pulse.waveform([0.0, 0.5, 1.0, 1.5, 2.0]).round(3) + 0.0
            array([ 1.   ,  0.573,  0.   , -0.064,  0.   ])
        """
        w = validate_positive_float(bandwidth)
        if not np.isfinite(w):
            raise ValueError(f"'bandwidth' must be finite (got {w})")

        def p_hat(f: npt.NDArray[np.floating]) -> npt.NDArray[np.complexfloating]:
            inside = np.abs(f) < w
            values = np.zeros(f.shape, dtype=complex)
            values[inside] = spectrum(np.abs(f[inside]))
            return np.where(f < 0, values.conj(), values)

        step = w / NUM_STEPS
        samples = p_hat(step * (np.arange(NUM_STEPS) + 0.5))

        def p(t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
            return 2 * staircase_transform(samples, 0.0, step, -t).real

        def r(tau: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
            return 2 * staircase_transform(np.abs(samples) ** 2, 0.0, step, -tau).real

        pulse = cls.__new__(cls)
        pulse._waveform = p
        pulse._spectrum = p_hat
        pulse._autocorrelation = r
        pulse._support = (-np.inf, np.inf)
        pulse._repr = f"Pulse.from_spectrum(spectrum={spectrum}, bandwidth={w})"
        return pulse

    def waveform(self, t: npt.ArrayLike) -> npt.NDArray[np.floating]:
        r"""
        Examples:
            >>> pulse = komm.Pulse.from_waveform(
            ...     waveform=lambda t: np.sin(np.pi * t),
            ...     support=(0, 1),
            ... )
            >>> pulse.waveform(
            ...     [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0],
            ... ).round(3)
            array([0.   , 0.   , 0.   , 0.   , 0.   , 0.707, 1.   , 0.707, 0.   ])
        """
        return self._waveform(np.asarray(t, dtype=float))

    def spectrum(self, f: npt.ArrayLike) -> npt.NDArray[np.complexfloating]:
        r"""
        Examples:
            >>> pulse = komm.Pulse.from_waveform(
            ...     waveform=lambda t: np.sin(np.pi * t),
            ...     support=(0, 1),
            ... )
            >>> np.abs(pulse.spectrum(
            ...     [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0],
            ... )).round(3)
            array([0.212, 0.36 , 0.5  , 0.6  , 0.637, 0.6  , 0.5  , 0.36 , 0.212])
        """
        return self._spectrum(np.asarray(f, dtype=float))

    def energy(self) -> float:
        r"""
        Examples:
            >>> pulse = komm.Pulse.from_waveform(
            ...     waveform=lambda t: np.sin(np.pi * t),
            ...     support=(0, 1),
            ... )
            >>> pulse.energy()  # doctest: +FLOAT_CMP
            0.5
        """
        return float(self.autocorrelation(0.0))

    def autocorrelation(self, tau: npt.ArrayLike) -> npt.NDArray[np.floating]:
        r"""
        Examples:
            >>> pulse = komm.Pulse.from_waveform(
            ...     waveform=lambda t: np.sin(np.pi * t),
            ...     support=(0, 1),
            ... )
            >>> pulse.autocorrelation(
            ...     [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0],
            ... ).round(3)
            array([0.   , 0.024, 0.159, 0.378, 0.5  , 0.378, 0.159, 0.024, 0.   ])
        """
        return self._autocorrelation(np.asarray(tau, dtype=float))

    def energy_spectral_density(self, f: npt.ArrayLike) -> npt.NDArray[np.floating]:
        r"""
        Examples:
            >>> pulse = komm.Pulse.from_waveform(
            ...     waveform=lambda t: np.sin(np.pi * t),
            ...     support=(0, 1),
            ... )
            >>> pulse.energy_spectral_density(
            ...     [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0],
            ... ).round(3)
            array([0.045, 0.13 , 0.25 , 0.36 , 0.405, 0.36 , 0.25 , 0.13 , 0.045])
        """
        return np.abs(self.spectrum(f)) ** 2

    @cached_property
    def support(self) -> tuple[float, float]:
        r"""
        Examples:
            >>> pulse = komm.Pulse.from_waveform(
            ...     waveform=lambda t: np.sin(np.pi * t),
            ...     support=(0, 1),
            ... )
            >>> pulse.support
            (0.0, 1.0)
        """
        return self._support

    def taps(
        self,
        samples_per_symbol: int,
        span: tuple[int, int] | None = None,
    ) -> Array1D[np.floating]:
        r"""
        Examples:
            >>> pulse = komm.Pulse.from_waveform(  # Triangular pulse
            ...     waveform=lambda t: 1 - np.abs(t),
            ...     support=(-1, 1),
            ... )
            >>> pulse.taps(samples_per_symbol=4)  # Default span is [-1, 1]
            array([0.  , 0.25, 0.5 , 0.75, 1.  , 0.75, 0.5 , 0.25, 0.  ])
            >>> pulse.taps(samples_per_symbol=4, span=(0, 1))
            array([1.  , 0.75, 0.5 , 0.25, 0.  ])
        """
        return super().taps(samples_per_symbol, span)

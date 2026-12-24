import numpy as np
import numpy.typing as npt


def rect(x: npt.ArrayLike) -> npt.NDArray[np.floating]:
    x = np.asarray(x)
    return 1.0 * (-0.5 <= x) * (x < 0.5)


def tri(x: npt.ArrayLike) -> npt.NDArray[np.floating]:
    x = np.asarray(x)
    return (1.0 - np.abs(x)) * (-1.0 <= x) * (x < 1.0) + 0.0


def raised_cosine(x: npt.ArrayLike, β: float) -> npt.NDArray[np.floating]:
    x = np.asarray(x)
    # The two sincs may cancel exactly, so we add 0.0 to avoid -0.0.
    return np.pi / 4 * np.sinc(x) * (np.sinc(β * x + 0.5) + np.sinc(β * x - 0.5)) + 0.0


def staircase_transform(
    samples: npt.NDArray[np.inexact], start: float, step: float, f: npt.ArrayLike
) -> npt.NDArray[np.complexfloating]:
    # Fourier transform of a staircase function.
    f = np.asarray(f)
    z = np.exp(-2j * np.pi * f * step)
    sums = np.polyval(samples[::-1], z)
    first = start + step / 2
    return step * np.sinc(f * step) * np.exp(-2j * np.pi * f * first) * sums

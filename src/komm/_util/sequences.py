from typing import Any

import numpy as np
import numpy.typing as npt

from ..types import Array1D
from .validators import validate_bool, validate_integer_array


def cross_correlation(
    sequence: npt.ArrayLike,
    other: npt.ArrayLike,
    shifts: npt.ArrayLike | None = None,
    normalized: bool = False,
) -> Array1D[Any]:
    x, y = np.asarray(sequence), np.asarray(other)
    if shifts is None:
        shifts = np.arange(x.size)
    shifts = validate_integer_array(shifts, ndim=1).astype(int)
    size = 2 ** (x.size + y.size - 1).bit_length()
    corr = cyclic_cross_correlation(
        np.pad(x, (0, size - x.size)),
        np.pad(y, (0, size - y.size)),
        shifts,
        normalized,
    )
    corr[(shifts <= -y.size) | (shifts >= x.size)] = 0
    return corr


def cyclic_cross_correlation(
    sequence: npt.ArrayLike,
    other: npt.ArrayLike,
    shifts: npt.ArrayLike | None = None,
    normalized: bool = False,
) -> Array1D[Any]:
    x, y = np.asarray(sequence), np.asarray(other)
    if not x.size > 0:
        raise ValueError("'sequence' must be non-empty")
    if not y.size == x.size:
        raise ValueError(f"'other' must have length {x.size} (got {y.size})")
    if shifts is None:
        shifts = np.arange(x.size)
    shifts = validate_integer_array(shifts, ndim=1).astype(int)
    normalized = validate_bool(normalized)
    # The DFT of the cyclic cross-correlation is X Y^*
    if np.isrealobj(x) and np.isrealobj(y):
        corr = np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(y).conj(), x.size)
    else:
        corr = np.fft.ifft(np.fft.fft(x) * np.fft.fft(y).conj())
    corr = corr[shifts % x.size]
    if np.issubdtype(np.result_type(x, y), np.integer):
        corr = np.rint(corr).astype(int)
    if normalized:
        corr = corr / np.sqrt(np.vdot(x, x) * np.vdot(y, y))
    return corr

from typing import Any

import numpy as np
import numpy.typing as npt

from ..types import Array1D
from .validators import validate_bool, validate_integer_array


def autocorrelation(
    sequence: npt.ArrayLike,
    shifts: npt.ArrayLike | None = None,
    normalized: bool = False,
) -> Array1D[Any]:
    sequence = np.asarray(sequence)
    if shifts is None:
        shifts = np.arange(sequence.size)
    shifts = validate_integer_array(shifts, ndim=1)
    normalized = validate_bool(normalized)
    size = 2 ** (2 * sequence.size - 1).bit_length()
    padded = np.pad(sequence, (0, size - sequence.size))
    acorr = cyclic_autocorrelation(padded, shifts)
    acorr[np.abs(shifts.astype(int)) >= sequence.size] = 0
    energy = np.dot(sequence, sequence.conj())
    return acorr / energy if normalized else acorr


def cyclic_autocorrelation(
    sequence: npt.ArrayLike,
    shifts: npt.ArrayLike | None = None,
    normalized: bool = False,
) -> Array1D[Any]:
    sequence = np.asarray(sequence)
    if not sequence.size > 0:
        raise ValueError("'sequence' must be non-empty")
    if shifts is None:
        shifts = np.arange(sequence.size)
    shifts = validate_integer_array(shifts, ndim=1)
    normalized = validate_bool(normalized)
    # The DFT of the cyclic autocorrelation is |X|^2
    spectrum = np.fft.fft(sequence)
    acorr = np.fft.ifft(np.abs(spectrum) ** 2)[shifts.astype(int) % sequence.size]
    if np.isrealobj(sequence):
        acorr = np.real(acorr)
    if np.issubdtype(sequence.dtype, np.integer):
        acorr = np.rint(acorr).astype(sequence.dtype)
    energy = np.dot(sequence, sequence.conj())
    return acorr / energy if normalized else acorr

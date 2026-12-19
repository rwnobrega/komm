from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from .validators import (
    validate_integer,
    validate_positive_float,
    validate_positive_integer,
)


def sampling_rate_compress(
    input: npt.ArrayLike,
    factor: int,
    offset: int = 0,
    axis: int = -1,
) -> npt.NDArray[Any]:
    r"""
    Performs sampling rate compression (downsampling). For a given input $x[n]$, *compression factor* $M$, and *offset* $\Delta \in [0 : M)$, the output is
    $$
    y[n] = x[n M + \Delta].
    $$
    In words, the compressor extracts every $M$-th element starting from the offset $\Delta$ along the specified axis. For more details, see <cite>OS99, Sec. 4.6.1</cite>.

    Parameters:
        input: The input array $x[n]$ to be compressed.
        factor: The compression factor $M$. Must be a positive integer.
        offset: The offset $\Delta$. Must satisfy $\Delta \in [0 : M)$. The default value is `0`.
        axis: The axis along which to extract elements. The default value is the last axis.

    Returns:
        output: The compressed array $y[n]$.

    Examples:
        >>> komm.sampling_rate_compress(
        ...     [[11, 12, 13, 14, 15],
        ...      [16, 17, 18, 19, 20]],
        ...     factor=3,
        ... )
        array([[11, 14],
               [16, 19]])
        >>> komm.sampling_rate_compress(
        ...     [[11, 12, 13, 14, 15],
        ...      [16, 17, 18, 19, 20]],
        ...     factor=3,
        ...     offset=1,
        ... )
        array([[12, 15],
               [17, 20]])
        >>> komm.sampling_rate_compress(
        ...     [[11, 12],
        ...      [13, 14],
        ...      [15, 16],
        ...      [17, 18],
        ...      [19, 20]],
        ...     factor=3,
        ...     axis=0,
        ... )
        array([[11, 12],
               [17, 18]])
    """
    factor = validate_positive_integer(factor)
    offset = validate_integer(offset, low=0, high=factor, rule="0 <= offset < factor")
    input = np.asarray(input)
    indexer = [slice(None)] * input.ndim
    indexer[axis] = slice(offset, input.shape[axis], factor)
    return input[tuple(indexer)]


def sampling_rate_expand(
    input: npt.ArrayLike,
    factor: int,
    offset: int = 0,
    axis: int = -1,
) -> npt.NDArray[Any]:
    r"""
    Performs sampling rate expansion (upsampling). For a given input $x[n]$, *expansion factor* $L$, and *offset* $\Delta \in [0 : L)$, the output is
    $$
    y[n] = \begin{cases}
    x[n \operatorname{div} L], & \text{if } n \bmod L = \Delta, \\\\
    0,       & \text{otherwise}.
    \end{cases}
    $$
    In words, the expander inserts $L-1$ zeros between each element of the input array along the specified axis, starting from the offset $\Delta$. For more details, see <cite>OS99, Sec. 4.6.2</cite>.

    Parameters:
        input: The input array $x[n]$ to be expanded.
        factor: The expansion factor $L$. Must be a positive integer.
        offset: The offset $\Delta$. Must satisfy $\Delta \in [0 : L)$. The default value is `0`.
        axis: The axis along which to insert zeros. The default value is the last axis.

    Returns:
        output: The expanded array $y[n]$.

    Examples:
        >>> komm.sampling_rate_expand([[1, 2], [3, 4]], factor=3)
        array([[1, 0, 0, 2, 0, 0],
               [3, 0, 0, 4, 0, 0]])
        >>> komm.sampling_rate_expand([[1, 2], [3, 4]], factor=3, offset=1)
        array([[0, 1, 0, 0, 2, 0],
               [0, 3, 0, 0, 4, 0]])
        >>> komm.sampling_rate_expand([[1, 2], [3, 4]], factor=3, axis=0)
        array([[1, 2],
               [0, 0],
               [0, 0],
               [3, 4],
               [0, 0],
               [0, 0]])
    """
    factor = validate_positive_integer(factor)
    offset = validate_integer(offset, low=0, high=factor, rule="0 <= offset < factor")
    input = np.asarray(input)
    shape = list(input.shape)
    shape[axis] *= factor
    output = np.zeros(shape, dtype=input.dtype)
    indexer = [slice(None)] * input.ndim
    indexer[axis] = slice(offset, shape[axis], factor)
    output[tuple(indexer)] = input
    return output


def convolve(
    input1: npt.ArrayLike,
    input2: npt.ArrayLike,
    axis: int = -1,
    mode: Literal["full", "valid", "same"] = "full",
):
    r"""
    Convolves two signals. This is like [`numpy.convolve`](https://numpy.org/doc/stable/reference/generated/numpy.convolve.html), but one of the inputs may be multidimensional (the other input must still be $1$-dimensional). The convolution is applied independently to each array along a specified axis.

    Note:
        This is a simple wrapper around `numpy.convolve`.

    Parameters:
        input1: The first input array.

        input2: The second input array.

        axis: The axis along which the convolution is applied in the multidimensional input. The default value is the last axis.

        mode: Convolution mode (same as `numpy.convolve`). The default value is `'full'`.

    Examples:
        >>> komm.convolve([1, 1], [1, 1])
        array([1, 2, 1])

        >>> komm.convolve([1, 1], [[1, 1, 0], [0, 1, 1]])
        array([[1, 2, 1, 0],
               [0, 1, 2, 1]])

        >>> komm.convolve([[1, 1, 0], [0, 1, 1]], [1, 1])
        array([[1, 2, 1, 0],
               [0, 1, 2, 1]])

        >>> komm.convolve([1, 1], [[1, 1, 0], [0, 1, 1]], axis=0)
        array([[1, 1, 0],
               [1, 2, 1],
               [0, 1, 1]])

        >>> komm.convolve([[1, 1]], [[1, 1]])
        Traceback (most recent call last):
        ...
        ValueError: at least one of the inputs must be 1-dimensional
    """
    input1 = np.asarray(input1)
    input2 = np.asarray(input2)
    if input1.ndim == 1:
        x, arr = input1, input2
    elif input2.ndim == 1:
        x, arr = input2, input1
    else:
        raise ValueError("at least one of the inputs must be 1-dimensional")
    return np.apply_along_axis(lambda y: np.convolve(x, y, mode), axis, arr)


def fourier_transform(
    waveform: npt.ArrayLike,
    time_step: float,
    nfft: int | None = None,
    axis: int = -1,
) -> tuple[npt.NDArray[np.complexfloating], npt.NDArray[np.floating]]:
    r"""
    Computes the Fourier transform. This function applies a shift to the spectrum (so that the zero frequency component is at the center) and scales the output by a given time step. Both the spectrum and the corresponding frequency bins are returned. The first sample of the waveform is taken at time $t = 0$; for a waveform starting at $t_0$, multiply the spectrum by $\mathrm{e}^{-\mathrm{j} 2 \pi f t_0}$.

    Note:
        This is a simple wrapper around `numpy.fft` functions.

    Parameters:
        waveform: The input array representing the waveform to be transformed.
        time_step: The time step between samples in the waveform. Must be positive.
        nfft: The number of points in the FFT. Must be a positive integer. The default value is the size of the input along the specified axis.
        axis: The axis along which to compute the Fourier transform. The default value is the last axis.

    Returns:
        spectrum: The spectrum corresponding to the input waveform.
        frequencies: The corresponding frequency bins.

    Examples:
        >>> spectrum, frequencies = komm.fourier_transform([1, 2, 3, 4], time_step=0.1)
        >>> spectrum
        array([-0.2+0.j , -0.2-0.2j,  1. +0.j , -0.2+0.2j])
        >>> frequencies
        array([-5. , -2.5,  0. ,  2.5])
    """
    waveform = np.asarray(waveform)
    time_step = validate_positive_float(time_step)
    n = waveform.shape[axis] if nfft is None else validate_positive_integer(nfft)
    spectrum: npt.NDArray[np.complexfloating] = np.fft.fft(waveform, n=n, axis=axis)
    spectrum = np.fft.fftshift(spectrum, axes=axis) * time_step
    frequencies = np.fft.fftshift(np.fft.fftfreq(n=n, d=time_step))
    return spectrum, frequencies

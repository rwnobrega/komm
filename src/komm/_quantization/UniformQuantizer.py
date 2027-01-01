from collections.abc import Callable
from typing import Self

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.decorators import cache
from .._util.validators import validate_float, validate_integer, validate_positive_float
from ..types import Array1D
from .util import locate_pdf, split_input


class UniformQuantizer(abc.ScalarQuantizer):
    r"""
    Uniform scalar quantizer. It is a [scalar quantizer](/ref/ScalarQuantizer) in which the separation between levels is a constant $\Delta$, called the *quantization step*, and the thresholds are the mid-point between adjacent levels. More precisely, for a given number of levels $L$ and *offset* $\theta \in \mathbb{R}$ (normalized by $\Delta$), the levels are given by
    $$
        y_i = (i - (L - 1)/2 + \theta) \Delta, \qquad i \in [0 : L),
    $$
    and the finite thresholds are given by
    $$
        \lambda_i = \frac{y_{i-1} + y_i}{2}, \qquad i \in [1 : L).
    $$
    For more details, see <cite>Say06, Sec. 9.4</cite>.

    Parameters:
        num_levels: The number of quantization levels $L$. It must be greater than $1$.

        step: The quantization step $\Delta$. It must be a positive number.

        offset: The offset $\theta$ of the quantizer. The default value is $0$.

    Examples:
        >>> quantizer = komm.UniformQuantizer(num_levels=4, step=0.5)
        >>> quantizer.levels
        array([-0.75, -0.25,  0.25,  0.75])
        >>> quantizer.thresholds
        array([-0.5,  0. ,  0.5])

        >>> quantizer = komm.UniformQuantizer(num_levels=5, step=0.5)
        >>> quantizer.levels
        array([-1. , -0.5,  0. ,  0.5,  1. ])
        >>> quantizer.thresholds
        array([-0.75, -0.25,  0.25,  0.75])

        >>> quantizer = komm.UniformQuantizer(num_levels=5, step=0.5, offset=2.0)
        >>> quantizer.levels
        array([0. , 0.5, 1. , 1.5, 2. ])
        >>> quantizer.thresholds
        array([0.25, 0.75, 1.25, 1.75])
    """

    def __init__(self, num_levels: int, step: float, offset: float = 0.0):
        self.num_levels = validate_integer(num_levels, low=2)
        self.step = validate_positive_float(step)
        self.offset = validate_float(offset)

    def __repr__(self) -> str:
        args = f"num_levels={self.num_levels}, step={self.step}, offset={self.offset}"
        return f"{self.__class__.__name__}({args})"

    @classmethod
    def mid_riser(cls, num_levels: int, step: float):
        r"""
        Constructs a *mid-riser* uniform quantizer. In a mid-riser quantizer, $0$ is always a threshold. It is a symmetric quantizer when $L$ is even.

        Parameters:
            num_levels: The number of quantization levels $L$. It must be greater than $1$.

            step: The quantization step $\Delta$. It must be a positive number.

        Examples:
            >>> quantizer = komm.UniformQuantizer.mid_riser(num_levels=4, step=0.5)
            >>> quantizer.levels
            array([-0.75, -0.25,  0.25,  0.75])
            >>> quantizer.thresholds
            array([-0.5,  0. ,  0.5])

            >>> quantizer = komm.UniformQuantizer.mid_riser(num_levels=5, step=0.5)
            >>> quantizer.levels
            array([-1.25, -0.75, -0.25,  0.25,  0.75])
            >>> quantizer.thresholds
            array([-1. , -0.5,  0. ,  0.5])
        """
        return cls(
            num_levels=num_levels,
            step=step,
            offset=0.0 if num_levels % 2 == 0 else -0.5,
        )

    @classmethod
    def mid_tread(cls, num_levels: int, step: float):
        r"""
        Constructs a *mid-tread* uniform quantizer. In a mid-tread quantizer, $0$ is always a level. It is a symmetric quantizer when $L$ is odd.

        Parameters:
            num_levels: The number of quantization levels $L$. It must be greater than $1$.

            step: The quantization step $\Delta$. It must be a positive number.

        Examples:
            >>> quantizer = komm.UniformQuantizer.mid_tread(num_levels=4, step=0.5)
            >>> quantizer.levels
            array([-1. , -0.5,  0. ,  0.5])
            >>> quantizer.thresholds
            array([-0.75, -0.25,  0.25])

            >>> quantizer = komm.UniformQuantizer.mid_tread(num_levels=5, step=0.5)
            >>> quantizer.levels
            array([-1. , -0.5,  0. ,  0.5,  1. ])
            >>> quantizer.thresholds
            array([-0.75, -0.25,  0.25,  0.75])
        """
        return cls(
            num_levels=num_levels,
            step=step,
            offset=0.0 if num_levels % 2 == 1 else -0.5,
        )

    @classmethod
    def optimal(
        cls,
        num_levels: int,
        input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
        offset: float = 0.0,
    ) -> Self:
        r"""
        Constructs the uniform quantizer with the *optimal* step for a given input pdf. Of all uniform quantizers with $L$ levels and offset $\theta$, this method returns the one that minimizes the [mean squared error](./#mean_squared_error).

        Parameters:
            num_levels: The number of quantization levels $L$. It must be greater than $1$.

            input_pdf: The pdf $f_X(x)$ of the input signal. Must be defined for all $x \in \mathbb{R}$ and integrate to $1$.

            offset: The offset $\theta$ of the quantizer. The default value is $0$. For non-negative input signals, $L/2$ avoids negative levels.

        Examples:
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer = komm.UniformQuantizer.optimal(
            ...     num_levels=8,
            ...     input_pdf=gaussian_pdf,
            ... )
            >>> quantizer.step  # doctest: +FLOAT_CMP
            0.5860194257362359
            >>> quantizer.levels.round(3)
            array([-2.051, -1.465, -0.879, -0.293,  0.293,  0.879,  1.465,  2.051])

            >>> exponential_pdf = lambda x: np.exp(-x) * (x >= 0)
            >>> quantizer = komm.UniformQuantizer.optimal(
            ...     num_levels=8,
            ...     input_pdf=exponential_pdf,
            ...     offset=4.0,
            ... )
            >>> quantizer.levels.round(3)
            array([0.326, 0.978, 1.63 , 2.282, 2.934, 3.586, 4.238, 4.89 ])
        """
        num_levels = validate_integer(num_levels, low=2)
        step = optimal_step(num_levels, input_pdf, offset)
        return cls(num_levels, step, offset)

    @property
    @cache
    def levels(self) -> Array1D[np.floating]:
        r"""
        Examples:
            >>> quantizer = komm.UniformQuantizer(num_levels=8, step=3.0)
            >>> quantizer.levels
            array([-10.5,  -7.5,  -4.5,  -1.5,   1.5,   4.5,   7.5,  10.5])

            >>> quantizer = komm.UniformQuantizer(num_levels=5, step=2.0)
            >>> quantizer.levels
            array([-4., -2.,  0.,  2.,  4.])
        """
        L, θ, Δ = self.num_levels, self.offset, self.step
        return np.array([(i - (L - 1) / 2 + θ) * Δ for i in range(L)])

    @property
    @cache
    def thresholds(self) -> Array1D[np.floating]:
        r"""
        Examples:
            >>> quantizer = komm.UniformQuantizer(num_levels=8, step=3.0)
            >>> quantizer.thresholds
            array([-9., -6., -3.,  0.,  3.,  6.,  9.])

            >>> quantizer = komm.UniformQuantizer(num_levels=5, step=2.0)
            >>> quantizer.thresholds
            array([-3., -1.,  1.,  3.])
        """
        return (self.levels + self.step / 2)[:-1]

    def mean_squared_error(
        self,
        input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
        points_per_interval: int = 4096,
    ) -> float:
        r"""
        Examples:
            >>> quantizer = komm.UniformQuantizer(num_levels=4, step=2.0)
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer.mean_squared_error(gaussian_pdf)  # doctest: +FLOAT_CMP
            0.33630528708592056
            >>> uniform_pdf = lambda x: 1/8 * (np.abs(x) <= 4)
            >>> quantizer.mean_squared_error(uniform_pdf)  # doctest: +FLOAT_CMP
            0.3333333676694088
            >>> quantizer.step**2 / 12  # doctest: +FLOAT_CMP
            0.3333333333333333
        """
        return super().mean_squared_error(input_pdf, points_per_interval)

    def output_pmf(
        self,
        input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
        points_per_interval: int = 4096,
    ) -> Array1D[np.floating]:
        r"""
        Examples:
            >>> quantizer = komm.UniformQuantizer(num_levels=4, step=2.0)
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer.output_pmf(gaussian_pdf).round(3)
            array([0.023, 0.477, 0.477, 0.023])
            >>> uniform_pdf = lambda x: 1/8 * (np.abs(x) <= 4)
            >>> quantizer.output_pmf(uniform_pdf).round(3)
            array([0.25, 0.25, 0.25, 0.25])
        """
        return super().output_pmf(input_pdf, points_per_interval)

    def digitize(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> quantizer = komm.UniformQuantizer(num_levels=4, step=2.0)
            >>> quantizer.digitize([-2.4,  0.8,  3.2])
            array([0, 2, 3])
        """
        return super().digitize(input)

    def quantize(self, input: npt.ArrayLike) -> npt.NDArray[np.floating]:
        r"""
        Examples:
            >>> quantizer = komm.UniformQuantizer(num_levels=4, step=2.0)
            >>> quantizer.quantize([-2.4,  0.8,  3.2])
            array([-3.,  1.,  3.])
        """
        return super().quantize(input)


def optimal_step(
    num_levels: int,
    input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
    offset: float,
) -> float:
    support, bulk = locate_pdf(input_pdf)

    def mse(step: float, points_per_interval: int = 256) -> float:
        quantizer = UniformQuantizer(num_levels, step, offset)
        pieces = split_input(
            input_pdf, support, bulk, quantizer.thresholds, points_per_interval
        )
        return sum(
            float(np.dot((level - x) ** 2, p))
            for level, (x, p) in zip(quantizer.levels, pieces)
        )

    # Larger steps waste all but one level
    max_step = 2 * max(map(abs, bulk))
    min_step = max_step / (100 * num_levels)

    # Coarse scan, since local minima may exist
    steps: list[float] = np.geomspace(min_step, max_step, num=400).tolist()
    best = min(steps, key=mse)
    ratio = steps[1] / steps[0]
    low, high = best / ratio, best * ratio

    # Ternary search
    while high - low > 1e-6 * high:
        third = (high - low) / 3
        if mse(low + third, 4096) < mse(high - third, 4096):
            high -= third
        else:
            low += third
    return (low + high) / 2

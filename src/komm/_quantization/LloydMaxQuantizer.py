from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.validators import validate_integer
from ..types import Array1D
from .util import locate_pdf, split_input


@dataclass
class LloydMaxQuantizer(abc.ScalarQuantizer):
    r"""
    Lloyd–Max scalar quantizer. It is a [scalar quantizer](/ref/ScalarQuantizer) that minimizes the mean squared error (MSE) between the input signal $X$ and its quantized version. The minimum is global for log-concave <span>pdf</span>s, but may be local for others. For more details, see <cite>Say06, Sec. 9.6.1</cite>.

    Parameters:
        num_levels: The number $L$ of quantization levels. It must be greater than $1$.

        input_pdf: The pdf $f_X(x)$ of the input signal. Must be defined for all $x \in \mathbb{R}$ and integrate to $1$.

    Examples:
        >>> uniform_pdf = lambda x: 1/8 * (np.abs(x) <= 4)
        >>> quantizer = komm.LloydMaxQuantizer(num_levels=8, input_pdf=uniform_pdf)
        >>> quantizer.levels.round(3)
        array([-3.5, -2.5, -1.5, -0.5,  0.5,  1.5,  2.5,  3.5])
        >>> quantizer.thresholds.round(3)  # doctest: +FLOAT_CMP
        array([-3., -2., -1.,  0.,  1.,  2.,  3.])

        >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
        >>> quantizer = komm.LloydMaxQuantizer(num_levels=8, input_pdf=gaussian_pdf)
        >>> quantizer.levels.round(3)
        array([-2.152, -1.344, -0.756, -0.245,  0.245,  0.756,  1.344,  2.152])
        >>> quantizer.thresholds.round(3)  # doctest: +FLOAT_CMP
        array([-1.748, -1.05 , -0.501,  0.   ,  0.501,  1.05 ,  1.748])
    """

    num_levels: int
    input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]]

    def __post_init__(self) -> None:
        self.num_levels = validate_integer(self.num_levels, low=2)
        self._levels, self._thresholds = lloyd_max_quantizer(
            self.num_levels,
            self.input_pdf,
            points_per_interval=1024,
            max_iter=1000,
        )

    @cached_property
    def levels(self) -> Array1D[np.floating]:
        r"""
        Examples:
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer = komm.LloydMaxQuantizer(num_levels=8, input_pdf=gaussian_pdf)
            >>> quantizer.levels.round(3)
            array([-2.152, -1.344, -0.756, -0.245,  0.245,  0.756,  1.344,  2.152])
        """
        return self._levels

    @cached_property
    def thresholds(self) -> Array1D[np.floating]:
        r"""
        Examples:
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer = komm.LloydMaxQuantizer(num_levels=8, input_pdf=gaussian_pdf)
            >>> quantizer.thresholds.round(3)  # doctest: +FLOAT_CMP
            array([-1.748, -1.05 , -0.501,  0.   ,  0.501,  1.05 ,  1.748])
        """
        return self._thresholds

    def mean_squared_error(
        self,
        input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
        points_per_interval: int = 4096,
    ) -> float:
        r"""
        Examples:
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer = komm.LloydMaxQuantizer(num_levels=8, input_pdf=gaussian_pdf)
            >>> quantizer.mean_squared_error(gaussian_pdf)  # doctest: +FLOAT_CMP
            0.03454776440954455
        """
        return super().mean_squared_error(input_pdf, points_per_interval)

    def output_pmf(
        self,
        input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
        points_per_interval: int = 4096,
    ) -> Array1D[np.floating]:
        r"""
        Examples:
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer = komm.LloydMaxQuantizer(num_levels=8, input_pdf=gaussian_pdf)
            >>> quantizer.output_pmf(gaussian_pdf).round(3)
            array([0.04 , 0.107, 0.161, 0.192, 0.192, 0.161, 0.107, 0.04 ])
        """
        return super().output_pmf(input_pdf, points_per_interval)

    def digitize(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer = komm.LloydMaxQuantizer(num_levels=8, input_pdf=gaussian_pdf)
            >>> quantizer.digitize([-2, -1, 1, 2])
            array([0, 2, 5, 7])
        """
        return super().digitize(input)

    def quantize(self, input: npt.ArrayLike) -> npt.NDArray[np.floating]:
        r"""
        Examples:
            >>> gaussian_pdf = lambda x: 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)
            >>> quantizer = komm.LloydMaxQuantizer(num_levels=8, input_pdf=gaussian_pdf)
            >>> quantizer.quantize([-2, -1, 1, 2]).round(3)
            array([-2.152, -0.756,  0.756,  2.152])
        """
        return super().quantize(input)


def lloyd_max_quantizer(
    num_levels: int,
    input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
    points_per_interval: int,
    max_iter: int,
) -> tuple[Array1D[np.floating], Array1D[np.floating]]:
    # See [Say06, eqs. (9.27) and (9.28)].
    support, bulk = locate_pdf(input_pdf)
    x_min, x_max = bulk
    center = 0.5 * (x_min + x_max)

    # Panter–Dite density, optimal for many levels
    x, p = next(split_input(input_pdf, support, bulk, np.array([]), 2**16))
    density = np.cbrt(p * np.gradient(x) ** 2)
    cdf = (np.cumsum(density) - density / 2) / density.sum()
    # Small offset avoids saddle points
    y = np.interp((np.arange(num_levels) + 0.5) / num_levels + 1e-7, cdf, x)
    λ = np.empty(num_levels - 1)

    for _ in range(max_iter):
        λ[:] = 0.5 * (y[:-1] + y[1:])
        y_old = y.copy()
        pieces = split_input(input_pdf, support, bulk, λ, points_per_interval)
        for i, (x, p) in enumerate(pieces):
            if p.sum() != 0:
                y[i] = np.dot(x, p) / p.sum()
        # Tolerance independent of mean and scale
        if np.allclose(y - center, y_old - center, atol=1e-9 * (x_max - x_min)):
            break

    return y, λ

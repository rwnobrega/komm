from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import cached_property

import numpy as np
import numpy.typing as npt

from ..types import Array1D
from .util import locate_pdf, split_input


class ScalarQuantizer(ABC):
    @cached_property
    @abstractmethod
    def levels(self) -> Array1D[np.floating]:
        r"""
        The quantizer levels $y_0, y_1, \ldots, y_{L-1}$.
        """
        raise NotImplementedError

    @cached_property
    @abstractmethod
    def thresholds(self) -> Array1D[np.floating]:
        r"""
        The quantizer finite thresholds $\lambda_1, \lambda_2, \ldots, \lambda_{L-1}$.
        """
        raise NotImplementedError

    @abstractmethod
    def digitize(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Returns the quantization indices for the input signal.

        Parameters:
            input: The input signal $x$ to be digitized.

        Returns:
            output: The integer indices of the quantization levels for each input sample.
        """
        input = np.asarray(input, dtype=float)
        output = np.digitize(input, self.thresholds, right=False)
        return output

    @abstractmethod
    def quantize(self, input: npt.ArrayLike) -> npt.NDArray[np.floating]:
        r"""
        Quantizes the input signal.

        Parameters:
            input: The input signal $x$ to be quantized.

        Returns:
            output: The quantized signal $y$.
        """
        return self.levels[self.digitize(input)]

    @abstractmethod
    def mean_squared_error(
        self,
        input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
        points_per_interval: int = 4096,
    ) -> float:
        r"""
        Computes the mean squared (quantization) error (MSE) of the quantizer for a given input pdf. It is defined as
        $$
            \mse = \int_{-\infty}^{\infty} (y - x)^2 f_X(x) \, dx,
        $$
        where $y$ is the quantized signal and $f_X(x)$ is the pdf of the input signal.

        Parameters:
            input_pdf: The pdf $f_X(x)$ of the input signal. Must be defined for all $x \in \mathbb{R}$ and integrate to $1$.
            points_per_interval: The number of points per interval for numerical integration. The default value is `4096`.

        Returns:
            mse: The mean square quantization error.
        """
        # See [Say06, eq. (9.3)].
        support, bulk = locate_pdf(input_pdf)
        pieces = split_input(
            input_pdf, support, bulk, self.thresholds, points_per_interval
        )
        return sum(
            float(np.dot((level - x) ** 2, p))
            for level, (x, p) in zip(self.levels, pieces)
        )

    @abstractmethod
    def output_pmf(
        self,
        input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
        points_per_interval: int = 4096,
    ) -> Array1D[np.floating]:
        r"""
        Computes the pmf of the quantizer output for a given input pdf. It is given by
        $$
            p_Y(y_i) = \int_{\lambda_i}^{\lambda_{i+1}} f_X(x) \, dx, \qquad i \in [0 : L),
        $$
        where $\lambda_0 = -\infty$, $\lambda_L = +\infty$, and $f_X(x)$ is the pdf of the input signal. The entropy of the quantizer output is the [entropy](/ref/entropy) of this pmf.

        Parameters:
            input_pdf: The pdf $f_X(x)$ of the input signal. Must be defined for all $x \in \mathbb{R}$ and integrate to $1$.
            points_per_interval: The number of points per interval for numerical integration. The default value is `4096`.

        Returns:
            output_pmf: The pmf $p_Y$ of the quantizer output. It is a 1D-array of length $L$, in the same order as the levels.
        """
        support, bulk = locate_pdf(input_pdf)
        pieces = split_input(
            input_pdf, support, bulk, self.thresholds, points_per_interval
        )
        pmf = np.array([p.sum() for _, p in pieces])
        return pmf / pmf.sum()

from abc import ABC, abstractmethod
from math import e, log
from typing import Generic, Literal, TypeVar, cast

import numpy as np
import numpy.typing as npt

from .._util.validators import (
    validate_integer_array,
    validate_log_base,
    validate_pmf,
    validate_positive_float,
)
from ..types import Array1D, Array2D

T = TypeVar("T", np.floating, np.complexfloating)


class Constellation(ABC, Generic[T]):
    @property
    @abstractmethod
    def matrix(self) -> Array2D[T]:
        r"""
        The constellation matrix $\mathbf{X}$.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def order(self) -> int:
        r"""
        The order $M$ of the constellation.
        """
        return self.matrix.shape[0]

    @property
    @abstractmethod
    def dimension(self) -> int:
        r"""
        The dimension $N$ of the constellation.
        """
        return self.matrix.shape[1]

    def _validate_priors(self, priors: npt.ArrayLike | None) -> Array1D[np.floating]:
        M = self.order
        if priors is None:
            priors = np.ones(M) / M
        return validate_pmf(priors, size=M)

    def _validate_received(self, received: npt.ArrayLike) -> npt.NDArray[T]:
        N = self.dimension
        received = np.asarray(received)
        if received.shape[-1] % N != 0:
            raise ValueError(
                "last dimension of 'received' must be a multiple of the constellation"
                f" dimension {N} (got {received.shape[-1]})"
            )
        return received

    @abstractmethod
    def mean(self, priors: npt.ArrayLike | None = None) -> Array1D[T]:
        r"""
        Computes the mean $\mathbf{m}$ of the constellation given prior probabilities $p_i$ of the constellation symbols. It is given by
        $$
        \mathbf{m} = \sum_{i \in [0 : M)} p_i \mathbf{x}_i.
        $$

        Parameters:
            priors: The prior probabilities of the constellation symbols. Must be a 1D-array whose size is equal to the order $M$ of the constellation. If not given, uniform priors are assumed.

        Returns:
            mean: The mean $\mathbf{m}$ of the constellation.
        """
        priors = self._validate_priors(priors)
        return cast(Array1D[T], np.dot(priors, self.matrix))

    @abstractmethod
    def mean_energy(self, priors: npt.ArrayLike | None = None) -> float:
        r"""
        Computes the mean energy $E$ of the constellation given prior probabilities $p_i$ of the constellation symbols. It is given by
        $$
        E = \sum_{i \in [0 : M)} p_i \lVert \mathbf{x}_i \rVert^2.
        $$

        Parameters:
            priors: The prior probabilities of the constellation symbols. Must be a 1D-array whose size is equal to the order $M$ of the constellation. If not given, uniform priors are assumed.

        Returns:
            mean_energy: The mean energy $E$ of the constellation.
        """
        priors = self._validate_priors(priors)
        mean_energy = priors @ np.sum(np.abs(self.matrix) ** 2, axis=1)
        return float(mean_energy)

    @abstractmethod
    def minimum_distance(self) -> float:
        r"""
        Computes the minimum Euclidean distance $d_\mathrm{min}$ of the constellation. It is given by
        $$
        d_\mathrm{min} = \min_ { i, j \in [0 : M), ~ i \neq j } \lVert \mathbf{x}_i - \mathbf{x}_j \rVert.
        $$
        """
        distances = np.linalg.norm(self.matrix[:, np.newaxis] - self.matrix, axis=2)
        np.fill_diagonal(distances, np.inf)  # Ignore self-distances
        minimum_distance = np.min(distances)
        return float(minimum_distance)

    @abstractmethod
    def indices_to_symbols(self, indices: npt.ArrayLike) -> npt.NDArray[T]:
        r"""
        Returns the constellation symbols corresponding to the given indices.

        Parameters:
            indices: The indices to be converted to symbols. Must be an array of integers in $[0 : M)$.

        Returns:
            symbols: The symbols corresponding to the given indices. Has the same shape as `indices`, but with the last dimension expanded by a factor of $N$.
        """
        indices = validate_integer_array(indices, low=0, high=self.order)
        symbols = self.matrix[indices].reshape(*indices.shape[:-1], -1)
        return symbols

    def _squared_distances(self, input: npt.NDArray[T]) -> npt.NDArray[np.floating]:
        if self.dimension == 1:
            return np.abs(input - self.matrix.T) ** 2
        # |r - x|² = |r|² - 2<r, x> + |x|²
        input_energies = np.sum(np.abs(input) ** 2, axis=-1, keepdims=True)
        energies = np.sum(np.abs(self.matrix) ** 2, axis=-1)
        correlations = np.real(input @ self.matrix.conj().T)
        return input_energies - 2 * correlations + energies

    @abstractmethod
    def closest_indices(self, received: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Returns the indices of the constellation symbols closest to the given received points.

        Parameters:
            received: The received points. Must be an array whose last dimension is a multiple of $N$.

        Returns:
            indices: The indices of the symbols closest to the received points. Has the same shape as `received`, but with the last dimension contracted by a factor of $N$.
        """
        N = self.dimension
        received = self._validate_received(received)
        distances = self._squared_distances(received.reshape(-1, N))
        indices = np.argmin(distances, axis=-1).reshape(*received.shape[:-1], -1)
        return indices

    @abstractmethod
    def closest_symbols(self, received: npt.ArrayLike) -> npt.NDArray[T]:
        r"""
        Returns the constellation symbols closest to the given received points.

        Parameters:
            received: The received points. Must be an array whose last dimension is a multiple of $N$.

        Returns:
            symbols: The symbols closest to the received points. Has the same shape as `received`.
        """
        received = np.asarray(received)
        indices = self.closest_indices(received)
        symbols = self.indices_to_symbols(indices).reshape(*received.shape[:-1], -1)
        return symbols

    @abstractmethod
    def posteriors(
        self,
        received: npt.ArrayLike,
        noise_power: float,
        priors: npt.ArrayLike | None = None,
    ) -> npt.NDArray[np.floating]:
        r"""
        Returns the posterior probabilities of each constellation symbol given received points, the noise power, and prior probabilities.

        The posteriors are computed under the [Gaussian channel](/ref/GaussianChannel) model $Y = X + Z$, assuming that each received point is the transmitted symbol corrupted by additive Gaussian noise of power $\sigma_Z^2$. For real-valued constellations the noise is real Gaussian with variance $\sigma_Z^2$; for complex-valued constellations it is circularly symmetric complex Gaussian, with the noise power equally divided between the real and imaginary parts, i.e., $\mathrm{E}[\mathrm{Re}\\{Z_n\\}^2] = \mathrm{E}[\mathrm{Im}\\{Z_n\\}^2] = \sigma_Z^2/2$.

        Parameters:
            received: The received points. Must be an array whose last dimension is a multiple of $N$.

            noise_power: The noise power (variance) $\sigma_Z^2$. Must satisfy $\sigma_Z^2 > 0$.

            priors: The prior probabilities of the symbols. Must be a 1D-array whose size is equal to $M$. If not given, uniform priors are assumed.

        Returns:
            posteriors: The posterior probabilities of each symbol given the received points. Has the same shape as `received`, but with the last dimension changed by a factor of $M / N$.
        """
        N = self.dimension
        noise_power = validate_positive_float(noise_power)
        priors = self._validate_priors(priors)
        received = self._validate_received(received)
        r = received.reshape(-1, N)
        distances = self._squared_distances(r)
        variance = noise_power if np.iscomplexobj(self.matrix) else 2 * noise_power
        with np.errstate(divide="ignore"):
            logp = -distances / variance + np.log(priors)
        logp -= np.max(logp, axis=-1, keepdims=True)
        p = np.exp(logp)
        p /= np.sum(p, axis=-1, keepdims=True)
        return p.reshape(*received.shape[:-1], -1)

    @abstractmethod
    def mutual_information(
        self,
        noise_power: float,
        priors: npt.ArrayLike | None = None,
        base: float | Literal["e"] = 2.0,
    ) -> float:
        r"""
        Computes the mutual information $\mathrm{I}(X ; Y)$ between the input $X$ and the output $Y = X + Z$ of the [Gaussian channel](/ref/GaussianChannel), where the input takes the constellation symbols with prior probabilities $p_i$. It is given by
        $$
            \mathrm{I}(X ; Y) = \sum_{i \in [0 : M)} p_i \, \mathrm{E} \left[ \log \frac{f_{Y \mid X}(\mathbf{x}\_i + Z \mid \mathbf{x}\_i)}{f_Y(\mathbf{x}\_i + Z)} \right],
        $$
        where $f_{Y \mid X}$ is the conditional pdf of the output given the input, and $f_Y$ is the pdf of the output, given by
        $$
            f_Y(\mathbf{y}) = \sum_{j \in [0 : M)} p_j f_{Y \mid X}(\mathbf{y} \mid \mathbf{x}\_j).
        $$
        The noise $Z$ is as in [posteriors](#posteriors). For more details, see <cite>SA15, Sec. 4.2</cite>.

        This method computes the expectation numerically, by the trapezoidal rule.

        Parameters:
            noise_power: The noise power (variance) $\sigma_Z^2$. Must satisfy $\sigma_Z^2 > 0$.

            priors: The prior probabilities of the symbols. Must be a 1D-array whose size is equal to $M$. If not given, uniform priors are assumed.

            base: The base of the logarithm to be used. It must be a positive float other than `1.0` or the string `'e'`. The default value is `2.0`.

        Returns:
            mutual_information: The mutual information $\mathrm{I}(X ; Y)$.
        """
        noise_power = validate_positive_float(noise_power)
        priors = self._validate_priors(priors)
        base = validate_log_base(base)
        base = e if base == "e" else base
        x, variance = self.matrix, noise_power
        if np.iscomplexobj(x):
            x, variance = np.hstack((x.real, x.imag)), noise_power / 2
        if not x.shape[1] <= 2:
            raise NotImplementedError(
                "method is only implemented for at most two real dimensions"
                f" (got {x.shape[1]})"
            )
        nodes, weights = normal_quadrature(x.shape[1])
        correlations = nodes @ x.T / np.sqrt(variance)
        squared_distances = np.sum((x[:, np.newaxis] - x) ** 2, axis=-1)
        with np.errstate(divide="ignore"):
            log_priors = np.log(priors)
        expectation = 0.0
        for i in np.flatnonzero(priors):
            # Log of p_j f(y | x_j) / f(y | x_i)
            exponents: npt.NDArray[np.floating] = (
                log_priors
                - squared_distances[i] / (2 * variance)
                + correlations
                - correlations[:, [i]]
            )
            peak = np.max(exponents, axis=-1)
            terms = np.sum(np.exp(exponents - peak[:, np.newaxis]), axis=-1)
            expectation += priors[i] * (weights @ (peak + np.log(terms)))
        return float(-expectation / log(base))


def normal_quadrature(
    num_dims: int,
) -> tuple[Array2D[np.floating], Array1D[np.floating]]:
    # Trapezoidal rule on [-10, 10] per axis
    num_points = 201 if num_dims == 1 else 151
    u = np.linspace(-10.0, 10.0, num_points)
    w = (u[1] - u[0]) * np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi)
    if num_dims == 1:
        return u.reshape(-1, 1), w
    u0, u1 = np.meshgrid(u, u, indexing="ij")
    return np.column_stack((u0.ravel(), u1.ravel())), np.outer(w, w).ravel()

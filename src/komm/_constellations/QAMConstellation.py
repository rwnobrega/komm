from collections.abc import Iterable
from math import isqrt
from typing import Literal

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.decorators import cache
from .._util.validators import (
    validate_float,
    validate_float_array,
    validate_integer,
    validate_integer_array,
    validate_positive_float,
)
from ..types import Array1D, Array2D
from .PAMConstellation import PAMConstellation, pam_matrix


class QAMConstellation(abc.Constellation[np.complexfloating]):
    r"""
    Quadrature amplitude modulation (QAM) constellation. It is a complex one-dimensional [constellation](/ref/Constellation) obtained by a Cartesian product of two [PAM constellations](/ref/PAMConstellation), namely, the *in-phase constellation*, and the *quadrature constellation*. For more details, see <cite>SA15, Sec. 2.5.1</cite>.

    Parameters:
        orders: A tuple $(M_\mathrm{I}, M_\mathrm{Q})$ with the orders of the in-phase and quadrature constellations, respectively. If specified as a single integer $M$, then it is assumed that $M_\mathrm{I} = M_\mathrm{Q} = \sqrt{M}$; in this case, $M$ must be a perfect square. Must satisfy $M_\mathrm{I}, M_\mathrm{Q} \geq 1$ and $M_\mathrm{I} M_\mathrm{Q} \geq 2$.

        deltas: A tuple $(\delta_\mathrm{I}, \delta_\mathrm{Q})$ with the distances of the in-phase and quadrature constellations, respectively. If specified as a single float $\delta$, then it is assumed that $\delta_\mathrm{I} = \delta_\mathrm{Q} = \delta$. Must satisfy $\delta_\mathrm{I}, \delta_\mathrm{Q} > 0$. The default value is `2.0`.

        phase_offset: The phase offset $\phi$ of the constellation (in turns, not radians). The default value is `0.0`.

    Examples:
        1. The square $16$-QAM constellation with $(M_\mathrm{I}, M_\mathrm{Q}) = (4, 4)$ and $(\delta_\mathrm{I}, \delta_\mathrm{Q}) = (2, 2)$ is depicted below.
            <figure markdown>
            ![16-QAM constellation.](/fig/constellation_qam_16.svg)
            </figure>

                >>> const = komm.QAMConstellation(16)

        1.  The rectangular $8$-QAM constellation with $(M_\mathrm{I}, M_\mathrm{Q}) = (4, 2)$ and $(\delta_\mathrm{I}, \delta_\mathrm{Q}) = (2, 4)$ is depicted below.
            <figure markdown>
            ![8-QAM constellation.](/fig/constellation_qam_8.svg)
            </figure>

                >>> const = komm.QAMConstellation(orders=(4, 2), deltas=(2.0, 4.0))
    """

    def __init__(
        self,
        orders: tuple[int, int] | int,
        deltas: tuple[float, float] | float = 2.0,
        phase_offset: float = 0.0,
    ) -> None:
        if isinstance(orders, Iterable):
            pair = validate_integer_array(orders, low=1, shape=(2,))
            Mi, Mq = pair.tolist()
            if (Mi, Mq) == (1, 1):
                raise ValueError("'orders' must not be (1, 1)")
            self._orders = (Mi, Mq)
        else:
            M = validate_integer(orders, low=2)
            if not isqrt(M) ** 2 == M:
                raise ValueError(
                    "if a single integer, 'orders' must be a perfect square"
                )
            self._orders = (isqrt(M), isqrt(M))
        if isinstance(deltas, Iterable):
            δi, δq = validate_float_array(deltas, shape=(2,)).tolist()
            if not (δi > 0 and δq > 0):
                raise ValueError("elements of 'deltas' must be positive")
            self._deltas = (δi, δq)
        else:
            δ = validate_positive_float(deltas)
            self._deltas = (δ, δ)
        self._phase_offset = validate_float(phase_offset)

    def __repr__(self) -> str:
        args = ", ".join([
            f"orders={self._orders}",
            f"deltas={self._deltas}",
            f"phase_offset={self._phase_offset}",
        ])
        return f"{self.__class__.__name__}({args})"

    @property
    @cache
    def matrix(self) -> Array2D[np.complexfloating]:
        r"""
        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.matrix
            array([[-3.-3.j],
                   [-3.-1.j],
                   [-3.+1.j],
                   [-3.+3.j],
                   [-1.-3.j],
                   [-1.-1.j],
                   [-1.+1.j],
                   [-1.+3.j],
                   [ 1.-3.j],
                   [ 1.-1.j],
                   [ 1.+1.j],
                   [ 1.+3.j],
                   [ 3.-3.j],
                   [ 3.-1.j],
                   [ 3.+1.j],
                   [ 3.+3.j]])
        """
        Mi, Mq = self._orders
        δi, δq = self._deltas
        φ = self._phase_offset
        matrix_i = pam_matrix(Mi, δi)
        matrix_q = pam_matrix(Mq, δq)
        matrix = (matrix_i + 1j * matrix_q.T) * np.exp(2j * np.pi * φ)
        return matrix.reshape(-1, 1)

    @property
    def order(self) -> int:
        r"""
        For the QAM constellation, it is given by
        $$
            M = M_\mathrm{I} M_\mathrm{Q}.
        $$

        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.order
            16
        """
        Mi, Mq = self._orders
        return Mi * Mq

    @property
    def dimension(self) -> int:
        r"""
        For the QAM constellation, it is given by $N = 1$.

        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.dimension
            1
        """
        return 1

    def mean(self, priors: npt.ArrayLike | None = None) -> Array1D[np.complexfloating]:
        r"""
        For uniform priors, the mean of the QAM constellation is given by
        $$
            \mathbf{m} = 0.
        $$

        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.mean()
            array([0.+0.j])
        """
        if priors is None:
            return np.zeros((1,), dtype=complex)
        return super().mean(priors)

    def mean_energy(self, priors: npt.ArrayLike | None = None) -> float:
        r"""
        For uniform priors, the mean energy of the QAM constellation is given by
        $$
            E = \frac{\delta_\mathrm{I}^2}{12}(M_\mathrm{I}^2 - 1) + \frac{\delta_\mathrm{Q}^2}{12}(M_\mathrm{Q}^2 - 1).
        $$
        For the special case of a square QAM constellation, this simplifies to
        $$
            E = \frac{\delta^2}{6}(M - 1).
        $$

        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.mean_energy()
            10.0
        """
        if priors is None:
            Mi, Mq = self._orders
            δi, δq = self._deltas
            return δi**2 * (Mi**2 - 1) / 12 + δq**2 * (Mq**2 - 1) / 12
        return super().mean_energy(priors)

    def minimum_distance(self) -> float:
        r"""
        For the QAM constellation, the minimum distance is given by
        $$
            d_{\min} = \begin{cases}
                \delta_\mathrm{Q}, & M_\mathrm{I} = 1, \\\\
                \delta_\mathrm{I}, & M_\mathrm{Q} = 1, \\\\
                \min(\delta_\mathrm{I}, \delta_\mathrm{Q}), & \text{otherwise}.
            \end{cases}
        $$

        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.minimum_distance()
            2.0
        """
        return min(δ for M, δ in zip(self._orders, self._deltas) if M > 1)

    def indices_to_symbols(
        self, indices: npt.ArrayLike
    ) -> npt.NDArray[np.complexfloating]:
        r"""
        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.indices_to_symbols([3, 0])
            array([-3.+3.j, -3.-3.j])
            >>> const.indices_to_symbols([[3, 0], [1, 2]])
            array([[-3.+3.j, -3.-3.j],
                   [-3.-1.j, -3.+1.j]])
        """
        return super().indices_to_symbols(indices)

    def closest_indices(self, received: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.closest_indices([-3.1 + 2.9j, -3 - 3.5j])
            array([3, 0])
        """
        Mi, Mq = self._orders
        δi, δq = self._deltas
        φ = self._phase_offset
        Ai, Aq = δi / 2, δq / 2
        z = np.multiply(received, np.exp(-2j * np.pi * φ))
        received_i = np.real(z) / Ai
        received_q = np.imag(z) / Aq
        indices_i = np.clip(np.around((received_i + Mi - 1) / 2), 0, Mi - 1).astype(int)
        indices_q = np.clip(np.around((received_q + Mq - 1) / 2), 0, Mq - 1).astype(int)
        indices = Mq * indices_i + indices_q
        return indices

    def closest_symbols(
        self, received: npt.ArrayLike
    ) -> npt.NDArray[np.complexfloating]:
        r"""
        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.closest_symbols([-3.1 + 2.9j, -3 - 3.5j])
            array([-3.+3.j, -3.-3.j])
        """
        return super().closest_symbols(received)

    def posteriors(
        self,
        received: npt.ArrayLike,
        noise_power: float,
        priors: npt.ArrayLike | None = None,
    ) -> npt.NDArray[np.floating]:
        r"""
        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.posteriors([-3.1 + 2.9j], noise_power=4.0).round(3)
            array([0.   , 0.012, 0.211, 0.519, 0.   , 0.004, 0.07 , 0.173,
                   0.   , 0.   , 0.003, 0.008, 0.   , 0.   , 0.   , 0.   ])
        """
        return super().posteriors(received, noise_power, priors)

    def mutual_information(
        self,
        noise_power: float,
        priors: npt.ArrayLike | None = None,
        base: float | Literal["e"] = 2.0,
    ) -> float:
        r"""
        Examples:
            >>> const = komm.QAMConstellation(16)
            >>> const.mutual_information(noise_power=4.0)  # doctest: +FLOAT_CMP
            1.7472767403054432
        """
        if priors is None:
            # Two independent PAM constellations
            noise_power = validate_positive_float(noise_power)
            return sum(
                PAMConstellation(M, δ).mutual_information(noise_power / 2, base=base)
                for M, δ in zip(self._orders, self._deltas)
                if M > 1
            )
        return super().mutual_information(noise_power, priors, base)

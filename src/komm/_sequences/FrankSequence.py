from functools import cached_property
from math import isqrt
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.validators import validate_integer
from ..types import Array1D


class FrankSequence(abc.Sequence[np.complexfloating]):
    r"""
    Frank sequence. The Frank sequence of *length* $L = N^2$, with $N \geq 2$, and *root index* $q \in [1 : N)$ is the complex [sequence](/ref/Sequence) given by
    $$
        x[n] = \mathrm{e}^{-\mathrm{j} 2 \pi q \lfloor n / N \rfloor n / N}, \quad n \in [0 : L).
    $$
    For $q = 1$, it is the $N \times N$ DFT matrix read row by row.

    Frank sequences have constant amplitude, that is, $|x[n]| = 1$ for all $n$, and at most $N$ distinct phases. If $N$ is prime, their [cyclic autocorrelation](./#cyclic_autocorrelation) is zero except at multiples of $L$, and the [cyclic cross-correlation](./#cyclic_cross_correlation) of any two of them has constant magnitude. For more details, see <cite>LM04, Sec. 6.2.1</cite> (therein only for $q = 1$ and with a positive exponent).

    Notes:
        - Not to be confused with *Frank–Zadoff–Chu* sequences, another name for [Zadoff–Chu sequences](/ref/ZadoffChuSequence).

    Parameters:
        length: The length $L$ of the Frank sequence. Must be a perfect square satisfying $L \geq 4$.
        root_index: The root index $q$ of the Frank sequence. Must be in $[1 : N)$. The default value is $1$.
    """

    def __init__(self, length: int, root_index: int = 1) -> None:
        length = validate_integer(length, low=4)
        if not isqrt(length) ** 2 == length:
            raise ValueError(f"'length' must be a perfect square (got {length})")
        root_index = validate_integer(
            root_index, low=1, high=isqrt(length), rule="1 <= root_index < sqrt(length)"
        )
        self.root_index = root_index
        self._length = length

    def __repr__(self) -> str:
        args = f"length={self.length}, root_index={self.root_index}"
        return f"{self.__class__.__name__}({args})"

    @cached_property
    def sequence(self) -> Array1D[np.complexfloating]:
        r"""
        Examples:
            >>> frank = komm.FrankSequence(9, root_index=1)
            >>> frank.sequence.round(6)
            array([ 1. +0.j      ,  1. +0.j      ,  1. +0.j      ,  1. +0.j      ,
                   -0.5-0.866025j, -0.5+0.866025j,  1. +0.j      , -0.5+0.866025j,
                   -0.5-0.866025j])
        """
        return frank_sequence(self._length, self.root_index)

    @cached_property
    def length(self) -> int:
        r"""
        Examples:
            >>> frank = komm.FrankSequence(9)
            >>> frank.length
            9
        """
        return self._length

    def autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.complexfloating | np.floating]:
        r"""
        For Frank sequences with $q = 1$, it satisfies
        $$
            \max_{\ell \neq 0} |R[\ell]| = \begin{cases}
                1 / \sin(\pi / N), & \text{$N$ even}, \\\\
                1 / (2 \sin(\pi / 2N)), & \text{$N$ odd},
            \end{cases}
        $$
        which approaches $N / \pi$ for large $N$.

        Examples:
            >>> frank = komm.FrankSequence(9, root_index=1)
            >>> np.abs(frank.autocorrelation()).round(6)
            array([9., 1., 1., 0., 1., 1., 0., 1., 1.])
        """
        return super().autocorrelation(shifts, normalized)

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.complexfloating | np.floating]:
        r"""
        For Frank sequences with $q$ coprime to $N$, it is given by
        $$
            \tilde{R}[\ell] = \begin{cases}
                L, & \ell = 0, \, \pm L, \, \pm 2L, \ldots, \\\\
                0, & \text{otherwise}.
            \end{cases}
        $$

        Examples:
            >>> frank = komm.FrankSequence(9, root_index=1)
            >>> frank.cyclic_autocorrelation(normalized=True).round(6) + 0.0
            array([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j, 0.+0.j, 0.+0.j, 0.+0.j, 0.+0.j,
                   0.+0.j])
        """
        return super().cyclic_autocorrelation(shifts, normalized)

    def cyclic_cross_correlation(
        self,
        other: abc.Sequence[Any],
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        For two Frank sequences of length $L$, with root indices $q$ and $q'$ such that $|q' - q|$ is coprime to $N$, it satisfies
        $$
            |\tilde{R}\_{xy}[\ell]| = \sqrt{L}, \quad \forall \ell.
        $$

        Examples:
            >>> frank1 = komm.FrankSequence(9, root_index=1)
            >>> frank2 = komm.FrankSequence(9, root_index=2)
            >>> np.abs(frank1.cyclic_cross_correlation(frank2)).round(6)
            array([3., 3., 3., 3., 3., 3., 3., 3., 3.])
        """
        return super().cyclic_cross_correlation(other, shifts, normalized)


def frank_sequence(length: int, root_index: int) -> Array1D[np.complexfloating]:
    N = isqrt(length)
    i, k = np.divmod(np.arange(length), N)
    return np.exp(-2j * np.pi * root_index * i * k / N)

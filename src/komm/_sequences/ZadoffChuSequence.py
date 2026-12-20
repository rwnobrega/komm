from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.validators import validate_integer
from ..types import Array1D


class ZadoffChuSequence(abc.Sequence[np.complexfloating]):
    r"""
    Zadoff–Chu sequence. The Zadoff–Chu sequence of *length* $L \geq 2$ and *root index* $q \in [1 : L)$ is the complex [sequence](/ref/Sequence) given by
    $$
        x[n] = \begin{cases}
            \mathrm{e}^{-\mathrm{j} \pi q n^2 / L}, & \text{$L$ even}, \\\\
            \mathrm{e}^{-\mathrm{j} \pi q n (n + 1) / L}, & \text{$L$ odd},
        \end{cases} \quad n \in [0 : L).
    $$

    Zadoff–Chu sequences have constant amplitude, that is, $|x[n]| = 1$ for all $n$. If $L$ is prime, their [cyclic autocorrelation](./#cyclic_autocorrelation) is zero except at multiples of $L$, and the [cyclic cross-correlation](./#cyclic_cross_correlation) of any two of them has constant magnitude. For more details, see <cite>And22</cite> and <cite>LM04, Sec. 6.2.3</cite> (therein with a positive exponent).

    Notes:
        - These sequences are also called *Frank–Zadoff–Chu* sequences.

    Parameters:
        length: The length $L$ of the Zadoff–Chu sequence. Must satisfy $L \geq 2$.
        root_index: The root index $q$ of the Zadoff–Chu sequence. Must be in $[1 : L)$. The default value is $1$.
    """

    def __init__(self, length: int, root_index: int = 1) -> None:
        length = validate_integer(length, low=2)
        root_index = validate_integer(
            root_index, low=1, high=length, rule="1 <= root_index < length"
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
            >>> zadoff_chu = komm.ZadoffChuSequence(5, root_index=1)
            >>> zadoff_chu.sequence.round(6)
            array([ 1.      +0.j      ,  0.309017-0.951057j, -0.809017+0.587785j,
                    0.309017-0.951057j,  1.      +0.j      ])
        """
        return zadoff_chu_sequence(self._length, self.root_index)

    @cached_property
    def length(self) -> int:
        r"""
        Examples:
            >>> zadoff_chu = komm.ZadoffChuSequence(5, root_index=1)
            >>> zadoff_chu.length
            5
        """
        return self._length

    def autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.complexfloating | np.floating]:
        r"""
        For Zadoff–Chu sequences with $q$ coprime to $L$, it satisfies
        $$
            |R[\ell]| = \left| \frac{\sin(\pi q \ell^2 / L)}{\sin(\pi q \ell / L)} \right|, \quad 0 < |\ell| < L.
        $$

        Examples:
            >>> zadoff_chu = komm.ZadoffChuSequence(5, root_index=1)
            >>> np.abs(zadoff_chu.autocorrelation()).round(6)
            array([5.      , 1.      , 0.618034, 0.618034, 1.      ])
        """
        return super().autocorrelation(shifts, normalized)

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.complexfloating | np.floating]:
        r"""
        For Zadoff–Chu sequences with $q$ coprime to $L$, it is given by
        $$
            \tilde{R}[\ell] = \begin{cases}
                L, & \ell = 0, \, \pm L, \, \pm 2L, \ldots, \\\\
                0, & \text{otherwise}.
            \end{cases}
        $$

        Examples:
            >>> zadoff_chu = komm.ZadoffChuSequence(5, root_index=1)
            >>> zadoff_chu.cyclic_autocorrelation(normalized=True).round(15) + 0.0
            array([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j, 0.+0.j])
        """
        return super().cyclic_autocorrelation(shifts, normalized)

    def cyclic_cross_correlation(
        self,
        other: abc.Sequence[Any],
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        For two Zadoff–Chu sequences of length $L$, with root indices $q$ and $q'$ such that $|q' - q|$ is coprime to $L$, it satisfies
        $$
            |\tilde{R}\_{xy}[\ell]| = \sqrt{L}, \quad \forall \ell.
        $$

        Examples:
            >>> zadoff_chu1 = komm.ZadoffChuSequence(5, root_index=1)
            >>> zadoff_chu2 = komm.ZadoffChuSequence(5, root_index=2)
            >>> np.abs(zadoff_chu1.cyclic_cross_correlation(zadoff_chu2)).round(6)
            array([2.236068, 2.236068, 2.236068, 2.236068, 2.236068])
        """
        return super().cyclic_cross_correlation(other, shifts, normalized)


def zadoff_chu_sequence(length: int, root_index: int) -> Array1D[np.complexfloating]:
    n = np.arange(length)
    return np.exp(-1j * np.pi * root_index * n * (n + length % 2) / length)

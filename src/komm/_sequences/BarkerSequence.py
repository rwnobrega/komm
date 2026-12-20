from functools import cached_property

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.validators import validate_choice
from ..types import Array1D


class BarkerSequence(abc.BinarySequence):
    r"""
    Barker sequence. A Barker sequence is a [binary sequence](/ref/BinarySequence) with [autocorrelation](./#autocorrelation) $R[\ell]$ satisfying $|R[\ell]| \leq 1$, for $\ell \neq 0$. The only known Barker sequences (up to negation and reversion) are shown in the table below. For more details, see <cite>LM04, Sec. 6.1</cite> and [Wikipedia: Barker code](https://en.wikipedia.org/wiki/Barker_code).

    | Length $L$ | Bits $b[n]$            |
    | :--------: | ---------------------- |
    | $2$        | $01$ and $00$          |
    | $3$        | $001$                  |
    | $4$        | $0010$ and $0001$      |
    | $5$        | $00010$                |
    | $7$        | $0001101$              |
    | $11$       | $00011101101$          |
    | $13$       | $0000011001010$        |

    Parameters:
        length: Length of the Barker sequence. Must be in the set $\\{ 2, 3, 4, 5, 7, 11, 13 \\}$.
    """

    def __init__(self, length: int) -> None:
        self._length = validate_choice(length, (2, 3, 4, 5, 7, 11, 13))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(length={self.length})"

    @cached_property
    def bits(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> barker = komm.BarkerSequence(length=13)
            >>> barker.bits
            array([0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0])
        """
        return barker_sequence(self._length)

    @cached_property
    def sequence(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> barker = komm.BarkerSequence(length=13)
            >>> barker.sequence
            array([ 1,  1,  1,  1,  1, -1, -1,  1,  1, -1,  1, -1,  1])
        """
        return super().sequence

    @cached_property
    def length(self) -> int:
        r"""
        Examples:
            >>> barker = komm.BarkerSequence(length=13)
            >>> barker.length
            13
        """
        return self._length

    def autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.integer | np.floating]:
        r"""
        For Barker sequences of odd length, it is given by
        $$
            R[\ell] = \begin{cases}
                L, & \ell = 0, \\\\
                (-1)^{(L - 1) / 2}, & \ell = \pm 2, \, \pm 4, \ldots, \, \pm (L - 1), \\\\
                0, & \text{otherwise}.
            \end{cases}
        $$

        Examples:
            >>> barker = komm.BarkerSequence(length=13)
            >>> barker.autocorrelation()
            array([13,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1])
        """
        return super().autocorrelation(shifts, normalized)

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.integer | np.floating]:
        r"""
        For Barker sequences of odd length, it is given by
        $$
            \tilde{R}[\ell] = \begin{cases}
                L, & \ell = 0, \, \pm L, \, \pm 2L, \ldots, \\\\
                (-1)^{(L - 1) / 2}, & \text{otherwise}.
            \end{cases}
        $$

        Examples:
            >>> barker = komm.BarkerSequence(length=13)
            >>> barker.cyclic_autocorrelation()
            array([13,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1])
        """
        return super().cyclic_autocorrelation(shifts, normalized)


def barker_sequence(length: int) -> Array1D[np.integer]:
    return np.array(
        {
            2: [0, 1],
            3: [0, 0, 1],
            4: [0, 0, 1, 0],
            5: [0, 0, 0, 1, 0],
            7: [0, 0, 0, 1, 1, 0, 1],
            11: [0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1],
            13: [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0],
        }[length]
    )

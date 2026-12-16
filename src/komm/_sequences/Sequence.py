from functools import cached_property
from typing import Generic, TypeVar

import numpy as np
import numpy.typing as npt

from .._util.sequences import cross_correlation, cyclic_cross_correlation
from ..types import Array1D

T = TypeVar("T", np.integer, np.floating, np.complexfloating)


class Sequence(Generic[T]):
    r"""
    General real or complex sequence. It is denoted by $x[n]$, and its length (or period) is denoted by $L$.

    Parameters:
        sequence: The sequence $x[n]$. Must be a 1D-array with real or complex elements.

    Examples:
        >>> seq = komm.Sequence([1, 1j, -1, -1j])
        >>> seq.sequence
        array([ 1.+0.j,  0.+1.j, -1.+0.j, -0.-1.j])
    """

    def __init__(self, sequence: npt.ArrayLike) -> None:
        sequence = np.asarray(sequence)
        if not sequence.ndim == 1:
            shape = sequence.shape
            raise ValueError(f"'sequence' must be a 1D-array (got shape {shape})")
        if not np.issubdtype(sequence.dtype, np.inexact):
            sequence = sequence.astype(int)
        self._sequence = sequence

    def __repr__(self) -> str:
        args = f"sequence={self.sequence.tolist()}"
        return f"{self.__class__.__name__}({args})"

    @property
    def sequence(self) -> Array1D[T]:
        r"""
        The sequence, $x[n]$.
        """
        return self._sequence

    @cached_property
    def length(self) -> int:
        r"""
        The length (or period) $L$ of the sequence.
        """
        return self.sequence.size

    def autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[T | np.floating]:
        r"""
        Returns the autocorrelation $R[\ell]$ of the sequence. It is given by
        $$
            R[\ell] = \sum_{n \in \mathbb{Z}} x[n] x^*[n - \ell],
        $$
        where $x[n] = 0$ for $n \notin [0 : L)$. The autocorrelation is conjugate symmetric and satisfies $R[\ell] = 0$ for $|\ell| \geq L$.

        Parameters:
            shifts: The shifts $\ell$ at which to evaluate the autocorrelation. Must be a 1D-array. The default value is $[0 : L)$.
            normalized: If `True`, returns the autocorrelation divided by the sequence energy, so that $R[0] = 1$. The default value is `False`.

        Returns:
            The autocorrelation $R[\ell]$ of the sequence.

        Examples:
            >>> seq = komm.Sequence([1, 1j, -1, -1j])
            >>> seq.autocorrelation(shifts=[-2, -1, 0, 1, 2])
            array([-2.+0.j,  0.-3.j,  4.+0.j,  0.+3.j, -2.+0.j])
        """
        return cross_correlation(self.sequence, self.sequence, shifts, normalized)

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[T | np.floating]:
        r"""
        Returns the cyclic autocorrelation $\tilde{R}[\ell]$ of the sequence. It is given by
        $$
            \tilde{R}[\ell] = \sum_{n \in [0 : L)} x[n] \tilde{x}^*[n - \ell],
        $$
        where $\tilde{x}[n]$ is the periodic extension of $x[n]$, with period $L$. The cyclic autocorrelation is conjugate symmetric and periodic with period $L$.

        Parameters:
            shifts: The shifts $\ell$ at which to evaluate the cyclic autocorrelation. Must be a 1D-array. The default value is $[0 : L)$.
            normalized: If `True`, returns the cyclic autocorrelation divided by the sequence energy, so that $\tilde{R}[0] = 1$. The default value is `False`.

        Returns:
            The cyclic autocorrelation $\tilde{R}[\ell]$ of the sequence.

        Raises:
            ValueError: If the sequence is empty.

        Examples:
            >>> seq = komm.Sequence([1, 1j, -1, -1j])
            >>> seq.cyclic_autocorrelation(shifts=[-2, -1, 0, 1, 2])
            array([-4.+0.j,  0.-4.j,  4.+0.j,  0.+4.j, -4.+0.j])
        """
        return cyclic_cross_correlation(
            self.sequence, self.sequence, shifts, normalized
        )

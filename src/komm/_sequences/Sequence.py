from functools import cached_property
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from .. import abc
from ..types import Array1D

T = TypeVar("T", np.integer, np.floating, np.complexfloating)


class Sequence(abc.Sequence[T]):
    r"""
    General real or complex sequence. It is denoted by $x[n]$, and its length (or period) is denoted by $L$.

    Parameters:
        sequence: The sequence $x[n]$. Must be a 1D-array with real or complex elements.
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

    @cached_property
    def sequence(self) -> Array1D[T]:
        r"""
        Examples:
            >>> seq = komm.Sequence([1, 1j, -1, -1j])
            >>> seq.sequence
            array([ 1.+0.j,  0.+1.j, -1.+0.j, -0.-1.j])
        """
        return self._sequence

    @cached_property
    def length(self) -> int:
        r"""
        Examples:
            >>> seq = komm.Sequence([1, 1j, -1, -1j])
            >>> seq.length
            4
        """
        return super().length

    def autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[T | np.floating]:
        r"""
        Examples:
            >>> seq = komm.Sequence([1, 1j, -1, -1j])
            >>> seq.autocorrelation(shifts=[-2, -1, 0, 1, 2])
            array([-2.+0.j,  0.-3.j,  4.+0.j,  0.+3.j, -2.+0.j])
        """
        return super().autocorrelation(shifts, normalized)

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[T | np.floating]:
        r"""
        Examples:
            >>> seq = komm.Sequence([1, 1j, -1, -1j])
            >>> seq.cyclic_autocorrelation(shifts=[-2, -1, 0, 1, 2])
            array([-4.+0.j,  0.-4.j,  4.+0.j,  0.+4.j, -4.+0.j])
        """
        return super().cyclic_autocorrelation(shifts, normalized)

    def cross_correlation(
        self,
        other: abc.Sequence[Any],
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        Examples:
            >>> seq1 = komm.Sequence([1, 1j, -1, -1j])
            >>> seq2 = komm.Sequence([1, 1j])
            >>> seq1.cross_correlation(seq2, shifts=[-1, 0, 1, 2, 3])
            array([ 0.-1.j,  2.+0.j,  0.+2.j, -2.+0.j,  0.-1.j])
        """
        return super().cross_correlation(other, shifts, normalized)

    def cyclic_cross_correlation(
        self,
        other: abc.Sequence[Any],
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        Examples:
            >>> seq1 = komm.Sequence([1, 1j, -1, -1j])
            >>> seq2 = komm.Sequence([1, 1, -1, -1])
            >>> seq1.cyclic_cross_correlation(seq2)
            array([ 2.+2.j, -2.+2.j, -2.-2.j,  2.-2.j])
        """
        return super().cyclic_cross_correlation(other, shifts, normalized)

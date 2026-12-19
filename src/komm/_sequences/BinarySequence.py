from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import abc
from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._util.validators import validate_binary_array
from ..types import Array1D


class BinarySequence(abc.BinarySequence):
    r"""
    General binary sequence. It is a [sequence](/ref/Sequence) given by
    $$
        x[n] = (-1)^{b[n]},
    $$
    where $b[n]$ are bits; that is, bit $\mathtt{0}$ maps to $+1$, and bit $\mathtt{1}$ maps to $-1$.

    Parameters:
        bits: The bits $b[n]$. Must be a 1D-array with elements in $\\{ \mathtt{0}, \mathtt{1} \\}$.
    """

    def __init__(self, bits: npt.ArrayLike) -> None:
        self._bits = validate_binary_array(bits, ndim=1).astype(int)

    def __repr__(self) -> str:
        args = f"bits={self.bits.tolist()}"
        return f"{self.__class__.__name__}({args})"

    @cached_property
    def bits(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> seq = komm.BinarySequence([0, 1, 1, 0])
            >>> seq.bits
            array([0, 1, 1, 0])
        """
        return self._bits

    @cached_property
    def sequence(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> seq = komm.BinarySequence([0, 1, 1, 0])
            >>> seq.sequence
            array([ 1, -1, -1,  1])
        """
        return super().sequence

    @cached_property
    def length(self) -> int:
        r"""
        Examples:
            >>> seq = komm.BinarySequence([0, 1, 1, 0])
            >>> seq.length
            4
        """
        return super().length

    def autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.integer | np.floating]:
        r"""
        Examples:
            >>> seq = komm.BinarySequence([0, 1, 1, 0])
            >>> seq.autocorrelation(shifts=[-2, -1, 0, 1, 2])
            array([-2, -1,  4, -1, -2])
        """
        return super().autocorrelation(shifts, normalized)

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.integer | np.floating]:
        r"""
        Examples:
            >>> seq = komm.BinarySequence([0, 1, 1, 0])
            >>> seq.cyclic_autocorrelation(shifts=[-2, -1, 0, 1, 2])
            array([-4,  0,  4,  0, -4])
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
            >>> seq1 = komm.BinarySequence([0, 1, 1, 0])
            >>> seq2 = komm.BinarySequence([0, 1])
            >>> seq1.cross_correlation(seq2, shifts=[-1, 0, 1, 2, 3])
            array([-1,  2,  0, -2,  1])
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
            >>> seq1 = komm.BinarySequence([0, 1, 1, 0])
            >>> seq2 = komm.BinarySequence([0, 0, 1, 1])
            >>> seq1.cyclic_cross_correlation(seq2)
            array([ 0, -4,  0,  4])
        """
        return super().cyclic_cross_correlation(other, shifts, normalized)

    def minimal_polynomial(self) -> BinaryPolynomial:
        r"""
        Examples:
            >>> seq = komm.BinarySequence([0, 1, 1])
            >>> seq.minimal_polynomial()  # X^2 + X + 1
            BinaryPolynomial(0b111)
        """
        return super().minimal_polynomial()

from functools import cached_property
from typing import Any, Generic, TypeVar

import numpy as np
import numpy.typing as npt

from .._util.validators import validate_bool, validate_integer_array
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
        return self.cross_correlation(self, shifts, normalized)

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
        return self.cyclic_cross_correlation(self, shifts, normalized)

    def cross_correlation(
        self,
        other: "Sequence[Any]",
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        Returns the cross-correlation $R_{xy}[\ell]$ of the sequence with another one. It is given by
        $$
            R_{xy}[\ell] = \sum_{n \in \mathbb{Z}} x[n] y^\*[n - \ell],
        $$
        where $y[n]$ is the other sequence, of length $M$, with $x[n] = 0$ for $n \notin [0 : L)$ and $y[n] = 0$ for $n \notin [0 : M)$. The cross-correlation satisfies $R_{xy}[-\ell] = R_{yx}^\*[\ell]$, and $R_{xy}[\ell] = 0$ for $\ell \leq -M$ and for $\ell \geq L$.

        Parameters:
            other: The other sequence, $y[n]$.
            shifts: The shifts $\ell$ at which to evaluate the cross-correlation. Must be a 1D-array. The default value is $[0 : L)$.
            normalized: If `True`, returns the cross-correlation divided by $\sqrt{E_x E_y}$, where $E_x$ and $E_y$ are the sequence energies, so that $|R_{xy}[\ell]| \leq 1$. The default value is `False`.

        Returns:
            The cross-correlation $R_{xy}[\ell]$ of the sequences.

        Examples:
            >>> seq1 = komm.Sequence([1, 1j, -1, -1j])
            >>> seq2 = komm.Sequence([1, 1j])
            >>> seq1.cross_correlation(seq2, shifts=[-1, 0, 1, 2, 3])
            array([ 0.-1.j,  2.+0.j,  0.+2.j, -2.+0.j,  0.-1.j])
        """
        L, M = self.length, other.length
        if shifts is None:
            shifts = np.arange(L)
        shifts = validate_integer_array(shifts, ndim=1).astype(int)
        size = 2 ** (L + M - 1).bit_length()
        x = Sequence[Any](np.pad(self._sequence, (0, size - L)))
        y = Sequence[Any](np.pad(other._sequence, (0, size - M)))
        corr = x.cyclic_cross_correlation(y, shifts, normalized)
        corr[(shifts <= -M) | (shifts >= L)] = 0
        return corr

    def cyclic_cross_correlation(
        self,
        other: "Sequence[Any]",
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        Returns the cyclic cross-correlation $\tilde{R}\_{xy}[\ell]$ of the sequence with another one. It is given by
        $$
            \tilde{R}\_{xy}[\ell] = \sum_{n \in [0 : L)} x[n] \tilde{y}^\*[n - \ell],
        $$
        where $\tilde{y}[n]$ is the periodic extension of the other sequence $y[n]$, with period $L$. The cyclic cross-correlation satisfies $\tilde{R}\_{xy}[-\ell] = \tilde{R}\_{yx}^\*[\ell]$ and is periodic with period $L$.

        Parameters:
            other: The other sequence, $y[n]$. Must have length $L$.
            shifts: The shifts $\ell$ at which to evaluate the cyclic cross-correlation. Must be a 1D-array. The default value is $[0 : L)$.
            normalized: If `True`, returns the cyclic cross-correlation divided by $\sqrt{E_x E_y}$, where $E_x$ and $E_y$ are the sequence energies, so that $|\tilde{R}\_{xy}[\ell]| \leq 1$. The default value is `False`.

        Returns:
            The cyclic cross-correlation $\tilde{R}\_{xy}[\ell]$ of the sequences.

        Raises:
            ValueError: If the sequences are empty.

        Examples:
            >>> seq1 = komm.Sequence([1, 1j, -1, -1j])
            >>> seq2 = komm.Sequence([1, 1, -1, -1])
            >>> seq1.cyclic_cross_correlation(seq2)
            array([ 2.+2.j, -2.+2.j, -2.-2.j,  2.-2.j])
        """
        L, M = self.length, other.length
        if not L > 0:
            raise ValueError("'sequence' must be non-empty")
        if not M == L:
            raise ValueError(f"'other' must have length {L} (got {M})")
        if shifts is None:
            shifts = np.arange(L)
        shifts = validate_integer_array(shifts, ndim=1).astype(int)
        normalized = validate_bool(normalized)
        x, y = self._sequence, other._sequence
        # The DFT of the cyclic cross-correlation is X Y^*
        if np.isrealobj(x) and np.isrealobj(y):
            corr = np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(y).conj(), L)
        else:
            corr = np.fft.ifft(np.fft.fft(x) * np.fft.fft(y).conj())
        corr = corr[shifts % L]
        if np.issubdtype(np.result_type(x, y), np.integer):
            corr = np.rint(corr).astype(int)
        if normalized:
            corr = corr / np.sqrt(np.vdot(x, x) * np.vdot(y, y))
        return corr

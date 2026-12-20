from abc import ABC, abstractmethod
from functools import cached_property
from typing import Any, Generic, TypeVar

import numpy as np
import numpy.typing as npt

from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._util.docs import mkdocstrings
from .._util.validators import validate_bool, validate_integer_array
from ..types import Array1D

T = TypeVar("T", np.integer, np.floating, np.complexfloating)


@mkdocstrings(inherited_members=True)
class Sequence(ABC, Generic[T]):
    @cached_property
    @abstractmethod
    def sequence(self) -> Array1D[T]:
        r"""
        The sequence, $x[n]$.
        """
        raise NotImplementedError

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
        """
        L, M = self.length, other.length
        if shifts is None:
            shifts = np.arange(L)
        shifts = validate_integer_array(shifts, ndim=1).astype(int)
        size = 2 ** (L + M - 1).bit_length()
        corr = self._correlate(other, shifts, normalized, size)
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
        """
        L, M = self.length, other.length
        if not L > 0:
            raise ValueError("'sequence' must be non-empty")
        if not M == L:
            raise ValueError(f"'other' must have length {L} (got {M})")
        if shifts is None:
            shifts = np.arange(L)
        shifts = validate_integer_array(shifts, ndim=1).astype(int)
        return self._correlate(other, shifts, normalized, L)

    def _correlate(
        self,
        other: "Sequence[Any]",
        shifts: Array1D[np.integer],
        normalized: bool,
        size: int,
    ) -> Array1D[Any]:
        normalized = validate_bool(normalized)
        x: npt.NDArray[Any] = self.sequence
        y: npt.NDArray[Any] = other.sequence
        # The DFT of the cyclic cross-correlation is X Y^*
        if np.isrealobj(x) and np.isrealobj(y):
            dft = np.fft.rfft(x, size) * np.fft.rfft(y, size).conj()
            corr = np.fft.irfft(dft, size)
        else:
            dft = np.fft.fft(x, size) * np.fft.fft(y, size).conj()
            corr = np.fft.ifft(dft)
        corr = corr[shifts % size]
        if np.issubdtype(np.result_type(x, y), np.integer):
            corr = np.rint(corr).astype(int)
        if normalized:
            corr = corr / np.sqrt(np.vdot(x, x) * np.vdot(y, y))
        return corr


class BinarySequence(Sequence[np.integer]):
    @cached_property
    @abstractmethod
    def bits(self) -> Array1D[np.integer]:
        r"""
        The bits, $b[n]$.
        """
        raise NotImplementedError

    @cached_property
    def sequence(self) -> Array1D[np.integer]:
        return (-1) ** self.bits

    def minimal_polynomial(self) -> BinaryPolynomial:
        r"""
        Returns the minimal polynomial of the sequence. The *minimal polynomial* of a binary sequence is the feedback polynomial of the shortest [LFSR](/ref/LFSRSequence) that generates its periodic extension. It is given by
        $$
            p(X) = \frac{X^L + 1}{\gcd(X^L + 1, b(X))},
        $$
        where $L$ is the length of the sequence, and $b(X) = \sum_{n \in [0 : L)} b[n] X^n$. The degree of $p(X)$ is called the *linear complexity* of the sequence.

        Returns:
            result: The minimal polynomial $p(X)$.
        """
        modulus = BinaryPolynomial(2**self.length + 1)
        poly = BinaryPolynomial.from_coefficients(self.bits)
        return modulus // BinaryPolynomial.gcd(modulus, poly)

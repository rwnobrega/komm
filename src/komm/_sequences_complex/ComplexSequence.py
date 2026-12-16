from functools import cached_property

import numpy as np
import numpy.typing as npt

from .._util.sequences import autocorrelation, cyclic_autocorrelation
from ..types import Array1D


class ComplexSequence:
    r"""
    General complex sequence. It is denoted by $x[n]$, with elements in $\\mathbb{C}$. Its length (or period) is denoted by $L$.

    Parameters:
        sequence: The complex sequence. Must be a 1D-array of length $L$ with elements in $\\mathbb{C}$.

    Examples:
        >>> seq = ComplexSequence([1, 1j, -1, -1j])
        >>> seq.sequence
        array([ 1.+0.j,  0.+1.j, -1.+0.j, -0.-1.j])
    """

    def __init__(self, sequence: npt.ArrayLike) -> None:
        sequence = np.asarray(sequence, dtype=complex)
        if not sequence.ndim == 1:
            shape = sequence.shape
            raise ValueError(f"'sequence' must be a 1D-array (got shape {shape})")
        self._sequence = sequence

    def __repr__(self) -> str:
        args = f"sequence={self.sequence.tolist()}"
        return f"{self.__class__.__name__}({args})"

    @property
    def sequence(self) -> Array1D[np.complexfloating]:
        r"""
        The complex sequence, $x[n]$.
        """
        return self._sequence

    @cached_property
    def length(self) -> int:
        r"""
        The length (or period) $L$ of the complex sequence.
        """
        return self.sequence.size

    def autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.complexfloating]:
        r"""
        Returns the autocorrelation $R[\ell]$ of the complex sequence. It is given by
        $$
            R[\ell] = \sum_{n \in \mathbb{Z}} x[n] x^*[n - \ell],
        $$
        where $x[n] = 0$ for $n \notin [0 : L)$. The autocorrelation is conjugate symmetric and satisfies $R[\ell] = 0$ for $|\ell| \geq L$.

        Parameters:
            shifts: The shifts $\ell$ at which to evaluate the autocorrelation. Must be a 1D-array. The default value is $[0 : L)$.
            normalized: If `True`, returns the autocorrelation divided by the sequence energy, so that $R[0] = 1$. The default value is `False`.

        Returns:
            The autocorrelation $R[\ell]$ of the complex sequence.

        Examples:
            >>> seq = ComplexSequence([1, 1j, -1, -1j])
            >>> seq.autocorrelation(shifts=[-2, -1, 0, 1, 2])
            array([-2.+0.j,  0.-3.j,  4.+0.j,  0.+3.j, -2.+0.j])
        """
        return autocorrelation(self.sequence, shifts, normalized)

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.complexfloating]:
        r"""
        Returns the cyclic autocorrelation $\tilde{R}[\ell]$ of the complex sequence. It is given by
        $$
            \tilde{R}[\ell] = \sum_{n \in [0 : L)} x[n] \tilde{x}^*[n - \ell],
        $$
        where $\tilde{x}[n]$ is the periodic extension of $x[n]$, with period $L$. The cyclic autocorrelation is conjugate symmetric and periodic with period $L$.

        Parameters:
            shifts: The shifts $\ell$ at which to evaluate the cyclic autocorrelation. Must be a 1D-array. The default value is $[0 : L)$.
            normalized: If `True`, returns the cyclic autocorrelation divided by the sequence energy, so that $\tilde{R}[0] = 1$. The default value is `False`.

        Returns:
            The cyclic autocorrelation $\tilde{R}[\ell]$ of the complex sequence.

        Raises:
            ValueError: If the sequence is empty.

        Examples:
            >>> seq = ComplexSequence([1, 1j, -1, -1j])
            >>> seq.cyclic_autocorrelation(shifts=[-2, -1, 0, 1, 2])
            array([-4.+0.j,  0.-4.j,  4.+0.j,  0.+4.j, -4.+0.j])
        """
        return cyclic_autocorrelation(self.sequence, shifts, normalized)

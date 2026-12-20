from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import abc
from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._util.validators import validate_integer
from ..types import Array1D
from .BinarySequence import BinarySequence
from .LFSRSequence import LFSRSequence


class KasamiSequence(abc.BinarySequence):
    r"""
    Kasami sequence. Let $u[n]$ be the bits of a [maximum-length](/ref/LFSRSequence/#is_maximum_length) [LFSR sequence](/ref/LFSRSequence) of even degree $m$. Taking every $(2^{m/2} + 1)$-th bit gives a maximum-length sequence of degree $m/2$,
    $$
        w[n] = u[(2^{m/2} + 1) n + j], \quad n \in [0 : 2^{m/2} - 1),
    $$
    where $j = 0$, or $j = 1$ if $j = 0$ gives only zeros. The Kasami sequence with *shift* $k \in [0 : 2^{m/2} - 1)$ is the [binary sequence](/ref/BinarySequence) with bits
    $$
        b[n] = u[n] \oplus w[(n - k) \bmod (2^{m/2} - 1)], \quad n \in [0 : L),
    $$
    where $L = 2^m - 1$ is the length of the LFSR sequence.

    The $2^{m/2} - 1$ Kasami sequences of an LFSR sequence, together with the LFSR sequence itself, form a family of $2^{m/2}$ sequences with low [cyclic cross-correlation](./#cyclic_cross_correlation), known as the *small set* of Kasami sequences. Its cyclic cross-correlations and off-peak [cyclic autocorrelations](./#cyclic_autocorrelation) have magnitude at most $2^{m/2} + 1$, the lowest possible value for binary families of this size and length (*Welch bound*). For more details, see <cite>PS08, Sec. 12.2–5</cite>, <cite>Gol05, Sec. 13.4.1</cite>, and [Wikipedia: Kasami code](https://en.wikipedia.org/wiki/Kasami_code).

    Parameters:
        lfsr: The LFSR sequence, with bits $u[n]$.
        shift: The shift $k$. Must be in $[0 : 2^{m/2} - 1)$. The default value is `0`.
    """

    def __init__(self, lfsr: LFSRSequence, shift: int = 0) -> None:
        m = lfsr.feedback_polynomial.degree
        if not (lfsr.is_maximum_length() and m % 2 == 0):
            raise ValueError("'lfsr' must be a maximum-length sequence of even degree")
        q = 2 ** (m // 2) + 1
        self.lfsr = lfsr
        self.shift = validate_integer(shift, low=0, high=q - 2)
        w = lfsr.bits[0::q]
        if not w.any():
            w = lfsr.bits[1::q]
        self._w = BinarySequence(w)

    def __repr__(self) -> str:
        args = f"lfsr={self.lfsr}, shift={self.shift}"
        return f"{self.__class__.__name__}({args})"

    @cached_property
    def bits(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lfsr = komm.LFSRSequence(0b10011)
            >>> kasami = komm.KasamiSequence(lfsr, shift=0)
            >>> kasami.bits
            array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0])
        """
        u, w = self.lfsr.bits, self._w.bits
        return u ^ np.roll(np.resize(w, u.size), self.shift)

    @cached_property
    def sequence(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lfsr = komm.LFSRSequence(0b10011)
            >>> kasami = komm.KasamiSequence(lfsr, shift=0)
            >>> kasami.sequence
            array([ 1, -1, -1, -1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1,  1])
        """
        return super().sequence

    @cached_property
    def length(self) -> int:
        r"""
        For Kasami sequences, it is given by $L = 2^m - 1$.

        Examples:
            >>> lfsr = komm.LFSRSequence(0b10011)
            >>> kasami = komm.KasamiSequence(lfsr, shift=0)
            >>> kasami.length
            15
        """
        return self.lfsr.length

    def cyclic_autocorrelation(
        self, shifts: npt.ArrayLike | None = None, normalized: bool = False
    ) -> Array1D[np.integer | np.floating]:
        r"""
        For Kasami sequences, it takes values in $\\{ -1, -1 \pm 2^{m/2} \\}$ when $\ell$ is not a multiple of $L$.

        Examples:
            >>> lfsr = komm.LFSRSequence(0b10011)
            >>> kasami = komm.KasamiSequence(lfsr, shift=0)
            >>> kasami.cyclic_autocorrelation()
            array([15,  3, -5, -1,  3,  3, -1, -5, -5, -1,  3,  3, -1, -5,  3])
        """
        return super().cyclic_autocorrelation(shifts, normalized)

    def cyclic_cross_correlation(
        self,
        other: abc.Sequence[Any],
        shifts: npt.ArrayLike | None = None,
        normalized: bool = False,
    ) -> Array1D[Any]:
        r"""
        For two sequences of the same Kasami family, it takes values in $\\{ -1, -1 \pm 2^{m/2} \\}$.

        Examples:
            >>> lfsr = komm.LFSRSequence(0b10011)
            >>> kasami0 = komm.KasamiSequence(lfsr, shift=0)
            >>> kasami1 = komm.KasamiSequence(lfsr, shift=1)
            >>> np.unique(kasami0.cyclic_cross_correlation(kasami1))
            array([-5, -1,  3])
        """
        return super().cyclic_cross_correlation(other, shifts, normalized)

    def minimal_polynomial(self) -> BinaryPolynomial:
        r"""
        For Kasami sequences, it is given by
        $$
            p(X) = p_u(X) \, p_w(X),
        $$
        where $p_u(X)$ and $p_w(X)$ are the minimal polynomials of $u[n]$ and $w[n]$, of degrees $m$ and $m/2$.

        Examples:
            >>> lfsr = komm.LFSRSequence(0b10011)
            >>> kasami = komm.KasamiSequence(lfsr, shift=0)
            >>> kasami.minimal_polynomial()
            BinaryPolynomial(0b1111001)
        """
        return self.lfsr.feedback_polynomial * self._w.minimal_polynomial()

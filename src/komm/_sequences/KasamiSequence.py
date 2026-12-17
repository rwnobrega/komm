import numpy as np

from .._util.validators import validate_integer
from .BinarySequence import BinarySequence
from .LFSRSequence import LFSRSequence


class KasamiSequence(BinarySequence):
    r"""
    Kasami sequence. Let $u[i]$ be the bits of a [maximum-length](/ref/LFSRSequence/#is_maximum_length) [LFSR sequence](/ref/LFSRSequence) of even degree $n$. Taking every $(2^{n/2} + 1)$-th bit gives a maximum-length sequence of degree $n/2$,
    $$
        w[i] = u[(2^{n/2} + 1) i + j], \quad i \in [0 : 2^{n/2} - 1),
    $$
    where $j = 0$, or $j = 1$ if $j = 0$ gives only zeros. The Kasami sequence with *shift* $k \in [0 : 2^{n/2} - 1)$ is the [binary sequence](/ref/BinarySequence) with bits
    $$
        b[i] = u[i] \oplus w[(i - k) \bmod (2^{n/2} - 1)], \quad i \in [0 : L),
    $$
    where $L = 2^n - 1$ is the length of the LFSR sequence.

    The $2^{n/2} - 1$ Kasami sequences of an LFSR sequence, together with the LFSR sequence itself, form a family of $2^{n/2}$ sequences, known as the *small set* of Kasami sequences. The [cyclic cross-correlation](/ref/Sequence/#cyclic_cross_correlation) between any two of them takes values in $\\{ -1, -1 \pm 2^{n/2} \\}$. For more details, see <cite>PS08, Sec. 12.2–5</cite>, <cite>Gol05, Sec. 13.4.1</cite>, and [Wikipedia: Kasami code](https://en.wikipedia.org/wiki/Kasami_code).

    Parameters:
        lfsr: The LFSR sequence, with bits $u[i]$.
        shift: The shift $k$. Must be in $[0 : 2^{n/2} - 1)$. The default value is `0`.

    Examples:
        >>> lfsr = komm.LFSRSequence(0b10011)
        >>> kasami0 = komm.KasamiSequence(lfsr, shift=0)
        >>> kasami0.bits
        array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0])
        >>> kasami1 = komm.KasamiSequence(lfsr, shift=1)
        >>> kasami1.bits
        array([1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0])
        >>> np.unique(kasami0.cyclic_cross_correlation(kasami1))
        array([-5, -1,  3])
    """

    def __init__(self, lfsr: LFSRSequence, shift: int = 0) -> None:
        n = lfsr.feedback_polynomial.degree
        if not (lfsr.is_maximum_length() and n % 2 == 0):
            raise ValueError("'lfsr' must be a maximum-length sequence of even degree")
        q = 2 ** (n // 2) + 1
        self.lfsr = lfsr
        self.shift = validate_integer(shift, low=0, high=q - 2)
        w = lfsr.bits[0::q]
        if not w.any():
            w = lfsr.bits[1::q]
        super().__init__(lfsr.bits ^ np.roll(np.tile(w, q), self.shift))

    def __repr__(self) -> str:
        args = f"lfsr={self.lfsr}, shift={self.shift}"
        return f"{self.__class__.__name__}({args})"

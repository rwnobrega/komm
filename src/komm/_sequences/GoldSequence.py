import numpy as np

from .._util.validators import validate_integer
from .BinarySequence import BinarySequence
from .LFSRSequence import LFSRSequence


class GoldSequence(BinarySequence):
    r"""
    Gold sequence. Let $u[i]$ and $v[i]$ be the bits of two [LFSR sequences](/ref/LFSRSequence) that form a [preferred pair](/ref/LFSRSequence/#is_preferred_pair). The Gold sequence with *shift* $k \in [0 : L)$ is the [binary sequence](/ref/BinarySequence) with bits
    $$
        b[i] = u[i] \oplus v[(i - k) \bmod L], \quad i \in [0 : L),
    $$
    where $L = 2^n - 1$ is the length of the LFSR sequences.

    The $L$ Gold sequences of a preferred pair, together with the pair itself, form a family of $2^n + 1$ sequences. The [cyclic cross-correlation](/ref/Sequence/#cyclic_cross_correlation) between any two of them takes values in $\\{ -1, -1 \pm 2^{\lfloor (n + 2) / 2 \rfloor} \\}$. For more details, see <cite>PS08, Sec. 12.2–5</cite>, <cite>Gol05, Sec. 13.4.1</cite>, and [Wikipedia: Gold code](https://en.wikipedia.org/wiki/Gold_code).

    Parameters:
        lfsr1: The first LFSR sequence, with bits $u[i]$.
        lfsr2: The second LFSR sequence, with bits $v[i]$.
        shift: The shift $k$. Must be in $[0 : L)$. The default value is `0`.

    **Tables:**

    - [Table of preferred pairs.](/tables/gold-sequences/#preferred-pairs)
    - [C/A codes of GPS.](/tables/gold-sequences/#gps)

    Examples:
        >>> lfsr1 = komm.LFSRSequence(0b100101)
        >>> lfsr2 = komm.LFSRSequence(0b111101)
        >>> gold0 = komm.GoldSequence(lfsr1, lfsr2, shift=0)
        >>> gold0.bits
        array([0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0,
               1, 1, 1, 1, 1, 1, 0, 1, 0])
        >>> gold1 = komm.GoldSequence(lfsr1, lfsr2, shift=1)
        >>> gold1.bits
        array([1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0,
               1, 1, 0, 1, 0, 0, 0, 0, 0])
        >>> np.unique(gold0.cyclic_cross_correlation(gold1))
        array([-9, -1,  7])
    """

    def __init__(
        self,
        lfsr1: LFSRSequence,
        lfsr2: LFSRSequence,
        shift: int = 0,
    ) -> None:
        if not LFSRSequence.is_preferred_pair(lfsr1, lfsr2):
            raise ValueError("'lfsr1' and 'lfsr2' must form a preferred pair")
        self.lfsr1 = lfsr1
        self.lfsr2 = lfsr2
        self.shift = validate_integer(shift, low=0, high=lfsr1.length)
        super().__init__(lfsr1.bits ^ np.roll(lfsr2.bits, self.shift))

    def __repr__(self) -> str:
        args = ", ".join([
            f"lfsr1={self.lfsr1}",
            f"lfsr2={self.lfsr2}",
            f"shift={self.shift}",
        ])
        return f"{self.__class__.__name__}({args})"

import numpy as np
import numpy.typing as npt

from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._util.validators import validate_binary_array
from ..types import Array1D
from .Sequence import Sequence


class BinarySequence(Sequence[np.integer]):
    r"""
    General binary sequence. It is a [sequence](/ref/Sequence) given by
    $$
        x[n] = (-1)^{b[n]},
    $$
    where $b[n]$ are bits; that is, bit $\mathtt{0}$ maps to $+1$, and bit $\mathtt{1}$ maps to $-1$.

    Parameters:
        bits: The bits $b[n]$. Must be a 1D-array with elements in $\\{ \mathtt{0}, \mathtt{1} \\}$.

    Examples:
        >>> seq = komm.BinarySequence([0, 1, 1, 0])
        >>> seq.sequence
        array([ 1, -1, -1,  1])
        >>> seq.autocorrelation()
        array([ 4, -1, -2,  1])
        >>> seq.cyclic_autocorrelation()
        array([ 4,  0, -4,  0])
    """

    def __init__(self, bits: npt.ArrayLike) -> None:
        self._bits = validate_binary_array(bits, ndim=1).astype(int)
        super().__init__((-1) ** self._bits)

    def __repr__(self) -> str:
        args = f"bits={self.bits.tolist()}"
        return f"{self.__class__.__name__}({args})"

    @property
    def bits(self) -> Array1D[np.integer]:
        r"""
        The bits, $b[n]$.
        """
        return self._bits

    def minimal_polynomial(self) -> BinaryPolynomial:
        r"""
        Returns the minimal polynomial of the sequence. The *minimal polynomial* of a binary sequence is the feedback polynomial of the shortest [LFSR](/ref/LFSRSequence) that generates its periodic extension. It is given by
        $$
            p(X) = \frac{X^L + 1}{\gcd(X^L + 1, b(X))},
        $$
        where $L$ is the length of the sequence, and $b(X) = \sum_{n \in [0 : L)} b[n] X^n$. The degree of $p(X)$ is called the *linear complexity* of the sequence.

        Returns:
            result: The minimal polynomial $p(X)$.

        Examples:
            >>> seq = komm.BinarySequence([0, 1, 1])
            >>> seq.minimal_polynomial()  # X^2 + X + 1
            BinaryPolynomial(0b111)
        """
        modulus = BinaryPolynomial(2**self.length + 1)
        poly = BinaryPolynomial.from_coefficients(self.bits)
        return modulus // BinaryPolynomial.gcd(modulus, poly)

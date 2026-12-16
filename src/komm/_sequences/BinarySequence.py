import numpy as np
import numpy.typing as npt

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

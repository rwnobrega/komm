from fractions import Fraction
from math import ceil, floor

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.decorators import cache
from .._util.docs import mkdocstrings
from .._util.progress import tqdm_bar
from .._util.validators import validate_pmf
from ..types import Array1D
from .util import Word, ceil_log, integer_to_symbols


@mkdocstrings(filters=["!.*"])
class ShannonFanoEliasCode(abc.SymbolCode):
    r"""
    Binary Shannon–Fano–Elias code. For a given pmf $p$ over $\mathcal{X}$, it is a [symbol code](/ref/SymbolCode) in which the codeword $\Enc(x)$ associated with a source symbol $x \in \mathcal{X}$ is formed by the first $\ell(x)$ bits of the binary expansion of
    $$
        \bar{F}(x) = \sum_{x' < x} p(x') + \frac{p(x)}{2},
    $$
    where
    $$
        \ell(x) = \left\lceil \log_2 \frac{1}{p(x)} \right\rceil + 1.
    $$
    For more details, see <cite>CT06, Sec. 5.9</cite>.

    Notes:
        Shannon–Fano–Elias codes are always [prefix-free](/ref/SymbolCode/#is_prefix_free) (hence [uniquely decodable](/ref/SymbolCode/#is_uniquely_decodable)).

    Parameters:
        pmf: The pmf $p$ to be considered. Must be a 1D-array of size $|\mathcal{X}| \geq 2$ of positive values that sum to $1$. Zero probabilities are not allowed, since $\ell(x)$ is undefined for $p(x) = 0$.

    Examples:
        >>> pmf = [0.25, 0.5, 0.125, 0.125]
        >>> code = komm.ShannonFanoEliasCode(pmf)
        >>> code.codewords
        [(0, 0, 1), (1, 0), (1, 1, 0, 1), (1, 1, 1, 1)]
        >>> code.average_length(pmf)  # doctest: +FLOAT_CMP
        2.75
    """

    def __init__(self, pmf: npt.ArrayLike):
        self.pmf = validate_pmf(pmf)
        if not self.pmf.size >= 2:
            raise ValueError(f"'pmf' must have size at least 2 (got {self.pmf.size})")
        if not np.all(self.pmf > 0):
            raise ValueError("'pmf' must be positive")
        self._enc_mapping = shannon_fano_elias_code(self.pmf)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(pmf={self.pmf.tolist()})"

    @property
    def source_cardinality(self) -> int:
        return self.pmf.size

    @property
    def target_cardinality(self) -> int:
        return 2

    @property
    def enc_mapping(self) -> dict[int, Word]:
        return self._enc_mapping

    @cache
    def is_prefix_free(self) -> bool:
        return True


def shannon_fano_elias_code(pmf: Array1D[np.floating]) -> dict[int, Word]:
    # Exact sums, slack of epsilon per symbol.
    eps = Fraction(np.finfo(float).eps)
    slack = min(pmf.size * eps, Fraction(float(pmf.min())) / 2)
    codewords: list[Word] = []
    total = end = Fraction(0)
    with tqdm_bar(pmf.size, "Generating Shannon-Fano-Elias code") as pbar:
        for p in map(Fraction, pmf.tolist()):
            length = ceil_log(ceil(1 / p), 2) + 1
            # Clamp, since float sums may exceed one.
            value = min(floor((total + p / 2 + slack) * 2**length), 2**length - 1)
            if not value >= end * 2**length:
                raise ValueError("'pmf' must sum to 1.0")
            codewords.append(integer_to_symbols(value, base=2, width=length))
            total += p
            end = Fraction(value + 1, 2**length)
            pbar.update()
    return dict(enumerate(codewords))

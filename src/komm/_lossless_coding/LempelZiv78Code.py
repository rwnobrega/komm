from dataclasses import dataclass, field
from itertools import chain

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.progress import tqdm_chunked
from .._util.validators import validate_integer, validate_integer_array
from ..types import Array1D
from .util import Word, ceil_log, integer_to_symbols, symbols_to_integer, take

Token = tuple[int, int]


@dataclass
class LempelZiv78Code(abc.TokenCode[Token]):
    r"""
    Lempel–Ziv 78 (LZ78 or LZ2) code. It is a lossless data compression algorithm based on a dictionary. For more details, see <cite>MacK03, Sec. 6.4</cite>, <cite>Say06, Sec. 5.4.2</cite> and <cite>CT06, Sec. 13.4.2</cite>.

    Let $\mathcal{X}$ be the source alphabet. The source sequence is parsed into *phrases*, one per token, which are kept in a *dictionary* whose entry $0$ is the empty word. If the dictionary is *preloaded*, entries $1$ to $|\mathcal{X}|$ are the one-symbol words, entry $x + 1$ being $(x)$. The token format is $(p, x)$, where $p \in [0 : i)$ is the index of the longest dictionary entry $w_p$ matching the source, $x \in \mathcal{X}$ is the source symbol following the match, and $i$ is the size of the dictionary at the moment. The phrase of a token is $w_p$ followed by $x$, with $k = |w_p| + 1$ symbols, and becomes entry $i$ of the dictionary. If no symbol follows the match, the last token is $(p, -1)$, whose phrase is $w_p$, with $k = |w_p|$ symbols.

    Let $\mathcal{Y}$ be the target alphabet. A token is represented as a word in $\mathcal{Y}^n$, consisting of $p$ followed by $x$, where $$n = \lceil \log i \rceil + \lceil \log |\mathcal{X}| \rceil$$ and all logs are to base $|\mathcal{Y}|$. The last token $(p, -1)$ is represented by $p$ alone, with $n = \lceil \log i \rceil$. Integers are written most significant digit first.

    Note:
        Here, for simplicity, we assume that the source alphabet is $\mathcal{X} = [0 : |\mathcal{X}|)$ and the target alphabet is $\mathcal{Y} = [0 : |\mathcal{Y}|)$, where $|\mathcal{X}| \geq 2$ and $|\mathcal{Y}| \geq 2$ are called the *source cardinality* and *target cardinality*, respectively.

    Parameters:
        source_cardinality: The source cardinality $|\mathcal{X}|$. Must satisfy $|\mathcal{X}| \geq 2$.
        target_cardinality: The target cardinality $|\mathcal{Y}|$. Must satisfy $|\mathcal{Y}| \geq 2$. The default value is $2$ (binary).
        preloaded: Whether the dictionary starts with the one-symbol words. The default value is `False`.

    Examples:
        >>> lz78 = komm.LempelZiv78Code(2)  # Binary source, binary target
        >>> lz78 = komm.LempelZiv78Code(3, 4)  # Ternary source, quaternary target
    """

    source_cardinality: int
    target_cardinality: int = 2
    preloaded: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        self.source_cardinality = validate_integer(self.source_cardinality, low=2)
        self.target_cardinality = validate_integer(self.target_cardinality, low=2)

    def _size(self, i: int) -> int:
        # Dictionary size at the i-th token
        return i + (self.source_cardinality + 1 if self.preloaded else 1)

    def source_to_tokens(self, source: npt.ArrayLike) -> list[Token]:
        r"""
        Examples:
            >>> lz78 = komm.LempelZiv78Code(2)
            >>> lz78.source_to_tokens([1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0])
            [(0, 1), (0, 0), (1, 1), (2, 1), (4, 0), (2, 0)]
        """
        source = validate_integer_array(
            source, low=0, high=self.source_cardinality, ndim=1
        )
        # Entry p extended by x
        children: dict[Token, int] = {}
        if self.preloaded:
            children = {(0, x): x + 1 for x in range(self.source_cardinality)}
        tokens: list[Token] = []
        p = 0
        for x in tqdm_chunked(source.tolist(), "Compressing LZ78"):
            if (p, x) in children:
                p = children[p, x]
                continue
            tokens.append((p, x))
            children[p, x] = len(children) + 1
            p = 0
        if p > 0:
            tokens.append((p, -1))
        return tokens

    def tokens_to_source(self, tokens: list[Token]) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lz78 = komm.LempelZiv78Code(2)
            >>> lz78.tokens_to_source([(0, 1), (0, 0), (1, 1), (2, 1), (4, 0), (2, 0)])
            array([1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0])
        """
        calX = self.source_cardinality
        dictionary: dict[int, Word] = {0: ()}
        if self.preloaded:
            dictionary |= {x + 1: (x,) for x in range(calX)}
        source: list[int] = []
        for i, (p, x) in enumerate(tokens):
            pointer_only = x == -1 and p > 0 and i == len(tokens) - 1
            if not (0 <= p < len(dictionary) and (0 <= x < calX or pointer_only)):
                raise ValueError(f"invalid token: {(p, x)}")
            word = dictionary[p]
            source.extend(word)
            if x >= 0:
                source.append(x)
            dictionary[len(dictionary)] = word + (x,)
        return np.array(source, dtype=int)

    def tokens_to_target(self, tokens: list[Token]) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lz78 = komm.LempelZiv78Code(2)
            >>> lz78.tokens_to_target([(0, 1), (0, 0), (1, 1), (2, 1), (4, 0), (2, 0)])
            array([1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0])
        """
        calX, calY = self.source_cardinality, self.target_cardinality
        M = ceil_log(calX, calY)
        target: list[int] = []
        for i, (p, x) in enumerate(tokens):
            pointer_only = x == -1 and p > 0 and i == len(tokens) - 1
            if not (0 <= p < self._size(i) and (0 <= x < calX or pointer_only)):
                raise ValueError(f"invalid token: {(p, x)}")
            k = ceil_log(self._size(i), calY)
            target.extend(integer_to_symbols(p, base=calY, width=k))
            if x >= 0:
                target.extend(integer_to_symbols(x, base=calY, width=M))
        return np.array(target, dtype=int)

    def target_to_tokens(self, target: npt.ArrayLike) -> list[Token]:
        r"""
        Examples:
            >>> lz78 = komm.LempelZiv78Code(2)
            >>> lz78.target_to_tokens(
            ...     [1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0]
            ... )
            [(0, 1), (0, 0), (1, 1), (2, 1), (4, 0), (2, 0)]
        """
        calX, calY = self.source_cardinality, self.target_cardinality
        M = ceil_log(calX, calY)
        target = validate_integer_array(
            target, low=0, high=self.target_cardinality, ndim=1
        )
        tokens: list[Token] = []
        it = iter(target.tolist())
        for first in it:
            symbols = chain([first], it)
            k = ceil_log(self._size(len(tokens)), calY)
            p = symbols_to_integer(take(symbols, k), base=calY)
            head = next(symbols, None)
            if head is None:  # Last token may lack symbol
                x = -1
            else:
                x = symbols_to_integer(take(chain([head], symbols), M), base=calY)
            tokens.append((p, x))
        return tokens

    def encode(self, input: npt.ArrayLike) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lz78 = komm.LempelZiv78Code(2)
            >>> lz78.encode([1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0])
            array([1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0])

            >>> lz78 = komm.LempelZiv78Code(2, 8)
            >>> lz78.encode(np.zeros(15, dtype=int))
            array([0, 1, 0, 2, 0, 3, 0, 4, 0])
        """
        return super().encode(input)

    def decode(self, input: npt.ArrayLike) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lz78 = komm.LempelZiv78Code(2)
            >>> lz78.decode([1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0])
            array([1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0])

            >>> lz78 = komm.LempelZiv78Code(2, 8)
            >>> lz78.decode([0, 1, 0, 2, 0, 3, 0, 4, 0])
            array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        """
        return super().decode(input)

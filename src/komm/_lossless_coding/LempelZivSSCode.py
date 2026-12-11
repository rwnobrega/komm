from math import ceil
from typing import Literal

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.progress import tqdm_bar
from .._util.validators import (
    validate_integer,
    validate_integer_array,
    validate_positive_integer,
)
from ..types import Array1D
from .util import (
    ceil_log,
    find_longest_match,
    integer_to_symbols,
    symbols_to_integer,
    take,
)

Token = tuple[Literal[0], int] | tuple[Literal[1], int, int]


class LempelZivSSCode(abc.TokenCode[Token]):
    r"""
    Lempel–Ziv–Storer–Szymanski (LZSS) code. It is a lossless data compression algorithm which is a variation of the [Lempel–Ziv 77](/ref/LempelZiv77Code) algorithm. For more details, see <cite>CT06, Sec. 13.4.1</cite>.

    Let $\mathcal{X}$ be the source alphabet, $S \geq 1$ be the size of the *search buffer*, and $L \geq 1$ be the size of the *lookahead buffer*; the *sliding window* has size $W = S + L$. The source sequence is parsed into *phrases*, one per token. A token is either a *literal* $(0, x)$, where $x \in \mathcal{X}$ is a source symbol, or a *reference* $(1, p, \ell)$, where $p \in [1 : S]$ is the *pointer* (location of the beginning of the match, measured backward from the end of the search buffer), and $\ell \in [1 : L]$ is the *length* of the match. The phrase of a literal is $x$, with $k = 1$ symbol, and that of a reference is the match, with $k = \ell$ symbols. A reference is used only if $\ell$ is at least the [break-even point](/ref/LempelZivSSCode/#break_even).

    Let $\mathcal{Y}$ be the target alphabet. A literal is represented as a word in $\mathcal{Y}^n$, consisting of $0$ followed by $x$, where $$n = 1 + \lceil \log |\mathcal{X}| \rceil,$$ and a reference as a word in $\mathcal{Y}^n$, consisting of $1$ followed by $p - 1$ and $\ell - 1$, where $$n = 1 + \lceil \log S \rceil + \lceil \log L \rceil,$$ and all logs are to base $|\mathcal{Y}|$. Integers are written most significant digit first.

    Note:
        Here, for simplicity, we assume that the source alphabet is $\mathcal{X} = [0 : |\mathcal{X}|)$ and the target alphabet is $\mathcal{Y} = [0 : |\mathcal{Y}|)$, where $|\mathcal{X}| \geq 2$ and $|\mathcal{Y}| \geq 2$ are called the *source cardinality* and *target cardinality*, respectively.

    Parameters:
        search_size: The search buffer size $S$. Must satisfy $S \geq 1$.
        lookahead_size: The lookahead buffer size $L$. Must satisfy $L \geq 1$.
        source_cardinality: The source cardinality $|\mathcal{X}|$. Must satisfy $2 \leq |\mathcal{X}| \leq 256$.
        target_cardinality: The target cardinality $|\mathcal{Y}|$. Must satisfy $|\mathcal{Y}| \geq 2$. The default value is $2$ (binary).
        search_buffer: The initial state of the search buffer. Must be a 1D-array of length $S$ with elements in $\mathcal{X}$. The default value corresponds to $(0, \ldots, 0) \in \mathcal{X}^S$.

    Examples:
        >>> lzss = komm.LempelZivSSCode(
        ...     search_size=2**13,
        ...     lookahead_size=16,
        ...     source_cardinality=256,
        ...     target_cardinality=2,
        ... )
    """

    def __init__(
        self,
        *,
        search_size: int,
        lookahead_size: int,
        source_cardinality: int,
        target_cardinality: int = 2,
        search_buffer: npt.ArrayLike | None = None,
    ):
        self.search_size = validate_positive_integer(search_size)
        self.lookahead_size = validate_positive_integer(lookahead_size)
        self.source_cardinality = validate_integer(
            source_cardinality, low=2, high=257, rule="2 <= source_cardinality <= 256"
        )
        self.target_cardinality = validate_integer(target_cardinality, low=2)
        if search_buffer is None:
            self.search_buffer = [0] * self.search_size
        else:
            self.search_buffer = np.asarray(search_buffer, dtype=int).tolist()
            if len(self.search_buffer) != self.search_size:
                raise ValueError(
                    "length of 'search_buffer' must be S ="
                    f" {self.search_size} (got {len(self.search_buffer)})"
                )

    def __repr__(self) -> str:
        args = ", ".join([
            f"search_size={self.search_size}",
            f"lookahead_size={self.lookahead_size}",
            f"source_cardinality={self.source_cardinality}",
            f"target_cardinality={self.target_cardinality}",
        ])
        return f"{self.__class__.__name__}({args})"

    @property
    def window_size(self) -> int:
        r"""
        The sliding window size $W$. It is given by $W = S + L$.
        """
        return self.search_size + self.lookahead_size

    def _get_widths(self) -> tuple[int, int, int]:
        calY = self.target_cardinality
        p_width = ceil_log(self.search_size, calY)
        l_width = ceil_log(self.lookahead_size, calY)
        x_width = ceil_log(self.source_cardinality, calY)
        return p_width, l_width, x_width

    @property
    def break_even(self) -> int:
        r"""
        The break-even point for encoding a reference. A match must be at least this long to cost no more as a reference than as literals. It is given by
        $$
            \left\lceil \frac{1 + \lceil \log S \rceil + \lceil \log L \rceil}{1 + \lceil \log |\mathcal{X}| \rceil} \right\rceil,
        $$
        where all logs are to base $|\mathcal{Y}|$.
        """
        p_width, l_width, x_width = self._get_widths()
        # Cost as a reference: 1 (flag) + p_width + l_width
        # Cost as literals: length * (1 (flag) + x_width)
        # Break even when: 1 + p_width + l_width <= length * (1 + x_width)
        return ceil((1 + p_width + l_width) / (1 + x_width))

    def source_to_tokens(self, source: npt.ArrayLike) -> list[Token]:
        r"""
        Examples:
            >>> lzss = komm.LempelZivSSCode(
            ...     search_size=8,
            ...     lookahead_size=4,
            ...     source_cardinality=4,
            ... )
            >>> lzss.source_to_tokens([3, 0, 0, 0, 3, 2, 0, 3])
            [(0, 3), (1, 4, 4), (0, 2), (1, 3, 2)]
        """
        source = validate_integer_array(
            source, low=0, high=self.source_cardinality, ndim=1
        )
        ss, ls = self.search_size, self.lookahead_size
        break_even = self.break_even
        buffer = bytes(self.search_buffer + source.tolist())
        tokens: list[Token] = []
        pbar = tqdm_bar(len(buffer), "Compressing LZSS", initial=ss)
        i = ss
        while i < len(buffer):
            p, l = find_longest_match(buffer, i, ss, min(ls, len(buffer) - i))
            if l >= break_even:  # Reference
                tokens.append((1, ss - p, l))
                i += l
                pbar.update(l)
            else:  # Literal
                tokens.append((0, buffer[i]))
                i += 1
                pbar.update(1)
        pbar.close()
        return tokens

    def tokens_to_source(self, tokens: list[Token]) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lzss = komm.LempelZivSSCode(
            ...     search_size=8,
            ...     lookahead_size=4,
            ...     source_cardinality=4,
            ... )
            >>> lzss.tokens_to_source([(0, 3), (1, 4, 4), (0, 2), (1, 3, 2)])
            array([3, 0, 0, 0, 3, 2, 0, 3])
        """
        ss, ls, calX = self.search_size, self.lookahead_size, self.source_cardinality
        buffer = self.search_buffer.copy()
        for token in tokens:
            match token:
                case (1, p, l) if 1 <= p <= ss and 1 <= l <= ls:  # Reference
                    for _ in range(l):
                        buffer.append(buffer[-p])
                case (0, x) if 0 <= x < calX:  # Literal
                    buffer.append(x)
                case _:
                    raise ValueError(f"invalid token: {token}")
        source = np.array(buffer[ss:], dtype=int)
        return source

    def tokens_to_target(self, tokens: list[Token]) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lzss = komm.LempelZivSSCode(
            ...     search_size=8,
            ...     lookahead_size=4,
            ...     source_cardinality=4,
            ... )
            >>> lzss.tokens_to_target([(0, 3), (1, 4, 4), (0, 2), (1, 3, 2)])
            array([0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1])
        """
        ss, ls, calX = self.search_size, self.lookahead_size, self.source_cardinality
        calY = self.target_cardinality
        p_width, l_width, x_width = self._get_widths()
        target: list[int] = []
        for token in tokens:
            match token:
                case (1, p, l) if 1 <= p <= ss and 1 <= l <= ls:  # Reference
                    target.append(1)
                    target.extend(integer_to_symbols(p - 1, base=calY, width=p_width))
                    target.extend(integer_to_symbols(l - 1, base=calY, width=l_width))
                case (0, x) if 0 <= x < calX:  # Literal
                    target.append(0)
                    target.extend(integer_to_symbols(x, base=calY, width=x_width))
                case _:
                    raise ValueError(f"invalid token: {token}")
        return np.array(target, dtype=int)

    def target_to_tokens(self, target: npt.ArrayLike) -> list[Token]:
        r"""
        Examples:
            >>> lzss = komm.LempelZivSSCode(
            ...     search_size=8,
            ...     lookahead_size=4,
            ...     source_cardinality=4,
            ... )
            >>> lzss.target_to_tokens(
            ...     [0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1]
            ... )
            [(0, 3), (1, 4, 4), (0, 2), (1, 3, 2)]
        """
        target = validate_integer_array(
            target, low=0, high=self.target_cardinality, ndim=1
        )
        calY = self.target_cardinality
        p_width, l_width, x_width = self._get_widths()
        tokens: list[Token] = []
        it = iter(target.tolist())
        for flag in it:
            if flag == 1:  # Reference
                p = symbols_to_integer(take(it, p_width), base=calY) + 1
                l = symbols_to_integer(take(it, l_width), base=calY) + 1
                tokens.append((1, p, l))
            elif flag == 0:  # Literal
                x = symbols_to_integer(take(it, x_width), base=calY)
                tokens.append((0, x))
            else:
                raise ValueError(f"invalid flag in input: {flag}")
        return tokens

    def encode(self, input: npt.ArrayLike) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lzss = komm.LempelZivSSCode(
            ...     search_size=8,
            ...     lookahead_size=4,
            ...     source_cardinality=4,
            ... )
            >>> lzss.encode([3, 0, 0, 0, 3, 2, 0, 3])
            array([0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1])
        """
        return super().encode(input)

    def decode(self, input: npt.ArrayLike) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> lzss = komm.LempelZivSSCode(
            ...     search_size=8,
            ...     lookahead_size=4,
            ...     source_cardinality=4,
            ... )
            >>> lzss.decode([0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1])
            array([3, 0, 0, 0, 3, 2, 0, 3])
        """
        return super().decode(input)

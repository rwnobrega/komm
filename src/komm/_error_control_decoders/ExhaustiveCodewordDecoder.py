from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.decorators import blockwise, chunkwise
from .._util.matrices import matmul
from .._util.validators import (
    validate_binary_array,
    validate_decision_type,
    validate_soft_array,
)
from .util import codeword_correlations


@dataclass
class ExhaustiveCodewordDecoder(abc.CodewordDecoder[abc.BlockCode]):
    r"""
    Exhaustive codeword decoder for general [block codes](/ref/BlockCode). This decoder implements a brute-force search over all possible codewords to find the one that is closest (in terms of Hamming distance, for hard-decision decoding, or Euclidean distance, for soft-decision decoding) to the received word. This is the maximum-likelihood (ML) codeword, which is also the maximum a posteriori (MAP) codeword when messages are equiprobable. For more details, see <cite>MacK03, Sec. 25.1</cite>.

    Ties are broken so that the error probability does not depend on the transmitted codeword.

    Parameters:
        code: The block code to be used for decoding.
        input_type: The type of the input. Either `'hard'` or `'soft'`. The default value is `'hard'`.

    Notes:
        - Input type: `hard` (bits) or `soft` ([L-values](/conventions#l-values), as floats).
        - Output type: `hard` (bits).
    """

    code: abc.BlockCode
    input_type: Literal["hard", "soft"] = "hard"

    def __post_init__(self) -> None:
        self.input_type = validate_decision_type(self.input_type)
        k = self.code.dimension
        self._codewords = self.code.codewords()
        self._polar = (-1.0) ** self._codewords
        G = self.code.generator_matrix
        self._projector = matmul(self.code.generator_matrix_right_inverse, G)
        # About 64 MiB of metrics
        self._chunk_size = max(1, 2**26 // (8 * 2**k))

    def decode_to_codeword(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> code = komm.HammingCode(3)

            >>> decoder = komm.ExhaustiveCodewordDecoder(code, input_type="hard")
            >>> decoder.decode_to_codeword([
            ...     [1, 1, 0, 1, 0, 1, 1],
            ...     [1, 0, 1, 1, 0, 0, 0],
            ... ])
            array([[1, 1, 0, 0, 0, 1, 1],
                   [1, 0, 1, 1, 0, 1, 0]])

            >>> decoder = komm.ExhaustiveCodewordDecoder(code, input_type="soft")
            >>> decoder.decode_to_codeword([-1.3, -0.8, +1.1, -0.8, +1.2, -0.2, -1.4])
            array([1, 1, 0, 0, 0, 1, 1])
        """

        @blockwise(self.code.length)
        @chunkwise(self._chunk_size, "Decoding with exhaustive codeword algorithm")
        def decode_to_codeword(x: npt.NDArray[np.floating]):
            shift = matmul((x < 0).astype(int), self._projector)
            metrics = codeword_correlations(np.where(shift, -x, x), self._polar)
            v_hat = self._codewords[np.argmax(metrics, axis=-1)]
            return v_hat ^ shift

        if self.input_type == "hard":
            return decode_to_codeword((-1.0) ** validate_binary_array(input))
        else:  # self.input_type == "soft"
            return decode_to_codeword(validate_soft_array(input))

    def decode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer | np.floating]:
        r"""
        Examples:
            >>> code = komm.HammingCode(3)

            >>> decoder = komm.ExhaustiveCodewordDecoder(code, input_type="hard")
            >>> decoder.decode([
            ...     [1, 1, 0, 1, 0, 1, 1],
            ...     [1, 0, 1, 1, 0, 0, 0],
            ... ])
            array([[1, 1, 0, 0],
                   [1, 0, 1, 1]])

            >>> decoder = komm.ExhaustiveCodewordDecoder(code, input_type="soft")
            >>> decoder.decode([-1.3, -0.8, +1.1, -0.8, +1.2, -0.2, -1.4])
            array([1, 1, 0, 0])
        """
        return self.code.project_word(self.decode_to_codeword(input))

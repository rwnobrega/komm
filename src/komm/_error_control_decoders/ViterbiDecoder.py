from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from .. import abc
from .._error_control_convolutional.TerminatedConvolutionalCode import (
    TerminatedConvolutionalCode,
)
from .._util.bit_operations import int_to_bits
from .._util.decorators import blockwise, chunkwise
from .._util.validators import (
    validate_binary_array,
    validate_decision_type,
    validate_soft_array,
)
from .util import branch_costs


@dataclass
class ViterbiDecoder(abc.CodewordDecoder[TerminatedConvolutionalCode]):
    r"""
    Viterbi decoder for [terminated convolutional codes](/ref/TerminatedConvolutionalCode). This decoder searches the trellis of the encoder for the maximum-likelihood (ML) codeword, which is also the maximum a posteriori (MAP) codeword when messages are equiprobable. For more details, see <cite>LC04, Sec. 12.1</cite>.

    Parameters:
        code: The terminated convolutional code to be used for decoding.
        input_type: The type of the input. Either `'hard'` or `'soft'`. The default value is `'hard'`.

    Notes:
        - Input type: `hard` (bits) or `soft` ([L-values](/conventions#l-values), as floats).
        - Output type: `hard` (bits).
    """

    code: TerminatedConvolutionalCode
    input_type: Literal["hard", "soft"] = "hard"

    def __post_init__(self) -> None:
        self.input_type = validate_decision_type(self.input_type)
        encoder = self.code.trellis_encoder()
        self._trellis = encoder.trellis
        self._num_input_bits = encoder.num_input_bits
        self._num_output_bits = encoder.num_output_bits
        self._kept = encoder.kept
        trellis, n = self._trellis, self._num_output_bits
        # About 64 MiB of decisions and metrics
        section_bytes = int(trellis.widths.max()) + 8 * 2**n
        self._chunk_size = max(1, 2**26 // (len(trellis) * section_bytes))

    def _decode(
        self,
        input: npt.ArrayLike,
        symbols: Literal["input", "output"],
        positions: npt.NDArray[np.integer],
    ) -> npt.NDArray[np.integer]:
        # Bits of the given symbols on the best path
        trellis, n = self._trellis, self._num_output_bits
        width = self._num_input_bits if symbols == "input" else n

        @blockwise(self.code.length)
        @chunkwise(self._chunk_size, "Decoding with Viterbi algorithm")
        def decode(li: npt.NDArray[np.floating]) -> npt.NDArray[np.integer]:
            # Deleted bits as null L-values
            lu = np.zeros((li.shape[0], len(trellis) * n))
            lu[:, self._kept] = li
            branch_metrics = branch_costs(lu.reshape(lu.shape[0], -1, n))
            sequence = trellis.viterbi(branch_metrics, symbols=symbols)
            return int_to_bits(sequence, width=width)[:, positions]

        if self.input_type == "hard":
            li = (-1.0) ** validate_binary_array(input)  # Bits as unit L-values
        else:  # self.input_type == "soft"
            li = validate_soft_array(input)
        return decode(li)

    def decode_to_codeword(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> code = komm.TerminatedConvolutionalCode(
            ...     convolutional_code=komm.ConvolutionalCode([[0b111, 0b101]]),
            ...     num_blocks=4,
            ...     mode="direct-truncation",
            ... )

            >>> decoder = komm.ViterbiDecoder(code, input_type="hard")
            >>> decoder.decode_to_codeword([1, 1, 1, 1, 1, 0, 0, 0])
            array([1, 1, 1, 0, 1, 1, 0, 0])

            >>> decoder = komm.ViterbiDecoder(code, input_type="soft")
            >>> decoder.decode_to_codeword(
            ...     [-0.7, -0.5, -0.8, -0.6, -1.1, +0.4, +0.9, +0.8]
            ... )
            array([1, 1, 1, 0, 1, 1, 0, 0])
        """
        return self._decode(input, "output", self._kept)

    def decode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer | np.floating]:
        r"""
        Examples:
            >>> code = komm.TerminatedConvolutionalCode(
            ...     convolutional_code=komm.ConvolutionalCode([[0b111, 0b101]]),
            ...     num_blocks=4,
            ...     mode="direct-truncation",
            ... )

            >>> decoder = komm.ViterbiDecoder(code, input_type="hard")
            >>> decoder.decode([1, 1, 1, 1, 1, 0, 0, 0])
            array([1, 0, 0, 0])

            >>> decoder = komm.ViterbiDecoder(code, input_type="soft")
            >>> decoder.decode([-0.7, -0.5, -0.8, -0.6, -1.1, +0.4, +0.9, +0.8])
            array([1, 0, 0, 0])
        """
        return self._decode(input, "input", np.arange(self.code.dimension))

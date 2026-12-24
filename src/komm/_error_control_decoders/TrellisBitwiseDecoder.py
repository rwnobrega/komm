from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from .. import abc
from .._error_control_block.util import systematic_positions
from .._util.decorators import blockwise, chunkwise
from .._util.validators import validate_decision_type, validate_soft_array
from .util import branch_costs


@dataclass
class TrellisBitwiseDecoder(abc.CodewordDecoder[abc.BlockCode]):
    r"""
    Trellis bitwise decoder for general [block codes](/ref/BlockCode). This decoder runs the [Bahl–Cocke–Jelinek–Raviv (BCJR) algorithm](/ref/Trellis#forward_backward) on the [minimal trellis](/ref/BlockCode#minimal_trellis) of the code to compute the a posteriori L-value of each bit, assuming equiprobable messages. Its hard decisions, the signs of the L-values, are the bitwise maximum a posteriori (MAP) decisions, and may not form a codeword. For more details, see <cite>LC04, Sec. 14.4.1</cite> and <cite>MacK03, Ch. 25</cite>.

    Compared with the [exhaustive bitwise decoder](/ref/ExhaustiveBitwiseDecoder), its cost grows with the width of the trellis, instead of with the number of codewords.

    The message bits are the code bits at the systematic positions of the generator matrix. If it is not systematic, only `decode_to_codeword` is available.

    Parameters:
        code: The block code to be used for decoding.
        output_type: The type of the output. Either `'hard'` or `'soft'`. The default value is `'soft'`.

    Notes:
        - Input type: `soft` ([L-values](/conventions#l-values), as floats).
        - Output type: `hard` (bits) or `soft` (L-values).
    """

    code: abc.BlockCode
    output_type: Literal["hard", "soft"] = "soft"

    def __post_init__(self) -> None:
        self.output_type = validate_decision_type(self.output_type)
        self._trellis = self.code.minimal_trellis()
        self._message_positions = systematic_positions(self.code.generator_matrix)
        # About 64 MiB of metrics
        section_bytes = 8 * (int(self._trellis.widths.max()) + 2 * 2)
        self._chunk_size = max(1, 2**26 // (len(self._trellis) * section_bytes))

    def _decode(
        self, input: npt.ArrayLike, positions: npt.NDArray[np.integer]
    ) -> npt.NDArray[np.integer | np.floating]:
        @blockwise(self.code.length)
        @chunkwise(self._chunk_size, "Decoding with BCJR algorithm")
        def decode(li: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
            branch_metrics = -branch_costs(li[..., np.newaxis])
            log_posteriors = self._trellis.forward_backward(branch_metrics)
            lo = log_posteriors[..., 0] - log_posteriors[..., 1]
            return lo[:, positions]

        output = decode(validate_soft_array(input))
        if self.output_type == "hard":
            output = (output < 0.0).astype(int)
        return output

    def decode_to_codeword(
        self, input: npt.ArrayLike
    ) -> npt.NDArray[np.integer | np.floating]:
        r"""
        Examples:
            >>> code = komm.HammingCode(3)
            >>> l_values = [-1.3, -0.8, +1.1, -0.8, +1.2, -0.2, -1.4]

            >>> decoder = komm.TrellisBitwiseDecoder(code)
            >>> decoder.decode_to_codeword(l_values)
            array([-1.4867878 , -0.47876436,  1.30351111, -0.2634431 ,  1.38090385,
                   -0.20271875, -1.57367212])

            >>> decoder = komm.TrellisBitwiseDecoder(code, output_type="hard")
            >>> decoder.decode_to_codeword(l_values)
            array([1, 1, 0, 1, 0, 1, 1])
        """
        return self._decode(input, np.arange(self.code.length))

    def decode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer | np.floating]:
        r"""
        Raises:
            NotImplementedError: If the generator matrix is not systematic.

        Examples:
            >>> code = komm.HammingCode(3)
            >>> l_values = [-1.3, -0.8, +1.1, -0.8, +1.2, -0.2, -1.4]

            >>> decoder = komm.TrellisBitwiseDecoder(code)
            >>> decoder.decode(l_values)
            array([-1.4867878 , -0.47876436,  1.30351111, -0.2634431 ])

            >>> decoder = komm.TrellisBitwiseDecoder(code, output_type="hard")
            >>> decoder.decode(l_values)
            array([1, 1, 0, 1])
        """
        if self._message_positions is None:
            raise NotImplementedError(
                "message L-values need a systematic generator matrix"
            )
        return self._decode(input, self._message_positions)

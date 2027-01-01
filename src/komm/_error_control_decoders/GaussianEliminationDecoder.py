from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .. import abc
from .._util.decorators import blockwise, vectorize
from .._util.matrices import solution_set, xrref
from .._util.validators import validate_integer_array
from ..types import Array1D, Array2D


@dataclass
class GaussianEliminationDecoder(abc.CodewordDecoder[abc.BlockCode]):
    r"""
    Gaussian elimination decoder for general [block codes](/ref/BlockCode) over the [binary erasure channel](/ref/BinaryErasureChannel). The non-erased bits must be correct. This decoder performs bitwise MAP decoding: it solves the linear system relating the erased positions to the received ones, and returns the bits shared by all its solutions. For more details, see <cite>RU08, Sec. 3.2</cite>.

    Parameters:
        code: The block code to be used for decoding.

    Notes:
        - Input type: `erasure` (bits, with `2` denoting an erasure).
        - Output type: `erasure` (bits, with `2` denoting an undetermined position).
    """

    code: abc.BlockCode

    def __post_init__(self) -> None:
        # Information bits at the pivots
        self._transform, G, self._information_set = xrref(self.code.generator_matrix)
        self._parity_set = np.delete(np.arange(self.code.length), self._information_set)
        self._parity_submatrix = G[:, self._parity_set]

    def decode_to_codeword(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Raises:
            ValueError: If no codeword agrees with `input` in the non-erased positions.

        Examples:
            >>> code = komm.HammingCode(3)
            >>> decoder = komm.GaussianEliminationDecoder(code)
            >>> decoder.decode_to_codeword([2, 1, 0, 2, 2, 1, 1])
            array([1, 1, 0, 0, 0, 1, 1])
            >>> decoder.decode_to_codeword([2, 2, 0, 2, 0, 1, 1])  # Stopping set
            array([1, 1, 0, 0, 0, 1, 1])
            >>> decoder.decode_to_codeword([1, 0, 2, 1, 2, 2, 2])
            array([1, 0, 2, 1, 0, 2, 2])
            >>> decoder.decode_to_codeword([1, 1, 1, 1, 1, 1, 0])  # Not a codeword
            Traceback (most recent call last):
            ...
            ValueError: input is not compatible with any codeword
        """
        input = validate_integer_array(input, low=0, high=3)
        P, K, M = self._parity_submatrix, self._information_set, self._parity_set

        @blockwise(self.code.length)
        @vectorize("Decoding with Gaussian elimination algorithm")
        def decode_to_codeword(r: npt.NDArray[np.integer]):
            w0, N = _compatible_information_bits(P, r[K], r[M])
            v_hat = np.empty_like(r)
            v_hat[K] = _shared_bits(w0, N)
            v_hat[M] = _shared_bits(w0 @ P, N @ P)
            return v_hat

        return decode_to_codeword(input)

    def decode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Raises:
            ValueError: If no codeword agrees with `input` in the non-erased positions.

        Examples:
            >>> code = komm.HammingCode(3)
            >>> decoder = komm.GaussianEliminationDecoder(code)
            >>> decoder.decode([2, 1, 0, 2, 2, 1, 1])
            array([1, 1, 0, 0])
            >>> decoder.decode([2, 2, 0, 2, 0, 1, 1])  # Stopping set
            array([1, 1, 0, 0])
            >>> decoder.decode([1, 0, 2, 1, 2, 2, 2])
            array([1, 0, 2, 1])
            >>> decoder.decode([1, 1, 1, 1, 1, 1, 0])  # Not a codeword
            Traceback (most recent call last):
            ...
            ValueError: input is not compatible with any codeword
        """
        input = validate_integer_array(input, low=0, high=3)
        P, K, M = self._parity_submatrix, self._information_set, self._parity_set
        T = self._transform

        @blockwise(self.code.length)
        @vectorize("Decoding with Gaussian elimination algorithm")
        def decode(r: npt.NDArray[np.integer]):
            w0, N = _compatible_information_bits(P, r[K], r[M])
            return _shared_bits(w0 @ T, N @ T)

        return decode(input)


def _compatible_information_bits(
    P: Array2D[np.integer], r_info: Array1D[np.integer], r_parity: Array1D[np.integer]
) -> tuple[Array1D[np.integer], Array2D[np.integer]]:
    # Returns (w0, N) such that the compatible information bits are w0 + span(N).
    # See [RU08, Sec. 3.2, pp. 72–74].
    erased, known = r_info == 2, r_parity != 2
    w0 = np.where(erased, 0, r_info)
    s = (w0 @ P + r_parity)[known] % 2
    try:
        w0[erased], N_erased = solution_set(P[:, known][erased], s)
    except ValueError:
        raise ValueError("input is not compatible with any codeword") from None
    N = np.zeros((N_erased.shape[0], w0.size), dtype=int)
    N[:, erased] = N_erased
    return w0, N


def _shared_bits(
    x0: Array1D[np.integer], X: Array2D[np.integer]
) -> Array1D[np.integer]:
    # Bits shared by all x in x0 + span(X).
    return np.where((X % 2).any(axis=0), 2, x0 % 2)

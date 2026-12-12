from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import numpy as np
import numpy.typing as npt

from .. import abc

T = TypeVar("T", bound=abc.BlockCode)


class BlockDecoder(ABC, Generic[T]):
    code: T

    @abstractmethod
    def decode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer | np.floating]:
        r"""
        Decodes received words. This method takes one or more sequences of received words and returns their corresponding estimated message sequences.

        Parameters:
            input: The input sequence(s). Can be either a single sequence whose length is a multiple of $n$, or a multidimensional array where the last dimension is a multiple of $n$.

        Returns:
            output: The output sequence(s). Has the same shape as the input, with the last dimension contracted from $bn$ to $bk$, where $b$ is a positive integer.
        """
        raise NotImplementedError


class CodewordDecoder(BlockDecoder[T]):
    @abstractmethod
    def decode_to_codeword(
        self, input: npt.ArrayLike
    ) -> npt.NDArray[np.integer | np.floating]:
        r"""
        Decodes received words to estimates of the $n$ code bits. This method takes one or more sequences of received words and returns their corresponding estimated sequences. Depending on the decoder, the estimates may be bits, erasure-marked bits, or [L-values](/conventions#l-values), and need not form a valid codeword.

        Parameters:
            input: The input sequence(s). Can be either a single sequence whose length is a multiple of $n$, or a multidimensional array where the last dimension is a multiple of $n$.

        Returns:
            output: The output sequence(s). Has the same shape as the input.
        """
        raise NotImplementedError

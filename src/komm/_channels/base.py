from abc import ABC, abstractmethod
from functools import cached_property
from typing import Literal

import numpy as np
import numpy.typing as npt

from ..types import Array2D


class DiscreteMemorylessChannel(ABC):
    @cached_property
    @abstractmethod
    def input_cardinality(self) -> int:
        r"""
        The channel input cardinality $|\mathcal{X}|$.
        """
        raise NotImplementedError

    @cached_property
    @abstractmethod
    def output_cardinality(self) -> int:
        r"""
        The channel output cardinality $|\mathcal{Y}|$.
        """
        raise NotImplementedError

    @cached_property
    @abstractmethod
    def transition_matrix(self) -> Array2D[np.floating]:
        r"""
        The channel transition probability matrix $p_{Y \mid X}$.
        """
        raise NotImplementedError

    @abstractmethod
    def mutual_information(
        self,
        input_pmf: npt.ArrayLike,
        base: float | Literal["e"] = 2.0,
    ) -> float:
        r"""
        Returns the mutual information $\mathrm{I}(X ; Y)$ between the input $X$ and the output $Y$ of the channel. It is given by
        $$
            \mathrm{I}(X ; Y) = \mathrm{H}(X) - \mathrm{H}(X \mid Y),
        $$
        where $\mathrm{H}(X)$ is the entropy of $X$ and $\mathrm{H}(X \mid Y)$ is the conditional entropy of $X$ given $Y$. By default, the base of the logarithm is $2$, in which case the mutual information is measured in bits. See <cite>CT06, Ch. 2</cite>.

        Parameters:
            input_pmf: The pmf $p_X$ of the channel input $X$. It must be a 1D-array of non-negative values that sum to $1$.

            base: The base of the logarithm to be used. It must be a positive float other than `1.0` or the string `'e'`. The default value is `2.0`.

        Returns:
            The mutual information $\mathrm{I}(X ; Y)$ between the input $X$ and the output $Y$.
        """
        raise NotImplementedError

    @abstractmethod
    def capacity(self, base: float | Literal["e"] = 2.0) -> float:
        r"""
        Returns the channel capacity $C$. It is given by
        $$
            C = \max_{p_X} \mathrm{I}(X ; Y).
        $$
        See <cite>CT06, Ch. 7</cite>.

        Parameters:
            base: The base of the logarithm to be used. It must be a positive float other than `1.0` or the string `'e'`. The default value is `2.0`.

        Returns:
            The channel capacity $C$.
        """
        raise NotImplementedError

    @abstractmethod
    def transmit(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Transmits the input sequence through the channel and returns the output sequence.

        Parameters:
            input: The input sequence. Its elements must be in $[0 : |\mathcal{X}|)$.

        Returns:
            output: The output sequence.
        """
        raise NotImplementedError

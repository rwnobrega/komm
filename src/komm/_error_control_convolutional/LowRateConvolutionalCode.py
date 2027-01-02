from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import abc
from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._algebra.BinaryPolynomialFraction import BinaryPolynomialFraction
from .._finite_state_machine.MealyMachine import MealyMachine
from .._util.decorators import cache
from .._util.format import format_list as fmt
from .._util.matrices import polynomial_values
from .._util.validators import validate_integer_array
from ..types import Array1D, Array2D


class LowRateConvolutionalCode(abc.ConvolutionalCode):
    r"""
    Low-rate convolutional encoder. It is an $(n, 1)$ non-recursive [convolutional encoder](/ref/ConvolutionalCode) defined by a single *generator row* $g(D) \in \mathbb{F}_2[D]^n$ and realized in controllable canonical form.

    Note:
        As in [`ConvolutionalCode`](/ref/ConvolutionalCode), the least significant bit of each polynomial is the coefficient of $D^0$, unlike MATLAB's `poly2trellis`. For example, the encoder below is `poly2trellis(7, [171 133])`.

    Parameters:
        g_row: The generator row $g(D)$ of the encoder. Must be an $n$-vector whose entries are either [binary polynomials](/ref/BinaryPolynomial) or integers to be converted to the former. Must have a nonzero entry.

    **Tables:**

    - [Table of optimal low-rate convolutional codes.](/tables/convolutional-codes/#low-rate)

    Examples:
        Consider the low-rate convolutional encoder with $(n, k, \sigma) = (2, 1, 6)$ depicted below.

        <figure markdown>
        ![Convolutional encoder for low-rate (2, 1, 6) code.](/fig/cc_low_rate_2_1_6.svg)
        </figure>

        Its generator row is given by
        $$
            g(D) =
            \begin{bmatrix}
                D^6 + D^3 + D^2 + D + 1  &&  D^6 + D^5 + D^3 + D^2 + 1
            \end{bmatrix}.
        $$

            >>> code = komm.LowRateConvolutionalCode([0b1001111, 0b1101101])
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code = komm.LowRateConvolutionalCode([79, 109])
    """

    g_row: list[BinaryPolynomial]

    def __init__(self, g_row: npt.ArrayLike | Sequence[Any]) -> None:
        g_row = polynomial_values(g_row)
        g_row = validate_integer_array(g_row, low=0, ndim=1)
        if not np.any(g_row):
            raise ValueError("'g_row' must have a nonzero entry")
        self.g_row = [BinaryPolynomial(x) for x in g_row]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({fmt(self.g_row)})"

    @property
    def num_input_bits(self) -> int:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.num_input_bits
            1
        """
        return 1

    @property
    def num_output_bits(self) -> int:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.num_output_bits
            2
        """
        return len(self.g_row)

    @property
    def rate(self) -> float:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.rate
            0.5
        """
        return super().rate

    @property
    @cache
    def degree(self) -> int:
        r"""
        For a low-rate convolutional encoder realized in controllable canonical form, the degree $\sigma$ is the maximum degree of the polynomials in the generator row $g(D)$.

        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.degree
            6
        """
        return max(p.degree for p in self.g_row)

    @property
    @cache
    def generator_matrix(self) -> Array2D[np.object_]:
        r"""
        For a low-rate convolutional encoder, it is given by
        $$
            G(D) = \big[ ~ g(D) ~ \big].
        $$

        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> for row in code.generator_matrix:
            ...     print("[" + ", ".join(str(x) for x in row) + "]")
            [0b1001111/0b1, 0b1101101/0b1]
        """
        n, k = self.num_output_bits, self.num_input_bits
        G_mat = np.empty((k, n), dtype=object)
        for j in range(n):
            p = BinaryPolynomialFraction(self.g_row[j])
            G_mat[0, j] = p
        return G_mat

    @property
    @cache
    def constraint_lengths(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.constraint_lengths
            array([6])
        """
        return np.array([self.degree], dtype=int)

    @property
    def overall_constraint_length(self) -> int:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.overall_constraint_length
            6
        """
        return super().overall_constraint_length

    @property
    def memory_order(self) -> int:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.memory_order
            6
        """
        return super().memory_order

    @cache
    def state_space_representation(
        self,
    ) -> tuple[
        Array2D[np.integer],
        Array2D[np.integer],
        Array2D[np.integer],
        Array2D[np.integer],
    ]:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> A_mat, B_mat, C_mat, D_mat = code.state_space_representation()
            >>> A_mat
            array([[0, 1, 0, 0, 0, 0],
                   [0, 0, 1, 0, 0, 0],
                   [0, 0, 0, 1, 0, 0],
                   [0, 0, 0, 0, 1, 0],
                   [0, 0, 0, 0, 0, 1],
                   [0, 0, 0, 0, 0, 0]])
            >>> B_mat
            array([[1, 0, 0, 0, 0, 0]])
            >>> C_mat
            array([[1, 0],
                   [1, 1],
                   [1, 1],
                   [0, 0],
                   [0, 1],
                   [1, 1]])
            >>> D_mat
            array([[1, 1]])
        """
        σ = self.degree
        beta = np.array([p.coefficients(σ + 1) for p in self.g_row]).T
        A_mat = np.eye(σ, σ, k=1, dtype=int)
        B_mat = np.eye(1, σ, dtype=int)
        C_mat = beta[1:]
        D_mat = np.array([beta[0]])
        return A_mat, B_mat, C_mat, D_mat

    @cache
    def finite_state_machine(self) -> MealyMachine:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> fsm = code.finite_state_machine()
            >>> (fsm.input_cardinality, fsm.output_cardinality, fsm.num_states)
            (2, 4, 64)
        """
        return super().finite_state_machine()

    @cache
    def is_catastrophic(self) -> bool:
        """
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.is_catastrophic()
            False
        """
        return super().is_catastrophic()

    def path_weight_distribution(self, max_weight: int) -> Array2D[np.integer]:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> table = code.path_weight_distribution(16)
            >>> table.sum(axis=0)[10:]
            array([  11,    0,   38,    0,  193,    0, 1331])
            >>> (np.arange(len(table)) @ table)[10:]
            array([   36,     0,   211,     0,  1404,     0, 11633])
        """
        return super().path_weight_distribution(max_weight)

    @cache
    def free_distance(self) -> int:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.free_distance()
            10
        """
        return super().free_distance()

    def encode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.encode([1, 1, 1, 1])
            array([1, 1, 0, 1, 1, 0, 0, 1])
        """
        return super().encode(input)

    def encode_with_state(
        self,
        input: npt.ArrayLike,
        initial_state: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]]:
        r"""
        Examples:
            >>> code = komm.LowRateConvolutionalCode([0o117, 0o155])
            >>> code.encode_with_state([1, 1, 1, 1], [0, 0, 0, 0, 0, 0])
            (array([1, 1, 0, 1, 1, 0, 0, 1]), array([1, 1, 1, 1, 0, 0]))
            >>> code.encode_with_state([1, 1, 1, 1], [1, 1, 1, 1, 0, 0])
            (array([0, 1, 0, 0, 1, 1, 1, 1]), array([1, 1, 1, 1, 1, 1]))
        """
        return super().encode_with_state(input, initial_state)

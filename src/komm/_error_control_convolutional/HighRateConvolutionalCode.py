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


class HighRateConvolutionalCode(abc.ConvolutionalCode):
    r"""
    High-rate convolutional encoder. It is an $(n, n-1)$ systematic [convolutional encoder](/ref/ConvolutionalCode) defined by a single *check row* $h(D) \in \mathbb{F}_2[D]^n$ and realized in observable canonical form. By convention, the first $n - 1$ positions represent the information bits.

    Parameters:
        h_row: The check row $h(D)$ of the encoder. Must be an $n$-vector, with $n \geq 2$, whose entries are either [binary polynomials](/ref/BinaryPolynomial) or integers to be converted to the former. Its entries must satisfy $\gcd(h_0(D), \ldots, h_{n-1}(D)) = 1$, and its last entry $h_{n-1}(D)$ must have constant term $1$.

    **Tables:**

    - [Table of optimal high-rate convolutional codes.](/tables/convolutional-codes/#high-rate)

    Examples:
        Consider the high-rate convolutional encoder with $(n, k, \sigma) = (4, 3, 3)$ depicted below.

        <figure markdown>
        ![Convolutional encoder for high-rate (4, 3, 3) code.](/fig/cc_high_rate_4_3_3.svg)
        </figure>

        Its check row is given by
        $$
            h(D) =
            \begin{bmatrix}
                D^3 + D  &&  D^3 + D^2 + 1  &&  D^3 + D + 1  &&  D^3 + 1
            \end{bmatrix}.
        $$

            >>> code = komm.HighRateConvolutionalCode([0b1010, 0b1101, 0b1011, 0b1001])
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
    """

    h_row: list[BinaryPolynomial]

    def __init__(self, h_row: npt.ArrayLike | Sequence[Any]) -> None:
        h_row = polynomial_values(h_row)
        h_row = validate_integer_array(h_row, low=0, ndim=1)
        if not h_row.size >= 2:
            raise ValueError("'h_row' must have at least two entries")
        if not h_row[-1] % 2 == 1:
            raise ValueError("last entry of 'h_row' must have constant term 1")
        self.h_row = [BinaryPolynomial(x) for x in h_row]
        if not BinaryPolynomial.gcd(*self.h_row) == 1:
            raise ValueError("entries of 'h_row' must be coprime")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({fmt(self.h_row)})"

    @property
    def num_input_bits(self) -> int:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.num_input_bits
            3
        """
        return len(self.h_row) - 1

    @property
    def num_output_bits(self) -> int:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.num_output_bits
            4
        """
        return len(self.h_row)

    @property
    def rate(self) -> float:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.rate
            0.75
        """
        return super().rate

    @property
    @cache
    def degree(self) -> int:
        r"""
        For a high-rate convolutional encoder realized in observable canonical form, the degree $\sigma$ is the maximum degree of the polynomials in the check row $h(D)$.

        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.degree
            3
        """
        return max(p.degree for p in self.h_row)

    @property
    @cache
    def generator_matrix(self) -> Array2D[np.object_]:
        r"""
        For a high-rate convolutional encoder with check row
        $$
            h(D) =
            \begin{bmatrix}
                h_0(D)  &&  h_1(D)  &&  \cdots  &&  h_{n-1}(D)
            \end{bmatrix},
        $$
        the generator matrix is given by
        $$
            G(D) =
            \begin{bmatrix}
                1      & 0      & \cdots & 0      & h_0(D) / h_{n-1}(D)     \\\\[1ex]
                0      & 1      & \cdots & 0      & h_1(D) / h_{n-1}(D)     \\\\[1ex]
                \vdots & \vdots & \ddots & \vdots & \vdots                  \\\\[1ex]
                0      & 0      & \cdots & 1      & h_{n-2}(D) / h_{n-1}(D)
            \end{bmatrix}.
        $$

        Examples:
            If the check row is
            $$
                h(D) =
                \begin{bmatrix}
                    D^3 + D  &&  D^3 + D^2 + 1  &&  D^3 + D + 1  &&  D^3 + 1
                \end{bmatrix},
            $$
            then the generator matrix is
            $$
                G(D) =
                \begin{bmatrix}
                    1 & 0 & 0 & \frac{D^3 + D}{D^3 + 1} \\\\[1ex]
                    0 & 1 & 0 & \frac{D^3 + D^2 + 1}{D^3 + 1} \\\\[1ex]
                    0 & 0 & 1 & \frac{D^3 + D + 1}{D^3 + 1}
                \end{bmatrix}.
            $$

                >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
                >>> for row in code.generator_matrix:
                ...     print("[" + ", ".join(str(x).ljust(12) for x in row) + "]")
                [0b1/0b1     , 0b0/0b1     , 0b0/0b1     , 0b110/0b111 ]
                [0b0/0b1     , 0b1/0b1     , 0b0/0b1     , 0b1101/0b1001]
                [0b0/0b1     , 0b0/0b1     , 0b1/0b1     , 0b1011/0b1001]
        """
        n, k = self.num_output_bits, self.num_input_bits
        G_mat = np.empty((k, n), dtype=object)
        for i in range(n - 1):
            for j in range(n - 1):
                G_mat[i, j] = BinaryPolynomialFraction(int(i == j))
            G_mat[i, -1] = BinaryPolynomialFraction(self.h_row[i], self.h_row[-1])
        return G_mat

    @property
    @cache
    def constraint_lengths(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.constraint_lengths
            array([2, 3, 3])
        """
        ps = self.h_row[:-1]
        q = self.h_row[-1]
        gs = [BinaryPolynomial.gcd(p, q) for p in ps]
        nus = [max(p.degree, q.degree) - g.degree for p, g in zip(ps, gs)]
        return np.array(nus, dtype=int)

    @property
    def overall_constraint_length(self) -> int:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.overall_constraint_length
            8
        """
        return super().overall_constraint_length

    @property
    def memory_order(self) -> int:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.memory_order
            3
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
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> A_mat, B_mat, C_mat, D_mat = code.state_space_representation()
            >>> A_mat
            array([[0, 1, 0],
                   [0, 0, 1],
                   [1, 0, 0]])
            >>> B_mat
            array([[1, 0, 1],
                   [0, 1, 0],
                   [0, 0, 1]])
            >>> C_mat
            array([[0, 0, 0, 0],
                   [0, 0, 0, 0],
                   [0, 0, 0, 1]])
            >>> D_mat
            array([[1, 0, 0, 0],
                   [0, 1, 0, 1],
                   [0, 0, 1, 1]])
        """
        n, σ = self.num_output_bits, self.degree
        beta = np.array([p.coefficients(σ + 1) for p in self.h_row[:-1]])
        beta = np.fliplr(beta)
        alpha = np.array([self.h_row[-1].coefficients(σ + 1)])
        alpha = np.fliplr(alpha)
        A_mat = np.eye(σ, σ, k=1, dtype=int)
        C_mat = np.zeros((σ, n), dtype=int)
        if σ > 0:
            A_mat[-1, :] = alpha[0, :-1]
            C_mat[-1, -1] = 1
        B_mat = np.empty((n - 1, σ), dtype=int)
        for j in range(σ):
            B_mat[:, j] = beta[:, j] ^ (alpha[0, j] * beta[:, -1])
        D_mat = np.hstack([np.eye(n - 1, dtype=int), beta[:, -1:]])
        return A_mat, B_mat, C_mat, D_mat

    @cache
    def finite_state_machine(self) -> MealyMachine:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> fsm = code.finite_state_machine()
            >>> (fsm.input_cardinality, fsm.output_cardinality, fsm.num_states)
            (8, 16, 8)
        """
        return super().finite_state_machine()

    @cache
    def is_catastrophic(self) -> bool:
        """
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.is_catastrophic()
            False
        """
        return super().is_catastrophic()

    def path_weight_distribution(self, max_weight: int) -> Array2D[np.integer]:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> table = code.path_weight_distribution(7)
            >>> table.sum(axis=0)
            array([  0,   0,   0,   0,  10,  46, 202, 949])
            >>> np.arange(len(table)) @ table
            array([   0,    0,    0,    0,   30,  171,  904, 4962])
        """
        return super().path_weight_distribution(max_weight)

    @cache
    def free_distance(self) -> int:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.free_distance()
            4
        """
        return super().free_distance()

    def encode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.encode([1, 1, 1, 1, 1, 1])
            array([1, 1, 1, 0, 1, 1, 1, 0])
        """
        return super().encode(input)

    def encode_with_state(
        self,
        input: npt.ArrayLike,
        initial_state: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]]:
        r"""
        Examples:
            >>> code = komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11])
            >>> code.encode_with_state([1, 1, 1, 1, 1, 1], [0, 0, 0])
            (array([1, 1, 1, 0, 1, 1, 1, 0]), array([1, 0, 1]))
            >>> code.encode_with_state([1, 1, 1, 1, 1, 1], [1, 0, 1])
            (array([1, 1, 1, 1, 1, 1, 1, 0]), array([1, 1, 0]))
        """
        return super().encode_with_state(input, initial_state)

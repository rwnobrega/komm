from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import abc
from .._algebra.BinaryPolynomial import BinaryPolynomial
from .._algebra.BinaryPolynomialFraction import BinaryPolynomialFraction
from .._finite_state_machine.MealyMachine import MealyMachine
from .._util.decorators import cache
from .._util.format import format_list as fmt
from .._util.matrices import block_diagonal, polynomial_rank, polynomial_values
from .._util.validators import validate_integer_array
from ..types import Array1D, Array2D


class ConvolutionalCode(abc.ConvolutionalCode):
    r"""
    Binary convolutional encoder. It is characterized by a *matrix of feedforward polynomials* $P(D)$, of shape $k \times n$, and (optionally) by a *vector of feedback polynomials* $q(D)$, of length $k$. The parameters $k$ and $n$ are the number of input and output bits per block, respectively. In this class, the encoder is realized in controllable canonical form. For more details, see <cite>McE98</cite>, <cite>JZ15</cite>, <cite>LC04, Chs. 11, 12</cite>, and [EC Zoo: Convolutional code](https://errorcorrectionzoo.org/c/convolutional).

    Note:
        Unlike MATLAB's `poly2trellis`, where the leftmost bit of each polynomial is the coefficient of $D^0$, here it is the least significant bit. For example, `poly2trellis(7, [171 133])` corresponds to `ConvolutionalCode([[0o117, 0o155]])`. In general, each polynomial of row $i$ must be reversed within the width $K = \nu_i + 1$, where $\nu_i$ is the [constraint length](./#constraint_lengths) of the row, as in `BinaryPolynomial(g).reciprocal(width=K)`.

    Parameters:
        feedforward_polynomials: The matrix of feedforward polynomials $P(D)$, which is a $k \times n$ matrix whose entries are either [binary polynomials](/ref/BinaryPolynomial) or integers to be converted to the former. Must have full row rank.

        feedback_polynomials: The vector of feedback polynomials $q(D)$, which is a $k$-vector whose entries are either [binary polynomials](/ref/BinaryPolynomial) or integers to be converted to the former. Each entry $q_i(D)$ must have constant term $1$ and satisfy $\gcd(p_{i,0}(D), \ldots, p_{i,n-1}(D), q_i(D)) = 1$. The default value corresponds to no feedback, that is, $q_i(D) = 1$ for all $i \in [0 : k)$.

    Examples:
        1. Consider the encoder with parameters $(n, k, \sigma) = (3, 2, 7)$ depicted below.

            <figure markdown>
            ![Convolutional encoder with parameters (3, 2, 7).](/fig/cc_3_2_7.svg)
            </figure>

            Its matrix of feedforward polynomials is given by
            $$
                P(D) =
                \begin{bmatrix}
                    D^4 + D^3 + 1  &  D^4 + D^2 + D + 1  &  0 \\\\
                    0  &  D^3 + D  &  D^3 + D^2 + 1
                \end{bmatrix}.
            $$

                >>> code = komm.ConvolutionalCode(
                ...     feedforward_polynomials=[
                ...         [0b11001, 0b10111,      0],
                ...         [      0,  0b1010, 0b1101],
                ...     ],
                ... )
                >>> code = komm.ConvolutionalCode(
                ...     feedforward_polynomials=[[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]],
                ... )

        1. Consider the feedback encoder with parameters $(n, k, \sigma) = (2, 1, 4)$ depicted below.

            <figure markdown>
            ![Feedback convolutional encoder with parameters (2, 1, 4).](/fig/cc_2_1_4_fb.svg)
            </figure>

            Its matrix of feedforward polynomials is given by
            $$
                P(D) =
                \begin{bmatrix}
                    D^4 + D^2 + D + 1 && D^4 + D^3 + 1
                \end{bmatrix},
            $$
            and its vector of feedback polynomials is given by
            $$
                q(D) =
                \begin{bmatrix}
                    D^4 + D^2 + D + 1
                \end{bmatrix}.
            $$

                >>> code = komm.ConvolutionalCode(
                ...     feedforward_polynomials=[[0b10111, 0b11001]],
                ...     feedback_polynomials=[0b10111],
                ... )
                >>> code = komm.ConvolutionalCode(
                ...     feedforward_polynomials=[[0o27, 0o31]],
                ...     feedback_polynomials=[0o27],
                ... )

    """

    feedforward_polynomials: list[list[BinaryPolynomial]]
    feedback_polynomials: list[BinaryPolynomial]

    def __init__(
        self,
        feedforward_polynomials: npt.ArrayLike | Sequence[Any],
        feedback_polynomials: npt.ArrayLike | Sequence[Any] | None = None,
    ) -> None:
        feedforward_polynomials = polynomial_values(feedforward_polynomials)
        ff = validate_integer_array(feedforward_polynomials, low=0, ndim=2)
        if feedback_polynomials is None:
            feedback_polynomials = np.ones(ff.shape[0], dtype=int)
        feedback_polynomials = polynomial_values(feedback_polynomials)
        fb = validate_integer_array(feedback_polynomials, low=1, ndim=1)
        if fb.shape[0] != ff.shape[0]:
            raise ValueError("feedback and feedforward dimensions do not match")
        if not np.all(fb % 2 == 1):
            raise ValueError("'feedback_polynomials' must have constant term 1")
        if not polynomial_rank(ff) == ff.shape[0]:
            raise ValueError("'feedforward_polynomials' must have full row rank")
        self.feedforward_polynomials = [[BinaryPolynomial(p) for p in ps] for ps in ff]
        self.feedback_polynomials = [BinaryPolynomial(q) for q in fb]
        for ps, q in zip(self.feedforward_polynomials, self.feedback_polynomials):
            if not BinaryPolynomial.gcd(*ps, q) == 1:
                raise ValueError("feedback and feedforward rows must be coprime")

    def __repr__(self) -> str:
        args = f"feedforward_polynomials={fmt(map(fmt, self.feedforward_polynomials))}"
        if not np.all([q == 1 for q in self.feedback_polynomials]):
            args += f", feedback_polynomials={fmt(self.feedback_polynomials)}"
        return f"{self.__class__.__name__}({args})"

    @property
    def num_input_bits(self) -> int:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> code.num_input_bits
            2
        """
        return len(self.feedforward_polynomials)

    @property
    def num_output_bits(self) -> int:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> code.num_output_bits
            3
        """
        return len(self.feedforward_polynomials[0])

    @property
    def rate(self) -> float:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> code.rate  # doctest: +FLOAT_CMP
            0.6666666666666666
        """
        return super().rate

    @property
    def degree(self) -> int:
        r"""
        For a convolutional encoder realized in controllable canonical form, the degree $\sigma$ is equal to the overall constraint length $\nu$.

        Examples:
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> code.degree
            7
        """
        return self.overall_constraint_length

    @property
    @cache
    def generator_matrix(self) -> Array2D[np.object_]:
        r"""
        For a convolutional encoder with matrix of feedforward polynomials
        $$
            P(D) =
            \begin{bmatrix}
                p_{0,0}(D)   & p_{0,1}(D)   & \cdots & p_{0,n-1}(D)   \\\\
                p_{1,0}(D)   & p_{1,1}(D)   & \cdots & p_{1,n-1}(D)   \\\\
                \vdots       & \vdots       & \ddots & \vdots         \\\\
                p_{k-1,0}(D) & p_{k-1,1}(D) & \cdots & p_{k-1,n-1}(D)
            \end{bmatrix},
        $$
        and vector of feedback polynomials
        $$
            q(D) =
            \begin{bmatrix}
                q_0(D)     \\\\
                q_1(D)     \\\\
                \vdots     \\\\
                q_{k-1}(D)
            \end{bmatrix},
        $$
        the generator matrix is given by
        $$
            G(D) =
            \begin{bmatrix}
                p_{0,0}(D)/q_0(D)       & p_{0,1}(D)/q_0(D)       & \cdots & p_{0,n-1}(D)/q_0(D)       \\\\
                p_{1,0}(D)/q_1(D)       & p_{1,1}(D)/q_1(D)       & \cdots & p_{1,n-1}(D)/q_1(D)       \\\\
                \vdots                  & \vdots                  & \ddots & \vdots                    \\\\
                p_{k-1,0}(D)/q_{k-1}(D) & p_{k-1,1}(D)/q_{k-1}(D) & \cdots & p_{k-1,n-1}(D)/q_{k-1}(D)
            \end{bmatrix}.
        $$

        Examples:
            If matrix of feedforward polynomials is
            $$
                P(D) =
                \begin{bmatrix}
                    D^4 + D^2 + D + 1 && D^4 + D^3 + 1
                \end{bmatrix}
            $$
            and vector of feedback polynomials is
            $$
                q(D) =
                \begin{bmatrix}
                    D^4 + D^2 + D + 1
                \end{bmatrix},
            $$
            then the generator matrix is given by
            $$
                G(D) =
                \begin{bmatrix}
                    1 & \frac{D^4 + D^3 + 1}{D^4 + D^2 + D + 1}
                \end{bmatrix}.
            $$

                >>> code = komm.ConvolutionalCode([[0o27, 0o31]], [0o27])
                >>> for row in code.generator_matrix:
                ...     print("[" + ", ".join(str(x) for x in row) + "]")
                [0b1/0b1, 0b11001/0b10111]
        """
        n, k = self.num_output_bits, self.num_input_bits
        G_mat = np.empty((k, n), dtype=object)
        for i, j in product(range(k), range(n)):
            p = BinaryPolynomialFraction(self.feedforward_polynomials[i][j])
            q = BinaryPolynomialFraction(self.feedback_polynomials[i])
            G_mat[i, j] = p / q
        return G_mat

    @property
    @cache
    def constraint_lengths(self) -> Array1D[np.integer]:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> code.constraint_lengths
            array([4, 3])
        """
        nus = np.empty(self.num_input_bits, dtype=int)
        for i in range(self.num_input_bits):
            ps = self.feedforward_polynomials[i]
            q = self.feedback_polynomials[i]
            nus[i] = max(np.amax([p.degree for p in ps]), q.degree)
        return nus

    @property
    def overall_constraint_length(self) -> int:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> code.overall_constraint_length
            7
        """
        return super().overall_constraint_length

    @property
    def memory_order(self) -> int:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> code.memory_order
            4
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
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> A_mat, B_mat, C_mat, D_mat = code.state_space_representation()
            >>> A_mat
            array([[0, 1, 0, 0, 0, 0, 0],
                   [0, 0, 1, 0, 0, 0, 0],
                   [0, 0, 0, 1, 0, 0, 0],
                   [0, 0, 0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0, 1, 0],
                   [0, 0, 0, 0, 0, 0, 1],
                   [0, 0, 0, 0, 0, 0, 0]])
            >>> B_mat
            array([[1, 0, 0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 1, 0, 0]])
            >>> C_mat
            array([[0, 1, 0],
                   [0, 1, 0],
                   [1, 0, 0],
                   [1, 1, 0],
                   [0, 1, 0],
                   [0, 0, 1],
                   [0, 1, 1]])
            >>> D_mat
            array([[1, 1, 0],
                   [0, 0, 1]])

            >>> code = komm.ConvolutionalCode([[0o27, 0o31]], [0o27])
            >>> A_mat, B_mat, C_mat, D_mat = code.state_space_representation()
            >>> A_mat
            array([[1, 1, 0, 0],
                   [1, 0, 1, 0],
                   [0, 0, 0, 1],
                   [1, 0, 0, 0]])
            >>> B_mat
            array([[1, 0, 0, 0]])
            >>> C_mat
            array([[0, 1],
                   [0, 1],
                   [0, 1],
                   [0, 0]])
            >>> D_mat
            array([[1, 1]])
        """
        betas = [
            np.array([p.coefficients(nu + 1) for p in ps]).T
            for nu, ps in zip(self.constraint_lengths, self.feedforward_polynomials)
        ]

        alphas = [
            q.coefficients(nu + 1)[:, np.newaxis]
            for nu, q in zip(self.constraint_lengths, self.feedback_polynomials)
        ]

        A_blocks: list[npt.NDArray[np.integer]] = []
        B_blocks: list[npt.NDArray[np.integer]] = []
        C_blocks: list[npt.NDArray[np.integer]] = []
        D_blocks: list[npt.NDArray[np.integer]] = []

        for alpha, beta, nu in zip(alphas, betas, self.constraint_lengths):
            nu = int(nu)  # FIXME: Why `np.eye` does not accept `np.integer`?
            if nu == 0:
                A_blocks.append(np.zeros((0, 0), dtype=int))
            else:
                A_blocks.append(np.hstack([alpha[1:], np.eye(nu, nu - 1, dtype=int)]))
            B_blocks.append(np.eye(1, nu, dtype=int))
            C_blocks.append(beta[1:] ^ (alpha[1:] * beta[0]))
            D_blocks.append(beta[0])

        A_mat = block_diagonal(A_blocks)
        B_mat = block_diagonal(B_blocks)
        C_mat = np.vstack(C_blocks)
        D_mat = np.vstack(D_blocks)

        return A_mat, B_mat, C_mat, D_mat

    @cache
    def finite_state_machine(self) -> MealyMachine:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0b111, 0b101]])
            >>> code.finite_state_machine()
            MealyMachine(transitions=[[0, 1], [2, 3], [0, 1], [2, 3]],
                         outputs=[[0, 3], [1, 2], [3, 0], [2, 1]])
        """
        return super().finite_state_machine()

    @cache
    def is_catastrophic(self) -> bool:
        """
        Examples:
            >>> code = komm.ConvolutionalCode([[0b111, 0b101]])
            >>> code.is_catastrophic()
            False

            >>> code = komm.ConvolutionalCode([[0b11, 0b101]])
            >>> code.is_catastrophic()
            True
        """
        return super().is_catastrophic()

    def path_weight_distribution(self, max_weight: int) -> Array2D[np.integer]:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0o7, 0o5]])
            >>> table = code.path_weight_distribution(8)
            >>> table
            array([[0, 0, 0, 0, 0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0, 1, 0, 0, 0],
                   [0, 0, 0, 0, 0, 0, 2, 0, 0],
                   [0, 0, 0, 0, 0, 0, 0, 4, 0],
                   [0, 0, 0, 0, 0, 0, 0, 0, 8]])
            >>> table.sum(axis=0)
            array([0, 0, 0, 0, 0, 1, 2, 4, 8])
            >>> np.arange(len(table)) @ table
            array([ 0,  0,  0,  0,  0,  1,  4, 12, 32])
        """
        return super().path_weight_distribution(max_weight)

    @cache
    def free_distance(self) -> int:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]])
            >>> code.free_distance()
            5

            >>> code = komm.ConvolutionalCode([[0b11, 0b101]])  # Catastrophic
            >>> code.free_distance()
            4
        """
        return super().free_distance()

    def encode(self, input: npt.ArrayLike) -> npt.NDArray[np.integer]:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0b111, 0b101]])
            >>> code.encode([1, 1, 1, 1])
            array([1, 1, 0, 1, 1, 0, 1, 0])
            >>> code.encode([[1, 1, 1, 1], [1, 0, 0, 0]])
            array([[1, 1, 0, 1, 1, 0, 1, 0],
                   [1, 1, 1, 0, 1, 1, 0, 0]])
        """
        return super().encode(input)

    def encode_with_state(
        self,
        input: npt.ArrayLike,
        initial_state: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]]:
        r"""
        Examples:
            >>> code = komm.ConvolutionalCode([[0b111, 0b101]])
            >>> code.encode_with_state([1, 1, 1, 1], [0, 0])
            (array([1, 1, 0, 1, 1, 0, 1, 0]), array([1, 1]))
            >>> code.encode_with_state([1, 1, 1, 1], [1, 1])
            (array([1, 0, 1, 0, 1, 0, 1, 0]), array([1, 1]))
        """
        return super().encode_with_state(input, initial_state)

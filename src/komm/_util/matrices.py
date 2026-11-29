from collections.abc import Sequence
from math import prod
from typing import Any, SupportsIndex

import numpy as np
import numpy.typing as npt

from .._algebra.BinaryPolynomial import BinaryPolynomial
from ..types import Array1D, Array2D
from .progress import tqdm_iter
from .validators import validate_nonnegative_integer


def _float_matmul(x: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.floating]:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    # One float product: BLAS, exact below 2^53.
    rows = x.reshape(prod(x.shape[:-1]), x.shape[-1])
    return (rows @ y).reshape(*x.shape[:-1], y.shape[-1])


def matmul(x: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.integer]:
    r"""
    Multiplies two matrices in $\ZZ_2$. The first factor may have extra leading dimensions, which are kept in the product.

    Parameters:
        x: The first factor. Its elements must be `0` or `1`.
        y: The second factor. Its elements must be `0` or `1`. Must be a 2D-array.

    Returns:
        product: The product of the factors.

    Examples:
        >>> matmul([[1, 1, 0], [0, 1, 1]], [[1, 0], [1, 1], [0, 1]])
        array([[0, 1],
               [1, 0]])
    """
    return _float_matmul(x, y).astype(int) & 1


def matrix_power(matrix: npt.ArrayLike, exponent: SupportsIndex) -> Array2D[np.integer]:
    r"""
    Raises a square matrix to a nonnegative integer power in $\ZZ_2$.

    Parameters:
        matrix: The matrix. Its elements must be `0` or `1`. Must be a square 2D-array.
        exponent: The exponent. Must be a nonnegative integer.

    Returns:
        power: The matrix raised to the given power.

    Examples:
        >>> matrix_power([[1, 1], [1, 0]], 2)
        array([[0, 1],
               [1, 1]])
        >>> matrix_power([[1, 1], [1, 0]], 3)
        array([[1, 0],
               [0, 1]])
    """
    matrix = np.asarray(matrix, dtype=int)
    exponent = validate_nonnegative_integer(exponent)
    power = np.eye(matrix.shape[0], dtype=int)
    while exponent > 0:  # Square and multiply
        if exponent & 1:
            power = matmul(power, matrix)
        matrix = matmul(matrix, matrix)
        exponent >>= 1
    return power


def boolean_matmul(x: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    r"""
    Multiplies two Boolean matrices, with OR as addition and AND as multiplication. The first factor may have extra leading dimensions, which are kept in the product.

    Parameters:
        x: The first factor. Its elements must be `0` or `1`.
        y: The second factor. Its elements must be `0` or `1`. Must be a 2D-array.

    Returns:
        product: The product of the factors.

    Examples:
        >>> boolean_matmul([[1, 1, 0], [0, 1, 1]], [[1, 0], [1, 0], [0, 0]])
        array([[ True, False],
               [ True, False]])
    """
    return _float_matmul(x, y) > 0


def rref(matrix: npt.ArrayLike) -> Array2D[np.integer]:
    r"""
    Computes the row-reduced echelon form of a matrix in $\ZZ_2$.

    Parameters:
        matrix: The matrix to reduce. Its elements must be `0` or `1`.

    Returns:
        reduced: The row-reduced echelon form of the matrix.

    Examples:
        >>> rref([[1, 1, 1], [1, 1, 0], [0, 0, 1]])
        array([[1, 1, 0],
               [0, 0, 1],
               [0, 0, 0]])
    """
    reduced = np.asarray(matrix, dtype=bool).copy()
    n_rows, n_cols = reduced.shape
    r = 0
    cols = range(n_cols)
    if reduced.size > 2**20:  # Small matrices finish before the bar shows
        cols = tqdm_iter(cols, "Row-reducing matrix", unit="col")
    for c in cols:
        if r == n_rows:
            break
        # Find a pivot in column c
        p = r + int(np.argmax(reduced[r:, c]))
        if not reduced[p, c]:
            continue
        # Swap rows
        if p != r:
            reduced[[r, p]] = reduced[[p, r]]
        # Subtract the row from others
        others = np.flatnonzero(reduced[:, c])
        reduced[others[others != r]] ^= reduced[r]
        r += 1
    return reduced.astype(int)


def xrref(
    matrix: npt.ArrayLike,
) -> tuple[Array2D[np.integer], Array2D[np.integer], Array1D[np.integer]]:
    r"""
    Computes the row-reduced echelon form of a matrix in $\ZZ_2$. Returns the row transformation matrix, the reduced matrix, and the pivot indices. The relation between the input matrix `matrix` and the reduced matrix `reduced` is given by the equation `reduced = row_transform @ matrix`.

    Parameters:
        matrix: The matrix to reduce. Its elements must be `0` or `1`.

    Returns:
        row_transform: The row transformation matrix.
        reduced: The row-reduced echelon form of the matrix.
        pivots: The pivot indices.

    Examples:
        >>> matrix = [[1, 1, 1], [1, 1, 0], [0, 0, 1]]
        >>> row_transform, reduced, pivots = xrref(matrix)
        >>> row_transform
        array([[0, 1, 0],
               [0, 0, 1],
               [1, 1, 1]])
        >>> reduced
        array([[1, 1, 0],
               [0, 0, 1],
               [0, 0, 0]])
        >>> pivots
        array([0, 2])
        >>> np.array_equal((row_transform @ matrix) % 2, reduced)
        True
    """
    matrix = np.asarray(matrix, dtype=int)
    n_rows, n_cols = matrix.shape
    eye = np.eye(n_rows, dtype=int)
    augmented = np.concatenate((matrix, eye), axis=1)
    augmented_rref = rref(augmented)

    reduced = augmented_rref[:, :n_cols]
    row_transform = augmented_rref[:, n_cols:]

    pivots: list[int] = []
    for j, col in enumerate(reduced.T):
        if len(pivots) >= n_rows:
            break
        if np.array_equal(col, eye[len(pivots)]):
            pivots.append(j)

    return row_transform, reduced, np.array(pivots, dtype=int)


def rank(matrix: npt.ArrayLike) -> int:
    r"""
    Computes the rank of a matrix in $\ZZ_2$.

    Parameters:
        matrix: The matrix. Its elements must be `0` or `1`.

    Returns:
        rank: The rank of the matrix.

    Examples:
        >>> rank([[1, 1, 1], [1, 1, 0], [0, 0, 1]])
        2
    """
    reduced = rref(matrix)
    return int(np.count_nonzero(reduced.any(axis=1)))


def row_span(matrix: npt.ArrayLike) -> Array2D[np.integer]:
    r"""
    Lists all XOR combinations of the rows of a matrix. Row $i$ of the output is the XOR of the rows selected by the binary expansion of $i$ (LSB-first). For a matrix in $\ZZ_2$, these are all the vectors in its row space.

    Parameters:
        matrix: The matrix. Its elements must be nonnegative integers. Must be a 2D-array.

    Returns:
        span: The $2^r \times c$ matrix of combinations, where $r \times c$ is the shape of the input.

    Examples:
        >>> row_span([[1, 1, 0], [0, 1, 1]])
        array([[0, 0, 0],
               [1, 1, 0],
               [0, 1, 1],
               [1, 0, 1]])
    """
    matrix = np.asarray(matrix)
    span = np.zeros((2 ** matrix.shape[0], matrix.shape[1]), dtype=matrix.dtype)
    for j, row in enumerate(matrix):
        span[2**j : 2 ** (j + 1)] = span[: 2**j] ^ row
    return span


def trellis_oriented_form(matrix: npt.ArrayLike) -> Array2D[np.integer]:
    r"""
    Computes a trellis-oriented form of a matrix in $\ZZ_2$. A matrix is in trellis-oriented form if its rows are linearly independent, no two rows have their leading one in the same column, and no two rows have their trailing one in the same column. The result has the same row space as the input.

    Parameters:
        matrix: The matrix. Its elements must be `0` or `1`.

    Returns:
        tof: A trellis-oriented form of the matrix.

    Examples:
        >>> trellis_oriented_form([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1]])
        array([[1, 1, 0, 0],
               [0, 1, 1, 0],
               [0, 0, 1, 1]])

        >>> trellis_oriented_form([[1, 1, 0], [0, 1, 1], [1, 0, 1]])
        array([[1, 1, 0],
               [0, 1, 1]])
    """
    # See [LC04, Sec. 9.2]
    tof = rref(matrix).astype(bool)
    tof = tof[tof.any(axis=1)]
    n_cols = tof.shape[1]
    trailing = n_cols - 1 - np.argmax(tof[:, ::-1], axis=1)
    for c in reversed(range(n_cols)):
        rows = np.flatnonzero(trailing == c)
        if rows.size < 2:
            continue
        # Last row has the largest leading one
        others = rows[:-1]
        tof[others] ^= tof[rows[-1]]
        trailing[others] = n_cols - 1 - np.argmax(tof[others, ::-1], axis=1)
    return tof.astype(int)


def pseudo_inverse(matrix: npt.ArrayLike) -> Array2D[np.integer]:
    r"""
    Computes a pseudo inverse of a matrix in $\ZZ_2$.

    Parameters:
        matrix: The matrix. Its elements must be `0` or `1`.

    Returns:
        p_inverse: A pseudo inverse of the matrix.

    Examples:
        >>> matrix = [[1, 0, 1], [1, 1, 1]]
        >>> p_inverse = pseudo_inverse(matrix)
        >>> p_inverse
        array([[1, 0],
               [1, 1],
               [0, 0]])
        >>> (matrix @ p_inverse) % 2
        array([[1, 0],
               [0, 1]])

        >>> matrix = [[1, 1, 1], [1, 1, 0], [0, 0, 1]]
        >>> p_inverse = pseudo_inverse(matrix)
        >>> p_inverse
        array([[0, 1, 0],
               [0, 0, 0],
               [0, 0, 1]])
        >>> np.array_equal((matrix @ p_inverse @ matrix) % 2, matrix)
        True
        >>> np.array_equal((p_inverse @ matrix @ p_inverse) % 2, p_inverse)
        True
    """
    row_transform, reduced, pivots = xrref(matrix)
    p_inverse = np.zeros_like(reduced.T)
    p_inverse[pivots] = row_transform[: pivots.size]
    return p_inverse


def null_matrix(matrix: npt.ArrayLike) -> Array2D[np.integer]:
    r"""
    Computes a null matrix of a matrix in $\ZZ_2$.
    """
    _, reduced, pivots = xrref(matrix)
    n_cols = reduced.shape[1]
    n_pivots = pivots.size
    null = np.empty((n_cols - n_pivots, n_cols), dtype=int)
    not_pivots = np.setdiff1d(range(n_cols), pivots)
    null[:, not_pivots] = np.eye(n_cols - n_pivots, dtype=int)
    null[:, pivots] = reduced[:n_pivots, not_pivots].T
    return null


def solution_set(
    matrix: npt.ArrayLike, vector: npt.ArrayLike
) -> tuple[Array1D[np.integer], Array2D[np.integer]]:
    r"""
    Solves the linear system $x A = b$ in $\ZZ_2$.

    Parameters:
        matrix: The matrix $A$. Its elements must be `0` or `1`.
        vector: The vector $b$. Its elements must be `0` or `1`.

    Returns:
        particular: A solution $x_0$ of the system.
        kernel: A left null matrix of $A$, whose rows span $\{ x : x A = 0 \}$.

    Together they describe every solution: $\{ x : x A = b \} = x_0 + \mathrm{span}(\text{kernel})$.

    Raises:
        ValueError: If the system has no solution.

    Examples:
        >>> matrix = [[1, 0, 1], [1, 1, 1]]
        >>> particular, kernel = solution_set(matrix, [0, 1, 0])
        >>> particular
        array([1, 1])
        >>> kernel
        array([], shape=(0, 2), dtype=int64)
        >>> (particular @ matrix) % 2
        array([0, 1, 0])

        >>> matrix = [[1, 1], [1, 1]]
        >>> solution_set(matrix, [1, 1])
        (array([1, 0]), array([[1, 1]]))
        >>> solution_set(matrix, [1, 0])
        Traceback (most recent call last):
        ...
        ValueError: system has no solution
    """
    matrix = np.asarray(matrix)
    n = len(matrix)
    # One row per equation: [A^T | b]
    reduced = rref(np.column_stack((matrix.T, vector)))
    reduced = reduced[reduced.any(axis=1)]
    pivots = np.argmax(reduced, axis=1)
    if not np.all(pivots < n):  # No row reads 0 = 1
        raise ValueError("system has no solution")
    free = np.delete(np.arange(n), pivots)
    particular = np.zeros(n, dtype=int)  # Free unknowns at zero
    particular[pivots] = reduced[:, n]
    kernel = np.eye(n, dtype=int)[free]  # One free unknown at one
    kernel[:, pivots] = reduced[:, free].T
    return particular, kernel


def block_diagonal(arrays: Sequence[npt.ArrayLike]) -> Array2D[Any]:
    arrays_np = [np.asarray(a) for a in arrays]
    total_rows = sum(a.shape[0] for a in arrays_np)
    total_cols = sum(a.shape[1] for a in arrays_np)
    result = np.zeros((total_rows, total_cols), dtype=arrays_np[0].dtype)
    r_off, c_off = 0, 0
    for a in arrays_np:
        r, c = a.shape
        result[r_off : r_off + r, c_off : c_off + c] = a
        r_off += r
        c_off += c
    return result


def polynomial_values(value: npt.ArrayLike | Sequence[Any]) -> npt.NDArray[Any]:
    # Binary polynomials become their integer values
    array = np.asarray(value)
    if array.dtype != object:
        return array
    values = [x.value if isinstance(x, BinaryPolynomial) else x for x in array.flat]
    return np.array(values).reshape(array.shape)


def polynomial_rank(matrix: npt.ArrayLike) -> int:
    r"""
    Computes the rank of a matrix over $\ZZ_2[D]$.

    Parameters:
        matrix: The matrix. Its elements must be [binary polynomials](/ref/BinaryPolynomial) or integers to be converted to the former.

    Returns:
        rank: The rank of the matrix.

    Examples:
        >>> polynomial_rank([[0b11, 0b1], [0b110, 0b10]])
        1
    """
    # Fraction-free elimination
    rows = [[BinaryPolynomial(a) for a in row] for row in np.array(matrix, dtype=int)]
    rank = 0
    for j in range(len(rows[0]) if rows else 0):
        pivot = next((row for row in rows if row[j] != 0), None)
        if pivot is None:
            continue
        rows.remove(pivot)
        rows = [[pivot[j] * a + row[j] * b for a, b in zip(row, pivot)] for row in rows]
        rank += 1
    return rank


def invariant_factors(matrix: npt.ArrayLike) -> list[BinaryPolynomial]:
    r"""
    Computes the invariant factors of a matrix over $\ZZ_2[D]$.

    Parameters:
        matrix: The matrix. Its elements must be [binary polynomials](/ref/BinaryPolynomial) or integers to be converted to the former.

    Returns:
        factors: The invariant factors of the matrix.

    Examples:
        >>> invariant_factors([[0b1, 0b111, 0b101, 0b11], [0b10, 0b111, 0b100, 0b1]])
        [BinaryPolynomial(0b1), BinaryPolynomial(0b111)]
    """
    # See [McE98, Appendix B, p. 1128]
    BP = BinaryPolynomial
    matrix = np.array(matrix, dtype=int)
    k, n = matrix.shape
    if k > n:
        raise ValueError("number of rows cannot exceed number of columns")
    if np.all(matrix == 0):
        return []

    while True:
        # E1: Find entry of least size and move it to position (0,0)
        _, i0, j0 = min(
            (BP(a).degree, i, j) for (i, j), a in np.ndenumerate(matrix) if a != 0
        )
        matrix[[0, i0], :] = matrix[[i0, 0], :]
        matrix[:, [0, j0]] = matrix[:, [j0, 0]]
        a0 = BP(matrix[0, 0])

        # E2: Reduce first row and column modulo a0
        for j in range(1, n):
            q = BP(matrix[0, j]) // a0
            for i in range(k):
                matrix[i, j] = BP(matrix[i, j]) - q * BP(matrix[i, 0])
        for i in range(1, k):
            q = BP(matrix[i, 0]) // a0
            for j in range(n):
                matrix[i, j] = BP(matrix[i, j]) - q * BP(matrix[0, j])
        if np.any(matrix[0, 1:]) or np.any(matrix[1:, 0]):
            continue  # Remainders are smaller than a0

        # E3: Make a0 divide the remaining entries
        rows = [i for (i, _), a in np.ndenumerate(matrix[1:, 1:]) if BP(a) % a0 != 0]
        if not rows:
            return [a0] + invariant_factors(matrix[1:, 1:])
        matrix[0, :] ^= matrix[rows[0] + 1, :]

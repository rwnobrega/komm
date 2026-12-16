from .._algebra.BinaryPolynomial import BinaryPolynomial, default_primitive_polynomial
from .._util.validators import validate_integer
from .LFSRSequence import LFSRSequence


class MaximumLengthSequence(LFSRSequence):
    r"""
    Maximum-length sequence (MLS). It is an [LFSR sequence](/ref/LFSRSequence) whose feedback polynomial $p(X)$ is primitive. If $p(X)$ has degree $n$, then the sequence has length $L = 2^n - 1$, the maximum possible.

    Maximum-length sequences have the following properties:

    1. *Balance:* In bit format, the sequence has $2^{n - 1}$ ones and $2^{n - 1} - 1$ zeros.

    2. *Autocorrelation:* The cyclic autocorrelation of the sequence satisfies
    $$
        \tilde{R}[\ell] =
        \begin{cases}
            L, & \ell = 0, \, \pm L, \, \pm 2L, \ldots, \\\\
            -1, & \text{otherwise}.
        \end{cases}
    $$

    3. *Shift-and-add:* In bit format, the modulo-$2$ sum of two distinct cyclic shifts of the sequence is another cyclic shift of it.

    For more details, see [Wikipedia: Maximum-length sequence](https://en.wikipedia.org/wiki/Maximum_length_sequence).

    Of all primitive polynomials of degree $n$, this class takes the one in [the list of default primitive polynomials](/tables/primitive-polynomials).

    Notes:
        - These sequences are also called *m-sequences*.
        - Different start states yield cyclic shifts of the same sequence.
        - The cyclic shifts of the sequence, together with the all-zero word, form a code equivalent to the [simplex code](/ref/SimplexCode) with parameter $\mu = n$.

    Parameters:
        degree: The degree $n$ of the feedback polynomial. Only degrees in the range $[1 : 24]$ are implemented.

        start_state_polynomial: The start state polynomial of the LFSR, specified either as a [binary polynomial](/ref/BinaryPolynomial) or as an integer to be converted to the former. Must be nonzero and have degree less than $n$. The default value is `0b1`.

    Examples:
        >>> mls = komm.MaximumLengthSequence(degree=4)
        >>> mls.feedback_polynomial
        BinaryPolynomial(0b10011)
        >>> mls.bit_sequence
        array([0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1])
        >>> mls.cyclic_autocorrelation()
        array([15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1])
    """

    def __init__(
        self, degree: int, start_state_polynomial: BinaryPolynomial | int = 0b1
    ) -> None:
        self.degree = validate_integer(degree)
        super().__init__(
            feedback_polynomial=default_primitive_polynomial(self.degree),
            start_state_polynomial=start_state_polynomial,
        )

    def __repr__(self) -> str:
        args = (
            f"degree={self.degree}, "
            f"start_state_polynomial={self.start_state_polynomial}"
        )
        return f"{self.__class__.__name__}({args})"

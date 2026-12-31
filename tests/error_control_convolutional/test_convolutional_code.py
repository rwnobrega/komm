from collections import Counter

import numpy as np
import pytest

import komm
from komm._util.matrices import polynomial_rank


def test_convolutional_code_basic():
    # [LC04, pp. 454–456]
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b1101, 0b1111]],
    )
    assert (code.num_output_bits, code.num_input_bits) == (2, 1)
    np.testing.assert_equal(code.constraint_lengths, [3])
    np.testing.assert_equal(code.memory_order, 3)
    np.testing.assert_equal(code.degree, 3)

    # [LC04, pp. 456–458]
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b11, 0b10, 0b11], [0b10, 0b1, 0b1]],
    )
    assert (code.num_output_bits, code.num_input_bits) == (3, 2)
    np.testing.assert_equal(code.constraint_lengths, [1, 1])
    np.testing.assert_equal(code.memory_order, 1)
    np.testing.assert_equal(code.degree, 2)

    # [RL09, p. 154]
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b111, 0b101]],
    )
    assert (code.num_output_bits, code.num_input_bits) == (2, 1)
    np.testing.assert_equal(code.constraint_lengths, [2])
    np.testing.assert_equal(code.memory_order, 2)
    np.testing.assert_equal(code.degree, 2)

    # Ibid.
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b111, 0b101]],
        feedback_polynomials=[0b111],
    )
    assert (code.num_output_bits, code.num_input_bits) == (2, 1)
    np.testing.assert_equal(code.constraint_lengths, [2])
    np.testing.assert_equal(code.memory_order, 2)
    np.testing.assert_equal(code.degree, 2)


def test_convolutional_code_repr():
    code = komm.ConvolutionalCode([[0b111, 0b101], [0b11, 0b1]], [0b111, 0b11])
    args = "feedforward_polynomials=[[0b111, 0b101], [0b11, 0b1]]"
    args += ", feedback_polynomials=[0b111, 0b11]"
    assert repr(code) == f"ConvolutionalCode({args})"


def test_convolutional_code_encode_books():
    # [Abr10, p. 307]
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b111, 0b101]],
    )
    np.testing.assert_equal(
        code.encode([1, 0, 1, 1, 1, 0, 1, 1, 0, 0]),
        [1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1],
    )

    # [LC04, pp. 454–456]
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b1101, 0b1111]],
    )
    np.testing.assert_equal(
        code.encode([1, 0, 1, 1, 1, 0, 0, 0]),
        [1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1],
    )

    # [LC04, pp. 456–458]
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b11, 0b10, 0b11], [0b10, 0b1, 0b1]],
    )
    np.testing.assert_equal(
        code.encode([1, 1, 0, 1, 1, 0, 0, 0]),
        [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    )

    # [RL09, p. 154]
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b111, 0b101]],
    )
    np.testing.assert_equal(
        code.encode([1, 0, 0, 0]),
        [1, 1, 1, 0, 1, 1, 0, 0],
    )

    # Ibid.
    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b111, 0b101]],
        feedback_polynomials=[0b111],
    )
    np.testing.assert_equal(
        code.encode([1, 1, 1, 0]),
        [1, 1, 1, 0, 1, 1, 0, 0],
    )


@pytest.mark.parametrize(
    "feedforward_polynomials, feedback_polynomials, message, codeword",
    [
        # fmt: off
        (
            [[0o7, 0o5]],
            None,
            komm.to_binary(0xCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 200),
            komm.to_binary(0xBE84A1FACDF49B0D258444495561C0D11F496CD12589847E89BDCE6CE5555B0039B0E5589B37E56CEBE5612BD2BDF7DC0000, 400),
        ),
        (
            [[0o117, 0o155]],
            None,
            komm.to_binary(0xCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 200),
            komm.to_binary(0x3925A704C66355EB62F33DE3C4512D01A6D681376CCEC5F7FB8091BA4FF29B35456641CF63217AB7FD748A0560B5D4DC0000, 400),
        ),
        (
            [[0o31, 0o27, 0o00], [0o00, 0o12, 0o15]],
            None,
            komm.to_binary(0xCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 200),
            komm.to_binary(0x6C889449F6801E93DAF4E498CCF75404897D7459CE571F1581A4D05B2011986C0C8501D4000, 300),
        ),
        (
            [[0o27, 0o31]],
            [0o27],
            komm.to_binary(0xCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 200),
            komm.to_binary(0x525114C160C91F2AC5511933F5D6EA2ECEB9F48CC779F998D9D86A762D57DF2A23DAA7551F298D762D85D6E70E526B2C0000, 400),
        ),
        # fmt: on
    ],
)
def test_convolutional_code_encode_matlab(
    feedforward_polynomials, feedback_polynomials, message, codeword
):
    code = komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)
    np.testing.assert_equal(code.encode(message), codeword)


def test_convolutional_code_state_space_representation():
    code = komm.ConvolutionalCode(feedforward_polynomials=[[0b111, 0b101]])
    A_mat, B_mat, C_mat, D_mat = code.state_space_representation()
    np.testing.assert_equal(A_mat, [[0, 1], [0, 0]])
    np.testing.assert_equal(B_mat, [[1, 0]])
    np.testing.assert_equal(C_mat, [[1, 0], [1, 1]])
    np.testing.assert_equal(D_mat, [[1, 1]])

    # Heide Gluesing-Luerssen: On the Weight Distribution of Convolutional Codes, p. 9.
    code = komm.ConvolutionalCode(feedforward_polynomials=[[0b1111, 0b1101]])
    A_mat, B_mat, C_mat, D_mat = code.state_space_representation()
    np.testing.assert_equal(A_mat, [[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    np.testing.assert_equal(B_mat, [[1, 0, 0]])
    np.testing.assert_equal(C_mat, [[1, 0], [1, 1], [1, 1]])
    np.testing.assert_equal(D_mat, [[1, 1]])

    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b11001, 0b10111, 0], [0, 0b1010, 0b1101]]
    )
    A_mat, B_mat, C_mat, D_mat = code.state_space_representation()
    np.testing.assert_equal(
        A_mat,
        [
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 0],
        ],
    )
    np.testing.assert_equal(
        B_mat,
        [
            [1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
        ],
    )
    np.testing.assert_equal(
        C_mat,
        [
            [0, 1, 0],
            [0, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 1, 1],
        ],
    )
    np.testing.assert_equal(
        D_mat,
        [
            [1, 1, 0],
            [0, 0, 1],
        ],
    )

    code = komm.ConvolutionalCode(
        feedforward_polynomials=[[0b10111, 0b11001]],
        feedback_polynomials=[0b10111],
    )
    A_mat, B_mat, C_mat, D_mat = code.state_space_representation()
    np.testing.assert_equal(
        A_mat,
        [
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
        ],
    )
    np.testing.assert_equal(
        B_mat,
        [
            [1, 0, 0, 0],
        ],
    )
    np.testing.assert_equal(
        C_mat,
        [
            [0, 1],
            [0, 1],
            [0, 1],
            [0, 0],
        ],
    )
    np.testing.assert_equal(
        D_mat,
        [
            [1, 1],
        ],
    )


@pytest.mark.parametrize(
    "feedforward_polynomials, feedback_polynomials",
    [
        ([[0o7, 0o5]], None),
        ([[0o117, 0o155]], None),
        ([[0o31, 0o27, 0o00], [0o00, 0o12, 0o15]], None),
        ([[0o27, 0o31]], [0o27]),
    ],
)
def test_convolutional_encoder_vs_fsm(
    feedforward_polynomials, feedback_polynomials, rng
):
    code = komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)
    n, k = code.num_output_bits, code.num_input_bits

    u = rng.integers(2, size=100 * k)
    v1 = code.encode(u)

    fsm = code.finite_state_machine()
    input = komm.bits_to_int(u, width=k)
    output, _ = fsm.process(input, 0)
    v2 = komm.int_to_bits(output, width=n)

    np.testing.assert_equal(v1, v2)


@pytest.mark.parametrize(
    "feedforward_polynomials, free_distance, forney_indices",
    [
        # Table 2: (2, 1) codes
        ([[0o1, 0o1]], 2, [0]),
        ([[0o1, 0o3]], 3, [1]),
        ([[0o5, 0o7]], 5, [2]),
        ([[0o13, 0o17]], 6, [3]),
        ([[0o23, 0o35]], 7, [4]),
        ([[0o53, 0o75]], 8, [5]),
        ([[0o133, 0o171]], 10, [6]),  # NASA
        ([[0o561, 0o753]], 12, [8]),
        ([[0o2335, 0o3661]], 14, [10]),
        # Table 3: (3, 1) codes
        ([[0o1, 0o1, 0o1]], 3, [0]),
        ([[0o1, 0o3, 0o3]], 5, [1]),
        ([[0o5, 0o7, 0o7]], 8, [2]),
        ([[0o13, 0o15, 0o17]], 10, [3]),
        ([[0o25, 0o33, 0o37]], 12, [4]),
        ([[0o47, 0o53, 0o75]], 13, [5]),
        ([[0o133, 0o145, 0o175]], 15, [6]),
        ([[0o225, 0o331, 0o367]], 16, [7]),
        ([[0o557, 0o663, 0o711]], 18, [8]),
        ([[0o1117, 0o1365, 0o1633]], 20, [9]),
        ([[0o2353, 0o2671, 0o3175]], 22, [10]),
        # Table 4: (3, 2) codes
        ([[0o1, 0o0, 0o1], [0o0, 0o1, 0o1]], 2, [0, 0]),
        ([[0o3, 0o2, 0o3], [0o2, 0o1, 0o1]], 3, [1, 1]),
        ([[0o1, 0o2, 0o3], [0o4, 0o1, 0o7]], 4, [1, 2]),
        ([[0o7, 0o4, 0o1], [0o2, 0o5, 0o7]], 5, [2, 2]),
        ([[0o3, 0o6, 0o7], [0o14, 0o1, 0o17]], 6, [2, 3]),
        ([[0o13, 0o6, 0o13], [0o6, 0o13, 0o17]], 7, [3, 3]),
        ([[0o3, 0o16, 0o15], [0o34, 0o31, 0o17]], 8, [3, 4]),  # Typo in the book
        ([[0o25, 0o30, 0o17], [0o50, 0o7, 0o65]], 9, [4, 5]),
        ([[0o63, 0o54, 0o31], [0o26, 0o53, 0o43]], 10, [5, 5]),
        # Table 5: (4, 1) codes
        ([[0o1, 0o1, 0o1, 0o1]], 4, [0]),
        ([[0o1, 0o3, 0o3, 0o3]], 7, [1]),
        ([[0o5, 0o7, 0o7, 0o7]], 10, [2]),
        ([[0o13, 0o15, 0o15, 0o17]], 13, [3]),
        ([[0o25, 0o27, 0o33, 0o37]], 16, [4]),
        ([[0o53, 0o67, 0o71, 0o75]], 18, [5]),
        ([[0o135, 0o135, 0o147, 0o163]], 20, [6]),
        ([[0o235, 0o275, 0o313, 0o357]], 22, [7]),
        ([[0o463, 0o535, 0o733, 0o745]], 24, [8]),
        ([[0o1117, 0o1365, 0o1633, 0o1653]], 27, [9]),
        ([[0o2327, 0o2353, 0o2671, 0o3175]], 29, [10]),  # Typo in the book
        # Table 6: (4, 3) codes
        # fmt: off
        ([[0o1, 0o0, 0o0, 0o1], [0o0, 0o1, 0o0, 0o1], [0o0, 0o0, 0o1, 0o1]], 2, [0, 0, 0]),
        ([[0o1, 0o1, 0o1, 0o1], [0o3, 0o1, 0o0, 0o0], [0o0, 0o3, 0o1, 0o0]], 3, [0, 1, 1]),
        ([[0o1, 0o1, 0o1, 0o1], [0o0, 0o3, 0o2, 0o1], [0o0, 0o2, 0o5, 0o5]], 4, [0, 1, 2]),
        ([[0o3, 0o2, 0o2, 0o3], [0o4, 0o3, 0o0, 0o7], [0o0, 0o2, 0o5, 0o5]], 5, [1, 2, 2]),
        ([[0o3, 0o4, 0o0, 0o7], [0o6, 0o1, 0o4, 0o3], [0o2, 0o6, 0o7, 0o1]], 6, [2, 2, 2]),
        ([[0o7, 0o6, 0o2, 0o1], [0o14, 0o5, 0o0, 0o15], [0o10, 0o4, 0o17, 0o1]], 7, [2, 3, 3]),
        ([[0o1, 0o14, 0o16, 0o3], [0o10, 0o13, 0o2, 0o7], [0o16, 0o0, 0o3, 0o13]], 8, [3, 3, 3]),
        # fmt: on
    ],
)
def test_convolutional_code_free_distance_g_mcelice(
    feedforward_polynomials, free_distance, forney_indices
):
    # [McE98, pp. 1086–1088]
    code = komm.ConvolutionalCode(feedforward_polynomials)
    np.testing.assert_equal(code.constraint_lengths, forney_indices)
    assert code.is_catastrophic() is False
    assert code.free_distance() == free_distance


def test_convolutional_code_free_distance_unobservable():
    # Feedbacks share the factor 1 + D
    code = komm.ConvolutionalCode(
        [[0b11, 0b111, 0b101], [0b0, 0b10, 0b11]], [0b101, 0b11]
    )
    assert code.is_catastrophic() is False
    # Input (D + D^2, 1 + D + D^2), output (D, 0, 1)
    assert code.encode([0, 1, 1, 1, 1, 1, 0, 0, 0, 0]).sum() == 2
    assert code.free_distance() == 2


def test_convolutional_code_catastrophic_lin_costello():
    # [LC04, Example 11.9 (a)]
    code = komm.ConvolutionalCode([[0b1101, 0b1111]])
    assert code._minors_gcd() == komm.BinaryPolynomial(0b1)
    assert code.is_catastrophic() is False
    # [LC04, Example 11.9 (b)]
    code = komm.ConvolutionalCode([[0b11, 0b10, 0b11], [0b10, 0b1, 0b1]])
    assert code._minors_gcd() == komm.BinaryPolynomial(0b1)
    assert code.is_catastrophic() is False
    # [LC04, Example 11.10]
    code = komm.ConvolutionalCode([[0b11, 0b101]])
    assert code._minors_gcd() == komm.BinaryPolynomial(0b11)
    assert code.is_catastrophic() is True
    # Same, with feedback
    code = komm.ConvolutionalCode([[0b11, 0b101]], [0b111])
    assert code.is_catastrophic() is True
    # Infinite-weight input, finite-weight output
    assert np.sum(code.encode([1, 0] + [1] * 78)) == 3


def test_convolutional_code_catastrophic_mceliece():
    # [McE98, Example 6.2]
    code = komm.ConvolutionalCode([[0b111, 0b101]])
    assert code.is_catastrophic() is False
    code = komm.ConvolutionalCode([[0b1001, 0b1111]])
    assert code.is_catastrophic() is True
    # [McE98, Example 6.4]
    code = komm.ConvolutionalCode([[0b1, 0b10, 0b1], [0b10, 0b11, 0b101]])
    assert code._minors_gcd() == komm.BinaryPolynomial(0b111)
    assert code.is_catastrophic() is True
    # [McE98, Example 6.5]
    code = komm.ConvolutionalCode([[0b11, 0b10, 0b11], [0b10, 0b1, 0b11]])
    assert code._minors_gcd() == komm.BinaryPolynomial(0b1)
    assert code.is_catastrophic() is False


def test_convolutional_code_catastrophic_common_factor():
    # First row has the factor 1 + D
    code = komm.ConvolutionalCode([[0b11, 0b101, 0b1111], [0b0, 0b1010, 0b100]])
    assert code._minors_gcd() == komm.BinaryPolynomial(0b110)
    assert code.is_catastrophic() is True
    # Infinite-weight input, finite-weight output
    assert np.sum(code.encode(np.tile([1, 0], 40))) == 5


def test_convolutional_code_catastrophic_minors(rng):
    # Non-catastrophic iff gcd of minors is D^s
    for _ in range(200):
        k = int(rng.integers(1, 4))
        n = int(rng.integers(k + 1, k + 3))
        feedforward_polynomials = rng.integers(1, 16, size=(k, n))
        if polynomial_rank(feedforward_polynomials) < k:
            continue
        code = komm.ConvolutionalCode(feedforward_polynomials)
        delta = code._minors_gcd()
        assert code.is_catastrophic() == (len(delta.exponents()) != 1)


@pytest.mark.parametrize(
    "feedforward_polynomials, feedback_polynomials, delta, is_catastrophic",
    [
        (
            [[0b1, 0b111, 0b101, 0b11], [0b10, 0b111, 0b100, 0b1]],
            None,
            0b111,
            True,
        ),
        (
            [[0b1, 0b111, 0b101, 0b11], [0b0, 0b11, 0b10, 0b1]],
            None,
            0b1,
            False,
        ),
        (
            [[0b1, 0b10, 0b11, 0b0], [0b0, 0b11, 0b10, 0b1]],
            None,
            0b1,
            False,
        ),
        (
            [[0b11, 0b0, 0b1, 0b10], [0b10, 0b111, 0b100, 0b1]],
            None,
            0b111,
            True,
        ),
        (
            [[0b1, 0b1, 0b1, 0b1], [0b0, 0b11, 0b10, 0b1]],
            None,
            0b1,
            False,
        ),
        (
            [[0b11, 0b0, 0b1, 0b10], [0b1, 0b10, 0b11, 0b0]],
            None,
            0b10,
            False,
        ),
        (
            [[0b11, 0b0, 0b1, 0b10], [0b0, 0b11, 0b10, 0b1]],
            [0b11, 0b11],
            0b1,
            False,
        ),
    ],
)
def test_convolutional_code_mceliece_table_8(
    feedforward_polynomials, feedback_polynomials, delta, is_catastrophic
):
    # [McE98, Table 8, p. 1107; see p. 1079 for the matrices]
    code = komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)
    if feedback_polynomials is None:
        assert code._minors_gcd() == komm.BinaryPolynomial(delta)
    assert code.is_catastrophic() == is_catastrophic


@pytest.mark.parametrize(
    "feedforward_polynomials, feedback_polynomials",
    [
        ([[0o7, 0o5]], None),
        ([[0o31, 0o27, 0o00], [0o00, 0o12, 0o15]], None),
        ([[0o27, 0o31]], [0o27]),
    ],
)
def test_convolutional_code_encode_batch(
    feedforward_polynomials, feedback_polynomials, rng
):
    code = komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)
    k, σ = code.num_input_bits, code.degree
    u = rng.integers(2, size=(3, 4, 10 * k))
    s = rng.integers(2, size=(3, 4, σ))
    # Sequences at once against one at a time
    np.testing.assert_equal(
        code.encode(u),
        [[code.encode(u[i, j]) for j in range(4)] for i in range(3)],
    )
    v, s_final = code.encode_with_state(u, s)
    for i, j in np.ndindex(3, 4):
        v_ij, s_ij = code.encode_with_state(u[i, j], s[i, j])
        np.testing.assert_equal(v[i, j], v_ij)
        np.testing.assert_equal(s_final[i, j], s_ij)
    # Initial state broadcast over the sequences
    v, s_final = code.encode_with_state(u, s[0, 0])
    for i, j in np.ndindex(3, 4):
        v_ij, s_ij = code.encode_with_state(u[i, j], s[0, 0])
        np.testing.assert_equal(v[i, j], v_ij)
        np.testing.assert_equal(s_final[i, j], s_ij)


@pytest.mark.parametrize(
    "initial_state, message",
    [
        ([0, 0, 0], "last dimension of 'initial_state' must be"),
        ([[0, 0], [0, 0]], "could not broadcast"),
        ([2, 5], "elements of 'initial_state' must be 0 or 1"),
    ],
)
def test_convolutional_code_encode_invalid_state(initial_state, message):
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    with pytest.raises(ValueError, match=message):
        code.encode_with_state([1, 0, 1, 1], initial_state)


def test_convolutional_code_encode_state_not_integer():
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    with pytest.raises(TypeError, match="'initial_state' must contain only integers"):
        code.encode_with_state([1, 0, 1, 1], [0.3, 1.7])


@pytest.mark.parametrize("bit", [2, -1])
def test_convolutional_code_encode_invalid_input(bit):
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    with pytest.raises(ValueError, match="elements of 'input' must be 0 or 1"):
        code.encode([bit, 0, 1, 1])


def test_convolutional_code_encode_input_not_integer():
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    with pytest.raises(TypeError, match="'input' must contain only integers"):
        code.encode([1.0, 0.0, 1.0, 1.0])


@pytest.mark.parametrize("u", [[1, 0, 1], 1])
def test_convolutional_code_encode_invalid_input_length(u):
    code = komm.ConvolutionalCode([[0o7, 0o5, 0o0], [0o0, 0o3, 0o2]])
    with pytest.raises(ValueError, match="'input' must be a multiple of 2"):
        code.encode(u)


@pytest.mark.parametrize(
    "feedforward_polynomials",
    [
        [[0]],
        [[0, 0]],
        [[0b11, 0b1], [0b11, 0b1]],
        [[0b11, 0b1], [0b110, 0b10]],
        [[1], [1]],
    ],
)
def test_convolutional_code_not_full_rank(feedforward_polynomials):
    message = "'feedforward_polynomials' must have full row rank"
    with pytest.raises(ValueError, match=message):
        komm.ConvolutionalCode(feedforward_polynomials)


@pytest.mark.parametrize(
    "feedforward_polynomials, feedback_polynomials",
    [
        ([[0b11, 0b1]], [0b10]),
        ([[0b111, 0b101]], [0b110]),
        # [McE98, Example 3.4, G_1]
        ([[0b1, 0b111, 0b101, 0b11], [0b10, 0b111, 0b100, 0b1]], [0b111, 0b10]),
    ],
)
def test_convolutional_code_feedback_constant_term(
    feedforward_polynomials, feedback_polynomials
):
    message = "'feedback_polynomials' must have constant term 1"
    with pytest.raises(ValueError, match=message):
        komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)


@pytest.mark.parametrize(
    "feedforward_polynomials, feedback_polynomials",
    [
        ([[0b11, 0b11]], [0b11]),
        ([[0b1111, 0b101]], [0b11]),
        ([[0b11, 0b1, 0b0], [0b0, 0b111, 0b111]], [0b1, 0b111]),
    ],
)
def test_convolutional_code_rows_not_coprime(
    feedforward_polynomials, feedback_polynomials
):
    message = "feedback and feedforward rows must be coprime"
    with pytest.raises(ValueError, match=message):
        komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)


def test_convolutional_code_rows_coprime():
    # Entries share factors with the feedback
    code = komm.ConvolutionalCode([[0b11, 0b111]], [0b1001])
    np.testing.assert_equal(code.constraint_lengths, [3])


def test_convolutional_code_binary_polynomials():
    code = komm.ConvolutionalCode([[0o7, 0o5]], [0o7])
    code1 = komm.ConvolutionalCode(
        code.feedforward_polynomials, code.feedback_polynomials
    )
    assert repr(code1) == repr(code)
    code2 = komm.ConvolutionalCode([[komm.BinaryPolynomial(0o7), 0o5]], [0o7])
    assert repr(code2) == repr(code)


def test_convolutional_code_invalid_polynomials():
    with pytest.raises(TypeError, match="'feedforward_polynomials' must contain only"):
        komm.ConvolutionalCode([[0o7, 5.5]])
    with pytest.raises(TypeError, match="'feedforward_polynomials' must contain only"):
        komm.ConvolutionalCode([[komm.BinaryPolynomial(0o7), 5.5]])
    with pytest.raises(ValueError, match="elements of 'feedforward_polynomials' must"):
        komm.ConvolutionalCode([[0o7, -0o5]])
    with pytest.raises(ValueError, match="'feedforward_polynomials' must be a 2D"):
        komm.ConvolutionalCode([0o7, 0o5])
    with pytest.raises(ValueError, match="elements of 'feedback_polynomials' must"):
        komm.ConvolutionalCode([[0o7, 0o5]], [0])
    with pytest.raises(ValueError, match="'feedback_polynomials' must be a 1D-array"):
        komm.ConvolutionalCode([[0o7, 0o5]], [[0o7]])


def path_weights_by_search(code, max_weight):
    # Depth-first search from the all-zero state
    fsm = code.finite_state_machine()
    counts = Counter()

    def search(s, x, i, j):
        i += x.bit_count()
        j += fsm.outputs[s, x].bit_count()
        s = fsm.transitions[s, x]
        if j > max_weight:
            return
        if s == 0:
            counts[i, j] += 1
            return
        for x in range(fsm.input_cardinality):
            search(s, x, i, j)

    for x in range(1, fsm.input_cardinality):
        search(0, x, 0, 0)
    num_rows = max((i for i, _ in counts), default=0) + 1
    table = np.zeros((num_rows, max_weight + 1), dtype=int)
    for (i, j), count in counts.items():
        table[i, j] = count
    return table


@pytest.mark.parametrize(
    "code, max_weight",
    [
        (komm.ConvolutionalCode([[0o7, 0o5]]), 3),
        (komm.ConvolutionalCode([[0o7, 0o5]]), 12),
        (komm.ConvolutionalCode([[0o27, 0o31]], [0o27]), 10),
        (komm.ConvolutionalCode([[0o31, 0o27, 0o0], [0o0, 0o12, 0o15]]), 8),
        (komm.LowRateConvolutionalCode([0o117, 0o155]), 14),
        (komm.HighRateConvolutionalCode([0o12, 0o15, 0o13, 0o11]), 7),
    ],
)
def test_convolutional_code_path_weight_distribution_search(code, max_weight):
    np.testing.assert_equal(
        code.path_weight_distribution(max_weight),
        path_weights_by_search(code, max_weight),
    )


@pytest.mark.parametrize(
    "code, A, B",
    [
        (  # [LC04, Example 11.12]
            komm.ConvolutionalCode([[0b1101, 0b1111]]),
            [0, 0, 0, 0, 0, 0, 1, 3, 5, 11, 25],  # [LC04, eq. (11.106)]
            [0, 0, 0, 0, 0, 0, 2, 7, 18],  # [LC04, eq. (11.131)]
        ),
        (  # [LC04, Example 11.13]
            komm.ConvolutionalCode([[0b11, 0b10, 0b11], [0b10, 0b01, 0b01]]),
            [0, 0, 0, 2, 5, 15],  # [LC04, eq. (11.109)]
            [],
        ),
        (  # [LC04, Example 11.14]
            komm.ConvolutionalCode([[0b111, 0b101]], [0b111]),
            [0, 0, 0, 0, 0, 1, 2, 4, 8],  # [LC04, eq. (11.148)]
            [0, 0, 0, 0, 0, 3, 6, 14, 32],  # [LC04, eq. (11.154)]
        ),
        (  # [LC04, Example 12.5]
            komm.ConvolutionalCode([[0b011, 0b101, 0b111]]),
            [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2],  # [LC04, eq. (12.15)]
            [0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 6],  # [LC04, eq. (12.53)]
        ),
    ],
)
def test_convolutional_code_path_weight_distribution_lin_costello(code, A, B):
    max_weight = max(len(A), len(B)) - 1
    table = code.path_weight_distribution(max_weight)
    codeword_wef = table.sum(axis=0)
    bit_wef = np.arange(len(table)) @ table
    np.testing.assert_equal(codeword_wef[: len(A)], A)
    np.testing.assert_equal(bit_wef[: len(B)], B)


@pytest.mark.parametrize(
    "feedforward_polynomials, feedback_polynomials, max_weight, error, message",
    [
        ([[0b11, 0b101]], None, 10, ValueError, "cycle of zero output weight"),
        (
            [[0b11, 0b101, 0b1111], [0b0, 0b1010, 0b100]],
            None,
            10,
            ValueError,
            "cycle of zero output weight",
        ),
        ([[0b11, 0b101]], [0b111], 10, ValueError, "cycle of zero output weight"),
        ([[0o117, 0o155]], None, 54, ValueError, "too large for 64-bit counts"),
        ([[0o7, 0o5]], None, -1, ValueError, "'max_weight' must be a non-negative"),
        ([[0o7, 0o5]], None, 1.5, TypeError, "'max_weight' must be an integer"),
    ],
)
def test_convolutional_code_path_weight_distribution_invalid(
    feedforward_polynomials, feedback_polynomials, max_weight, error, message
):
    code = komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)
    with pytest.raises(error, match=message):
        code.path_weight_distribution(max_weight)


@pytest.mark.parametrize(
    "code",
    [
        komm.ConvolutionalCode([[0o7, 0o5]]),
        komm.LowRateConvolutionalCode([0o7, 0o5]),
        komm.HighRateConvolutionalCode([0o7, 0o5]),
    ],
)
def test_convolutional_code_path_weight_distribution_not_integer(code):
    code.path_weight_distribution(7)  # Fills the cache
    with pytest.raises(TypeError, match="'max_weight' must be an integer"):
        code.path_weight_distribution(7.0)

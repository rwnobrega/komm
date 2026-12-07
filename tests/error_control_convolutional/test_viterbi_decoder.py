from re import escape

import numpy as np
import pytest

import komm


def test_viterbi_stream_decoder_books():
    # [Abr10, p. 307]
    code = komm.ConvolutionalCode(feedforward_polynomials=[[0b111, 0b101]])
    traceback_length = 12
    decoder = komm.ViterbiStreamDecoder(code, traceback_length, input_type="hard")
    recvword = [1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1]
    recvword_ = np.concatenate(
        [recvword, np.zeros(traceback_length * code.num_output_bits, dtype=int)]
    )
    message_hat = decoder.decode(recvword_)
    message_hat_ = message_hat[traceback_length:]
    np.testing.assert_equal(message_hat_, [1, 0, 1, 1, 1, 0, 1, 1, 0, 0])


@pytest.mark.parametrize(
    "feedforward_polynomials, feedback_polynomials, recvword, message_hat",
    [
        # fmt: off
        (
            [[0o7, 0o5]],
            None,
            komm.to_binary(0x974B4459A5230EDE0B95CEEE67577B289B10E5F299954FCC6BCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 400),
            komm.to_binary(0x1055CB0F07D8E51B703C77E5589DC1FCDBEC820C9A12A130C0, 200),
        ),
        (
            [[0o117, 0o155]],
            None,
            komm.to_binary(0x974B4459A5230EDE0B95CEEE67577B289B10E5F299954FCC6BCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 400),
            komm.to_binary(0x1CA9300A1F7524061B0ADA89EC7E72D5906920081222BEDF0, 200),
        ),
        (
            [[0o31, 0o27, 0o00], [0o00, 0o12, 0o15]],
            None,
            komm.to_binary(0x7577B289B10E5F299954FCC6BCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 300),
            komm.to_binary(0x4B592F74786E69C9E75CFA836CFFA14F917D51AAE2C9ED60, 200),
        ),
        (
            [[0o27, 0o31]],
            [0o27],
            komm.to_binary(0x974B4459A5230EDE0B95CEEE67577B289B10E5F299954FCC6BCD698970BD55FE82A5E2BDD4DC8E3FF01C3F713E33EB2C9200, 400),
            komm.to_binary(0x192F33AE3EBA2F9050B8577ADB33477613A7EA67CC7965DA40, 200),
        ),
        # fmt: on
    ],
)
def test_viterbi_stream_decoder_matlab(
    feedforward_polynomials, feedback_polynomials, recvword, message_hat
):
    code = komm.ConvolutionalCode(feedforward_polynomials, feedback_polynomials)
    tblen = len(message_hat) // code.num_input_bits
    recvword = np.concatenate(
        [recvword, np.zeros(code.num_output_bits * tblen, dtype=int)]
    )
    decoder = komm.ViterbiStreamDecoder(code, traceback_length=tblen, input_type="hard")
    message_hat = np.pad(message_hat, (len(message_hat), 0), mode="constant")
    np.testing.assert_equal(message_hat, decoder.decode(recvword))


@pytest.mark.parametrize("traceback_length", [1, 2, 3])
def test_viterbi_stream_decoder_short_traceback(traceback_length, rng):
    # Noiseless input needs no long traceback
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    decoder = komm.ViterbiStreamDecoder(code, traceback_length=traceback_length)
    u = rng.integers(0, 2, 40)
    v = code.encode(np.concatenate([u, np.zeros(traceback_length, dtype=int)]))
    np.testing.assert_equal(decoder.decode(v)[traceback_length:], u)


def test_viterbi_stream_decoder_parallel_transitions(rng):
    # Second input bit has no memory
    code = komm.ConvolutionalCode([[0b11, 0b10, 0b0], [0b0, 0b0, 0b1]])
    decoder = komm.ViterbiStreamDecoder(code, traceback_length=5)
    u = rng.integers(0, 2, 40)
    v = code.encode(np.concatenate([u, np.zeros(10, dtype=int)]))
    np.testing.assert_equal(decoder.decode(v)[10:], u)


def test_viterbi_stream_decoder_infinite_input():
    # Two code bits known for sure
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    decoder = komm.ViterbiStreamDecoder(code, traceback_length=4, input_type="soft")
    u = [1, 0, 1, 1, 0, 0, 1, 0, 0, 0]
    r = 4.0 * (-1.0) ** code.encode(u)
    r[[0, 3]] *= np.inf  # One of each sign
    output = np.concatenate([decoder.decode(r), decoder.flush()])
    np.testing.assert_equal(output[4:], u)  # Delay of 4


@pytest.mark.parametrize("feedforward_polynomials", [[[0o7, 0o5]], [[0o117, 0o155]]])
def test_viterbi_stream_decoder_contradictory_input(feedforward_polynomials, rng):
    # No branch from state 0 outputs 01
    code = komm.ConvolutionalCode(feedforward_polynomials)
    decoder = komm.ViterbiStreamDecoder(code, traceback_length=10, input_type="soft")
    decoder.decode([np.inf, -np.inf])
    u = rng.integers(0, 2, 100)
    r = 4.0 * (-1.0) ** code.encode(u)
    output = np.concatenate([decoder.decode(r), decoder.flush()])
    np.testing.assert_equal(output[10:], u)  # Delay of 10


@pytest.mark.parametrize(
    "feedforward_polynomials",
    [
        [[0o7, 0o5]],
        [[0o7, 0o5, 0o0], [0o0, 0o3, 0o2]],
    ],
)
def test_viterbi_stream_decoder_initial_state(feedforward_polynomials, rng):
    code = komm.ConvolutionalCode(feedforward_polynomials)
    k, σ, tblen = code.num_input_bits, code.degree, 10
    for s in range(2**σ):
        decoder = komm.ViterbiStreamDecoder(code, tblen, initial_state=s)
        u = rng.integers(0, 2, 20 * k)
        padded = np.concatenate([u, np.zeros(tblen * k, dtype=int)])
        v, _ = code.encode_with_state(padded, komm.int_to_bits(s, width=σ))
        np.testing.assert_equal(decoder.decode(v)[tblen * k :], u)


@pytest.mark.parametrize(
    "feedforward_polynomials",
    [
        [[0o7, 0o5]],
        [[0o7, 0o5, 0o0], [0o0, 0o3, 0o2]],
    ],
)
@pytest.mark.parametrize("tblen", [0, 1, 5, 30])
def test_viterbi_stream_decoder_flush(feedforward_polynomials, tblen, rng):
    code = komm.ConvolutionalCode(feedforward_polynomials)
    k = code.num_input_bits
    decoder = komm.ViterbiStreamDecoder(code, tblen)
    for _ in range(2):  # Flush resets the decoder
        u = rng.integers(0, 2, 20 * k)
        output = np.concatenate([decoder.decode(code.encode(u)), decoder.flush()])
        np.testing.assert_equal(output, np.pad(u, (tblen * k, 0)))


def test_viterbi_stream_decoder_invalid_traceback_length():
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    message = "'traceback_length' must be a non-negative integer (got -1)"
    with pytest.raises(ValueError, match=escape(message)):
        komm.ViterbiStreamDecoder(code, -1)


def test_viterbi_stream_decoder_traceback_length_not_integer():
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    with pytest.raises(TypeError, match="'traceback_length' must be an integer"):
        komm.ViterbiStreamDecoder(code, 10.0)  # type: ignore


@pytest.mark.parametrize("initial_state", [-1, 4])
def test_viterbi_stream_decoder_invalid_initial_state(initial_state):
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    message = f"'initial_state' must be in [0:4) (got {initial_state})"
    with pytest.raises(ValueError, match=escape(message)):
        komm.ViterbiStreamDecoder(code, 10, initial_state=initial_state)


def test_viterbi_stream_decoder_initial_state_not_integer():
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    with pytest.raises(TypeError, match="'initial_state' must be an integer"):
        komm.ViterbiStreamDecoder(code, 10, initial_state=1.0)  # type: ignore


def test_viterbi_stream_decoder_invalid_input_type():
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    with pytest.raises(ValueError, match="'input_type' must be 'hard' or 'soft'"):
        komm.ViterbiStreamDecoder(code, 10, input_type="sotf")  # type: ignore


@pytest.mark.parametrize("bit", [2, -1])
def test_viterbi_stream_decoder_invalid_input(bit):
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    decoder = komm.ViterbiStreamDecoder(code, 10)
    with pytest.raises(ValueError, match="elements of 'input' must be 0 or 1"):
        decoder.decode([bit, 1, 0, 1])


def test_viterbi_stream_decoder_input_not_integer():
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    decoder = komm.ViterbiStreamDecoder(code, 10)
    with pytest.raises(TypeError, match="'input' must contain only integers"):
        decoder.decode([0.5, 1.0, 0.0, 1.0])


@pytest.mark.parametrize(
    "input_type, r, message",
    [
        ("hard", [[1, 1], [0, 1]], "'input' must be a 1D-array (got shape (2, 2))"),
        ("soft", [[1.0, -1.0]], "'input' must be a 1D-array (got shape (1, 2))"),
        ("hard", [1, 1, 0], "length of 'input' must be a multiple of 2 (got 3)"),
    ],
)
def test_viterbi_stream_decoder_invalid_input_shape(input_type, r, message):
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    decoder = komm.ViterbiStreamDecoder(code, 10, input_type=input_type)
    with pytest.raises(ValueError, match=escape(message)):
        decoder.decode(r)


@pytest.mark.parametrize("r", [[0, 1, 1, 0], [1j, 1, -1, 1]])
def test_viterbi_stream_decoder_input_not_float(r):
    code = komm.ConvolutionalCode([[0o7, 0o5]])
    decoder = komm.ViterbiStreamDecoder(code, 10, input_type="soft")
    with pytest.raises(TypeError, match="'input' must contain only floats"):
        decoder.decode(r)

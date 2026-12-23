from re import escape

import numpy as np
import pytest

import komm


def test_crc_wikipedia():
    # [https://en.wikipedia.org/wiki/Cyclic_redundancy_check]
    crc = komm.CyclicRedundancyCheck(0b1011)
    u = [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0]
    np.testing.assert_equal(crc.encode(u), [*u, 1, 0, 0])


@pytest.mark.parametrize(
    "args, bit_order, value",
    [
        ([0x107, 0x00, 0x55], "MSB-first", 0xA1),  # CRC-8/I-432-1
        ([0x107], "MSB-first", 0xF4),  # CRC-8/SMBUS
        ([0x18005], "LSB-first", 0xBB3D),  # CRC-16/ARC
        ([0x11021, 0xFFFF], "MSB-first", 0x29B1),  # CRC-16/IBM-3740
        ([0x11021, 0xFFFF, 0xFFFF], "LSB-first", 0x906E),  # CRC-16/IBM-SDLC
        ([0x11021], "LSB-first", 0x2189),  # CRC-16/KERMIT
        ([0x11021], "MSB-first", 0x31C3),  # CRC-16/XMODEM
        ([0x100065B, 0x555555], "LSB-first", 0xC25A56),  # CRC-24/BLE
        ([0x1864CFB], "MSB-first", 0xCDE703),  # CRC-24/LTE-A
        ([0x1800063], "MSB-first", 0x23EF52),  # CRC-24/LTE-B
        ([0x1864CFB, 0xB704CE], "MSB-first", 0x21CF02),  # CRC-24/OPENPGP
        ([0x104C11DB7, 0xFFFFFFFF, 0xFFFFFFFF], "LSB-first", 0xCBF43926),  # CRC-32
        ([0x4308C0111011401440411], "LSB-first", 0x9EA83F625023801FD612),  # CRC-82/DARC
    ],
)
def test_crc_catalogue(args, bit_order, value):
    # [https://reveng.sourceforge.io/crc-catalogue/all.htm]
    crc = komm.CyclicRedundancyCheck(*args)
    u = komm.int_to_bits(list(b"123456789"), width=8, bit_order=bit_order)
    b = komm.to_binary(value, crc.redundancy, bit_order)
    np.testing.assert_equal(crc.encode(u), [*u, *b])


@pytest.mark.parametrize("k", [0, 1, 7, 100])
@pytest.mark.parametrize(
    "generator_polynomial",
    [0b11, 0b1011, 0b11111, 0x107, 0x11021, 0x104C11DB7],
)
def test_crc_definition(generator_polynomial, k, rng):
    m = generator_polynomial.bit_length() - 1
    initial_state, final_xor = rng.integers(0, 2**m, 2).tolist()
    crc = komm.CyclicRedundancyCheck(generator_polynomial, initial_state, final_xor)

    def syndrome(word):
        poly = komm.BinaryPolynomial.from_coefficients(word[::-1])
        poly = (poly + (crc.initial_state << k)) % crc.generator_polynomial
        return (poly + crc.final_xor).coefficients(width=m)[::-1]

    u = rng.integers(0, 2, (3, 4, k))
    v = crc.encode(u)
    np.testing.assert_equal(v[..., :k], u)
    np.testing.assert_equal(crc.check(v), np.zeros((3, 4, m)))
    r = rng.integers(0, 2, (3, 4, k + m))
    np.testing.assert_equal(crc.check(r), np.apply_along_axis(syndrome, -1, r))


@pytest.mark.parametrize(
    "generator_polynomial, n",
    [(0b11, 8), (0b1011, 7), (0b11111, 5), (0b110101, 15), (0b10100110111, 15)],
)
def test_crc_cyclic_code(generator_polynomial, n, rng):
    crc = komm.CyclicRedundancyCheck(generator_polynomial)
    code = komm.CyclicCode(n, generator_polynomial)
    u = rng.integers(0, 2, (100, code.dimension))
    r = rng.integers(0, 2, (100, code.length))
    np.testing.assert_equal(crc.encode(u), np.fliplr(code.encode(np.fliplr(u))))
    np.testing.assert_equal(crc.check(r), np.fliplr(code.check(np.fliplr(r))))


generator_polynomials = [0b11, 0b1011, 0b11111, 0b110101, 0x107]
words = komm.int_to_bits(range(1, 2**12), width=12).reshape(-1, 12)


def detects_all(crc, errors):
    return np.all(np.any(crc.check(errors), axis=1))


@pytest.mark.parametrize("generator_polynomial", generator_polynomials)
def test_crc_error_bursts(generator_polynomial):
    crc = komm.CyclicRedundancyCheck(generator_polynomial)
    m = crc.redundancy
    lengths = 12 - np.argmax(words, axis=1) - np.argmax(words[:, ::-1], axis=1)
    assert detects_all(crc, words[lengths <= m])
    assert not detects_all(crc, words[lengths <= m + 1])


@pytest.mark.parametrize("generator_polynomial", generator_polynomials)
def test_crc_double_errors(generator_polynomial):
    crc = komm.CyclicRedundancyCheck(generator_polynomial)
    order = crc.generator_polynomial.order()

    def double_errors(n):
        i, j = np.triu_indices(n, k=1)
        return np.eye(n, dtype=int)[i] + np.eye(n, dtype=int)[j]

    assert detects_all(crc, double_errors(order))
    assert not detects_all(crc, double_errors(order + 1))


@pytest.mark.parametrize("generator_polynomial", generator_polynomials)
def test_crc_odd_weight_errors(generator_polynomial):
    crc = komm.CyclicRedundancyCheck(generator_polynomial)
    errors = words[np.sum(words, axis=1) % 2 == 1]
    is_multiple = crc.generator_polynomial % komm.BinaryPolynomial(0b11) == 0
    assert detects_all(crc, errors) == is_multiple


@pytest.mark.parametrize("generator_polynomial", generator_polynomials)
def test_crc_error_syndromes(generator_polynomial, rng):
    # Independent of I(X) and F(X)
    crc0 = komm.CyclicRedundancyCheck(generator_polynomial)
    m = crc0.redundancy
    initial_state, final_xor = rng.integers(0, 2**m, 2).tolist()
    crc = komm.CyclicRedundancyCheck(generator_polynomial, initial_state, final_xor)
    v = crc.encode(rng.integers(0, 2, 12 - m))
    np.testing.assert_equal(crc.check(v ^ words), crc0.check(words))


@pytest.mark.parametrize("initial_state", [0x00, 0xFF])
@pytest.mark.parametrize("final_xor", [0x00, 0xFF])
@pytest.mark.parametrize("num_zeros", [1, 10])
def test_crc_added_zeros(initial_state, final_xor, num_zeros, rng):
    crc = komm.CyclicRedundancyCheck(0x107, initial_state, final_xor)
    v = crc.encode(rng.integers(0, 2, 20))
    before, after = np.pad(v, (num_zeros, 0)), np.pad(v, (0, num_zeros))
    assert np.any(crc.check(before)) == (initial_state != 0)
    assert np.any(crc.check(after)) == (final_xor != 0)


def test_crc_5g_downlink_control(rng):
    # [ETSI18, Sec. 7.3.2, p. 97]
    g, rnti = 0x1B2B117, 0x4601
    crc = komm.CyclicRedundancyCheck(g, initial_state=0x32E241, final_xor=rnti)
    u = rng.integers(0, 2, 40)
    v = komm.CyclicRedundancyCheck(g).encode([*[1] * 24, *u])[24:]
    v[-16:] ^= komm.int_to_bits(rnti, width=16, bit_order="MSB-first")
    np.testing.assert_equal(crc.encode(u), v)


@pytest.mark.parametrize(
    "generator_polynomial, message",
    [
        (0b0, "'generator_polynomial' must have degree at least 1 (got 0b0)"),
        (0b1, "'generator_polynomial' must have degree at least 1 (got 0b1)"),
        (0b1010, "'generator_polynomial' must have constant term 1 (got 0b1010)"),
    ],
)
def test_crc_invalid_generator_polynomial(generator_polynomial, message):
    with pytest.raises(ValueError, match=escape(message)):
        komm.CyclicRedundancyCheck(generator_polynomial)


@pytest.mark.parametrize("name", ["initial_state", "final_xor"])
def test_crc_invalid_degree(name):
    message = f"'{name}' must have degree less than 3 (got 0b1000)"
    with pytest.raises(ValueError, match=escape(message)):
        komm.CyclicRedundancyCheck(0b1011, **{name: 0b1000})


@pytest.mark.parametrize("method", ["encode", "check"])
def test_crc_invalid_input(method):
    crc = komm.CyclicRedundancyCheck(0b1011)
    with pytest.raises(ValueError, match="elements of 'input' must be 0 or 1"):
        getattr(crc, method)([0, 1, 2])


@pytest.mark.parametrize("method", ["encode", "check"])
def test_crc_input_not_integer(method):
    crc = komm.CyclicRedundancyCheck(0b1011)
    with pytest.raises(TypeError, match="'input' must contain only integers"):
        getattr(crc, method)([0.0, 1.0, 1.0])


def test_crc_check_short_input():
    crc = komm.CyclicRedundancyCheck(0b1011)
    message = "last dimension of 'input' must be at least 3 (got 2)"
    with pytest.raises(ValueError, match=escape(message)):
        crc.check([0, 1])


def test_crc_repr():
    crc = komm.CyclicRedundancyCheck(0b1011, 0b111, 0b10)
    args = "generator_polynomial=0b1011, initial_state=0b111, final_xor=0b10"
    assert repr(crc) == f"CyclicRedundancyCheck({args})"

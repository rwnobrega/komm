from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from linecache import cache
from re import escape

import numpy as np
import pytest

from komm._util.validators import (
    validate_binary_array,
    validate_bit_order,
    validate_bool,
    validate_choice,
    validate_float,
    validate_float_array,
    validate_integer,
    validate_integer_array,
    validate_log_base,
    validate_nonnegative_float,
    validate_nonnegative_integer,
    validate_pmf,
    validate_positive_float,
    validate_positive_integer,
    validate_soft_array,
    validate_transition_matrix,
)


@pytest.mark.parametrize(
    "value",
    [3, np.int64(3), np.uint8(3), np.array(3)],
)
def test_validate_integer(value):
    integer = validate_integer(value)
    assert integer == 3
    assert type(integer) is int


@pytest.mark.parametrize(
    "value, got",
    [
        (3.0, "float"),
        (np.float64(3.0), "float64"),
        ("3", "str"),
        (None, "NoneType"),
        (np.array([3]), "ndarray"),
    ],
)
def test_validate_integer_not_integer(value, got):
    with pytest.raises(TypeError, match=rf"'value' must be an integer \(got {got}\)"):
        validate_integer(value)


def test_validate_integer_no_bounds():
    assert validate_integer(-5) == -5


def test_validate_integer_low():
    assert validate_integer(0, low=0) == 0
    assert validate_integer(1, low=1) == 1
    value = -1
    with pytest.raises(ValueError, match=r"'value' must be at least 0 \(got -1\)"):
        validate_integer(value, low=0)
    value = 0
    with pytest.raises(ValueError, match=r"'value' must be at least 1 \(got 0\)"):
        validate_integer(value, low=1)


def test_validate_integer_high():
    assert validate_integer(-1, high=2) == -1
    value = 2
    with pytest.raises(ValueError, match=r"'value' must be less than 2 \(got 2\)"):
        validate_integer(value, high=2)


def test_validate_integer_low_high():
    assert validate_integer(0, low=0, high=2) == 0
    assert validate_integer(1, low=0, high=2) == 1


@pytest.mark.parametrize("value", [-1, 2])
def test_validate_integer_low_high_invalid(value):
    with pytest.raises(ValueError, match=r"'value' must be in \[0:2\)"):
        validate_integer(value, low=0, high=2)


def test_validate_integer_rule():
    assert validate_integer(3, low=1, high=4, rule="1 <= d <= n") == 3


@pytest.mark.parametrize("d", [0, 4])
def test_validate_integer_rule_invalid(d):
    message = f"'d' must satisfy 1 <= d <= n (got {d})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_integer(d, low=1, high=4, rule="1 <= d <= n")


def test_validate_positive_integer():
    integer = validate_positive_integer(np.int64(1))
    assert integer == 1
    assert type(integer) is int


@pytest.mark.parametrize("n", [0, -1])
def test_validate_positive_integer_invalid(n):
    message = f"'n' must be a positive integer (got {n})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_positive_integer(n)


def test_validate_positive_integer_not_integer():
    n = 1.0
    with pytest.raises(TypeError, match=r"'n' must be an integer \(got float\)"):
        validate_positive_integer(n)  # type: ignore


def test_validate_nonnegative_integer():
    integer = validate_nonnegative_integer(np.int64(0))
    assert integer == 0
    assert type(integer) is int
    n = -1
    message = "'n' must be a non-negative integer (got -1)"
    with pytest.raises(ValueError, match=escape(message)):
        validate_nonnegative_integer(n)
    n = 0.0
    with pytest.raises(TypeError, match=r"'n' must be an integer \(got float\)"):
        validate_nonnegative_integer(n)  # type: ignore


@pytest.mark.parametrize("dtype", [np.int64, np.uint8])
def test_validate_integer_array(dtype):
    value = np.array([0, 1, 2], dtype=dtype)
    array = validate_integer_array(value)
    assert array.dtype == dtype
    np.testing.assert_equal(array, [0, 1, 2])


def test_validate_integer_array_bool_and_empty():
    array = validate_integer_array([True, False])
    assert np.issubdtype(array.dtype, np.integer)
    np.testing.assert_equal(array, [1, 0])
    array = validate_integer_array([])
    assert np.issubdtype(array.dtype, np.integer)
    assert array.size == 0


@pytest.mark.parametrize("value, dtype", [(2**63 - 1, np.int64), (2**63, np.uint64)])
def test_validate_integer_array_uint64(value, dtype):
    array = validate_integer_array(np.array([value], dtype=np.uint64))
    assert array.dtype == dtype
    np.testing.assert_equal(array, [value])


@pytest.mark.parametrize(
    "value, got",
    [
        ([1.0, 2.0], "float64"),
        ([1.5, 2.0], "float64"),
        (["1", "0"], "<U1"),
        ([1, 2**70], "object"),
    ],
)
def test_validate_integer_array_not_integer(value, got):
    with pytest.raises(
        TypeError, match=rf"'value' must contain only integers \(got {got}\)"
    ):
        validate_integer_array(value)


def test_validate_integer_array_no_bounds():
    np.testing.assert_equal(validate_integer_array([-5, 0, 5]), [-5, 0, 5])


def test_validate_integer_array_low():
    validate_integer_array([0, 1], low=0)
    value = [0, -1]
    with pytest.raises(ValueError, match="elements of 'value' must be at least 0"):
        validate_integer_array(value, low=0)
    value = [0, 1]
    with pytest.raises(ValueError, match="elements of 'value' must be at least 1"):
        validate_integer_array(value, low=1)


def test_validate_integer_array_high():
    validate_integer_array([-1, 1], high=2)
    value = [0, 2]
    with pytest.raises(ValueError, match="elements of 'value' must be less than 2"):
        validate_integer_array(value, high=2)


def test_validate_integer_array_low_high():
    validate_integer_array([[0, 1], [1, 0]], low=0, high=2)


@pytest.mark.parametrize("value", [[0, -1], [0, 2]])
def test_validate_integer_array_low_high_invalid(value):
    with pytest.raises(ValueError, match=r"elements of 'value' must be in \[0:2\)"):
        validate_integer_array(value, low=0, high=2)


def test_validate_integer_array_shape():
    validate_integer_array([1, 2], shape=(2,))


@pytest.mark.parametrize(
    "value, got",
    [
        ([1, 2, 3], "(3,)"),
        ([], "(0,)"),
        ([[1, 2]], "(1, 2)"),
    ],
)
def test_validate_integer_array_shape_invalid(value, got):
    message = f"'value' must have shape (2,) (got {got})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_integer_array(value, shape=(2,))


def test_validate_integer_array_ndim():
    validate_integer_array([], ndim=1)
    validate_integer_array([[1, 2]], ndim=2)


@pytest.mark.parametrize(
    "value, ndim, got",
    [
        ([[1, 2]], 1, "(1, 2)"),
        ([[]], 1, "(1, 0)"),
        (1, 1, "()"),
        ([1, 2], 2, "(2,)"),
    ],
)
def test_validate_integer_array_ndim_invalid(value, ndim, got):
    message = f"'value' must be a {ndim}D-array (got shape {got})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_integer_array(value, ndim=ndim)


@pytest.mark.parametrize("dtype", [np.int64, np.uint8, bool])
def test_validate_binary_array(dtype):
    array = validate_binary_array(np.array([0, 1, 1], dtype=dtype))
    assert np.issubdtype(array.dtype, np.integer)
    np.testing.assert_equal(array, [0, 1, 1])
    assert validate_binary_array([]).size == 0


@pytest.mark.parametrize(
    "value, kwargs, message",
    [
        ([0, 2], {}, "elements of 'value' must be 0 or 1"),
        ([-1, 1], {}, "elements of 'value' must be 0 or 1"),
        ([[0, 1], [1, 2]], {}, "elements of 'value' must be 0 or 1"),
        (np.array([0, 255], dtype=np.uint8), {}, "elements of 'value' must be 0 or 1"),
        (np.array([1, -128], dtype=np.int8), {}, "elements of 'value' must be 0 or 1"),
        ([[0, 1]], {"ndim": 1}, "'value' must be a 1D-array"),
        ([[0, 1]], {"shape": (2,)}, r"'value' must have shape \(2,\)"),
    ],
)
def test_validate_binary_array_invalid(value, kwargs, message):
    with pytest.raises(ValueError, match=message):
        validate_binary_array(value, **kwargs)


def test_validate_binary_array_not_integer():
    value = [0.0, 1.0]
    with pytest.raises(TypeError, match="'value' must contain only integers"):
        validate_binary_array(value)


@pytest.mark.parametrize(
    "value",
    [1, True, np.int64(1), 1.0, np.float64(1.0), np.float32(1.0), Fraction(1)],
)
def test_validate_float(value):
    real = validate_float(value)
    assert real == 1.0
    assert type(real) is float


@pytest.mark.parametrize(
    "value, got",
    [
        ("1", "str"),
        (None, "NoneType"),
        (1j, "complex"),
        (np.complex128(1), "complex128"),
        (Decimal(1), "Decimal"),
        (np.array(1.0), "ndarray"),
    ],
)
def test_validate_float_not_real(value, got):
    with pytest.raises(TypeError, match=rf"'value' must be a real number \(got {got}"):
        validate_float(value)


def test_validate_float_no_bounds():
    assert validate_float(-5.0) == -5.0


def test_validate_float_low():
    assert validate_float(0.0, low=0) == 0.0


@pytest.mark.parametrize("value", [-0.1, float("nan")])
def test_validate_float_low_invalid(value):
    with pytest.raises(ValueError, match="'value' must be at least 0"):
        validate_float(value, low=0)


def test_validate_float_high():
    assert validate_float(1.0, high=1) == 1.0
    value = 1.1
    with pytest.raises(ValueError, match=r"'value' must be at most 1 \(got 1.1\)"):
        validate_float(value, high=1)


def test_validate_float_low_high():
    assert validate_float(0.0, low=0, high=1) == 0.0
    assert validate_float(1.0, low=0, high=1) == 1.0


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_validate_float_low_high_invalid(value):
    with pytest.raises(ValueError, match=r"'value' must be in \[0, 1\]"):
        validate_float(value, low=0, high=1)


def test_validate_positive_float():
    real = validate_positive_float(np.float64(1.0))
    assert real == 1.0
    assert type(real) is float


@pytest.mark.parametrize("x", [0.0, -1.0, float("nan")])
def test_validate_positive_float_invalid(x):
    message = f"'x' must be a positive real number (got {x})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_positive_float(x)


def test_validate_positive_float_not_real():
    x = "1"
    with pytest.raises(TypeError, match=r"'x' must be a real number \(got str\)"):
        validate_positive_float(x)  # type: ignore


def test_validate_nonnegative_float():
    real = validate_nonnegative_float(np.float64(0.0))
    assert real == 0.0
    assert type(real) is float


@pytest.mark.parametrize("x", [-1.0, float("nan")])
def test_validate_nonnegative_float_invalid(x):
    message = f"'x' must be a non-negative real number (got {x})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_nonnegative_float(x)


def test_validate_nonnegative_float_not_real():
    x = "0"
    with pytest.raises(TypeError, match=r"'x' must be a real number \(got str\)"):
        validate_nonnegative_float(x)  # type: ignore


@pytest.mark.parametrize("dtype", [np.int64, np.uint8, np.float32, np.float64])
def test_validate_float_array(dtype):
    value = np.array([0, 1, 2], dtype=dtype)
    array = validate_float_array(value)
    assert array.dtype == np.float64
    np.testing.assert_equal(array, [0.0, 1.0, 2.0])


def test_validate_float_array_bool_and_empty():
    array = validate_float_array([True, False])
    assert array.dtype == np.float64
    np.testing.assert_equal(array, [1.0, 0.0])
    array = validate_float_array([])
    assert array.dtype == np.float64
    assert array.size == 0


@pytest.mark.parametrize(
    "value, got",
    [
        ([1j, 2.0], "complex128"),
        (["1.0", "2.0"], "<U3"),
        ([1, 2**70], "object"),
    ],
)
def test_validate_float_array_not_real(value, got):
    with pytest.raises(
        TypeError, match=rf"'value' must contain only real numbers \(got {got}\)"
    ):
        validate_float_array(value)


def test_validate_float_array_shape():
    validate_float_array([1.0, 2.0], shape=(2,))


@pytest.mark.parametrize(
    "value, got",
    [
        ([1.0, 2.0, 3.0], "(3,)"),
        ([], "(0,)"),
        ([[1.0, 2.0]], "(1, 2)"),
    ],
)
def test_validate_float_array_shape_invalid(value, got):
    message = f"'value' must have shape (2,) (got {got})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_float_array(value, shape=(2,))


def test_validate_float_array_ndim():
    validate_float_array([], ndim=1)
    validate_float_array([[1.0, 2.0]], ndim=2)


@pytest.mark.parametrize(
    "value, ndim, got",
    [
        ([[1.0, 2.0]], 1, "(1, 2)"),
        ([[]], 1, "(1, 0)"),
        (1.0, 1, "()"),
        ([1.0, 2.0], 2, "(2,)"),
    ],
)
def test_validate_float_array_ndim_invalid(value, ndim, got):
    message = f"'value' must be a {ndim}D-array (got shape {got})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_float_array(value, ndim=ndim)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_validate_soft_array(dtype):
    array = validate_soft_array(np.array([-np.inf, 0.0, 2.5], dtype=dtype))
    assert array.dtype == np.float64
    np.testing.assert_equal(array, [-np.inf, 0.0, 2.5])
    assert validate_soft_array([]).size == 0


@pytest.mark.parametrize(
    "value, kwargs, message",
    [
        ([[0.0, 1.0]], {"ndim": 1}, "'value' must be a 1D-array"),
        ([[0.0, 1.0]], {"shape": (2,)}, r"'value' must have shape \(2,\)"),
    ],
)
def test_validate_soft_array_invalid(value, kwargs, message):
    with pytest.raises(ValueError, match=message):
        validate_soft_array(value, **kwargs)


@pytest.mark.parametrize(
    "value, got",
    [
        ([0, 1], "int64"),
        (np.array([0, 1], dtype=np.uint8), "uint8"),
        ([True, False], "bool"),
        ([1j, 2.0], "complex128"),
        (["1.0", "2.0"], "<U3"),
    ],
)
def test_validate_soft_array_not_float(value, got):
    message = f"'value' must contain only floats (got {got})"
    with pytest.raises(TypeError, match=escape(message)):
        validate_soft_array(value)


@pytest.mark.parametrize("value", [False, True, np.False_, np.True_])
def test_validate_bool(value):
    boolean = validate_bool(value)
    assert boolean == value
    assert type(boolean) is bool


@pytest.mark.parametrize(
    "value, got",
    [
        (1, "int"),
        ("False", "str"),
        (None, "NoneType"),
        (np.array(True), "ndarray"),
    ],
)
def test_validate_bool_not_bool(value, got):
    with pytest.raises(TypeError, match=rf"'value' must be a boolean \(got {got}\)"):
        validate_bool(value)


@dataclass
class Flagged:
    flag: object

    def __post_init__(self):
        validate_bool(self.flag)


def test_arg_name():
    flag = 1
    with pytest.raises(TypeError, match="'flag' must be a boolean"):
        validate_bool(flag)
    with pytest.raises(TypeError, match="'flag' must be a boolean"):
        validate_bool(
            flag,
        )
    with pytest.raises(TypeError, match="'flag' must be a boolean"):
        Flagged(1)


def test_arg_name_no_source():
    with pytest.raises(TypeError, match="'value' must be a boolean"):
        eval("validate_bool(1)", {"validate_bool": validate_bool})


def test_arg_name_stale_source(monkeypatch: pytest.MonkeyPatch):
    code = compile("validate_bool(1)", "<stale>", "eval")
    monkeypatch.setitem(cache, "<stale>", (3, None, ["x)\n"], "<stale>"))
    with pytest.raises(TypeError, match="'value' must be a boolean"):
        eval(code, {"validate_bool": validate_bool})


def test_validate_log_base():
    assert validate_log_base("e") == "e"
    base = validate_log_base(2)
    assert base == 2.0
    assert type(base) is float


@pytest.mark.parametrize("value", [0, -1.0, 1, 1.0, float("nan"), "f", ""])
def test_validate_log_base_invalid(value):
    with pytest.raises(ValueError, match="'value' must be 'e' or a positive real"):
        validate_log_base(value)


@pytest.mark.parametrize("value", [None, 1j])
def test_validate_log_base_not_real(value):
    with pytest.raises(TypeError, match="'value' must be a real number"):
        validate_log_base(value)


def test_validate_pmf():
    pmf = validate_pmf([1, 0])
    assert pmf.dtype == np.float64
    np.testing.assert_equal(pmf, [1.0, 0.0])


@pytest.mark.parametrize(
    "value, message",
    [
        ([[0.5], [0.5]], r"'value' must be a 1D-array \(got shape \(2, 1\)\)"),
        ([1.5, -0.5], "'value' must be non-negative"),
        ([0.5, 0.6], "'value' must sum to 1.0"),
    ],
)
def test_validate_pmf_invalid(value, message):
    with pytest.raises(ValueError, match=message):
        validate_pmf(value)


def test_validate_pmf_size():
    validate_pmf([0.5, 0.5], size=2)


@pytest.mark.parametrize("value", [[1.0], [0.2, 0.3, 0.5]])
def test_validate_pmf_size_invalid(value):
    message = f"'value' must have size 2 (got {len(value)})"
    with pytest.raises(ValueError, match=escape(message)):
        validate_pmf(value, size=2)


@pytest.mark.parametrize(
    "value, got",
    [
        (["0.5", "0.5"], "<U3"),
        ([0.5j, 0.5], "complex128"),
        ([None, 1], "object"),
    ],
)
def test_validate_pmf_not_real(value, got):
    message = f"'value' must contain only real numbers (got {got})"
    with pytest.raises(TypeError, match=escape(message)):
        validate_pmf(value)


def test_validate_transition_matrix():
    matrix = validate_transition_matrix([[1, 0], [0, 1]])
    assert matrix.dtype == np.float64
    np.testing.assert_equal(matrix, [[1.0, 0.0], [0.0, 1.0]])


@pytest.mark.parametrize(
    "value, message",
    [
        ([0.5, 0.5], r"'value' must be a 2D-array \(got shape \(2,\)\)"),
        ([[1.5, -0.5]], "'value' must be non-negative"),
        ([[0.5, 0.6]], "rows of 'value' must sum to 1.0"),
        ([[0.5, 0.5]], r"'value' must be square \(got shape \(1, 2\)\)"),
    ],
)
def test_validate_transition_matrix_invalid(value, message):
    with pytest.raises(ValueError, match=message):
        validate_transition_matrix(value, square=True)


def test_validate_transition_matrix_not_real():
    value = [["1", "0"], ["0", "1"]]
    with pytest.raises(TypeError, match="'value' must contain only real numbers"):
        validate_transition_matrix(value)


def test_validate_choice():
    x = "b"
    assert validate_choice(x, ["a", "b"]) == "b"


@pytest.mark.parametrize(
    "x, choices, message",
    [
        ("c", ["a", "b"], "'x' must be 'a' or 'b'"),
        (4, [1, 2, 3], "'x' must be 1, 2 or 3"),
        (np.array(["a", "b"]), ["a", "b"], "'x' must be 'a' or 'b'"),
        (np.array(["a"]), ["a", "b"], "'x' must be 'a' or 'b'"),
    ],
)
def test_validate_choice_invalid(x, choices, message):
    with pytest.raises(ValueError, match=message):
        validate_choice(x, choices)


def test_arg_name_partial():
    bit_order = "LSB"
    with pytest.raises(ValueError, match="'bit_order' must be 'LSB-first' or"):
        validate_bit_order(bit_order)  # type: ignore

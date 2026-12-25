import numpy as np

from .._util.validators import validate_float_array


def validate_input_range(input_range: tuple[float, float]) -> tuple[float, float]:
    x_min, x_max = validate_float_array(input_range, shape=(2,)).tolist()
    if not np.isfinite([x_min, x_max]).all():
        raise ValueError(f"'input_range' must be finite (got {(x_min, x_max)})")
    if not x_min < x_max:
        raise ValueError(
            f"'input_range' must satisfy x_min < x_max (got {(x_min, x_max)})"
        )
    return x_min, x_max

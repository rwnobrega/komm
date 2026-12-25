from collections.abc import Callable, Iterator
from itertools import pairwise

import numpy as np
import numpy.typing as npt

from .._util.validators import validate_float_array
from ..types import Array1D


def validate_input_range(input_range: tuple[float, float]) -> tuple[float, float]:
    x_min, x_max = validate_float_array(input_range, shape=(2,)).tolist()
    if not np.isfinite([x_min, x_max]).all():
        raise ValueError(f"'input_range' must be finite (got {(x_min, x_max)})")
    if not x_min < x_max:
        raise ValueError(
            f"'input_range' must satisfy x_min < x_max (got {(x_min, x_max)})"
        )
    return x_min, x_max


def evaluate_pdf(
    input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
    x: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    # Treat overflow and poles as zero
    with np.errstate(all="ignore"):
        pdf = input_pdf(x)
    return np.where(np.isfinite(pdf), pdf, 0.0)


def locate_pdf(
    input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    r = np.geomspace(1e-9, 1e9, num=2**14)
    x = np.concatenate((-r[::-1], [0.0], r))

    # Bisect both ends of the support
    positive = evaluate_pdf(input_pdf, x) > 0
    ends = np.array([np.argmax(positive), x.size - 1 - np.argmax(positive[::-1])])
    inside, outside = x[ends], x[np.clip(ends + [-1, 1], 0, x.size - 1)]
    for _ in range(64):
        middle = (inside + outside) / 2
        positive = evaluate_pdf(input_pdf, middle) > 0
        inside = np.where(positive, middle, inside)
        outside = np.where(positive, outside, middle)
    x_min, x_max = map(float, inside)

    # Mix log and linear grids
    x = np.union1d(np.clip(x, x_min, x_max), np.linspace(x_min, x_max, num=2**14))
    cdf = np.cumsum(evaluate_pdf(input_pdf, (x[:-1] + x[1:]) / 2) * np.diff(x))
    if not np.isclose(cdf[-1], 1.0, atol=1e-2):
        raise ValueError(f"'input_pdf' must integrate to 1 (got {cdf[-1]:.3g})")

    # Range with nearly all the probability
    low, high = np.interp([1e-6, cdf[-1] - 1e-6], cdf, x[1:]).tolist()
    return (x_min, x_max), (low, high)


def split_input(
    input_pdf: Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]],
    support: tuple[float, float],
    bulk: tuple[float, float],
    thresholds: Array1D[np.floating],
    points_per_interval: int,
) -> Iterator[tuple[Array1D[np.floating], Array1D[np.floating]]]:
    x_min, x_max = support
    λ = np.concatenate(([x_min], np.clip(thresholds, x_min, x_max), [x_max]))

    # Smoothstep refines both ends of each interval
    t = (np.arange(points_per_interval) + 0.5) / points_per_interval
    s, ds = t**2 * (3 - 2 * t), 6 * t * (1 - t) / points_per_interval

    # Substitute x = center + scale * tan(u)
    center, scale = (bulk[1] + bulk[0]) / 2, (bulk[1] - bulk[0]) / 4
    for u_min, u_max in pairwise(np.arctan((λ - center) / scale)):
        tan = np.tan(u_min + (u_max - u_min) * s)
        x = center + scale * tan
        dx = scale * (1 + tan**2) * (u_max - u_min) * ds
        yield x, evaluate_pdf(input_pdf, x) * dx

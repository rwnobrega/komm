from functools import reduce

import numpy as np
import numpy.typing as npt


def extended_pmf(pmf: npt.ArrayLike, order: int) -> npt.NDArray[np.floating]:
    return reduce(np.kron, [np.asarray(pmf)] * order)

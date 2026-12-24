import numpy as np

type Array1D[DType: np.generic] = np.ndarray[tuple[int], np.dtype[DType]]
type Array2D[DType: np.generic] = np.ndarray[tuple[int, int], np.dtype[DType]]

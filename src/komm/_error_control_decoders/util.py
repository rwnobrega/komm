import numpy as np
import numpy.typing as npt


def branch_costs(lvalues: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    # Sum of |L| over disagreeing bits, for each output
    costs = np.zeros((*lvalues.shape[:-1], 1))
    for i in range(lvalues.shape[-1]):
        x = lvalues[..., i : i + 1]
        bit0, bit1 = costs + np.maximum(-x, 0), costs + np.maximum(x, 0)
        costs = np.concatenate([bit0, bit1], axis=-1)  # LSB first
    return costs


def codeword_correlations(
    lvalues: npt.NDArray[np.floating], polar: npt.NDArray[np.floating]
) -> npt.NDArray[np.floating]:
    finite = np.isfinite(lvalues)
    if np.all(finite):
        return lvalues @ polar.T
    # Codewords against infinite L-values get -inf
    signs = np.where(finite, 0.0, np.sign(lvalues))
    agree = signs @ polar.T == np.abs(signs).sum(axis=-1, keepdims=True)
    correlations = np.where(finite, lvalues, 0.0) @ polar.T
    return np.where(agree, correlations, -np.inf)


def marginalize(
    log_posteriors: npt.NDArray[np.floating],
    bits: npt.NDArray[np.integer],
) -> npt.NDArray[np.floating]:
    # L-value of each bit
    peaks = np.max(log_posteriors, axis=-1, keepdims=True)
    posteriors = np.exp(log_posteriors - peaks)
    p0, p1 = posteriors @ (bits == 0), posteriors @ (bits == 1)
    if np.all(np.minimum(p0, p1) > 1e-300):
        return np.log(p0) - np.log(p1)
    # Near zero, sum in log domain
    metrics = log_posteriors[..., np.newaxis]
    l0 = np.logaddexp.reduce(np.where(bits == 0, metrics, -np.inf), axis=-2)
    l1 = np.logaddexp.reduce(np.where(bits == 1, metrics, -np.inf), axis=-2)
    return l0 - l1

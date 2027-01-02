import numpy as np
import numpy.typing as npt

from .._finite_state_machine.Trellis import Trellis
from .._finite_state_machine.TrellisSection import TrellisSection
from .._util.matrices import row_span, trellis_oriented_form
from .._util.progress import tqdm_iter
from ..types import Array1D, Array2D


def extended_parity_submatrix(
    parity_submatrix: Array2D[np.integer],
) -> Array2D[np.integer]:
    last_column = (1 + np.sum(parity_submatrix, axis=1)) % 2
    extended_parity_submatrix = np.hstack([parity_submatrix, last_column[np.newaxis].T])
    return extended_parity_submatrix


def systematic_positions(
    generator_matrix: Array2D[np.integer],
) -> Array1D[np.integer] | None:
    # Column of each unit vector, if all present
    unit = (generator_matrix == 1) & (generator_matrix.sum(axis=0) == 1)
    if not unit.any(axis=1).all():
        return None
    return np.argmax(unit, axis=1)


def span_weight_distribution(matrix: Array2D[np.integer]) -> list[int]:
    n = matrix.shape[1]
    # Packed bits: faster XOR and popcount.
    packed = np.packbits(matrix, axis=1)
    # Batches of up to 2**10 words.
    low, high = row_span(packed[:10]), row_span(packed[10:])
    distribution = np.zeros(n + 1, dtype=int)
    desc = "Computing codeword weight distribution"
    for offset in tqdm_iter(high, desc, unit_scale=len(low)):
        weights = np.bitwise_count(low ^ offset).sum(axis=1, dtype=int)
        distribution += np.bincount(weights, minlength=n + 1)
    return distribution.tolist()


def trellis_weight_distribution(trellis: Trellis) -> list[int]:
    # counts[s, w]: paths of weight w into state s
    counts = np.ones((1, 1), dtype=object)
    for t, section in enumerate(trellis, start=1):
        new_counts = np.zeros((section.num_next_states, t + 1), dtype=object)
        for x in range(2):
            states = np.flatnonzero(section.transitions[:, x] >= 0)
            next_states = section.transitions[states, x]
            np.add.at(new_counts[:, x : x + t], next_states, counts[states])
        counts = new_counts
    return counts[0].tolist()


def syndrome_trellis(check_matrix: npt.ArrayLike) -> Trellis:
    # States: partial syndromes of active rows
    tof = trellis_oriented_form(check_matrix)
    n = tof.shape[1]
    first = np.argmax(tof, axis=1)
    last = n - 1 - np.argmax(tof[:, ::-1], axis=1)
    x = np.array([0, 1])  # Code bit, the single label
    sections: list[TrellisSection] = []
    for t in range(n):
        # Rows active at time t, or starting
        rows = np.flatnonzero((first <= t) & (t <= last))
        active, ending = first[rows] < t, last[rows] == t
        num_active = int(np.count_nonzero(active))
        num_states = 2**num_active
        bits = np.zeros((num_states, rows.size), dtype=int)
        bits[:, active] = (np.arange(num_states)[:, None] >> np.arange(num_active)) & 1
        # Partial syndromes after bit x
        syndromes = bits[:, None, :] ^ (tof[rows, t] * x[:, None])
        valid = ~syndromes[..., ending].any(axis=-1)
        weights = 1 << np.arange(np.count_nonzero(~ending))
        transitions = np.where(valid, syndromes[..., ~ending] @ weights, -1)
        sections.append(TrellisSection(transitions))
    return Trellis(sections)

import matplotlib.pyplot as plt
import numpy as np

import komm

STYLE = "default"


def plot(smaller=False):
    bits = komm.LegendreSequence(19).bits
    words = [np.ones(19, dtype=int), *(np.roll(bits, i) for i in range(19))]
    i, j = np.indices((20, 19))
    gray = smaller & ((i >= 16) | (j == 0))
    edges = np.where(gray, "0.78", "black")
    faces = np.where(words, edges, "white")
    fig, ax = plt.subplots(figsize=(4, 4.2))
    ax.scatter(j, i, s=11**2, c=faces.flat, edgecolors=edges.flat, lw=0.8)
    if smaller:
        ax.add_patch(plt.Rectangle((0.5, -0.5), 18, 16, fc="none", ec="C0", lw=2))
    ax.set(aspect="equal", xlim=(-0.6, 18.6), ylim=(19.6, -0.6))
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    return fig

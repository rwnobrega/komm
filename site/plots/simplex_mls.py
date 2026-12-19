from itertools import combinations, product

import matplotlib.pyplot as plt

import komm

STYLE = "default"

LABELS = {
    "000": (-0.07, -0.08),
    "001": (-0.13, 0.0),
    "010": (0.13, 0.06),
    "011": (-0.07, 0.08),
    "100": (0.05, -0.08),
    "101": (0.15, 0.0),
    "110": (0.14, 0.0),
    "111": (0.07, 0.08),
}


def project(word):
    x, y, z = word
    return x + 0.5 * y, z + 0.35 * y


def line(ax, u, v, **kwargs):
    ax.plot(*zip(project(u), project(v)), solid_capstyle="round", **kwargs)


def plot():
    words = [tuple(word) for word in komm.SimplexCode(2).codewords().tolist()]
    cube = list(product([0, 1], repeat=3))
    fig, ax = plt.subplots(figsize=(4.6, 4))
    for u, v in combinations(cube, 2):
        if sum(a != b for a, b in zip(u, v)) == 1:
            hidden = (0, 1, 0) in (u, v)
            line(ax, u, v, color="0.65", lw=1, ls="--" if hidden else "-")
    for u, v in combinations(words, 2):
        hidden = {u, v} == {(0, 1, 1), (1, 1, 0)}
        line(ax, u, v, color="C0", lw=2, ls="--" if hidden else "-")
    for tip, alpha in [((0, 1, 1), 0.1), ((1, 1, 0), 0.2)]:
        face = [project(word) for word in [(0, 0, 0), (1, 0, 1), tip]]
        ax.fill(*zip(*face), color="C0", alpha=alpha, lw=0)
    for word in cube:
        label = "".join(map(str, word))
        x, y = project(word)
        dx, dy = LABELS[label]
        color = "C0" if word in words else "0.5"
        ax.plot(x, y, "o", color=color, ms=8 if word in words else 4)
        ax.text(x + dx, y + dy, label, color=color, ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig

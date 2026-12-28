# Properties of maximum-length sequences
# https://komm.dev/gallery/mls-properties/

# %%
import numpy as np
import komm

mls = komm.LFSRSequence(feedback_polynomial=0b100101)
print(mls.bits)

# %%
windows = [np.roll(mls.bits, -i)[:5] for i in range(31)]
print(np.sort(komm.bits_to_int(np.concatenate(windows), width=5)))

# %%
print(np.bincount(mls.bits))

# %%
from itertools import groupby

lengths = [len(list(run)) for _, run in groupby(mls.bits)]
print(np.bincount(lengths))

# %%
print(np.array_equal(mls.bits ^ np.roll(mls.bits, 1), np.roll(mls.bits, 18)))

# %%
print(mls.cyclic_autocorrelation())

# %%
komm.global_rng.set(np.random.default_rng(seed=42))

mls = komm.LFSRSequence(feedback_polynomial=0b10001001)
coin = komm.DiscreteMemorylessSource(2)
tosses = komm.BinarySequence(coin.emit(127))
ell = np.arange(-63, 64)
examples = {
    "MLS": mls.cyclic_autocorrelation(ell),
    "Coin tosses": tosses.cyclic_autocorrelation(ell),
}

# %%
import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 1, sharex=True, sharey=True)
for ax, name in zip(axs, examples):
    ax.vlines(ell, 0, examples[name], lw=2)
    ax.set(ylabel=name)
    ax.set_axisbelow(True)
    ax.grid()
axs[-1].set(xlabel=r"$\ell$")
plt.show()

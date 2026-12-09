# Lempel–Ziv 78 and the entropy rate
# https://komm.dev/gallery/lz78-entropy-rate/

# %%
import numpy as np
import komm

komm.global_rng.set(np.random.default_rng(seed=42))

source = komm.MarkovSource(
    transitions=[[0, 1], [2, 3], [0, 1], [2, 3]],
    pmfs=[[0.9, 0.1], [0.5, 0.5], [0.5, 0.5], [0.1, 0.9]],
)
print(source.entropy_rate())
pi = source.chain.stationary_distribution()
pmf = pi @ source.pmfs  # Of each symbol
print(pmf)
print(komm.entropy(pmf))

# %%
x = source.emit(10_000_000)
print(x[:23])
lz78 = komm.LempelZiv78Code(2)
print(lz78.source_to_tokens(x[:23]))

# %%
coin = komm.DiscreteMemorylessSource(2)
z = coin.emit(10_000_000)

ns = np.logspace(2, 7, 11).astype(int)
rates_source = [lz78.encode(x[:n]).size / n for n in ns]
rates_coin = [lz78.encode(z[:n]).size / n for n in ns]

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.semilogx(ns, rates_source, "o-", label="Markov source")
ax.semilogx(ns, rates_coin, "s-", label="Fair coin")
ax.axhline(source.entropy_rate(), color="C0", ls="--")
ax.axhline(1, color="C1", ls="--")
ax.set(xlabel="Sequence length", ylabel="Rate (bits per symbol)", ylim=(0, 1.5))
ax.grid(which="both")
ax.legend()
plt.show()

# Coset leaders of a Reed–Muller code
# https://komm.dev/gallery/reed-muller-coset-leaders/

# %%
from math import comb
import numpy as np
import komm

code = komm.ReedMullerCode(5, 1)
n, k, d = code.length, code.dimension, code.minimum_distance()
print(n, k, d)
alpha = [
    1, 32, 496, 4960, 35960, 201376, 906192, 3365856,
    10119795, 21288320, 22064064, 8693888, 427924,
] + [0] * 20
print(sum(alpha) == 2**(n - k))

# %%
f_syndrome = np.array([alpha[w] / comb(n, w) for w in range(n + 1)])
print(np.round(f_syndrome[7:14], 4))

# %%
rng = np.random.default_rng(seed=42)
others = code.codewords()[1:]
f_cautious = []
for w in range(n + 1):
    errors = (rng.random((10_000, n)).argsort(axis=1) < w).astype(int)
    distances = w + others.sum(axis=1) - 2 * errors @ others.T
    f_cautious.append(np.mean((distances > w).all(axis=1)))
print(np.round(f_cautious[7:12], 4))

# %%
decoder = komm.ReedDecoder(code)
f_reed = []
for w in range(n + 1):
    errors = (rng.random((10_000, n)).argsort(axis=1) < w).astype(int)
    messages_hat = decoder.decode(errors)
    f_reed.append(np.mean(~messages_hat.any(axis=1)))
print(np.round(f_reed[7:18], 4))

# %%
def block_error(f, p):
    w = np.arange(n + 1)
    counts = f * np.array([comb(n, i) for i in w])
    p = np.asarray(p)[..., np.newaxis]
    return 1 - np.sum(counts * p**w * (1 - p) ** (n - w), axis=-1)

fractions = {
    "Syndrome": f_syndrome,
    "Cautious": f_cautious,
    "Reed": f_reed,
    "Bounded distance": (np.arange(n + 1) <= 7).astype(float),
}

# %%
import matplotlib.pyplot as plt

ps = np.linspace(0.02, 0.25, 47)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for name, f in fractions.items():
    ax1.plot(range(17), f[:17], "o-", label=name)
    ax2.semilogy(ps, block_error(f, ps), label=name)
ax1.set(xlabel="Weight $w$", ylabel="Fraction corrected")
ax2.set(xlabel="$p$", ylabel="BLER", ylim=(1e-9, 1))
ax1.set_xticks(range(0, 17, 2))
ax1.grid()
ax2.grid(which="both")
ax2.legend(loc="lower right")
fig.tight_layout()
plt.show()

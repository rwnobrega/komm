# Syndrome decoding without a table
# https://komm.dev/gallery/syndrome-search/

# %%
from itertools import combinations, islice, product

import numpy as np
import komm

def error_patterns(n):
    for w in range(n + 1):
        for ones in combinations(range(n), w):
            e = np.zeros(n, dtype=int)
            e[list(ones)] = 1
            yield e

print(np.array(list(islice(error_patterns(5), 8))))

# %%
def decode(code, r):
    H = code.check_matrix
    for tries, e in enumerate(error_patterns(code.length), start=1):
        s = (r ^ e) @ H.T % 2
        if not s.any():
            return r ^ e, tries

code = komm.BlockCode(generator_matrix=[
    [1, 0, 0, 1, 1],
    [0, 1, 1, 1, 0],
])
print(decode(code, [1, 1, 1, 1, 1]))
print(decode(code, [1, 1, 0, 0, 0]))

# %%
decoder = komm.SyndromeTableDecoder(code)
words = np.array(list(product([0, 1], repeat=5)))
decoded = np.array([decode(code, r)[0] for r in words])
print(np.array_equal(decoded, decoder.decode_to_codeword(words)))

# %%
rng = np.random.default_rng(seed=42)
komm.global_rng.set(rng)

code = komm.GolayCode()
source = komm.DiscreteMemorylessSource(2)
ps = np.logspace(-3, -1, 9)
mean_tries, max_tries = [], []
for p in ps:
    channel = komm.BinarySymmetricChannel(p)
    v = code.encode(source.emit((1000, code.dimension)))
    tries = [decode(code, r)[1] for r in channel.transmit(v)]
    mean_tries.append(np.mean(tries))
    max_tries.append(np.max(tries))

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.loglog(ps, mean_tries, "o-", label="Mean")
ax.loglog(ps, max_tries, "s-", label="Maximum")
ax.axhline(2048, color="k", ls="--")
ax.set(xlabel="$p$", ylabel="Error patterns tried", ylim=(1, 1e4))
ax.grid(which="both")
ax.legend()
plt.show()

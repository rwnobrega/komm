# Hadamard codes from Legendre sequences
# https://komm.dev/gallery/hadamard-legendre/

# %%
import numpy as np
import komm

legendre = komm.LegendreSequence(19)
print(legendre.bits)
print(legendre.cyclic_autocorrelation())

# %%
def legendre_code(p):
    bits = komm.LegendreSequence(p).bits
    shifts = [np.roll(bits, i) for i in range(p)]
    return komm.Codebook([np.ones(p, dtype=int), *shifts])

code = legendre_code(19)
print(code.codeword_distance_distribution())

# %%
hadamard = (-1) ** np.insert(code.codewords(), 0, 0, axis=1)
print(np.array_equal(hadamard @ hadamard.T, 20 * np.eye(20)))

# %%
for p in [3, 7, 11, 19, 23, 31, 43, 47]:
    d = (p + 1) // 2
    lengths = np.cumsum(np.ceil(d / 2.0 ** np.arange(p)))
    k = np.sum(lengths <= p)
    print(p, legendre_code(p).size, 2**k)

# %%
print(komm.Codebook.is_equivalent(legendre_code(3), komm.SimplexCode(2)))
print(komm.Codebook.is_equivalent(legendre_code(7), komm.SimplexCode(3)))
print(komm.Codebook.is_equivalent(legendre_code(31), komm.SimplexCode(5)))

# %%
smaller = komm.Codebook(code.codewords()[:16, 1:])
print(smaller.length, smaller.size, smaller.minimum_distance())

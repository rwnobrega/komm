# Simplex codes and maximum-length sequences
# https://komm.dev/gallery/simplex-mls/

# %%
import numpy as np
import komm

mls = komm.LFSRSequence(feedback_polynomial=0b10011)
print(mls.bits)

# %%
shifts = [np.roll(mls.bits, i) for i in range(15)]
code = komm.Codebook([np.zeros(15, dtype=int), *shifts])
print(code.codeword_distance_distribution())
print(code.is_linear())

# %%
cyclic = komm.CyclicCode(length=15, check_polynomial=0b10011)
print(sorted(cyclic.codewords().tolist()) == sorted(code.codewords().tolist()))

# %%
print(komm.Codebook.is_equivalent(code, komm.SimplexCode(4)))

# %%
longer = komm.Codebook(np.insert(code.codewords(), 0, 0, axis=1))
sequences = [komm.WalshHadamardSequence(16, index=i) for i in range(16)]
walsh = komm.Codebook([s.bits for s in sequences])
print(komm.Codebook.is_equivalent(longer, walsh))

# %%
points = (-1) ** code.codewords()
const = komm.SimplexConstellation(16)
gram = 16 * const.matrix @ const.matrix.T
print(np.array_equal(points @ points.T, gram))

# %%
points = (-1) ** longer.codewords()
const = komm.OrthogonalConstellation(16)
gram = 16 * const.matrix @ const.matrix.T
print(np.array_equal(points @ points.T, gram))

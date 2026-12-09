# Standard array and syndrome decoding
# https://komm.dev/gallery/standard-array/

# %%
import numpy as np
import komm

def bits(word):
    return "".join(map(str, word))

code = komm.BlockCode(generator_matrix=[
    [1, 0, 0, 1, 1],
    [0, 1, 1, 1, 0],
])
array = code.coset_leaders()[:, np.newaxis] ^ code.codewords()
print(array.shape)

for row in array:
    print(*[bits(word) for word in row])

# %%
for i, leader in enumerate(array[:, 0]):
    print(i, bits(code.check(leader)), bits(leader))

for j, codeword in enumerate(array[0, :]):
    print(j, bits(code.inverse_encode(codeword)), bits(codeword))

# %%
r = [1, 1, 1, 1, 1]
i = komm.from_binary(code.check(r))
print(r ^ array[i, 0])

decoder = komm.SyndromeTableDecoder(code)
print(decoder.decode_to_codeword(r))

# QR code format information
# https://komm.dev/gallery/qr-format/

# %%
import numpy as np
import komm

code = komm.BCHCode(mu=4, delta=7)
print((code.length, code.dimension, code.minimum_distance()))
print(code.generator_polynomial)

# %%
def bits(word):
    return "".join(map(str, word))

mask = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0])
decoder = komm.BerlekampDecoder(code)

def encode(message):
    return code.encode(message[::-1])[::-1] ^ mask

def decode(word):
    return decoder.decode((word ^ mask)[::-1])[::-1]

# %%
message = [0, 0, 1, 0, 1]
word = encode(message)
print(bits(word))

# %%
levels = [[0, 1], [0, 0], [1, 1], [1, 0]]  # L, M, Q, H
for i in range(8):
    pattern = komm.to_binary(i, width=3, bit_order="MSB-first")
    words = [encode(level + pattern) for level in levels]
    print(bits(pattern), *[bits(word) for word in words])

# %%
received = word.copy()
received[[1, 7, 12]] ^= 1  # Three errors
print(bits(received))
print(decode(received))

# %%
from itertools import combinations

count = 0
for w in range(4):
    for positions in combinations(range(15), w):
        received = word.copy()
        received[list(positions)] ^= 1
        count += np.array_equal(decode(received), message)
print(count)

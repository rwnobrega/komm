# Nadler code
# https://komm.dev/gallery/nadler-code/

# %%
from itertools import product

import numpy as np
import komm

table = [
    "00000 1100010", "00000 0011101", "10001 1000101", "10001 0111010",
    "01001 0001011", "01001 1110100", "11011 0010110", "11011 1101001",
    "00011 0101100", "00011 1010011", "11000 1011000", "11000 0100111",
    "01010 0110001", "01010 1001110", "10010 1111111", "10010 0000000",
    "00101 0000110", "00101 1111001", "10100 0010011", "10100 1101100",
    "01100 1000001", "01100 0111110", "11110 0001101", "11110 1110010",
    "00110 1010100", "00110 0101011", "11101 0100000", "11101 1011111",
    "01111 0011000", "01111 1100111", "10111 1001010", "10111 0110101",
]
nadler = np.array([[int(b) for b in row if b != " "] for row in table])

# %%
x = nadler[0] ^ nadler[2] ^ nadler[4]
print(any(np.array_equal(x, v) for v in nadler))

# %%
def codeword_distance_distribution(codewords):
    M, n = codewords.shape
    distances = np.sum(codewords[:, np.newaxis] ^ codewords, axis=-1)
    return np.bincount(distances.ravel(), minlength=n + 1) / M

print(codeword_distance_distribution(nadler))

# %%
rm = komm.ReedMullerCode(mu=4, rho=1)
G = np.delete(rm.generator_matrix, [1, 2, 4, 8], axis=1)
linear = komm.BlockCode(generator_matrix=G)
print(linear.codeword_weight_distribution())

# %%
def received_distance_distribution(codewords):
    M, n = codewords.shape
    received = np.array(list(product([0, 1], repeat=n)))
    distances = np.sum(received[:, np.newaxis] ^ codewords, axis=-1)
    d = np.min(distances, axis=-1)
    return np.bincount(d, minlength=n + 1) / M

alpha_nadler = received_distance_distribution(nadler)
print(alpha_nadler)

# %%
alpha_linear = linear.coset_leader_weight_distribution()
print(alpha_linear)

# %%
import matplotlib.pyplot as plt


def block_error(alpha, p):
    n = len(alpha) - 1
    i = np.arange(n + 1)
    return 1 - np.sum(alpha * p**i * (1 - p) ** (n - i))


ps = np.logspace(-3, np.log10(0.5))
fig, ax = plt.subplots()
ax.loglog(ps, [block_error(alpha_nadler, p) for p in ps], label="Nadler's code")
ax.loglog(ps, [block_error(alpha_linear, p) for p in ps], label="Linear code")
ax.set(xlabel="$p$", ylabel=r"$P_\mathrm{B}$")
ax.grid(which="both")
ax.legend()
plt.show()

# %%
parity = np.sum(nadler, axis=1, keepdims=True) % 2
vanlint = np.delete(np.hstack([nadler, parity]), 2, axis=1)
print(codeword_distance_distribution(vanlint))

# %%
print(received_distance_distribution(vanlint))

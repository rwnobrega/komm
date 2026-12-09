# Extended Huffman codes
# https://komm.dev/gallery/extended-huffman/

# %%
import numpy as np
import komm

pmf = [0.8, 0.02, 0.18]
print(komm.entropy(pmf))

code = komm.HuffmanCode(pmf)
print(code.codewords)
print(code.average_length(pmf))

# %%
pmf2 = np.kron(pmf, pmf)
code2 = komm.HuffmanCode(pmf2)
for i, word in enumerate(code2.codewords):
    print(divmod(i, 3), f"{pmf2[i]:.4f}", "".join(map(str, word)))
print(code2.average_length(pmf2))
print(code2.average_length(pmf2) / 2)

# %%
from functools import reduce

ks = np.arange(1, 9)
rates = []
for k in ks:
    pmf_k = reduce(np.kron, [pmf] * k)
    code_k = komm.HuffmanCode(pmf_k)
    rates.append(code_k.average_length(pmf_k) / k)

redundancy = np.array(rates) - komm.entropy(pmf)

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.semilogy(ks, redundancy, "o-", label="Huffman")
ax.semilogy(ks, 1 / ks, "--", label="$1/k$")
ax.set(xlabel="$k$", ylabel=r"$R_k - \mathrm{H}$")
ax.grid(which="both")
ax.legend()
plt.show()

# %%
x = np.array([0, 0, 0, 2, 0, 0, 2, 0])
pairs = x.reshape(-1, 2)
print(pairs)
u = 3 * pairs[:, 0] + pairs[:, 1]
print(u)
y = code2.encode(u)
print(y)

# %%
u_hat = code2.decode(y)
print(u_hat)
pairs_hat = np.column_stack([u_hat // 3, u_hat % 3])
x_hat = pairs_hat.ravel()
print(x_hat)

# %%
print(np.ravel_multi_index(pairs.T, (3, 3)))
print(np.column_stack(np.unravel_index(u_hat, (3, 3))).ravel())

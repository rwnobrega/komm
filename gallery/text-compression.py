# Text compression
# https://komm.dev/gallery/text-compression/

# %%
import numpy as np
import komm

x = np.fromfile("alice29.txt", dtype=np.uint8)
print(x.size)
print(x[253:315].tobytes())

# %%
print(np.unique(x).size)
pmf = np.bincount(x, minlength=256) / x.size
ranking = np.argsort(pmf, kind="stable")[::-1]  # Most frequent first
print(bytes(ranking[:15].tolist()))

# %%
import matplotlib.pyplot as plt

groups = {
    "Lowercase": range(ord("a"), ord("z") + 1),
    "Uppercase": range(ord("A"), ord("Z") + 1),
    "Space": [ord(" ")],
    "Line breaks": [ord("\r"), ord("\n")],
}

fig, ax = plt.subplots()
ax.bar(range(128), pmf[:128], width=1, color="gray")
for label, codes in groups.items():
    ax.bar(codes, pmf[codes], width=1, label=label)
ax.set(xlabel="Byte value", ylabel="Probability")
ax.legend()
plt.show()

# %%
print(komm.entropy(pmf))
huffman = komm.HuffmanCode(pmf)
print(huffman.average_length(pmf))

# %%
window = dict(search_size=2**16, lookahead_size=16)
codes = {
    "Huffman": huffman,
    "LZ77": komm.LempelZiv77Code(**window, source_cardinality=256),
    "LZSS": komm.LempelZivSSCode(**window, source_cardinality=256),
    "LZ78": komm.LempelZiv78Code(source_cardinality=256),
    "LZW": komm.LempelZivWelchCode(source_cardinality=256),
}
outputs = {name: code.encode(x) for name, code in codes.items()}
rates = {name: y.size / x.size for name, y in outputs.items()}

# %%
x_hats = [codes[name].decode(y) for name, y in outputs.items()]
print(all(np.array_equal(x_hat, x) for x_hat in x_hats))

# %%
fig, ax = plt.subplots()
bars = ax.barh(list(rates.keys()), list(rates.values()))
ax.bar_label(bars, fmt="%.2f", label_type="center", color="white")
ax.axvline(komm.entropy(pmf), color="k", ls="--", label="Entropy")
ax.set(xlabel="Rate (bits per character)", xlim=(0, 5))
ax.invert_yaxis()
ax.legend(loc="lower right")
plt.show()

# Huffman codes for LZSS tokens
# https://komm.dev/gallery/lzss-huffman/

# %%
import numpy as np
import komm

x = np.fromfile("alice29.txt", dtype=np.uint8)
lzss = komm.LempelZivSSCode(
    search_size=2**16,
    lookahead_size=16,
    source_cardinality=256,
)
tokens = lzss.source_to_tokens(x)
print(tokens[:5])

# %%
references = sum(t[0] for t in tokens)
literals = len(tokens) - references
print(literals, references)
fixed = {
    "Literals": 9 * literals,
    "Lengths": 5 * references,
    "Pointers": 16 * references,
}
print(sum(fixed.values()) / x.size)

# %%
symbols = [256 + t[2] - 1 if t[0] else t[1] for t in tokens]
print(symbols[:5])

# %%
pointers = [t[1] for t in tokens if t[0]]
sizes = [p.bit_length() for p in pointers]
print(pointers[:5], sizes[:5])

# %%
def huffman_lengths(symbols):
    values, counts = np.unique(symbols, return_counts=True)
    code = komm.HuffmanCode(counts / counts.sum())
    return dict(zip(values.tolist(), code.lengths))

symbol_lengths = huffman_lengths(symbols)
size_lengths = huffman_lengths(sizes)
huffman = {
    "Literals": sum(symbol_lengths[s] for s in symbols if s < 256),
    "Lengths": sum(symbol_lengths[s] for s in symbols if s >= 256),
    "Pointers": sum(size_lengths[k] + k - 1 for k in sizes),
    "Header": 8 * (272 + 17),
}
print(sum(huffman.values()) / x.size)

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 2.4), layout="constrained")
methods = ["Fixed widths", "Huffman codes"]
left = np.zeros(2)
for part in huffman:
    rates = np.array([fixed.get(part, 0), huffman[part]]) / x.size
    bars = ax.barh(methods, rates, left=left, label=part)
    if part != "Header":  # Too thin for a label
        ax.bar_label(bars, fmt="%.2f", label_type="center", color="white")
    left += rates
ax.bar_label(bars, labels=[f"{r:.2f}" for r in left], padding=3)
ax.set(xlabel="Rate (bits per character)", xlim=(0, 3.5))
ax.invert_yaxis()
fig.legend(loc="outside upper center", ncols=4)
plt.show()

# %%
for part in fixed:
    n = literals if part == "Literals" else references
    print(f"{part:8} {fixed[part] / n:5.2f} {huffman[part] / n:5.2f}")

# %%
print(sum(k - 1 for k in sizes) / x.size)

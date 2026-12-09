# Hard- and soft-decision decoding
# https://komm.dev/gallery/hard-soft-decoding/

# %%
import numpy as np
import komm

code = komm.HammingCode(3)
n, k = code.length, code.dimension
M = 2**k
points = (-1.0) ** code.codewords()
constellation = komm.Constellation(points)

# %%
r = np.array([0.8, -0.2, -0.1, 1.1, 0.9, 1.2, 1.0])
b = (r < 0).astype(int)
print(b)
h = (-1.0) ** b
print(h)
print(constellation.closest_indices(h))
print(constellation.closest_indices(r))

# %%
hdd_decoder = komm.ExhaustiveCodewordDecoder(code, input_type="hard")
print(hdd_decoder.decode(b))

sdd_decoder = komm.ExhaustiveCodewordDecoder(code, input_type="soft")
n0 = 1.0
l_values = 4 * r / n0
print(sdd_decoder.decode(l_values))

# %%
rng = np.random.default_rng(seed=42)
komm.global_rng.set(rng)

source = komm.DiscreteMemorylessSource(M)
eb = constellation.mean_energy() / k
ebn0_db = np.arange(8)
ebn0 = 10 ** (ebn0_db / 10)
bler_hdd, bler_sdd = [], []
for n0 in eb / ebn0:
    channel = komm.GaussianChannel(n0 / 2)
    num_errors_hdd = num_errors_sdd = num_blocks = 0
    while num_errors_sdd < 100:
        messages = source.emit(10_000)
        symbols = constellation.indices_to_symbols(messages)
        received = channel.transmit(symbols)
        hard = np.sign(received)
        messages_hdd = constellation.closest_indices(hard)
        messages_sdd = constellation.closest_indices(received)
        num_errors_hdd += np.sum(messages != messages_hdd)
        num_errors_sdd += np.sum(messages != messages_sdd)
        num_blocks += messages.size
    bler_hdd.append(num_errors_hdd / num_blocks)
    bler_sdd.append(num_errors_sdd / num_blocks)

# %%
rate = code.rate
p = komm.gaussian_q(np.sqrt(2 * rate * ebn0))
q = 1 - p
alpha = code.coset_leader_weight_distribution()
hdd_formula = 1 - sum(alpha[w] * p**w * q ** (n - w) for w in range(n + 1))

# %%
def pairwise(w):
    return komm.gaussian_q(np.sqrt(2 * w * rate * ebn0))

A = code.codeword_weight_distribution()
sdd_bound = sum(A[w] * pairwise(w) for w in range(1, n + 1))
uncoded = 1 - (1 - komm.gaussian_q(np.sqrt(2 * ebn0))) ** k

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.semilogy(ebn0_db, uncoded, "k--", label="Uncoded")
ax.semilogy(ebn0_db, hdd_formula, "C0", label="Hard, formula")
ax.semilogy(ebn0_db, bler_hdd, "C0o", label="Hard, simulation")
ax.semilogy(ebn0_db, sdd_bound, "C1", label="Soft, union bound")
ax.semilogy(ebn0_db, bler_sdd, "C1s", label="Soft, simulation")
ax.set(xlabel=r"$E_\mathrm{b}/N_0$ (dB)", ylabel="BLER", ylim=(1e-4, 1))
ax.set_xticks(ebn0_db)
ax.grid(which="both")
ax.legend(loc="lower left")
plt.show()

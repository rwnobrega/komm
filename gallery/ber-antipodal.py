# BER of binary antipodal signaling
# https://komm.dev/gallery/ber-antipodal/

# %%
import numpy as np
import komm

rng = np.random.default_rng(seed=42)
komm.global_rng.set(rng)

source = komm.DiscreteMemorylessSource(2)
constellation = komm.PAMConstellation(2)
eb = constellation.mean_energy()
ebn0_db = np.arange(11)
ebn0 = 10 ** (ebn0_db / 10)
ber = []
for n0 in eb / ebn0:
    channel = komm.GaussianChannel(n0 / 2)
    num_errors = num_bits = 0
    while num_errors < 100:
        bits = source.emit(1_000_000)
        symbols = constellation.indices_to_symbols(bits)
        received = channel.transmit(symbols)
        bits_hat = constellation.closest_indices(received)
        num_errors += np.sum(bits != bits_hat)
        num_bits += bits.size
    ber.append(num_errors / num_bits)

ber_theory = komm.gaussian_q(np.sqrt(2 * ebn0))

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.semilogy(ebn0_db, ber_theory, "C0", label="Theory")
ax.semilogy(ebn0_db, ber, "C0o", label="Simulation")
ax.axhline(1e-5, color="k", ls="--")
ax.set(xlabel=r"$E_\mathrm{b}/N_0$ (dB)", ylabel="BER", ylim=(1e-6, 1e-1))
ax.set_xticks(ebn0_db)
ax.grid(which="both")
ax.legend()
plt.show()

# %%
from math import log10

print(10 * log10(komm.gaussian_q_inv(1e-5) ** 2 / 2))

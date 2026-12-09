# BER of Viterbi decoding
# https://komm.dev/gallery/ber-viterbi/

# %%
import numpy as np
import komm

code = komm.ConvolutionalCode([[0b011, 0b101, 0b111]])
print(code.free_distance())

# %%
table = code.path_weight_distribution(60)
B = np.arange(len(table)) @ table
print(B[7:11])

# %%
rng = np.random.default_rng(seed=42)
komm.global_rng.set(rng)

terminated = komm.TerminatedConvolutionalCode(code, num_blocks=1000)
decoder = komm.ViterbiDecoder(terminated, input_type="soft")
source = komm.DiscreteMemorylessSource(2)
rate = terminated.rate
eb = 1 / rate
ebn0_db = np.arange(11)
ebn0 = 10 ** (ebn0_db / 10)
ber = []
for n0 in eb / ebn0[:7]:
    channel = komm.GaussianChannel(n0 / 2)
    num_errors = num_bits = 0
    while num_errors < 100:
        bits = source.emit((100, terminated.dimension))
        received = channel.transmit((-1.0) ** terminated.encode(bits))
        bits_hat = decoder.decode(4 * received / n0)
        num_errors += np.sum(bits != bits_hat)
        num_bits += bits.size
    ber.append(num_errors / num_bits)

# %%
def pairwise(j):
    return komm.gaussian_q(np.sqrt(2 * j * rate * ebn0[2:8]))

bound = sum(B[j] * pairwise(j) for j in range(len(B)))
uncoded = komm.gaussian_q(np.sqrt(2 * ebn0))

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.semilogy(ebn0_db, uncoded, "k--", label="Uncoded")
ax.semilogy(ebn0_db[2:8], bound, "C0", label="Union bound")
ax.semilogy(ebn0_db[:7], ber, "C0o", label="Simulation")
ax.set(xlabel=r"$E_\mathrm{b}/N_0$ (dB)", ylabel="BER", ylim=(1e-6, 1e-1))
ax.set_xticks(ebn0_db)
ax.grid(which="both")
ax.legend(loc="lower left")
plt.show()

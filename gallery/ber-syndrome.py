# BER of syndrome decoding
# https://komm.dev/gallery/ber-syndrome/

# %%
import numpy as np
import komm

def coefficients(code):
    n, k = code.length, code.dimension
    array = code.coset_leaders()[:, np.newaxis] ^ code.codewords()
    counts = [np.bincount(col, minlength=n + 1) for col in array.sum(-1).T]
    message_weights = code.inverse_encode(code.codewords()).sum(axis=-1)
    return counts[0], message_weights @ counts / k

def evaluate(c, p):
    n = len(c) - 1
    w = np.arange(n + 1)
    p = np.asarray(p)[..., np.newaxis]
    return np.sum(c * p**w * (1 - p) ** (n - w), axis=-1)

# %%
code = komm.HammingCode(3)
alpha, beta = coefficients(code)
print(alpha)
print(beta)

# %%
rng = np.random.default_rng(seed=42)
komm.global_rng.set(rng)

source = komm.DiscreteMemorylessSource(2)
decoder = komm.SyndromeTableDecoder(code)
bitwise = komm.ExhaustiveBitwiseDecoder(code, output_type="hard")
ps = np.linspace(0.05, 0.45, 9)
ber, ber_bitwise = [], []
for p in ps:
    channel = komm.BinarySymmetricChannel(p)
    bits = source.emit(100_000)
    received = channel.transmit(code.encode(bits))
    bits_hat = decoder.decode(received)
    ber.append(np.mean(bits != bits_hat))
    l_values = np.log((1 - p) / p) * (-1.0) ** received
    bits_hat = bitwise.decode(l_values)
    ber_bitwise.append(np.mean(bits != bits_hat))

# %%
import matplotlib.pyplot as plt

ps_fine = np.linspace(0, 0.5, 101)
p_star = (3 - np.sqrt(3)) / 6
fig, ax = plt.subplots()
ax.plot(ps_fine, ps_fine, "k--", label="Uncoded")
ax.plot(ps_fine, evaluate(beta, ps_fine), "C0", label="Theory")
ax.plot(ps, ber, "C0o", label="Simulation")
ax.plot(ps, ber_bitwise, "C1s", mfc="none", ms=9, label="Bitwise MAP")
ax.plot(p_star, p_star, "k*", ms=9)
ax.set(xlabel="$p$", ylabel="BER", xlim=(0, 0.5), ylim=(0, 0.5))
ax.grid()
ax.legend()
plt.show()

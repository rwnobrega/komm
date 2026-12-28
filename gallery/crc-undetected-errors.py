# Undetected errors of a CRC
# https://komm.dev/gallery/crc-undetected-errors/

# %%
import numpy as np
import komm

crc = komm.CyclicRedundancyCheck(0x18005)
m = crc.redundancy

def weight_distribution(n):
    messages = np.eye(n - m, dtype=int)
    code = komm.SystematicBlockCode(crc.encode(messages)[:, -m:])
    return code.codeword_weight_distribution()

def undetected(n, p):
    A = weight_distribution(n)
    return sum(A[w] * p**w * (1 - p) ** (n - w) for w in range(1, n + 1))

# %%
rng = np.random.default_rng(seed=42)
komm.global_rng.set(rng)

channel = komm.BinarySymmetricChannel(0.18)
errors = channel.transmit(np.zeros((1_000_000, 24), dtype=int))
detected = crc.check(errors).any(axis=1)
missed = np.sum(errors.any(axis=1) & ~detected)
print(missed)

# %%
import matplotlib.pyplot as plt

ps = np.geomspace(1e-3, 0.5, 501)
fig, ax = plt.subplots()
for n in [24, 80, 528]:
    ax.loglog(ps, 2**m * undetected(n, ps), label=f"$n = {n}$")
ax.loglog(0.18, 2**m * missed / 1_000_000, "C0o", label="Simulation")
ax.axhline(1, color="k", ls="--")
ax.set(xlabel="$p$", ylabel=r"$P_\mathrm{u} \; / \; 2^{-m}$")
ax.set(xlim=(1e-3, 0.5), ylim=(1e-3, 1e2))
ax.grid()
ax.legend()
plt.show()

# %%
print(weight_distribution(24)[:9])

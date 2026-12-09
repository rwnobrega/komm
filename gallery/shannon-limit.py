# Shannon limit of binary antipodal signaling
# https://komm.dev/gallery/shannon-limit/

# %%
import numpy as np
import komm

constellation = komm.PAMConstellation(2)
es = constellation.mean_energy()
esn0_db = np.linspace(-30, 10, 401)
esn0 = 10 ** (esn0_db / 10)
gaussian = 0.5 * np.log2(1 + 2 * esn0)
soft, hard = [], []
for n0 in es / esn0:
    soft.append(constellation.mutual_information(n0 / 2))
    p = komm.gaussian_q(np.sqrt(2 * es / n0))
    hard.append(komm.BinarySymmetricChannel(p).capacity())

# %%
def limit_db(capacity):
    return 10 * np.log10(esn0 / capacity)

rate = [1 / 4, 1 / 3, 1 / 2]
print(np.interp(rate, gaussian, limit_db(gaussian)).round(2))
print(np.interp(rate, soft, limit_db(soft)).round(2))
print(np.interp(rate, hard, limit_db(hard)).round(2))

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(limit_db(gaussian), gaussian, "k", label="Gaussian input")
ax.plot(limit_db(soft), soft, "C0", label="Soft decisions")
ax.plot(limit_db(hard), hard, "C1", label="Hard decisions")
ax.axvline(10 * np.log10(np.log(2)), color="k", ls="--")
ax.set(xlabel=r"$E_\mathrm{b}/N_0$ (dB)", ylabel="$R$")
ax.set(xlim=(-2, 8), ylim=(0, 1))
ax.grid()
ax.legend(loc="lower right")
plt.show()

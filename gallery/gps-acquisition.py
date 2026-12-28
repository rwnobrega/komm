# Acquisition of GPS satellites
# https://komm.dev/gallery/gps-acquisition/

# %%
import numpy as np
import komm

shifts = [5, 6, 7, 8, 17, 18, 139, 140, 141, 251, 252]
shifts += [254, 255, 256, 257, 258, 469, 470, 471, 472, 473, 474]
shifts += [509, 512, 513, 514, 515, 516, 859, 860, 861, 862]
lfsr1 = komm.LFSRSequence(0b10000001001, 0b1111111111)
lfsr2 = komm.LFSRSequence(0b11101001101, 0b1111111111)
L = lfsr1.length
codes = {
    prn: komm.GoldSequence(lfsr1, lfsr2, shift)
    for prn, shift in enumerate(shifts, start=1)
}

# %%
rng = np.random.default_rng(seed=42)
komm.global_rng.set(rng)

delays = {5: 358, 7: 259, 9: 536, 30: 81}
powers = {5: 0.5, 7: 1.0, 9: 1.0, 30: 0.5}
delayed = [np.roll(codes[prn].sequence, delays[prn]) for prn in delays]
signal = np.sqrt([powers[prn] for prn in delays]) @ delayed
channel = komm.GaussianChannel(100)
received = channel.transmit(np.tile(signal, 20))

# %%
average = komm.Sequence(received.reshape(-1, L).mean(axis=0))
peaks = []
for prn, code in codes.items():
    corr = average.cyclic_cross_correlation(code)
    peak, delay = corr.max(), corr.argmax()
    peaks.append(peak)
    if peak > L / 2:
        print(f"PRN {prn}: delay {delay}")

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.bar(list(codes), peaks)
ax.axhline(L / 2, color="k", ls="--")
ax.set(xlabel="PRN number", ylabel="Peak of the cross-correlation")
ax.set_xticks(list(delays))
ax.set_axisbelow(True)
ax.grid(axis="y")
plt.show()

# %%
from itertools import combinations

pairs = combinations(codes.values(), 2)
print(np.unique([a.cyclic_cross_correlation(b) for a, b in pairs]))

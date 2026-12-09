# Pulse shaping and matched filtering
# https://komm.dev/gallery/pulse-shaping/

# %%
import numpy as np
import komm

constellation = komm.PAMConstellation(4)
symbols = constellation.indices_to_symbols([3, 2, 1, 2, 0, 1, 2, 0, 3, 2])
print(symbols)

pulse = komm.RaisedCosinePulse(rolloff=0.25).root()
sps = 20
taps = pulse.taps(samples_per_symbol=sps, span=(-16, 16))
upsampled = komm.sampling_rate_expand(symbols, factor=sps)
signal = np.convolve(upsampled, taps)
filtered = np.convolve(signal, np.flip(taps)) / sps

# %%
print(komm.sampling_rate_compress(filtered, factor=sps)[32:42].round(2))
print(komm.sampling_rate_compress(signal, factor=sps)[16:26].round(2))

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(np.arange(signal.size) / sps - 16, signal, label="Transmitted")
ax.plot(np.arange(filtered.size) / sps - 32, filtered, label="Matched filter")
ax.plot(symbols, "ko", label="Symbols")
ax.set(xlabel="$t$", xlim=(-2, 11))
ax.grid()
ax.legend()
plt.show()

# %%
rng = np.random.default_rng(seed=42)
komm.global_rng.set(rng)

source = komm.DiscreteMemorylessSource(4)
symbols = constellation.indices_to_symbols(source.emit(150))
upsampled = komm.sampling_rate_expand(symbols, factor=sps)
signal = np.convolve(upsampled, taps, mode="valid")
filtered = np.convolve(signal, np.flip(taps), mode="valid") / sps
print(np.unique(komm.sampling_rate_compress(filtered, factor=sps).round(2)))

# %%
from numpy.lib.stride_tricks import sliding_window_view

t = np.arange(-sps, sps + 1) / sps
fig, (ax0, ax1) = plt.subplots(1, 2, sharey=True, figsize=(6.4, 3.2))
ax0.plot(t, sliding_window_view(signal, t.size)[::sps].T, "C0", alpha=0.2)
ax1.plot(t, sliding_window_view(filtered, t.size)[::sps].T, "C1", alpha=0.2)
ax0.set(title="Transmitted", xlabel="$t$")
ax1.set(title="Matched filter", xlabel="$t$")
fig.tight_layout()
plt.show()

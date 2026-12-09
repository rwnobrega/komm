# AMI and MLT-3 line codes
# https://komm.dev/gallery/ami-mlt3/

# %%
import numpy as np
import komm

ami = komm.MooreMachine(
    transitions=[[0, 1], [2, 3], [2, 3], [0, 1]],
    outputs=[0, 1, 0, 2],
)
mlt3 = komm.MooreMachine(
    transitions=[[0, 1], [1, 2], [2, 3], [3, 0]],
    outputs=[0, 1, 0, 2],
)
def encode(machine, bits):
    output, _ = machine.process(bits, initial_state=0)
    return np.array([0, +1, -1])[output]

bits = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0])
u_ami = encode(ami, bits)
print(u_ami)
u_mlt3 = encode(mlt3, bits)
print(u_mlt3)

# %%
import matplotlib.pyplot as plt

examples = {"Polar NRZ": 2 * bits - 1, "AMI": u_ami, "MLT-3": u_mlt3}

fig, axs = plt.subplots(3, 1, sharex=True, sharey=True)
for ax, name in zip(axs, examples):
    ax.stairs(examples[name], baseline=None, lw=2)
    ax.set(ylabel=name, xticks=range(bits.size + 1), yticks=[-1, 0, 1])
    ax.set_axisbelow(True)
    ax.grid()
axs[-1].set(xlabel="$t$")
plt.show()

# %%
komm.global_rng.set(np.random.default_rng(seed=42))

source = komm.DiscreteMemorylessSource(2)
bits = source.emit(640_000)

sps = 8
pulse = komm.RectangularPulse()  # NRZ pulse
taps = pulse.taps(samples_per_symbol=sps)
def periodogram(levels):
    blocks = komm.sampling_rate_expand(levels.reshape(-1, 64), factor=sps)
    waveform = komm.convolve(blocks, taps)
    spectrum, freqs = komm.fourier_transform(waveform, time_step=1 / sps)
    return freqs, np.mean(np.abs(spectrum) ** 2, axis=0) / 64

estimates = {
    "Polar NRZ": periodogram(2 * bits - 1),
    "AMI": periodogram(encode(ami, bits)),
    "MLT-3": periodogram(encode(mlt3, bits)),
}

# %%
f = np.linspace(0, 2, 401)
c = np.cos(2 * np.pi * f)
esd = pulse.energy_spectral_density(f)
formulas = {
    "Polar NRZ": (f, esd),
    "AMI": (f, esd * np.sin(np.pi * f) ** 2),
    "MLT-3": (f, esd * (3 - 2 * c) / (10 - 24 * c + 16 * c**2)),
}

fig, ax = plt.subplots()
for name in estimates:
    ax.plot(*estimates[name], label=name, lw=2)
    ax.plot(*formulas[name], "k--", lw=1)
ax.set(xlabel="$f$", ylabel="$S(f)$", xlim=(0, 2), ylim=(0, 1.6))
ax.grid()
ax.legend()
plt.show()

# Acquisition of GPS satellites

Each satellite of the Global Positioning System (GPS) has its own coarse/acquisition (C/A) code, a [Gold sequence](/ref/GoldSequence) of $L = 1023$ symbols, called _chips_, which it repeats every millisecond <cite>GPS22, Sec. 3.2.1.3</cite>. All satellites transmit at the same time and on the same carrier frequency, so the receiver gets the sum of their signals, each one far below the noise. The first task of the receiver is _acquisition_ <cite>PS08, Sec. 12.5</cite>: to find which satellites are in view, and the delay of each code. The satellites are known by their pseudorandom noise (PRN) numbers, from $1$ to $32$, and their codes differ only in the shift of the Gold sequence, given in the [table of C/A codes](/tables/gold-sequences/#gps):

```pycon
>>> import numpy as np
>>> import komm

>>> shifts = [5, 6, 7, 8, 17, 18, 139, 140, 141, 251, 252]
>>> shifts += [254, 255, 256, 257, 258, 469, 470, 471, 472, 473, 474]
>>> shifts += [509, 512, 513, 514, 515, 516, 859, 860, 861, 862]
>>> lfsr1 = komm.LFSRSequence(0b10000001001, 0b1111111111)
>>> lfsr2 = komm.LFSRSequence(0b11101001101, 0b1111111111)
>>> L = lfsr1.length
>>> codes = {
...     prn: komm.GoldSequence(lfsr1, lfsr2, shift)
...     for prn, shift in enumerate(shifts, start=1)
... }

```

In the example below, four satellites are in view, each one with its own delay, in chips. PRNs $7$ and $9$ arrive with power $1$, and the other two, with power $1/2$. The noise, from a [Gaussian channel](/ref/GaussianChannel), has power $100$, so that the satellites are $20$ or $23$ dB below the noise, as is typical outdoors. The example leaves out the data bits and the carrier, whose Doppler shift a real receiver also has to find. The receiver takes $20$ periods of the codes, with one sample per chip:

```pycon
>>> rng = np.random.default_rng(seed=42)
>>> komm.global_rng.set(rng)

>>> delays = {5: 358, 7: 259, 9: 536, 30: 81}
>>> powers = {5: 0.5, 7: 1.0, 9: 1.0, 30: 0.5}
>>> delayed = [np.roll(codes[prn].sequence, delays[prn]) for prn in delays]
>>> signal = np.sqrt([powers[prn] for prn in delays]) @ delayed
>>> channel = komm.GaussianChannel(100)
>>> received = channel.transmit(np.tile(signal, 20))

```

The receiver knows only the $32$ codes. It takes the average of the $20$ periods, which keeps the codes and weakens the noise, and computes the [cyclic cross-correlation](/ref/Sequence/#cyclic_cross_correlation) of the average with each code. At the right delay of a satellite in view, the chips of the code add up to about $L$, or $L / \sqrt{2}$ for the weaker ones. Everywhere else, they nearly cancel out. So the receiver takes a satellite to be in view if the peak of the cross-correlation is above $L / 2$, and the position of the peak gives the delay:

```pycon
>>> average = komm.Sequence(received.reshape(-1, L).mean(axis=0))
>>> peaks = []
>>> for prn, code in codes.items():
...     corr = average.cyclic_cross_correlation(code)
...     peak, delay = corr.max(), corr.argmax()
...     peaks.append(peak)
...     if peak > L / 2:
...         print(f"PRN {prn}: delay {delay}")
PRN 5: delay 358
PRN 7: delay 259
PRN 9: delay 536
PRN 30: delay 81

```

These are the four satellites, with the right delays. To plot the peak of each code, with [Matplotlib](https://matplotlib.org), and the threshold $L / 2$ as a dashed line:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.bar(list(codes), peaks)
ax.axhline(L / 2, color="k", ls="--")
ax.set(xlabel="PRN number", ylabel="Peak of the cross-correlation")
ax.set_xticks(list(delays))
ax.set_axisbelow(True)
ax.grid(axis="y")
plt.show()
```

<figure markdown>
  ![Peak of the cross-correlation with each C/A code.](/fig/gps_acquisition.svg)
</figure>

Two facts make such weak signals stand out. One is the _processing gain_. At the right delay, the $N = 20 L = 20460$ chips of a code add up in phase, so the signal power grows $N^2$ times, while the noise power grows only $N$ times. The signal-to-noise ratio becomes $N$ times larger, a gain of $43$ dB, which takes even the weaker satellites from $-23$ dB to $20$ dB. With a single period, the gain is only $30$ dB, and the peaks get lost among the $32 L = 32736$ values that the receiver computes.

The other is the low cross-correlation of the Gold sequences, which keeps the satellites from disturbing each other. Between any two of the $32$ codes, it takes only three values, all of them small next to $L$:

```pycon
>>> from itertools import combinations

>>> pairs = combinations(codes.values(), 2)
>>> np.unique([a.cyclic_cross_correlation(b) for a, b in pairs])
array([-65,  -1,  63])

```

The delays lead to the position of the receiver. Light travels about $293$ m during one chip, and about $300$ km during one period. So each delay gives the distance to a satellite, up to a multiple of $300$ km, which the data bits resolve, and up to the error of the receiver clock. This error is the same for all satellites, so four of them are enough to find the three coordinates of the receiver and the error. To get to within a few meters, the receiver then tracks each code to a small fraction of a chip.

# Properties of maximum-length sequences

A [maximum-length sequence](/ref/LFSRSequence/#is_maximum_length) (MLS) is the longest sequence that a linear-feedback shift register with $m$ bits can produce before repeating itself, with length $2^m - 1$. Nothing in it is random, since all of it follows from the first $m$ bits. Still, it looks like a sequence of coin tosses: it satisfies the three _randomness postulates_ of Golomb, on balance, runs, and autocorrelation, and is also called a _pseudo-noise_ sequence <cite>Gol67, Ch. III, Secs. 1 and 4</cite>. The MLS below has degree $m = 5$ and length $31$, and is the output of the register in the figure, with feedback polynomial $X^5 + X^2 + 1$:

<figure markdown>
  ![Linear-feedback shift register with taps at bits 2 and 5.](/fig/lfsr_5_2.svg)
</figure>

```pycon
>>> import numpy as np
>>> import komm

>>> mls = komm.LFSRSequence(feedback_polynomial=0b100101)
>>> mls.bits
array([0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1,
       0, 0, 1, 1, 0, 1, 0, 0, 1])

```

The state of the register is given by the next $m$ bits of the sequence, and the register goes through all the nonzero states before coming back to the first one. So the $31$ windows of $5$ bits of the sequence, taken cyclically, are the $31$ nonzero words of $5$ bits, once each. Read as integers, they are the numbers from $1$ to $31$:

```pycon
>>> windows = [np.roll(mls.bits, -i)[:5] for i in range(31)]
>>> np.sort(komm.bits_to_int(np.concatenate(windows), width=5))
array([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
       18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31])

```

This _window property_ explains the first two ways in which an MLS looks random. One is _balance_. Each bit of the sequence is the first bit of one window, and half of the $2^m$ words of $m$ bits start with $1$. Since the only word missing is the all-zero one, the sequence has $2^{m-1}$ ones and $2^{m-1} - 1$ zeros:

```pycon
>>> np.bincount(mls.bits)
array([15, 16])

```

The other is the length of the _runs_ of equal bits. A run of $k$ ones is a $0$, followed by $k$ ones, followed by a $0$. For $k \leq m - 2$, exactly $2^{m-k-2}$ words of $m$ bits start like this, so there are $2^{m-k-2}$ runs of $k$ ones and, likewise, $2^{m-k-2}$ runs of $k$ zeros. The only other runs are one of $m - 1$ zeros and one of $m$ ones. The sequence starts with $0$ and ends with $1$, so no run goes around the end. Below, entry $k$ is the number of runs of length $k$:

```pycon
>>> from itertools import groupby

>>> lengths = [len(list(run)) for _, run in groupby(mls.bits)]
>>> np.bincount(lengths)
array([0, 8, 4, 2, 1, 1])

```

Half of the runs have length $1$, a quarter have length $2$, and so on, as expected of coin tosses.

The third way comes from the linearity of the feedback. The sum (modulo $2$) of two different shifts of the sequence follows the same recurrence, so it is also a shift of the sequence. For example, the sum of the sequence and its shift by $1$ is its shift by $18$:

```pycon
>>> np.array_equal(mls.bits ^ np.roll(mls.bits, 1), np.roll(mls.bits, 18))
True

```

This _shift-and-add property_ gives the _autocorrelation_. With $0 \mapsto +1$ and $1 \mapsto -1$, the product of two symbols corresponds to the sum of two bits. So, for $\ell \neq 0$, the [cyclic autocorrelation](/ref/Sequence/#cyclic_autocorrelation) $\tilde{R}[\ell]$ is the number of zeros minus the number of ones of another shift of the sequence. By the balance, it is always $-1$:

```pycon
>>> mls.cyclic_autocorrelation()
array([31, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1])

```

Here, the MLS does better than coin tosses. For $L$ tosses, with $L$ odd, $\tilde{R}[\ell]$ has mean zero and standard deviation $\sqrt{L}$ at each $\ell \neq 0$. The code below takes an MLS of length $127$ and the same number of tosses:

```pycon
>>> komm.global_rng.set(np.random.default_rng(seed=42))

>>> mls = komm.LFSRSequence(feedback_polynomial=0b10001001)
>>> coin = komm.DiscreteMemorylessSource(2)
>>> tosses = komm.BinarySequence(coin.emit(127))
>>> ell = np.arange(-63, 64)
>>> examples = {
...     "MLS": mls.cyclic_autocorrelation(ell),
...     "Coin tosses": tosses.cyclic_autocorrelation(ell),
... }

```

To plot the two autocorrelations, with [Matplotlib](https://matplotlib.org):

```python
import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 1, sharex=True, sharey=True)
for ax, name in zip(axs, examples):
    ax.vlines(ell, 0, examples[name], lw=2)
    ax.set(ylabel=name)
    ax.set_axisbelow(True)
    ax.grid()
axs[-1].set(xlabel=r"$\ell$")
plt.show()
```

<figure markdown>
  ![Cyclic autocorrelations of an MLS and of coin tosses.](/fig/mls_properties.svg)
</figure>

Away from the origin, the MLS stays at $-1$, while the tosses go up to $27$ in absolute value. With a single sharp peak, an MLS is easy to align with a delayed copy of itself, which makes it useful for synchronization and for measuring distances, as GPS does with [Gold sequences](/ref/GoldSequence) (see [Acquisition of GPS satellites](gps-acquisition.md)). Early radar measurements of the distance to Venus used an MLS of length $2^{13} - 1 = 8191$ <cite>Gol67, Ch. I, Sec. 2</cite>.

The same properties have a reading in coding theory. By the shift-and-add property, the $2^m - 1$ shifts of an MLS, together with the all-zero word, form a linear code. By the balance, all of its nonzero codewords have weight $2^{m-1}$. This is the [simplex code](/ref/SimplexCode), up to the order of the bits (see [Simplex codes and maximum-length sequences](simplex-mls.md)).

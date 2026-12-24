# Undetected errors of a CRC

A [cyclic redundancy check](/ref/CyclicRedundancyCheck) (CRC) with $m$ parity bits misses exactly the error patterns that are nonzero codewords. Of the $2^n$ patterns of length $n = k + m$, these are $2^k - 1$, a fraction just below $2^{-m}$. This suggests that the probability of an undetected error is at most $2^{-m}$, a bound once taken for granted <cite>LH76</cite>. But the patterns are not equally likely. This page computes the probability over the [binary symmetric channel](/ref/BinarySymmetricChannel), and shows that the bound fails for short packets.

The example is the CRC of USB 2.0 data packets, with $m = 16$ and generator polynomial
$$
    g(X) = X^{16} + X^{15} + X^2 + 1,
$$
from the [table of standard CRCs](/tables/cyclic-redundancy-checks/#standard). The example leaves out the initial state and the final XOR, which do not change the error patterns that the CRC detects.

Let $A_w$ be the number of codewords of weight $w$, and $p$ the crossover probability of the channel. An error pattern of weight $w$ has probability $p^w (1 - p)^{n - w}$, so the probability of an undetected error is <cite>LC04, Sec. 3.4</cite>
$$
    P_\mathrm{u} = \sum_{w=1}^n A_w p^w (1 - p)^{n - w}.
$$
For each $k$, the CRC is a [systematic block code](/ref/SystematicBlockCode), whose parity submatrix holds the parity bits of the $k$ messages of weight $1$. This gives its weight distribution:

```pycon
>>> import numpy as np
>>> import komm

>>> crc = komm.CyclicRedundancyCheck(0x18005)
>>> m = crc.redundancy

>>> def weight_distribution(n):
...     messages = np.eye(n - m, dtype=int)
...     code = komm.SystematicBlockCode(crc.encode(messages)[:, -m:])
...     return code.codeword_weight_distribution()

>>> def undetected(n, p):
...     A = weight_distribution(n)
...     return sum(A[w] * p**w * (1 - p) ** (n - w) for w in range(1, n + 1))

```

The CRC covers only the data of the packet. With $1$, $8$, and $64$ bytes of data, the codeword has $n = 24$, $80$, and $528$ bits.

For $n = 24$, $P_\mathrm{u}$ is largest at $p = 0.18$. The simulation below sends a million packets over a channel with this $p$. By linearity, they can all be the all-zero codeword, so that the received words are the error patterns:

```pycon
>>> rng = np.random.default_rng(seed=42)
>>> komm.global_rng.set(rng)

>>> channel = komm.BinarySymmetricChannel(0.18)
>>> errors = channel.transmit(np.zeros((1_000_000, 24), dtype=int))
>>> detected = crc.check(errors).any(axis=1)
>>> missed = np.sum(errors.any(axis=1) & ~detected)
>>> print(missed)
184

```

By the formula, the expected number is $194$; by the bound, it would be at most $15$. To plot $P_\mathrm{u}$ for the three lengths, in units of $2^{-m}$, with [Matplotlib](https://matplotlib.org), and the bound as a dashed line:

```python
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
```

<figure markdown>
  ![Probability of an undetected error of the CRC of USB 2.0 data packets over the binary symmetric channel, relative to the bound.](/fig/crc_undetected_errors.svg)
</figure>

At $p = 1/2$, all error patterns are equally likely, and the bound holds. The peak comes from $g(X)$, which has only four terms. For $n = 24$, each of its $8$ shifts is a codeword of weight $4$, and there are no others:

```pycon
>>> weight_distribution(24)[:9]
[1, 0, 0, 0, 8, 0, 34, 0, 49]

```

So the CRC misses $8$ of the $\binom{24}{4} = 10626$ patterns of weight $4$, a fraction $49$ times larger than $2^{-16}$. These patterns are most likely at $p = 4 / n$, close to the peak. In longer packets, a smaller fraction of them are codewords, and the peak shrinks.

For small $p$, the bound holds, but it is loose: with $n = 24$, $P_\mathrm{u}$ is about $8 p^4$, which at $p = 10^{-3}$ is two million times smaller than $2^{-16}$. In both cases, what counts is the number of codewords of small weight, and not only $m$.

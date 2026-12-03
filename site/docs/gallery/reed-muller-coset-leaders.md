# Coset leaders of a Reed–Muller code

The first-order [Reed–Muller code](/ref/ReedMullerCode) of length $32$ has dimension $6$ and minimum distance $16$, so it corrects every error pattern of weight up to $t = 7$, and many decoders correct some heavier ones too. This page compares four decoders by the fraction of error patterns of each weight that they correct.

A syndrome decoder corrects exactly the [coset leaders](standard-array.md), so the [coset leader weight distribution](/ref/BlockCode#coset_leader_weight_distribution) $\alpha$, where $\alpha_w$ is the number of cosets whose leader has weight $w$, counts what it corrects at each weight. Komm finds it by a search over the $2^{26}$ syndromes, in about half a minute, so here it is typed in:

```pycon
>>> from math import comb
>>> import numpy as np
>>> import komm

>>> code = komm.ReedMullerCode(5, 1)
>>> n, k, d = code.length, code.dimension, code.minimum_distance()
>>> n, k, d
(32, 6, 16)
>>> alpha = [
...     1, 32, 496, 4960, 35960, 201376, 906192, 3365856,
...     10119795, 21288320, 22064064, 8693888, 427924,
... ] + [0] * 20
>>> sum(alpha) == 2**(n - k)
True

```

Dividing by the number $\binom{n}{w}$ of words of weight $w$ gives the fraction corrected:

```pycon
>>> f_syndrome = np.array([alpha[w] / comb(n, w) for w in range(n + 1)])
>>> np.round(f_syndrome[7:14], 4)
array([1.    , 0.9621, 0.759 , 0.342 , 0.0674, 0.0019, 0.    ])

```

Up to weight $7$, every error pattern is a coset leader, and none is above weight $12$, the [covering radius](/ref/BlockCode#covering_radius).

When a coset has several words of minimal weight, the syndrome decoder corrects only the one chosen as leader. A decoder that declares a failure instead, here called *cautious*, corrects only the *uniquely correctable* error patterns, the only words of minimal weight in their cosets. Their largest weight is the *Newton radius* of the code <cite>HK97</cite>. The simulation below sends the all-zero codeword and estimates the fraction from $10^4$ random patterns of each weight $w$: a pattern is uniquely correctable if every nonzero codeword is at distance more than $w$ from it.

```pycon
>>> rng = np.random.default_rng(seed=42)
>>> others = code.codewords()[1:]
>>> f_cautious = []
>>> for w in range(n + 1):
...     errors = (rng.random((10_000, n)).argsort(axis=1) < w).astype(int)
...     distances = w + others.sum(axis=1) - 2 * errors @ others.T
...     f_cautious.append(np.mean((distances > w).all(axis=1)))
>>> np.round(f_cautious[7:12], 4)
array([1.    , 0.9244, 0.5528, 0.0383, 0.    ])

```

The [Reed decoder](/ref/ReedDecoder) decodes by majority logic. Decoding $r + v$ with it gives the decoding of $r$ plus the message of $v$, for every codeword $v$, so whether it corrects a pattern does not depend on the codeword sent, and the same simulation applies:

```pycon
>>> decoder = komm.ReedDecoder(code)
>>> f_reed = []
>>> for w in range(n + 1):
...     errors = (rng.random((10_000, n)).argsort(axis=1) < w).astype(int)
...     messages_hat = decoder.decode(errors)
...     f_reed.append(np.mean(~messages_hat.any(axis=1)))
>>> np.round(f_reed[7:18], 4)
array([1.    , 0.4702, 0.3129, 0.1398, 0.0701, 0.0402, 0.0202, 0.0148,
       0.0097, 0.0047, 0.    ])

```

From weight $8$ to $10$, it corrects fewer patterns than the syndrome decoder, and from $11$ to $16$, more: it may keep the transmitted codeword even when another one is as close to the received word, or closer. From weight $17$ on, it corrects none: for the transmitted codeword to come out, its last step must be a majority vote over the bits of the error pattern itself, which then has more ones than zeros.

Over the [binary symmetric channel](/ref/BinarySymmetricChannel) with crossover probability $p$, a decoder that corrects a fraction $f_w$ of the error patterns of weight $w$ has
$$
    P_\mathrm{block} = 1 - \sum_{w = 0}^{n} f_w \binom{n}{w} p^w q^{n - w},
$$
with $q = 1 - p$, counting failures as errors. For the syndrome decoder, the maximum-likelihood decoder over this channel, $f_w \binom{n}{w} = \alpha_w$, as in [BER of syndrome decoding](ber-syndrome.md). A bounded-distance decoder has $f_w = 1$ up to $t$, and $f_w = 0$ above.

```pycon
>>> def block_error(f, p):
...     w = np.arange(n + 1)
...     counts = f * np.array([comb(n, i) for i in w])
...     p = np.asarray(p)[..., np.newaxis]
...     return 1 - np.sum(counts * p**w * (1 - p) ** (n - w), axis=-1)

>>> fractions = {
...     "Syndrome": f_syndrome,
...     "Cautious": f_cautious,
...     "Reed": f_reed,
...     "Bounded distance": (np.arange(n + 1) <= 7).astype(float),
... }

```

To plot the curves, with [Matplotlib](https://matplotlib.org):

```python
import matplotlib.pyplot as plt

ps = np.linspace(0.02, 0.25, 47)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for name, f in fractions.items():
    ax1.plot(range(17), f[:17], "o-", label=name)
    ax2.semilogy(ps, block_error(f, ps), label=name)
ax1.set(xlabel="Weight $w$", ylabel="Fraction corrected")
ax2.set(xlabel="$p$", ylabel="BLER", ylim=(1e-9, 1))
ax1.set_xticks(range(0, 17, 2))
ax1.grid()
ax2.grid(which="both")
ax2.legend(loc="lower right")
fig.tight_layout()
plt.show()
```

<figure markdown>
  ![Fraction of error patterns of each weight corrected by syndrome, cautious, Reed, and bounded-distance decoding of the (32, 6) Reed–Muller code, and their block error rates over the binary symmetric channel.](/fig/reed_muller_coset_leaders.svg)
</figure>

In the left panel, the bounded-distance, cautious, and syndrome decoders stop correcting after $t = 7$, the Newton radius $10$, and the covering radius $12$, respectively.

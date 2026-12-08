# Shannon limit of binary antipodal signaling

By the channel coding theorem, there are codes of rate $R$ with error probability as small as desired if $R$ is less than the capacity $C$ of the channel, and none if $R$ is greater. Over the additive white Gaussian noise (AWGN) channel, the capacity grows with the signal-to-noise ratio, and the _Shannon limit_ for rate $R$ is the smallest $E_\mathrm{b} / N_0$ for which $R \leq C$ <cite>LC04, Sec. 1.7</cite>. This page computes it for Gaussian input and for binary antipodal signaling, with soft and hard decisions.

The [Gaussian channel](/ref/GaussianChannel) has noise power $N_0 / 2$, and each channel use, with energy $E_\mathrm{s}$, carries $R$ information bits, so that $E_\mathrm{s} = R E_\mathrm{b}$. Its capacity, in bits per channel use, is achieved by Gaussian input and equals
$$
    C = \frac{1}{2} \log_2 \left( 1 + 2 E_\mathrm{s} / N_0 \right).
$$

Binary antipodal signaling restricts the input to the points $\pm 1$ of the [PAM constellation](/ref/PAMConstellation) of order $2$, as in [BER of binary antipodal signaling](ber-antipodal.md). Each channel use then carries one code bit, so that $R$ is also the code rate. With soft decisions, the decoder takes the output of this _binary-input AWGN_ (BI-AWGN) channel, whose capacity is the [mutual information](/ref/Constellation#mutual_information) between input and output with equally likely points. By the symmetry of the two points, it simplifies to
$$
    C = 1 - \mathrm{E} \left[ \log_2 \left( 1 + \mathrm{e}^{-L} \right) \right],
$$
where $L$, the [L-value](/conventions#l-values) that soft decoders take, is Gaussian with mean $4 E_\mathrm{s} / N_0$ and variance $8 E_\mathrm{s} / N_0$ when $+1$ is sent.

With hard decisions, the decoder takes only the closest point, and the channel becomes the [binary symmetric channel](/ref/BinarySymmetricChannel) with crossover probability $p = \mathrm{Q}(\sqrt{2 E_\mathrm{s} / N_0})$, whose capacity is
$$
    C = 1 - \Hb(p),
$$
where $\Hb$ is the [binary entropy function](/ref/binary_entropy).

```pycon
>>> import numpy as np
>>> import komm

>>> constellation = komm.PAMConstellation(2)
>>> es = constellation.mean_energy()
>>> esn0_db = np.linspace(-30, 10, 401)
>>> esn0 = 10 ** (esn0_db / 10)
>>> gaussian = 0.5 * np.log2(1 + 2 * esn0)
>>> soft, hard = [], []
>>> for n0 in es / esn0:
...     soft.append(constellation.mutual_information(n0 / 2))
...     p = komm.gaussian_q(np.sqrt(2 * es / n0))
...     hard.append(komm.BinarySymmetricChannel(p).capacity())

```

Coding at rate $R = C$ needs $E_\mathrm{b} / N_0 = (E_\mathrm{s} / N_0) / C$, so each value of $E_\mathrm{s} / N_0$ gives one point of the curve of the Shannon limit. For the rates $1/4$, $1/3$, and $1/2$, by interpolation, the limits in dB are:

```pycon
>>> def limit_db(capacity):
...     return 10 * np.log10(esn0 / capacity)

>>> rate = [1 / 4, 1 / 3, 1 / 2]
>>> np.interp(rate, gaussian, limit_db(gaussian)).round(2)
array([-0.82, -0.55,  0.  ])
>>> np.interp(rate, soft, limit_db(soft)).round(2)
array([-0.79, -0.5 ,  0.19])
>>> np.interp(rate, hard, limit_db(hard)).round(2)
array([0.97, 1.21, 1.77])

```

To plot the curves, with [Matplotlib](https://matplotlib.org), and a dashed line at $\ln 2$, or $-1.59$ dB:

```python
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
```

<figure markdown>
  ![Shannon limit of binary antipodal signaling over the AWGN channel, with soft and hard decisions, compared with Gaussian input.](/fig/shannon_limit.svg)
</figure>

Codes of rate $R$ with error probability as small as desired exist only to the right of each curve. As $R \to 0$, the limit with soft decisions approaches that of Gaussian input, $\ln 2$, while the limit with hard decisions approaches $(\pi / 2) \ln 2$, or $0.37$ dB: at low rates, hard decisions cost about $2$ dB, and at rate $1/2$, about $1.6$ dB.

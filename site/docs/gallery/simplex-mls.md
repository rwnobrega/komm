# Simplex codes and maximum-length sequences

A _regular simplex_ is a set of points at the same distance from each other. On a line, there is room for two such points; on a plane, for three, which form an equilateral triangle; in space, for four, which form a regular tetrahedron. In $n$ dimensions, there is room for $n + 1$. The [simplex code](/ref/SimplexCode) is named after it: for a parameter $\mu$, it has $2^\mu$ codewords of length $n = 2^\mu - 1$, and any two of them differ in exactly $2^{\mu - 1}$ bits. With $\mu = 2$, the codewords are $000$, $011$, $101$, and $110$, which are four of the eight vertices of a cube, and form a regular tetrahedron <cite>MS77, Ch. 1, §9</cite>:

<figure markdown>
  ![The codewords of the simplex code of length 3, as the vertices of a regular tetrahedron inside a cube.](/fig/simplex_mls.svg)
</figure>

Every simplex code comes ready-made from a [maximum-length sequence](/ref/LFSRSequence/#is_maximum_length) (MLS) of degree $\mu$. The one below has degree $\mu = 4$ and length $15$:

```pycon
>>> import numpy as np
>>> import komm

>>> mls = komm.LFSRSequence(feedback_polynomial=0b10011)
>>> mls.bits
array([0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1])

```

Take the $15$ cyclic shifts of the sequence, together with the all-zero word. Any two of these $16$ words differ in $8$ bits, so entry $8$ of the [codeword distance distribution](/ref/Codebook#codeword_distance_distribution) is $15$. Together, they form a [linear](/ref/Codebook#is_linear) code:

```pycon
>>> shifts = [np.roll(mls.bits, i) for i in range(15)]
>>> code = komm.Codebook([np.zeros(15, dtype=int), *shifts])
>>> code.codeword_distance_distribution()
array([ 1.,  0.,  0.,  0.,  0.,  0.,  0.,  0., 15.,  0.,  0.,  0.,  0.,
        0.,  0.,  0.])
>>> code.is_linear()
True

```

This follows from three [properties of maximum-length sequences](mls-properties.md). By the balance, each shift has $8$ ones, so it differs from the all-zero word in $8$ bits. By the autocorrelation, which is $-1$ away from the origin, two different shifts agree in $7$ bits and differ in $8$. By the shift-and-add property, the sum of two different shifts is another shift.

The $16$ words are the codewords of a [cyclic code](/ref/CyclicCode). The register produces each bit from the previous ones by the recurrence $b[n] = b[n-1] \oplus b[n-4]$, given by its feedback polynomial, $X^4 + X + 1$. In a cyclic code, the check polynomial plays the same role: every codeword follows its recurrence, with the indices taken modulo $15$. So, with the same polynomial, the codewords are the sequences that the register can produce, one for each of its $16$ start states:

```pycon
>>> cyclic = komm.CyclicCode(length=15, check_polynomial=0b10011)
>>> sorted(cyclic.codewords().tolist()) == sorted(code.codewords().tolist())
True

```

Up to the order of the bits, this is the simplex code with $\mu = 4$, also called the _maximum-length code_ <cite>LC04, Sec. 8.3.1</cite>; that is, the two codes are [equivalent](/ref/Codebook#is_equivalent):

```pycon
>>> simplex = komm.Codebook(komm.SimplexCode(4).codewords())
>>> komm.Codebook.is_equivalent(code, simplex)
True

```

Indeed, any four consecutive shifts form a generator matrix, whose columns are windows of four bits of the sequence. By the window property, they are all the nonzero columns, once each, as in the definition of the simplex code.

Put a $0$ in front of each codeword, and the generator matrix gets the only missing column, the zero one. Up to the order of the bits, the words are now the [Walsh–Hadamard sequences](/ref/WalshHadamardSequence) of length $16$:

```pycon
>>> longer = komm.Codebook(np.insert(code.codewords(), 0, 0, axis=1))
>>> sequences = [komm.WalshHadamardSequence(16, index=i) for i in range(16)]
>>> walsh = komm.Codebook([s.bits for s in sequences])
>>> komm.Codebook.is_equivalent(longer, walsh)
True

```

The simplex code also gives a constellation. With $0 \mapsto +1$ and $1 \mapsto -1$, each codeword is a point in $15$ dimensions, and the inner product of two different points is $7 - 8 = -1$. Up to a scale factor, the inner products are those of the [simplex constellation](/ref/SimplexConstellation) of order $16$:

```pycon
>>> points = (-1) ** code.codewords()
>>> const = komm.SimplexConstellation(16)
>>> gram = 16 * const.matrix @ const.matrix.T
>>> np.array_equal(points @ points.T, gram)
True

```

Since the inner products determine the distances and the angles, the two sets of points have the same shape. Over the AWGN channel, sending the bits of a codeword as $\pm 1$ is the same as sending a symbol of the simplex constellation.

With the $0$ in front, any two words agree in $8$ bits and differ in $8$, so the points are orthogonal, and their shape is that of the [orthogonal constellation](/ref/OrthogonalConstellation) of order $16$:

```pycon
>>> points = (-1) ** longer.codewords()
>>> const = komm.OrthogonalConstellation(16)
>>> gram = 16 * const.matrix @ const.matrix.T
>>> np.array_equal(points @ points.T, gram)
True

```

The mean of these points is $1$ in the new coordinate and $0$ in all the others. It takes energy, but does not help to tell the points apart. Subtracting it gives the simplex back, with the same distances and $15/16$ of the energy. In general, the simplex constellation of order $M$ saves $10 \log_{10} \frac{M}{M - 1}$ dB over the orthogonal one <cite>PS08, Sec. 3.2–4</cite>: $3$ dB for $M = 2$, where it is the antipodal constellation, but only $0.28$ dB for $M = 16$.

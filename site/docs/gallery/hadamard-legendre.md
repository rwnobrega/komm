# Hadamard codes from Legendre sequences

How many codewords can a code of length $19$ and minimum distance $10$ have? If the code is linear, at most $8$. The squares modulo $19$ give a nonlinear code with $20$, and no code has more.

The [Legendre sequence](/ref/LegendreSequence) of length $19$ has a $0$ at each square modulo $19$ and a $1$ elsewhere. Its [cyclic autocorrelation](/ref/LegendreSequence/#cyclic_autocorrelation) is $-1$ away from the origin:

```pycon
>>> import numpy as np
>>> import komm

>>> legendre = komm.LegendreSequence(19)
>>> legendre.bits
array([0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1])
>>> legendre.cyclic_autocorrelation()
array([19, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       -1, -1])

```

So any two different shifts of the sequence agree in $9$ bits and differ in $10$. Each shift has $9$ ones, so it also differs from the all-one word in $10$ bits. The $19$ shifts and the all-one word are $20$ words, any two of them at distance $10$, as the [codeword distance distribution](/ref/Codebook#codeword_distance_distribution) shows:

```pycon
>>> def legendre_code(p):
...     bits = komm.LegendreSequence(p).bits
...     shifts = [np.roll(bits, i) for i in range(p)]
...     return komm.Codebook([np.ones(p, dtype=int), *shifts])

>>> code = legendre_code(19)
>>> code.codeword_distance_distribution()
array([ 1.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0., 19.,  0.,  0.,
        0.,  0.,  0.,  0.,  0.,  0.,  0.])

```

These are the words, one per row, with a filled dot for each $1$:

<figure markdown>
  ![The all-one word and the 19 shifts of the Legendre sequence of length 19, as rows of dots.](/fig/hadamard_legendre.svg)
</figure>

Put a $0$ in front of each word, and any two of them agree in $10$ bits and differ in $10$. With $0 \mapsto +1$ and $1 \mapsto -1$, they are the rows of a _Hadamard matrix_, that is, a square matrix with entries $\pm 1$ and orthogonal rows:

```pycon
>>> hadamard = (-1) ** np.insert(code.codewords(), 0, 0, axis=1)
>>> np.array_equal(hadamard @ hadamard.T, 20 * np.eye(20))
True

```

So the code is a _Hadamard code_, that is, a code made from a Hadamard matrix <cite>MS77, Ch. 2, §3</cite>. Here, the matrix is that of the _Paley construction_, up to the order and the signs of its rows and columns. The _Sylvester construction_ gives only orders that are powers of $2$. Its rows are the [Walsh–Hadamard sequences](/ref/WalshHadamardSequence), which, without the first bit, form the [simplex codes](simplex-mls.md).

By the _Plotkin bound_, a code of length $n$ and minimum distance $d > n/2$ has at most $2 \lfloor d / (2d - n) \rfloor$ codewords <cite>HP03, Sec. 2.2</cite>. For $n = 19$ and $d = 10$, this is $20$. For linear codes of dimension $k$, the _Griesmer bound_ says more <cite>HP03, Sec. 2.7</cite>:
$$
    n \geq \sum_{i=0}^{k-1} \left\lceil \frac{d}{2^i} \right\rceil.
$$
For $k = 4$ and $d = 10$, this is $n \geq 10 + 5 + 3 + 2 = 20$. So, with length $19$, the dimension is at most $3$, and there are at most $8$ codewords.

The Paley construction works for every prime $p \equiv 3 \pmod 4$. It gives $p + 1$ codewords of length $p$, any two of them at distance $(p + 1)/2$, and no code has more. For each such prime below $50$, this loop prints $p$, the number of codewords, and the largest number that the Griesmer bound allows for a linear code with the same length and minimum distance:

```pycon
>>> for p in [3, 7, 11, 19, 23, 31, 43, 47]:
...     d = (p + 1) // 2
...     lengths = np.cumsum(np.ceil(d / 2.0 ** np.arange(p)))
...     k = np.sum(lengths <= p)
...     print(p, legendre_code(p).size, 2**k)
3 4 4
7 8 8
11 12 8
19 20 8
23 24 16
31 32 32
43 44 16
47 48 32

```

The numbers of codewords are equal for $p = 3$, $7$, and $31$, which are the lengths of simplex codes. For $p = 3$ and $p = 7$, the code is [equivalent](/ref/Codebook#is_equivalent) to the simplex code. For $p = 31$, it is not:

```pycon
>>> komm.Codebook.is_equivalent(legendre_code(3), komm.SimplexCode(2))
True
>>> komm.Codebook.is_equivalent(legendre_code(7), komm.SimplexCode(3))
True
>>> komm.Codebook.is_equivalent(legendre_code(31), komm.SimplexCode(5))
False

```

To send messages of $4$ bits, $16$ of the $20$ words are enough. One bit of each word can also go: the length drops from $19$ to $18$ and the [minimum distance](/ref/Codebook#minimum_distance) from $10$ to $9$, and the code still corrects any $4$ errors:

```pycon
>>> smaller = komm.Codebook(code.codewords()[:16, 1:])
>>> smaller.length, smaller.size, smaller.minimum_distance()
(18, 16, 9)

```

These are the $20$ words again, with the smaller code in a box and the rest in gray:

<figure markdown>
  ![The 20 words as rows of dots, with the code of length 18 in a box and the rest in gray.](/fig/hadamard_legendre_smaller.svg)
</figure>

By the Griesmer bound, a linear code with $16$ codewords and minimum distance $9$ has length at least $9 + 5 + 3 + 2 = 19$. So, with $18$ bits, a linear code with $16$ codewords corrects at most $3$ errors.

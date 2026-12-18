---
title: Gold sequences
---

<h2 markdown id="preferred-pairs">Preferred pairs</h2>

The table below lists [preferred pairs](/ref/LFSRSequence/#is_preferred_pair) of degree $m$, for $m \in [3 : 11]$. Here, $p_1(X)$ is the [default primitive polynomial](primitive-polynomials.md#default), and $p_2(X)$ is any of the polynomials that form a preferred pair with it. There are no preferred pairs if $m$ is a multiple of $4$. The [reciprocals](/ref/BinaryPolynomial/#reciprocal) of $p_1(X)$ and $p_2(X)$ also form a preferred pair.

<!-- table: gold_sequences_preferred_pairs -->

| Degree $m$ | $p_1(X)$         | $p_2(X)$                                                                                                                                                                                                                                                                                                                                                                                                   |
| :--------: | ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|    $3$     | `0b1011`         | `0b1101`                                                                                                                                                                                                                                                                                                                                                                                                   |
|    $5$     | `0b100101`       | `0b101111`, `0b110111`, `0b111011`, `0b111101`                                                                                                                                                                                                                                                                                                                                                             |
|    $6$     | `0b1000011`      | `0b1011011`, `0b1100111`                                                                                                                                                                                                                                                                                                                                                                                   |
|    $7$     | `0b10001001`     | `0b10000011`, `0b10001111`, `0b10011101`, `0b10100111`, `0b10101011`, `0b10111111`, `0b11000001`, `0b11010011`, `0b11010101`, `0b11101111`                                                                                                                                                                                                                                                                 |
|    $9$     | `0b1000010001`   | `0b1000011011`, `0b1001011001`, `0b1001110111`, `0b1010100101`, `0b1010101111`, `0b1011001111`, `0b1011011011`, `0b1100110001`, `0b1101011011`, `0b1110000101`, `0b1110001111`, `0b1110110101`                                                                                                                                                                                                             |
|    $10$    | `0b10000001001`  | `0b10001101111`, `0b10010001011`, `0b10011100111`, `0b10100001101`, `0b10100100011`, `0b10111100101`, `0b11001111001`, `0b11101001101`, `0b11101010101`, `0b11111011011`                                                                                                                                                                                                                                   |
|    $11$    | `0b100000000101` | `0b100000101011`, `0b100001100011`, `0b100001110001`, `0b100010001101`, `0b100010101001`, `0b100100010011`, `0b100100100101`, `0b100101000101`, `0b100101001001`, `0b101001111001`, `0b101100110011`, `0b101101101111`, `0b101101111101`, `0b101111100111`, `0b110000001101`, `0b110001101011`, `0b110101010101`, `0b110101011001`, `0b111000000101`, `0b111001110001`, `0b111011011101`, `0b111110010111` |

<!-- end table -->

[Download JSON](gold-sequences-preferred-pairs.json){ download="" }

<h2 markdown id="gps">C/A codes of GPS</h2>

The table below lists the C/A codes of the GPS satellites, by PRN number. Each one is the [Gold sequence](/ref/GoldSequence) with shift $k$, where the LFSR sequences have feedback polynomials `0b10000001001` and `0b11101001101`, and start state polynomial `0b1111111111`.

**Source:** <cite>GPS22, Table 3-Ia, pp. 6–7</cite>.

<div class="compact" markdown>

<!-- table: gold_sequences_gps -->

| PRN | Shift $k$ | PRN  | Shift $k$ | PRN  | Shift $k$ | PRN  | Shift $k$ |
| :-: | :-------: | :--: | :-------: | :--: | :-------: | :--: | :-------: |
| $1$ |    $5$    | $9$  |   $141$   | $17$ |   $469$   | $25$ |   $513$   |
| $2$ |    $6$    | $10$ |   $251$   | $18$ |   $470$   | $26$ |   $514$   |
| $3$ |    $7$    | $11$ |   $252$   | $19$ |   $471$   | $27$ |   $515$   |
| $4$ |    $8$    | $12$ |   $254$   | $20$ |   $472$   | $28$ |   $516$   |
| $5$ |   $17$    | $13$ |   $255$   | $21$ |   $473$   | $29$ |   $859$   |
| $6$ |   $18$    | $14$ |   $256$   | $22$ |   $474$   | $30$ |   $860$   |
| $7$ |   $139$   | $15$ |   $257$   | $23$ |   $509$   | $31$ |   $861$   |
| $8$ |   $140$   | $16$ |   $258$   | $24$ |   $512$   | $32$ |   $862$   |

<!-- end table -->

</div>

[Download JSON](gold-sequences-gps.json){ download="" }

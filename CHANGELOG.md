# Changelog

## Unreleased

### Added

- Added `py.typed` marker, so that type checkers use the annotations of the library.

- Added property [`rate`](https://komm.dev/ref/ConvolutionalCode/#rate) to convolutional codes.

### Fixed

- Fixed `minimum_distance` of `QAMConstellation` when one of the orders is 1.

## v0.39.0 (2026-12-28)

### Added

- Added parameter `preloaded` to `LempelZiv78Code`.

- Implemented [Shannon–Fano–Elias code](https://komm.dev/ref/ShannonFanoEliasCode).

- Implemented [Gold](https://komm.dev/ref/GoldSequence), [Kasami](https://komm.dev/ref/KasamiSequence), [Frank](https://komm.dev/ref/FrankSequence), and [Legendre](https://komm.dev/ref/LegendreSequence) sequences.

- Added methods [`cross_correlation`](https://komm.dev/ref/Sequence/#cross_correlation) and [`cyclic_cross_correlation`](https://komm.dev/ref/Sequence/#cyclic_cross_correlation) to sequences.

- Added method [`minimal_polynomial`](https://komm.dev/ref/BinarySequence/#minimal_polynomial) to binary sequences.

- Added method [`order`](https://komm.dev/ref/BinaryPolynomial/#order) to binary polynomials.

- Added methods [`is_maximum_length`](https://komm.dev/ref/LFSRSequence/#is_maximum_length) and [`is_preferred_pair`](https://komm.dev/ref/LFSRSequence/#is_preferred_pair) to LFSR sequences.

- Added support for even lengths to `ZadoffChuSequence`.

- Implemented [codebook](https://komm.dev/ref/Codebook), a binary code given by its codewords.

- Implemented [cyclic redundancy check](https://komm.dev/ref/CyclicRedundancyCheck).

- Implemented [general pulse](https://komm.dev/ref/Pulse), given by its waveform or its spectrum.

- Added class method [`optimal`](https://komm.dev/ref/UniformQuantizer/#optimal) to uniform quantizers, for a given input pdf.

- Added method [`output_pmf`](https://komm.dev/ref/ScalarQuantizer/#output_pmf) to quantizers, for a given input pdf.

- Implemented [folded labeling](https://komm.dev/ref/FoldedLabeling).

### Breaking changes

- Removed class method `maximum_length_sequence` from `LFSRSequence`; use a primitive feedback polynomial.

- Removed functions `autocorrelation` and `cyclic_autocorrelation`; use the methods of `Sequence`.

- Renamed `ComplexSequence` to `Sequence`, which keeps real sequences as real.

- Changed `BinarySequence` to be built only from its bits, with properties `bits` and `sequence` in place of `bit_sequence` and `polar_sequence`.

- Renamed parameter `start_state_polynomial` of `LFSRSequence` to `initial_state`.

- Dropped support for Python 3.11.

- Removed parameter `input_range` from `LloydMaxQuantizer` and from `mean_squared_error` of quantizers; the input pdf must be defined on the whole real line.

- Swapped the order of the parameters of `LloydMaxQuantizer` to `(num_levels, input_pdf)`.

- Renamed property `num_input_symbols` of `MealyMachine`, `MooreMachine`, and `TrellisSection` to `input_cardinality`, and `num_output_symbols` of the first two to `output_cardinality`.

### Fixed

- Fixed `ExhaustiveCodewordDecoder` and `TrellisCodewordDecoder`, whose ties favored the all-zero message.

- Fixed the length of `LFSRSequence` for non-primitive feedback polynomials.

- Fixed `LloydMaxQuantizer` and `mean_squared_error` of quantizers for unbounded pdfs.

- Fixed `mean_squared_error` of quantizers for thresholds outside the support of the pdf.

- Fixed early stopping of `LloydMaxQuantizer` for inputs with small variance or large mean.

- Fixed suboptimal `LloydMaxQuantizer` for many levels and for pdfs with several peaks.

- Fixed overflow of `entropy`, `relative_entropy`, and `ShannonCode` for tiny probabilities.

## v0.38.0 (2026-12-08)

### Added

- Implemented [inverse Marcum Q-function](https://komm.dev/ref/marcum_q_inv).

- Added parameter `information_set` to `HammingCode`, `SimplexCode`, `RepetitionCode`, and `SingleParityCheckCode`.

- Implemented [trellis](https://komm.dev/ref/Trellis) and [trellis section](https://komm.dev/ref/TrellisSection).

- Added method [`minimal_trellis`](https://komm.dev/ref/BlockCode/#minimal_trellis) to block codes.

- Added method `decode_to_codeword` to `ViterbiDecoder` and `BCJRDecoder`.

- Added support for tail-biting to `ViterbiDecoder` and `BCJRDecoder`.

- Implemented [trellis codeword decoder](https://komm.dev/ref/TrellisCodewordDecoder) and [trellis bitwise decoder](https://komm.dev/ref/TrellisBitwiseDecoder).

- Implemented [Markov source](https://komm.dev/ref/MarkovSource).

- Implemented [MacWilliams transform](https://komm.dev/ref/macwilliams_transform).

- Added method [`path_weight_distribution`](https://komm.dev/ref/ConvolutionalCode/#path_weight_distribution) to convolutional codes.

- Added method [`mutual_information`](https://komm.dev/ref/Constellation/#mutual_information) to constellations.

### Breaking changes

- Renamed parameter `kappa` of `SimplexCode` to `mu`.

- Swapped the order of the parameters of `ReedMullerCode` to `(mu, rho)`.

- Made decoders with soft input reject integer and boolean arrays, which are likely bits; pass L-values as floats.

- Removed methods `viterbi` and `forward_backward` from `MealyMachine`; use those of `Trellis`.

- Removed method `viterbi_streaming` from `MealyMachine`.

- Changed the parity submatrix of `GolayCode` to the one in Wikipedia.

- Changed the pointer of `LempelZiv77Code` to be measured backward from the end of the search buffer, as in `LempelZivSSCode`.

### Fixed

- Fixed `marcum_q`, which was inaccurate in the tail and wrong for large arguments.

- Fixed `ViterbiDecoder` and `BCJRDecoder` in zero termination, which accepted tails that the encoder never produces.

- Fixed `ReedDecoder`, whose ties favored the all-zero message.

- Fixed regression in `boxplus` (and hence `SCDecoder`), which returned NaN when both inputs were infinite.

- Fixed `ViterbiDecoder`, `ViterbiStreamDecoder`, `BCJRDecoder`, `ExhaustiveCodewordDecoder`, `ExhaustiveBitwiseDecoder`, and `ReedDecoder` for infinite L-values.

- Fixed `is_catastrophic`, `free_distance`, and `constraint_lengths` of convolutional codes, which were wrong in some cases, and made their constructors stricter.

- Fixed `lcm` of `BinaryPolynomial` for three or more arguments.

## v0.37.0 (2026-10-15)

### Added

- Implemented [exhaustive bitwise decoder](https://komm.dev/ref/ExhaustiveBitwiseDecoder).

- Added method `flush` to `ViterbiStreamDecoder`.

- Added support for dyadic ordering to `WalshHadamardSequence`.

- Implemented [Golomb](https://komm.dev/ref/GolombCode), [taboo](https://komm.dev/ref/TabooCode), [escape](https://komm.dev/ref/EscapeCode), and [Elias omega](https://komm.dev/ref/EliasOmegaCode) integer codes.

- Added parameter `stop_bit` to `UnaryCode`.

- Implemented [run-length code](https://komm.dev/ref/RunLengthCode).

- Implemented [symbol code](https://komm.dev/ref/SymbolCode).

- Added parameter `assignment` to `FanoCode` and `ShannonCode`, as in `HuffmanCode`.

- Added methods [`SymbolCode.is_complete`](https://komm.dev/ref/SymbolCode/#is_complete) and [`FixedToVariableCode.is_complete`](https://komm.dev/ref/FixedToVariableCode/#is_complete).

- Added support for non-prefix-free codes to `decode` of symbol codes and `FixedToVariableCode`.

### Breaking changes

- Renamed `ExhaustiveSearchDecoder` to `ExhaustiveCodewordDecoder`.

- Removed `SlepianArray`; see the [standard array example](https://komm.dev/gallery/standard-array).

- Changed the output of `project_word` of `CyclicCode` with `systematic=False` for words that are not codewords.

- Changed `codeword_weight_distribution` and `coset_leader_weight_distribution` of block codes to return a list of Python integers.

- Renamed parameter `extended` of `SimplexCode` to `lengthened`.

- Made parameters `extended` of `HammingCode` and `GolayCode`, `lengthened` of `SimplexCode`, and `policy` and `assignment` of `HuffmanCode` keyword-only.

- Changed `'metrics'` in the `memory` of `viterbi_streaming` of `MealyMachine` to one metric per state.

- Renamed parameter `state` of `ViterbiStreamDecoder` to `initial_state`, and made its `memory`, `cache_bit`, and `metric_function` private.

- Changed `encode` and `decode` of integer codes to work on arrays instead of iterators, and `encode_single` to return a tuple.

- Changed `HuffmanCode`, `FanoCode`, and `ShannonCode` to symbol codes, without source block size and with `average_length` in place of `rate`; see the [extended Huffman example](https://komm.dev/gallery/extended-huffman).

- Changed `TruncatedBinaryCode` to a symbol code, with `lengths` in place of `length`.

- Changed the default codewords of `ShannonCode`; for the previous ones, use `assignment="canonical"`.

- Changed `kraft_parameter` of symbol codes and `FixedToVariableCode` to return a `Fraction` instead of a float.

- Renamed method `is_fully_covering` to `is_complete` in variable-to-fixed codes.

### Fixed

- Fixed `check` of `CyclicCode`.

- Fixed the default primitive polynomial of degree 16, used by `FiniteBifield` and `LFSRSequence`.

- Fixed `codeword_weight_distribution` of `SingleParityCheckCode` and `coset_leader_weight_distribution` of `RepetitionCode` for lengths of 67 or more.

- Fixed regression in `FanoCode`, whose codewords did not follow the recursive partition.

- Fixed `lengths` and `rate` of `FixedToVariableCode` when the keys of `enc_mapping` are out of order.

## v0.36.0 (2026-09-28)

### Added

- Added puncturing to `TerminatedConvolutionalCode`.

- Added support for punctured codes to `ViterbiDecoder` and `BCJRDecoder`.

## v0.35.0 (2026-09-26)

### Added

- Implemented [Reed–Solomon codes](https://komm.dev/ref/ReedSolomonCode), represented by their binary images.

- Added support for Reed–Solomon codes to `BerlekampDecoder`.

- Added option to provide both the generator matrix and the check matrix to `BlockCode`, which must then satisfy $G H^\mathsf{T} = 0$.

- Added property [`FiniteBifield.primitive_element`](https://komm.dev/ref/FiniteBifield/#primitive_element), which returns a primitive element of the finite field.

### Breaking changes

- Removed method `bch_syndrome` from `BCHCode`. Instead of `code.bch_syndrome(r_poly)`, use `[r_poly.evaluate(code.alpha**i) for i in range(1, code.delta)]`.

- Removed properties `input_edges` and `output_edges` from `MealyMachine`, which kept a single edge per pair of states. Instead, use `inputs = np.flatnonzero(machine.transitions[s0] == s1)` for all inputs from `s0` to `s1`, and `machine.outputs[s0, inputs]` for their outputs.

### Fixed

- Changed `BerlekampDecoder` to return the received word when the error locator has too few roots.

- Fixed `viterbi`, `viterbi_streaming`, and `forward_backward` of `MealyMachine` (and hence `ViterbiDecoder`, `ViterbiStreamDecoder`, and `BCJRDecoder`) for machines with parallel transitions.

- Fixed `viterbi_streaming` of `MealyMachine` (and hence `ViterbiStreamDecoder`) to decide on the best survivor path.

- Fixed the bit order of the output of `BCJRDecoder` for convolutional codes with more than one input bit.

- Fixed channels and sources to draw from the current `global_rng` instead of the one set when they were created; equality of channels no longer depends on the generator.

- Fixed `BCJRDecoder` to return finite L-values for very reliable inputs.

- Changed `TerminatedConvolutionalCode` to reject tail-biting when the encoder cannot start and end at the same state.

- Fixed `capacity` of `DiscreteMemorylessChannel`, which could stop too early and underestimate the capacity.

## v0.34.0 (2026-09-15)

### Added

- Implemented [truncated binary](https://komm.dev/ref/TruncatedBinaryCode) integer code, whose domain is $[0 : M)$, where $M$ is a given cardinality.

- Implemented [Gaussian elimination decoder](https://komm.dev/ref/GaussianEliminationDecoder) and [peeling decoder](https://komm.dev/ref/PeelingDecoder) for general block codes over the binary erasure channel.

- Added functions [`to_binary`](https://komm.dev/ref/to_binary) and [`from_binary`](https://komm.dev/ref/from_binary), which convert a single integer to and from its bit representation. Unlike [`int_to_bits`](https://komm.dev/ref/int_to_bits) and [`bits_to_int`](https://komm.dev/ref/bits_to_int), they work with Python integers of arbitrary size.

### Breaking changes

- Changed method `emit` of `DiscreteMemorylessSource` to return a NumPy scalar when called without arguments. Previously, it returned a one-dimensional array of length $1$.

- Changed the API of [`bits_to_int`](https://komm.dev/ref/bits_to_int) and [`int_to_bits`](https://komm.dev/ref/int_to_bits):
  - The parameter `width` is now required in both, and both now always return a NumPy array, never a Python integer. The last dimension of the input of `bits_to_int` is split into blocks of `width` bits, and the bits produced by `int_to_bits` are concatenated along the last dimension, so that the two functions are inverses of each other. For example, instead of `komm.bits_to_int([0, 0, 0, 0, 1, 0])`, which returned `16`, use `komm.bits_to_int([0, 0, 0, 0, 1, 0], width=6)`, which returns `array([16])`; and `komm.bits_to_int([0, 0, 0, 0, 1, 0], width=3)` returns `array([0, 2])`. Likewise, `komm.int_to_bits([0, 1, 2, 3], width=2)` now returns a one-dimensional array of $8$ bits instead of a $4 \times 2$ array — append `.reshape(-1, 2)` to recover the latter.
  - Limited the parameter `width` of `bits_to_int` to $[1 : 64)$ and that of `int_to_bits` to $[0 : 64)$, since both functions now return arrays of machine integers. For wider integers, use the new functions [`to_binary`](https://komm.dev/ref/to_binary) and [`from_binary`](https://komm.dev/ref/from_binary), which also replace the old behavior of converting a single integer to and from a bit sequence.

## v0.33.0 (2026-08-24)

### Added

- Implemented [Elias gamma](https://komm.dev/ref/EliasGammaCode) and [Elias delta](https://komm.dev/ref/EliasDeltaCode) integer codes.

- Added property `lengths` to `FixedToVariableCode` and `VariableToFixedCode`, which returns the codeword (resp. sourceword) lengths.

- Added parameter `assignment` to `HuffmanCode`, which selects how the codewords are assigned once the Huffman tree is built: either `"tree"` (the default, from the paths of the tree) or `"canonical"`.

### Breaking changes

- Changed the API of integer codes to work with iterators: `encode` now takes an iterable of positive integers and returns an iterator over the bits of the concatenated codewords, and `decode` now takes an iterable of bits and returns an iterator over the decoded integers. Previously, both took and returned one-dimensional NumPy arrays. Encoding and decoding are now lazy: invalid or truncated input only raises `ValueError` when the offending codeword is consumed. For example, instead of `komm.FibonacciCode().encode([4, 1, 3])`, use `list(komm.FibonacciCode().encode([4, 1, 3]))`, or `np.fromiter(..., dtype=int)` to recover an array. Also added the methods `encode_single` and `decode_single`, which encode a single integer and decode a single codeword, respectively — the latter consumes exactly the bits of one codeword, leaving the iterator at the boundary with the next one — and the method `length`, which returns the codeword length for a given positive integer.

- Changed the convention of `UnaryCode` to agree with MacK03, Ch. 7: the codeword for a positive integer $n$ now consists of $n - 1$ zeros followed by a single $1$. Previously, the codeword for a non-negative integer $n$ consisted of $n$ ones followed by a single $0$. Note that the domain changed from non-negative to positive integers. For example, `komm.UnaryCode().encode([4, 1, 3])` now yields `[0, 0, 0, 1, 1, 0, 0, 1]` instead of `[1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0]`.

- Changed the signature of the class methods `FixedToVariableCode.from_codewords` and `FixedToVariableCode.from_lengths`: `codewords` (resp. `lengths`) is now the only positional parameter, and `source_cardinality` became an optional keyword-only parameter, whose default value is the number of codewords (resp. lengths), corresponding to source block size $k = 1$. For example, instead of `komm.FixedToVariableCode.from_codewords(3, [(0,), (1, 0), (1, 1)])`, use `komm.FixedToVariableCode.from_codewords([(0,), (1, 0), (1, 1)])`; and instead of `komm.FixedToVariableCode.from_lengths(2, [1, 2, 3, 3])`, use `komm.FixedToVariableCode.from_lengths([1, 2, 3, 3], source_cardinality=2)`.

- Changed the signature of the class method `VariableToFixedCode.from_sourcewords`: `sourcewords` is now the only positional parameter, and `target_cardinality` became an optional keyword-only parameter, whose default value is $2$ (binary code). For example, instead of `komm.VariableToFixedCode.from_sourcewords(2, [(0,), (1, 0), (1, 1)])`, use `komm.VariableToFixedCode.from_sourcewords([(0,), (1, 0), (1, 1)])`.

## v0.32.1 (2026-08-10)

### Added

- Implemented class method [`FixedToVariableCode.from_lengths`](https://komm.dev/ref/FixedToVariableCode/#from_lengths), which constructs the canonical prefix-free code with the given codeword lengths.

### Fixed

- Added input validation in lossless coding classes.

## v0.32.0 (2026-07-30)

### Added

- Added input validation in integer coding classes.

### Breaking changes

- Changed functions and methods that return a scalar to return a Python `float` instead of a NumPy scalar.

## v0.31.0 (2026-07-05)

### Added

- Implemented [Beaulieu pulse](https://komm.dev/ref/BeaulieuPulse), also known as flipped-exponential (FE) or "better than raised-cosine" (BTRC) pulse.

### Breaking changes

- Added method `root` to `RaisedCosinePulse` and `SincPulse`, which returns the respective square-root version. Removed `RootRaisedCosinePulse`. For example, instead of `komm.RootRaisedCosinePulse(0.25)`, use `komm.RaisedCosinePulse(0.25).root()`.

## v0.30.0 (2026-07-03)

### Added

- Implemented [orthogonal](https://komm.dev/ref/OrthogonalConstellation), [biorthogonal](https://komm.dev/ref/BiorthogonalConstellation), and [simplex](https://komm.dev/ref/SimplexConstellation) constellations.

- Implemented [cross-QAM](https://komm.dev/ref/CrossQAMConstellation) constellation.

### Breaking changes

- Corrected the noise variance used by `Constellation.posteriors` for complex constellations, to be consistent with the `GaussianChannel` convention. Soft-decision outputs (posteriors and L-values) for complex constellations now differ from previous versions; real constellations are unaffected.

### Fixed

- Fixed many issues found by Claude AI.

## v0.29.0 (2026-06-28)

### Added

- Implemented method `energy` in pulse classes.

### Breaking changes

- Renamed method `energy_density_spectrum` to `energy_spectral_density` in pulse classes.

## v0.28.1 (2026-03-12)

### Added

- Added [convolution](https://komm.dev/ref/convolve) helper function.

## v0.28.0 (2026-03-09)

### Breaking changes

- Replaced `AWGNChannel` with [`GaussianChannel`](https://komm.dev/ref/GaussianChannel).

## v0.27.0 (2025-12-20)

### Breaking changes

- Changed the default constructor of `LempelZiv77Code` to take `search_size` and `lookahead_size` instead of `window_size` and `lookahead_size`.

### Added

- Implemented [LZSS](https://komm.dev/ref/LempelZivSSCode) lossless compression code.

## v0.26.2 (2025-12-06)

### Added

- Added input validation in lossless source coding classes.

## v0.26.1 (2025-10-24)

### Fixed

- Fixed bug in `ReflectedRectangularLabeling`.

## v0.26.0 (2025-10-03)

### Breaking changes

- Changed the default constructor of `UniformQuantizer` to take `step` and `offset` instead of `input_range` and `choice`. Mid-tread and mid-riser uniform quantizers now have their own constructors. For example, instead of

  ```
  komm.UniformQuantizer(num_levels=4, input_range=(-1.0, 1.0), choice='mid-riser')
  ```

  use

  ```
  komm.UniformQuantizer.mid_riser(num_levels=4, step=0.5)
  ```

- Renamed method `entropy` to `entropy_rate` in `DiscreteMemorylessSource`.

### Added

- Implemented [finite-state Markov chains](https://komm.dev/ref/MarkovChain).

- Implemented [Lempel–Ziv 77](https://komm.dev/ref/LempelZiv77Code) lossless compression code — thanks [RhenzoHideki](https://github.com/RhenzoHideki/).

- Added token methods to Lempel–Ziv 78 code.

## v0.25.0 (2025-08-05)

### Breaking changes

- Removed modulation classes in favor of decoupled [constellation](https://komm.dev/ref/Constellation) and [labeling](https://komm.dev/ref/Labeling) classes. For example, instead of

  ```
  modulation = komm.QAModulation(16, labeling="reflected_2d")
  ```

  use

  ```
  constellation = komm.QAMConstellation(16)  # 16 symbols
  labeling = komm.ReflectedRectangularLabeling(4)  # 4 bits per symbol
  ```

  - To recover old `modulate()` behavior: Instead of

    ```
    symbols = modulation.modulate(bits)
    ```

    use

    ```
    indices = labeling.bits_to_indices(bits)
    symbols = constellation.indices_to_symbols(indices)
    ```

  - To recover old `demodulate_hard()` behavior: Instead of

    ```
    bits_hat = modulation.demodulate_hard(received)
    ```

    use

    ```
    indices_hat = constellation.closest_indices(received)
    bits_hat = labeling.indices_to_bits(indices_hat)
    ```

  - To recover old `demodulate_soft()` behavior: Instead of

    ```
    l_values = modulation.demodulate_soft(received, snr=5.0)
    ```

    use

    ```
    posteriors = constellation.posteriors(received, snr=5.0)
    l_values = labeling.marginalize(posteriors)
    ```

- The phase offset of constellations are now measured in [turns](<https://en.wikipedia.org/wiki/Turn_(angle)>) instead of radians.

- Renamed `__call__` methods to `emit`, in sources; `transmit`, in channels; and `decode`, in decoders.

### Added

- Added flag `bit_order` to [`bits_to_int`](https://komm.dev/ref/bits_to_int) and [`int_to_bits`](https://komm.dev/ref/int_to_bits) helper functions.

## v0.24.0 (2025-06-18)

### Breaking changes

- Converted `generator_matrix` from method to cached property in convolutional codes.

- Removed `TransmitFilter` class and moved some functionality to pulse classes. Pulse formatting should now be performed directly with NumPy's `convolve`, the new pulse `taps` method, and the new `sampling_rate_expand` helper function:

  ```
  pulse = komm.RaisedCosinePulse(rolloff=rolloff)
  info = [3, 1, -1, 1, -3, -1, 1, -3, 3, 1]
  x = komm.sampling_rate_expand(info, factor=sps)
  p = pulse.taps(samples_per_symbol=sps, span=(-8, 8))
  y = np.convolve(x, p)
  t = np.arange(y.size) / sps
  t -= 8  # Compensate for delay if desired
  ```

### Added

- Added sampling rate [compression](https://komm.dev/ref/sampling_rate_compress) and [expansion](https://komm.dev/ref/sampling_rate_expand) helper functions.
- Added [Fourier transform](https://komm.dev/ref/fourier_transform) helper function.

### Fixed

- Restored methods `constraint_lengths`, `overall_constraint_length`, and `memory_order` (according to [JZ15] definitions) in convolutional codes.

## v0.23.0 (2025-05-30)

### Breaking changes

- The property `transfer_function_matrix` of convolutional codes is now the method `generator_matrix()`.
- The property `overall_constraint_length` was renamed to `degree`.

### Added

- Implemented [`LowRateConvolutionalCode`](https://komm.dev/ref/LowRateConvolutionalCode) and [`HighRateConvolutionalCode`](https://komm.dev/ref/HighRateConvolutionalCode) classes.
- Added `is_catastrophic` method to convolutional codes.

## v0.22.0 (2025-05-13)

### Breaking changes

- Renamed `FiniteStateMachine` to `MealyMachine` and its corresponding constructor parameter `next_states` to `transitions`.

- Removed `ConvolutionalStreamEncoder` and add encoding methods to `ConvolutionalCode`. Instead of

  ```
  code = komm.ConvolutionalCode(...)
  encoder = komm.ConvolutionalStreamEncoder(code, initial_state)
  output = encoder(input)
  final_state = encoder.state
  ```

  use

  ```
  code = komm.ConvolutionalCode(...)
  output, final_state = code.encode_with_state(input, initial_state)
  ```

  or, to encode starting from the zero state, use

  ```
  code = komm.ConvolutionalCode(...)
  output = code.encode(input)
  ```

  Note that in the latter case the final state is not returned.

### Added

- Implemented [Moore machine](https://komm.dev/ref/MooreMachine).
- Implemented `free_distance` method for convolutional codes.

## v0.21.0 (2025-05-04)

### Breaking changes

- Modified BCJR decoder to accept L-values instead of direct channel output. As a consequence, the parameter `snr` of `BCJRDecoder` was removed. Instead of

  ```
  >>> decoder = komm.BCJRDecoder(code, snr=snr)
  >>> lo = decoder(r)
  ```

  use, for example,

  ```
  >>> decoder = komm.BCJRDecoder(code)
  >>> bpsk = komm.PSKModulation(2)
  >>> li = bpsk.demodulate_soft(r, snr=snr)
  >>> lo = decoder(li)
  ```

- Replaced `time()` convenience method with `axes()` in `TransmitFilter` to return both time and frequency axes. Instead of `ts = tx_filter.time()`, use `ts, fs = tx_filter.axes()`.

- Changed default value of rollof of root-raised-cosine pulse (from `0.0` to `1.0`) for consistency with raised-cosine pulse.

### Added

- Implemented [Polar codes](https://komm.dev/ref/PolarCode) and its [successive cancellation decoder](https://komm.dev/ref/SCDecoder).
- Added [`boxplus`](https://komm.dev/ref/boxplus) and [`binary_entropy_inv`](https://komm.dev/ref/binary_entropy_inv) utility functions.
- Implemented `autocorrelation` and `energy_density_spectrum` methods for pulses.

### Fixed

- Adjusted spectrum of pulses to return correct phases.

## v0.20.1 (2025-04-04)

### Added

- Implemented `mean_squared_error` method for quantizers.

### Fixed

- Fixed `BCJRDecoder` for the case of $k > 1$.

## v0.20.0 (2025-03-27)

### Breaking changes

- Renamed `__call__` method to `quantize`, and added `digitize` method in quantizers.

## v0.19.0 (2025-03-13)

### Breaking changes

- Adopt MSB-first instead of LSB-first for the labeling of modulation schemes.

### Added

- Implemented [unary code](https://komm.dev/ref/UnaryCode) and [Fibonacci code](https://komm.dev/ref/FibonacciCode).

## v0.18.0 (2025-03-10)

### Breaking changes

- Adopt MSB-first instead of LSB-first for `LempelZiv78` and `LempelZivWelch` classes.
- Hide `inv_enc_mapping` from `FixedToVariableCode`, and `inv_dec_mapping` from `VariableToFixedCode` classes.

## v0.17.0 (2025-02-26)

### Added

- Implemented [Lempel–Ziv 78](https://komm.dev/ref/LempelZiv78Code) and [Lempel–Ziv–Welch](https://komm.dev/ref/LempelZivWelchCode) lossless data compression algorithms.

## v0.16.2 (2025-02-18)

### Fixed

- Fixed regression in block decoders when processing input with errors beyond their error correction capability.

## v0.16.1 (2025-01-04)

### Added

- Added size property to lossless source coding codes.

## v0.16.0 (2025-01-03)

### Added

- Implemented [Shannon](https://komm.dev/ref/ShannonCode) and [Fano](https://komm.dev/ref/FanoCode) codes.
- Implemented method to compute the [Kraft parameter](https://komm.dev/ref/FixedToVariableCode#kraft_parameter) of a fixed-to-variable code.

## v0.15.1 (2024-12-31)

### Fixed

- Fixed `parse_prefix_free` when `allow_incomplete=True`.

## v0.15.0 (2024-12-30)

### Fixed

- Fixed Sardinas–Patterson algorithm.
- Encoding and decoding of [variable-to-fixed codes](https://komm.dev/ref/VariableToFixedCode) now require the code to be fully covering.

## v0.14.0 (2024-12-19)

### Breaking changes

- Removed `primitive_element` method from `FiniteField` class, since the implementation was incorrect. The method was assuming that the modulus was always primitive (which may not be true).

### Added

- Added polynomial [irreducibility](https://komm.dev/ref/BinaryPolynomial#is_irreducible) and [primitivity](https://komm.dev/ref/BinaryPolynomial#is_primitive) tests for binary polynomials.

- Restored sequence support in block code and decoders methods.
  - Block code methods `encode`, `inverse_encode`, `check`, and block decoders `__call__` now accept sequences spanning multiple blocks (as before v0.13.0) as well as multidimensional arrays.

- Added support for multidimensional input in modulation, demodulation, and channel methods.

## v0.13.0 (2024-12-12)

### Breaking changes

- Removed `BlockEncoder` and `BlockDecoder` classes in favor of direct methods and specialized decoder classes.
  - Block code methods are now called directly: `code.encode(u)`, `code.inverse_encode(v)`, and `code.check(r)` (previously `enc_mapping`, `inv_enc_mapping`, and `chk_mapping`). These methods are now vetorized (i.e., support input arrays of any shape). For example, for a code with dimension $k = 2$, instead of `encoder = BlockEncoder(code); encoder([0, 1, 0, 1])`, use `code.encode([[0, 1], [0, 1]])`.
  - Decoder methods are now individual classes: `BCJRDecoder`, `BerlekampDecoder`, `ExhaustiveSearchDecoder`, `ReedDecoder`, `SyndromeTableDecoder`, `ViterbiDecoder`, and `WagnerDecoder`. For example, instead of `decoder = komm.BlockDecoder(code, method="exhaustive-search-hard")`, use `decoder = komm.ExhaustiveSearchDecoder(code, input_type="hard")`. The decoder `__call__` are now vectorized (i.e., support input arrays of any shape). For example, for a code with length $n = 3$, instead of `decoder([0, 1, 0, 1, 1, 0])`, use `decoder([[0, 1, 0], [1, 1, 0]])`.
  - The decoders `majority-logic-repetition-code` and `meggitt` were removed for now.

- Renamed `ConvolutionalStreamDecoder` to `ViterbiStreamDecoder`.

- Merged lossless source coding encoders/decoders into code classes.
  - Removed `FixedToVariableEncoder`, `FixedToVariableDecoder`, `VariableToFixedEncoder`, `VariableToFixedDecoder`. For example, instead of `encoder = FixedToVariableEncoder(code); output = encoder(input)`, use `output = code.encode(input)`.

## v0.12.0 (2024-12-05)

### Added

- Implemented [Marcum Q-function](https://komm.dev/ref/marcum_q).

### Breaking changes

- Renamed `int2binlist` to `int_to_bits`, `binlist2int` to `bits_to_int`, `qfunc` to `gaussian_q`, `qfuncinv` to `gaussian_q_inv`, `acorr` to `autocorrelation`, and `cyclic_acorr` to `cyclic_autocorrelation`, for consistency with other functions.
- Removed `pack` and `unpack` functions from `komm` module. Instead of `komm.pack(arr, width)`, use `komm.bits_to_int(arr.reshape(-1, width))`; and instead of `komm.unpack(arr, width)`, use `komm.int_to_bits(arr, width).ravel()`.

## v0.11.0 (2024-12-01)

### Breaking changes

- Converted property `finite_state_machine` of `ConvolutionalCode` to a method.
- Removed properties `state_matrix`, `control_matrix`, `observation_matrix`, `transition_matrix` from `ConvolutionalCode`, and replaced them with the method `state_space_representation`. The new usage is `state_matrix, control_matrix, observation_matrix, transition_matrix = convolutional_code.state_space_representation()`.

## v0.10.0 (2024-11-29)

### Added

- Implemented [relative entropy](https://komm.dev/ref/relative_entropy) (KL divergence) function.
- Implemented Slepian array.
- Implemented [Lloyd-Max quantizer](https://komm.dev/ref/LloydMaxQuantizer).
- Implemented [Z-Channel](https://komm.dev/ref/ZChannel).
- Implemented [lexicodes](https://komm.dev/ref/Lexicode).
- Added progress bar (via `tqdm`) to potential slow methods.

### Breaking changes

- Converted cached properties to cached methods.
  - In `BlockCode`: `codewords`, `codeword_weight_distribution`, `minimum_distance`, `coset_leaders`, `coset_leader_weight_distribution`, `packing_radius`, and `covering_radius`.
  - In `ReedMullerCode`: `reed_partitions`.
- In `UniformQuantizer`:
  - Replaced `input_peak` with `input_range`.
  - Removed `"unquant"` choice (use `input_range=(0.0, input_peak)` and `choice="mid-tread"` instead).
- Converted the classes `BinaryErasureChannel`, `BinarySymmetricChannel`, `DiscreteMemorylessChannel`, `AWGNChannel`, `FixedToVariableEncoder`, `FixedToVariableDecoder`, `VariableToFixedEncoder`, `VariableToFixedDecoder`, and `DiscreteMemorylessSource` from mutable to immutable.
- Removed `RationalPolynomial` and `RationalPolynomialFraction` classes.
- Refactored _algebra_ and _pulse_ modules. See documentation for new usage.
- Adjusted string literals in `BlockDecoder` to kebab-case. For example, `method="exhaustive_search_hard"` should become `method="exhaustive-search-hard"`

> [!NOTE]
> Changelog started with version v0.10.0.

# Attribution and rights

## Project license

The [Apache License, Version 2.0](../LICENSE) covers original lab code,
documentation and benchmark data to the extent the contributors hold
rights in them. Section 3 limits each contributor’s patent grant to
claims they can license that are necessarily infringed by their
contribution alone or in combination with the work to which it was
submitted. This grant does not confer rights in patents controlled
solely by third parties.

## Mathematical sources

The mathematical reference is Przemysław Uznański, *Thin Matrix Multiplication
in O(N²) Time*, 16 December 2026, [izulin/thinmatmul](https://github.com/izulin/thinmatmul).
The experiments target Section 2, Example 2.1 (`prop:two`) at revision
`e922bf6c181bb0025560e58036aafc817cf1a327`.
The [paper](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/main.tex)
and [proof map](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/formalization/lean/PROOF-MAP.md)
identify the shared contractions and decoding. The paper credits
[Solomonik and Bläser, equation 11](https://arxiv.org/abs/2610.26563v2)
for the shared forward and transpose identity.

The lab contains a C implementation for studying that example. The upstream
paper, formalization and source distribution are excluded. The
[paper’s first footnote](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/main.tex#L30-L34)
disclaims an implied license and identifies US patent applications 64/218,085
and 64/219,851. This document makes no determination about their status,
scope or applicability. The lab’s license does not extend to the upstream
paper, proofs or code. The ordinary MLX projection benchmarks and the
POP-003 Metal kernel do not implement the paper’s two-column construction.

## Dependencies

On macOS, the C code links against the system Accelerate framework.
Use the applicable [Apple SDK agreements](https://developer.apple.com/support/terms/).
The optional Python driver uses an independently installed copy of
[MLX](https://github.com/ml-explore/mlx). MLX and mlx-metal 0.32.5 ship
Apple MIT notices. Retain the applicable copyright and permission notices
when redistributing copies or substantial portions under the
[MLX license](https://github.com/ml-explore/mlx/blob/v0.32.5/LICENSE).
No Apple SDK files, framework binaries, MLX packages or model weights are bundled.

## NumPy copy experiment

[EXP-010](../experiments/EXP-010/README.md) includes two experimental
patches against NumPy and an offline report containing the measured diff.
NumPy source context is distributed under the
[NumPy BSD 3-clause license](../experiments/EXP-010/patches/NUMPY-LICENSE.txt).
The source revisions are
[180e319f9a73](https://github.com/numpy/numpy/commit/180e319f9a7303df7e6217a99ce11673465ca7a5)
and [6ee2b4eabb5a](https://github.com/numpy/numpy/commit/6ee2b4eabb5a56ffb1e702ddb5e48d3db7a9a988).
The Accelerate call concerns ordinary data movement. It does not implement
the paper’s thin matrix multiplication algorithm.

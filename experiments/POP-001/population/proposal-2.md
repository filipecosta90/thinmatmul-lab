# Proposal 2 · Three FP64 vectors and saved intermediates

Rounding before the marginal subtraction may account for the failures. Widen
from operand addition through decode. Reuse three double vectors and store
p, q and r as bytes in existing scratch. Emit the first column after pair two.
This requires up to 192 KiB of extra stack at the API limit. Expect all seeds
and identity exponents to pass under both builds. Any target error or hard
failure rejects the hypothesis. Wider scales may still cancel.

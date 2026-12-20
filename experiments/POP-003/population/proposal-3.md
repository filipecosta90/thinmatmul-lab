# C · 32-thread reduction

Use one 32-thread group per output and FP32 strided FMAs. Combine the
partials in five fixed stages using shared storage and unconditional
barriers. Up to K=768, each path has at most 24 FMAs and five additions.
Expect a normalized error below 1e-5 on the ordinary fixtures. Require
exact low-bit recovery for both operands and tails. A single reproducible
miss rejects the tested domain. No claims for extreme scales or cancellation.

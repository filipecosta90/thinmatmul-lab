# Proposal 3 · Three FP64 vectors with a packed control check

If early rounding is decisive, widening both operands before each pre-add
and retaining FP64 until output should eliminate every observed unpacked
failure. Reuse forward, transpose and marginal vectors. Save p, q and r in
caller scratch with memcpy to avoid double-alignment assumptions. Emit column
zero after pair two. Stack growth at the API limit could reach 192 KiB.
Reject on any unpacked failure, identity mismatch, structural regression,
bounded exact disagreement or changed packed control. FP64 can still lose
small terms at wider exponent gaps.

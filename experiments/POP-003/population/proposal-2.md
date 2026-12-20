# B · 64-thread reduction

Use one 64-thread group per output. Accumulate FP32 FMAs, then use six
fixed reduction stages and unconditional barriers with 256 bytes of shared
storage. Fewer terms per lane may improve accuracy, at a synchronization
cost. Reject on any gate failure. Test one-hot selectors on both inputs
to distinguish lost individual contributions from reduction error.

# Proposal 1 · Seven FP64 vectors

Widen pre-adds, shared products, both reductions and corrections through decode.
Keep seven double vectors on the stack and narrow only the outputs. The simple
schedule leaves caller scratch unused. Stack growth can reach 448 KiB at the
API limit. Expect zero unpacked failures and exact identities in both modes.
Reject on any disagreement or structural regression. Larger scale gaps could
still exceed FP64 precision.

# EXP-010 data guide

Files ending in `-1` and `-2` are separate blocks of matched seeds on
the same Mac. Times are in microseconds unless indicated. A blank p95
means that the sample count did not support that estimate. Empty batch
or reuse fields identify copy-only tests. No raw traces are included.

| Prefix | Interpretation |
|---|---|
| repeat | Final copy candidate on NumPy 180e319f9a73. Includes API comparisons, fallback rows and eight products. |
| tipperf | Same patch and protocol on 6ee2b4eabb5a. |
| roundtrip.csv | Additional group on the first revision using the packaged runner. |
| survey | API, alignment and geometry sweep. The holdout shares fixed shapes and introduces new random shapes. |
| bank | Separate lifetime and allocation comparisons. For complete sequences use metric wall. |
| controls | Newer base, 123 fallback cells, 32 rounds per cell and up to 4096 calls per sample. Seeds start at 980101 / 980106. |
| pressure | A second process multiplies a 2 × 768 FP64 input by a transposed 768² weight. Eight seeds per block starting at 870000 / 880000. |
| copyperf | Earlier 32 × 32 tile and initial vDSP candidates. |
| unroll | Earlier portable 4 × 4 and NEON implementations. |

The [paired](../paired/PLAN.md), [survey](../survey/PLAN.md) and
[bank](../bank/PLAN.md) scripts cover the first five entries. The last
four entries are supplementary summaries. Their dedicated runners and
the separate diagnostic trace build are outside this release.

For the copy studies, positive `gain_pct` means time saved. Filter for
`trial=refined`, `api=copy`, and `reference=stock_api` for like-for-like
timing or `reference=stock_best` for the fastest stock sequence.
`aa_pct` describes duplicate variation. The seed range is descriptive.
`clears_wall` and `clears_all` refer to the study-specific screens.

For survey and controls, `predicted` is expected eligibility, `central_pct`
uses duplicate midpoints, `strict_pct` uses the slower candidate and faster
stock, and `optimistic_pct` reverses the selection. Only a sufficiently
large loss under the optimistic comparison triggers the strong loss flag.

In pressure, positive time changes mean **longer** intervals. Filter for
`trial=refined`, `ref=stock`, `bank=32`, `updates=4`. Compare `p95_central`
for peer completion gaps. It uses duplicate means within each seed. At
B=0 the view arm is a preallocated copyto. Otherwise it uses the transpose
view. Rate is completions per second. Service is median foreground time.
Response is p95 from scheduled release. The peer excludes partial end gaps.

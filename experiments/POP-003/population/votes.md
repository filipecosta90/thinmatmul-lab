# Decision before testing

Three independent Codex sessions read the same brief. The coordinator
summarized peer proposals after submission and did not vote.

| Voter | First | Second | Reason |
|---|---|---|---|
| A | C | B | Fewer threads, fewer stages, broader mantissa probes |
| B | C | A | Deterministic reduction order eases diagnosis |
| C | B | A | Fixed order with shorter per-lane accumulation |

Rank sums were A 4, B 3 and C 2. C advanced with no blockers or revisions.
All proposals bypass stock matmul. The coordinator added a separate control
using stock matmul with TF32 disabled to isolate the precision setting.

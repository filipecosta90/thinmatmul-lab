# POP-002 ballot before implementation

Three independent Codex sessions read the same brief and source. Each ranked
only its peers. The coordinator supplied proposal summaries and did not vote.

| Voter | First | Second | Reason |
|---|---|---|---|
| A | B | C | Sparse multiplication bound and room for carries |
| B | C | A | Deferred carries make the bounds easier to audit |
| C | B | A | Two digits per input and a simpler inner loop |

Rank sums were A 4, B 2 and C 3. B advanced without a blocker or revision.
All three proposals target exact arithmetic with finite binary32 inputs.

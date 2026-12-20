# Decision before testing

Three independent Codex proposer sessions received the same brief and source
access. After submissions each ranked the other two designs. The coordinator
summarized the submissions for the ballots and did not vote. These records
summarize the proposals and reasons. No agent transcripts are included.

| Voter | First | Second | Reason |
|---|---|---|---|
| 1 | 3 | 2 | Same arithmetic and storage. Proposal 3 explicitly checks packed controls. |
| 2 | 3 | 1 | Reuses scratch, saves 256 KiB at the API limit and checks the controls. |
| 3 | 2 | 1 | Lower stack demand leaves more headroom on small thread stacks. |

Rank sums were 4, 3 and 2 for proposals 1, 2 and 3. Proposal 3 advanced
without objections or revisions. The overlap between proposals 2 and 3
limits design diversity. The ballot selects a test, not a result.

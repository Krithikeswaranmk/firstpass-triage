# Label audit

GitBugs lists, for each VS Code issue, the numbers of issues its thread called duplicates. Before scoring search against those lists, I had the coding agent (Claude) read both issues in every pair used here. No person has checked these verdicts yet.

| Link | Same bug | Unclear from the text | Different bugs |
|---|---|---|---|
| One issue names the other (347 pairs) | 242 | 89 | 16 |
| A third issue names both (42 pairs) | 28 | 11 | 3 |

**What went wrong first.** The first version joined every linked issue into one cluster. That put 80 of 483 pairs (17%) in the "different bugs" column. Two causes:

- One bad link connects two unrelated groups, and the error spreads to every pair across them.
- Some entries are not issue numbers. `05321` and `935227` look like pieces of commit hashes. Reading `069337` as a number turned it into a link to a real, unrelated issue.

**Fix.** Drop entries that start with zero or are higher than the newest issue. Count only direct links as raw labels. Wrong pairs fell to 16 of 347 (5%).

**How scores are reported.** *Raw* uses direct links as the dataset gives them. *Reviewed* uses only pairs whose text shows the same bug. Reviewed scores are easier, because a pair that a reader cannot connect is one that search cannot connect either. Both are published.

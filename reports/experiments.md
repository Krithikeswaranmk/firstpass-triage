# What was tried, in order

Search changes were chosen on the tuning set (126 reviewed duplicates), then run once on the held-out set (113).

| Change | Tuning MRR | Held-out MRR | Kept |
|---|---|---|---|
| Keyword search on the raw body | 0.179 | 0.179 | Baseline |
| Keyword search on the cleaned body | 0.293 | 0.289 | Yes |
| Keywords and vectors, raw body | 0.305 | 0.295 | No |
| Keywords and vectors, cleaned body | 0.386 | 0.376 | Yes |
| More weight on vectors | 0.416 | 0.400 | Yes |
| Discount older issues | 0.618 | 0.535 | Yes |

## Mistakes found on the way

- **Duplicate groups were too big.** Linking duplicates of duplicates put unrelated issues together, and issue numbers were being read out of commit hashes. A review found 80 of 483 pairs wrong. Only direct links are used now, and of those 16 of 347 look wrong and 89 cannot be settled from the text.
- **Similarity alone is a weak duplicate test.** A cut-off that gave 8 right of 18 named on the tuning cases gave 7 right of 28 on the held-out ones.
- **More weight on vectors did not put more originals in the top eight** on the tuning set (61% before, 60% after). It only improved the order.

## The language model

### Version 1, 47 tuning cases, Groq `openai/gpt-oss-120b`

| | Dataset links only | With four accepted pairs |
|---|---|---|
| Duplicates found | 14 of 22 | 16 of 22 |
| Named duplicates that are right | 14 of 24 | 18 of 24 |
| Reports with missing details caught | 2 of 8 | 2 of 7 |

The ten named duplicates outside the dataset were each read in full by an AI coding agent. Four are the same failure, five are wrong and one cannot be settled. They are listed in `data/found_duplicates.json`. Only pairs the agent named were reviewed this way, so the review can raise the score but not lower it. That is why both columns are shown.

What went wrong, and what version 2 changed:

| Mistake | Example | Change |
|---|---|---|
| Same symptom in a different part of the product | A notebook that scrolls jumpily was matched to a debugger view that does (#134212, #129534) | The model answers "same place" and "same failure" separately, and code needs both |
| Opposite failures treated as one | An exclude setting ignored, and one newly applied (#69840, #68056) | The rule for "same failure" names this case. Older issues show 420 characters for the top five matches instead of 260 |
| Vague reports passed as ready | "dropdown button sometimes doesn't respond" (#143826, steps removed) | A report counts as complete only if nobody has to guess which control or action is meant |
| The original was just outside the list | Ranks 9, 11 and 11 | 12 older issues instead of 8, with 160 characters each after the fifth |

### Version 2, the same 47 cases: worse, so it was dropped

| | Version 1 | Version 2 |
|---|---|---|
| Duplicates found | 16 of 22 | 15 of 22 |
| Named duplicates that are right | 18 of 24 | 18 of 38 |
| The same, dataset links only | 14 of 24 | 14 of 38 |
| Reports with missing details caught | 2 of 7 | 2 of 7 |
| Whole decision right | 31 of 47 | 25 of 47 |
| Original among the issues shown | 18 of 22 | 21 of 22 |

All 20 named duplicates that were wrong or unclear were read. The likely cause is the two separate answers. With one label the model had "related" as a middle choice. With two yes or no answers it said yes to both for issues that only share a topic: an extra semicolon in PATH was matched to a missing PATH entry (#53941, #53438). The prompt also let it leave out matches with two "no" answers, so it mostly listed matches it already leaned towards.

The longer list worked as planned: the original was shown in 21 of 22 cases instead of 18. But more candidates also gave the model more chances to say yes, so the gain was lost.

Version 2 changed four things at once, so this run cannot say how much each one cost. The next test should change one thing: version 1's single label with 12 issues.

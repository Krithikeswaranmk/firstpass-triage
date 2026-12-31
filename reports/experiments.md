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

No model run has finished yet.

# Firstpass

Firstpass reads each new GitHub issue before a maintainer does. It finds the older report of the same bug, spots missing details and drafts the reply. A maintainer approves it before anything is posted.

**[Try the demo](https://firstpass-triage.onrender.com)** on a real issue. It sleeps when idle, so the first visit can take about a minute.

**Status:** working prototype, tested on real issues from VS Code. Search finds the original among its top 8 results for 74% of held-out duplicates, up from 25% with plain keyword search. Nobody has installed it on a live repository yet.

## What it does

1. **Cleans the issue.** Templates, system tables and extension lists make unrelated issues look alike, so they are removed. Errors, stack frames and screenshots are kept separately. Text in screenshots is read locally with OCR.
2. **Searches the repository's history.** Keyword search and vector search are combined, then discounted by age.
3. **Reads the best eight matches.** One model call judges each match as the same bug, related or different, and says whether the report has enough to act on.
4. **Decides in code.** Fixed rules turn those judgements into duplicate, needs information, ready, not a bug, or unsure. Each decision names its reason.
5. **Drafts the reply.** The wording is fixed. If the original was closed, the draft asks whether the bug has come back instead of calling it a duplicate.

The context store is one SQLite file per repository. It re-embeds only issues whose text changed, hides pairs a maintainer rejected, and fetches only what changed since the last run.

## Results

### Search

113 held-out VS Code duplicates, each searched against the older issues in a set of about 33,000. MRR rewards ranking the original first. "In top 8" is how often the original reaches the model, which reads the top 8. "In top 12" is what a longer list would give. Ranges are 95% bootstrap intervals.

| Search | MRR | nDCG@10 | In top 8 | In top 12 |
|---|---|---|---|---|
| BM25, raw body | 0.179 (0.12 to 0.25) | 0.192 | 25% | 27% |
| BM25, cleaned | 0.289 (0.22 to 0.36) | 0.317 | 42% | 47% |
| Vectors, cleaned | 0.334 (0.27 to 0.41) | 0.374 | 54% | 57% |
| Hybrid, raw body | 0.295 (0.22 to 0.37) | 0.318 | 45% | 48% |
| Hybrid, cleaned | 0.376 (0.30 to 0.45) | 0.404 | 55% | 60% |
| Hybrid, cleaned, tuned fusion | 0.400 (0.33 to 0.48) | 0.431 | 56% | 63% |
| Hybrid, cleaned, tuned fusion, recency (shipped) | **0.535** (0.46 to 0.61) | **0.571** | **74%** | **78%** |

The largest gain came from measuring the tuning set: half of its duplicates were filed within 16 days of the original. Discounting older issues raised tuning-set MRR from 0.416 to 0.618, and the held-out set confirmed it with a smaller gain, 0.400 to 0.535. In 27% of held-out cases the original still misses the top 8, and the model cannot recover those.

All runs, including the unreviewed labels, are in [reports/](reports). How the labels were checked is in [reports/label_audit.md](reports/label_audit.md).

### Triage decisions

Without a language model, naming the top search result when it is similar enough finds 7 of 40 held-out duplicates, and 7 of the 28 it names are right. The cut-off was chosen on the tuning cases. That is the score the model has to beat.

On the 47 tuning cases, the first version (Groq, `openai/gpt-oss-120b`) found 16 of 22 duplicates, and 18 of the 24 it named were right. Four of those 18 are pairs the dataset does not link; an AI coding agent accepted them after reading both issues in full. Counting only the dataset's links, it is 14 of 22 and 14 of 24. Search alone finds 8 of 22 on the same cases, with or without the four extra pairs. The agent caught only 2 of 7 reports with missing details. The model costs about $0.0008 per issue at list price and answers in about a second.

These are tuning scores, so they flatter the agent. A second version meant to fix the mistakes made things worse, so version 1 is what ships:

| 47 tuning cases | Version 1 (shipped) | Version 2 (rejected) |
|---|---|---|
| Duplicates found | 16 of 22 | 15 of 22 |
| Named duplicates that are right | 18 of 24 | 18 of 38 |
| Reports with missing details caught | 2 of 7 | 2 of 7 |
| Whole decision right | 31 of 47 | 25 of 47 |

The 93 held-out cases have not been run yet. What the mistakes looked like and why version 2 failed is in [reports/experiments.md](reports/experiments.md).

## Design choices

- **The model reads, code decides.** Decisions can be tested without a model. A match the search did not return, or a quoted error that is not in the issue, is thrown away with a warning.
- **One model call per issue.** The free Groq plan allows about 100 requests a day.
- **Issue text is untrusted.** It is marked as data in the prompt. Links and mentions are removed from the questions, the only model text that reaches a reporter. Drafting runs with read-only access, and posting is a separate job that waits for approval.
- **One key per provider.** Groq, then Gemini, then Hugging Face. There is no rotation between accounts.

## Use it on your repository

1. Copy [examples/firstpass.yml](examples/firstpass.yml) to `.github/workflows/`.
2. Add the repository secret `GROQ_API_KEY`. `GEMINI_API_KEY` and `HF_TOKEN` are optional fallbacks.
3. Create an environment called `firstpass` with yourself as a required reviewer. Its approval button is what posts a draft.

To try one issue locally:

```bash
pip install -e ".[ocr]"
export GROQ_API_KEY=...
firstpass triage https://github.com/owner/repo/issues/123
```

To run the demo: `pip install -e ".[server,ocr]" && uvicorn firstpass.server:app`

To put the demo online for free: `render.yaml` sets it up on Render. Render's free plan has 512 MB of memory, so that copy does not read screenshots. It asks Gemini and keeps Groq for the tests, so its answers come from a different model than the scores above. The `Demo check` workflow tests the container, or a live address, on three real issues.

## Reproduce the numbers

```bash
pip install -e ".[dev]"
bash evals/get_data.sh                     # GitBugs, about 33,000 VS Code issues
python -m evals.retrieval test reviewed    # search only, no key; the first run embeds the corpus (about 25 minutes)
python -m evals.baseline                   # duplicates without a model, no key
python -m evals.triage dev                 # the whole agent; resumes if the daily quota runs out
```

`Search check` runs on every change to search and fails if tuning-set scores drop by more than 0.02.

## Limits

- All tests use one project, VS Code. The age discount may need a different setting elsewhere.
- The labels were reviewed by an AI coding agent from the issue text. No person has checked them yet.
- Real reports with missing details are rare in this dataset: 8 of 200. Most of the needs-information cases are clear issues with their steps deleted, so they are easier to spot than real ones.
- The dataset has no images, so OCR has unit tests but no accuracy score.

## Credits

Data: [GitBugs](https://github.com/av9ash/gitbugs) by Avinash Patil, CC BY 4.0 ([paper](https://arxiv.org/abs/2504.09651)). Embeddings: all-MiniLM-L6-v2. Built with Claude Code. Code: MIT.

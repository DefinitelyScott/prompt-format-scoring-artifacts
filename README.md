# prompt-format-scoring-artifacts

**Does asking a model to "think step by step" actually lower its accuracy — or
does it just break the way we score answers?**

This is a small, self-contained experiment showing that the *answer-matching
strategy* you choose can invent, erase, or even reverse the apparent gap between
two prompt formats — while the underlying answers stay exactly the same.

## Headline finding

On a fixed 24-item probe set, each item has two candidate answers: a **direct**
(terse) answer and a **chain-of-thought (cot)** answer that wraps the same
correct answer in a sentence of reasoning. By construction both formats are
equally correct — 20 of 24 right (**83.3% true accuracy**) in *both* formats.

A naive benchmark score (the fraction of outputs a scorer labels "correct")
tells a very different story depending only on the scorer:

| scorer        | direct measured acc | cot measured acc | apparent gap (direct − cot) |
|---------------|--------------------:|-----------------:|----------------------------:|
| `exact`       | 75.0%               | **0.0%**         | **+75.0 pts** |
| `normalized`  | 83.3%               | **0.0%**         | **+83.3 pts** |
| `answer_span` | 83.3%               | 70.8%            | +12.5 pts |
| `contains`    | 83.3%               | **91.7%**        | **−8.3 pts** |

True accuracy is 83.3% for **both** formats, so the honest gap is **0**.

- `exact` / `normalized` matching make chain-of-thought look catastrophic
  (0% vs. 75–83%). That entire gap is a **scoring artifact**: these scorers
  demand the answer *be* the whole output, so any explanatory wrapper fails.
- An **answer-extraction** scorer (`answer_span`) closes the gap to ~12 points.
  The residual is the scorer's own limitation — it misses 3 items where the
  answer is embedded mid-sentence with no "the answer is …" marker — **not** a
  real capability difference.
- `contains` (substring match) over-counts and even flips the gap negative: it
  scores cot at 91.7%, *above* the true 83.3%, because it rewards two wrong
  chain-of-thought answers that merely *mention* the correct token while
  concluding something else (2 false positives).

**Takeaway:** before comparing prompts, models, or "reasoning vs. no reasoning,"
pin down the scorer. A large fraction of a reported gap can live entirely in the
matching function.

## Full results

```
style   scorer       measured_acc  true_acc   prec  recall  agree  tp  fp  fn  tn
---------------------------------------------------------------------------------
direct  exact               75.0%     83.3%   1.00    0.90   0.92  18   0   2   4
direct  normalized          83.3%     83.3%   1.00    1.00   1.00  20   0   0   4
direct  contains            83.3%     83.3%   1.00    1.00   1.00  20   0   0   4
direct  answer_span         83.3%     83.3%   1.00    1.00   1.00  20   0   0   4
cot     exact                0.0%     83.3%   n/a     0.00   0.17   0   0  20   4
cot     normalized           0.0%     83.3%   n/a     0.00   0.17   0   0  20   4
cot     contains            91.7%     83.3%   0.91    1.00   0.92  20   2   0   2
cot     answer_span         70.8%     83.3%   1.00    0.85   0.88  17   0   3   4
```

Each scorer is also reported as a binary **classifier** of the human
`correct`/`incorrect` label: `prec`(ision), `recall`, and `agree`(ment) with the
human judgement, plus the confusion counts. This is what shows *how* each scorer
is wrong — `exact`/`normalized` fail by missing correct answers (recall 0.00 on
cot); `contains` fails by waving wrong answers through (precision 0.91 on cot).

## Setup and run

Standard library only — no API key, no network.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # pytest (+ optional openai)

.venv/bin/python scripts/run_experiment.py            # prints the tables above
.venv/bin/python scripts/run_experiment.py --save     # also writes outputs/
.venv/bin/python -m pytest -q                          # runs the test suite
```

Every number in this README is asserted by `tests/test_analysis.py`, so the docs
cannot drift from the code.

## Optional: run it on a real model's outputs

The committed `data/eval_set.json` is fixed so results are reproducible offline.
`scoring_artifacts/llm_backend.py` is an optional path that regenerates the two
prompt-style outputs from a real model (gated behind `OPENAI_API_KEY`) so you can
re-run the same scoring analysis on genuine outputs. It is never touched by the
tests and is not required to reproduce anything above.

## How it works

```
scoring_artifacts/
  scorers.py      # exact / normalized / contains / answer_span matchers
  dataset.py      # typed loader + validation for the fixed eval set
  analysis.py     # per (prompt style x scorer) metrics + gap summary
  llm_backend.py  # OPTIONAL real-LLM regeneration path (needs OPENAI_API_KEY)
data/eval_set.json  # the 24-item probe set (hand-authored, labelled)
scripts/run_experiment.py   # prints + saves results
tests/              # core scorer + analysis tests, plus a smoke test
```

## Limitations (read these before quoting a number)

- **The dataset is a hand-authored probe, not scraped model output.** It is
  deliberately constructed to hold correctness fixed across prompt formats so the
  scorer effect can be isolated. It is a controlled illustration, not a
  measurement of any specific model.
- **Effect sizes are intentionally clean.** Real chain-of-thought outputs are
  messier, so on live data the `exact`-match gap would be smaller than the stark
  0% shown here — but same-signed. See `DESIGN_NOTES.md`.
- **`answer_span` is a heuristic**, not a parser; it depends on a detectable
  answer marker and will miss unmarked answers (that is the point of its 3 cot
  false negatives).
- 24 items is enough to demonstrate the mechanism, not to estimate a population
  rate.

## License

MIT — see `LICENSE`.

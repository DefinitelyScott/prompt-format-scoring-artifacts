# Design notes

Written so I (Scott) can defend every choice in an interview. If something here
sounds like a claim I can't back up, that's a bug — fix it before publishing.

## The question and why it's worth asking

Prompt/model comparisons ("does CoT help?", "is model A better than B?") almost
always end in a single accuracy number. That number is the output of a scoring
function that someone chose, usually without much thought. My claim is narrow and
defensible: **the scorer can account for a large share of a reported gap.** I show
this by holding correctness fixed and varying only the scorer.

This is not novel research — answer-matching sensitivity is well known in the QA
literature (SQuAD normalized EM, HELM's careful scoring, etc.). The contribution
here is a tiny, transparent, runnable demonstration of the mechanism.

## Key design decision: hold correctness constant

Each item ships two candidate outputs — `direct` (terse) and `cot` (a sentence of
reasoning ending in the same answer). Both carry the *same* `human_correct`
label. So the "true accuracy" is identical across formats by construction (83.3%,
20/24). Any measured difference is therefore attributable to the scorer, full
stop. This is the cleanest way to isolate one variable.

Trade-off: it makes the dataset synthetic and a little rigged-looking. I accept
that because the alternative — scraping real model outputs — reintroduces the
capability variable I'm trying to remove, and it can't run offline/deterministically
in CI. The README is explicit that this is a controlled probe, not a measurement.

## Why four scorers

They span the realistic spectrum from strict to loose:

- `exact` — strict string equality. Brittle to any surface form (trailing period,
  a leading "the"). This is the strawman people *say* they'd never use but often
  do via `==`.
- `normalized` — lowercase, strip punctuation, drop articles. The standard QA
  "normalized exact match." Fixes surface noise but still requires the answer to
  *be* the whole (normalized) output, so it dies on any wrapper text.
- `answer_span` — extract a final-answer span with a few ordered regexes, then
  normalized-compare. This is the "right" tool for CoT and it shows: it recovers
  most of the cot answers.
- `contains` — substring match. Tempting because it "just works" for embedded
  answers, but it is the one scorer here that produces false positives.

## The false-positive trap (the most interview-worthy part)

`contains` scores cot at 91.7%, *above* the 83.3% truth. Two items
(`q23` Starry Night, `q24` tallest mountain) have wrong chain-of-thought answers
whose reasoning names the correct entity ("van Gogh", "Everest") before
concluding the wrong one. Substring matching rewards the mention. `answer_span`
avoids this because it scores only the extracted final answer. Concretely:
loose matching trades recall for precision, and on reasoning-style outputs that
trade bites you.

## Scorer-as-classifier framing

I report each scorer as a binary classifier of the human label (precision /
recall / agreement + confusion counts), not just the headline "measured
accuracy." This makes the failure *mode* legible: `exact`/`normalized` fail by
recall (miss correct answers), `contains` fails by precision (accept wrong ones).
It also keeps me honest — `answer_span` isn't perfect (recall 0.85 on cot, 3
misses), and I say so rather than picking the scorer that flatters the story.

## The `answer_span` extractor

Design: a list of independent regexes (`answer is/: `, `final answer`,
`therefore/thus/hence`, `so,`, `=`), each scanned over the whole string; keep the
match that starts latest (final answers sit near the end). Fallback: the last
non-empty line.

Why "latest start" instead of consuming left-to-right: a sentence like
"…so the answer is 1969." contains multiple markers. A single left-to-right regex
sweep grabs the earliest marker and captures too much ("the answer is 1969").
Running each pattern independently and taking the latest start reliably lands on
the tightest final-answer span. This edge case is covered in
`tests/test_scorers.py`.

Known limitation: it's a heuristic, not a parser. Unmarked answers
(`q03`, `q10`, `q16` — "…written by Jane Austen." with no marker) fall back to the
whole line and miss. That's a deliberate, reported weakness, not a bug to paper
over.

## Alternatives considered

- **LLM-as-judge scorer.** More realistic and would likely beat `answer_span`,
  but it's non-deterministic, needs a key/network, and would make CI flaky. Out
  of scope for a repo whose selling point is offline reproducibility. It's the
  obvious "what I'd do next."
- **Token-set F1 with a threshold** (SQuAD-style partial credit). Would add a
  fifth, more forgiving scorer. I left it out to keep the four archetypes crisp;
  it's a natural extension.
- **Bigger / real dataset.** Better external validity, worse control and no
  offline determinism. The point here is the mechanism, not a population rate.

## What I'd do next

1. Add an LLM-judge scorer behind the existing optional key gate and compare it
   to `answer_span`.
2. Regenerate real outputs via `llm_backend.py`, hand-label them, and report how
   much the gap shrinks on genuine (messier) CoT — I expect same sign, smaller
   magnitude.
3. Add token-F1 partial-credit scoring and a small bootstrap CI on the gap.

## Reproducing

`.venv/bin/python scripts/run_experiment.py` prints the tables; every reported
number is asserted in `tests/test_analysis.py`, so `pytest` failing means the
docs and code have diverged.

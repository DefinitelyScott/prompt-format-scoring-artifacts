"""Run every scorer over every prompt style and summarize the disagreement.

Two complementary views are produced:

1. *Measured accuracy* -- the number a naive benchmark would report: the
   fraction of outputs a scorer labels "correct". This is what changes wildly
   between prompt formats even though the underlying answers do not.

2. *Scorer-as-classifier metrics* -- treating each scorer as a binary classifier
   of the human_correct label, we report precision, recall and agreement. This
   shows exactly HOW each scorer is wrong (missing correct answers vs. waving
   through wrong ones).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .dataset import Item, load_items, PROMPT_STYLES
from .scorers import SCORERS


@dataclass(frozen=True)
class ScorerReport:
    """Metrics for one (prompt_style, scorer) pair over the whole eval set."""

    prompt_style: str
    scorer: str
    n: int
    measured_correct: int          # how many outputs the scorer labels correct
    measured_accuracy: float       # measured_correct / n  (the "benchmark score")
    true_correct: int              # how many are correct per human labels
    true_accuracy: float           # true_correct / n
    tp: int
    fp: int
    fn: int
    tn: int
    precision: Optional[float]     # None when the scorer makes no positive calls
    recall: float
    agreement: float               # (tp + tn) / n : scorer vs human agreement


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate(items: List[Item]) -> List[ScorerReport]:
    """Compute a :class:`ScorerReport` for each prompt style and scorer."""
    reports: List[ScorerReport] = []
    for style in PROMPT_STYLES:
        for scorer_name, scorer in SCORERS.items():
            tp = fp = fn = tn = 0
            for item in items:
                cand = item.candidate(style)
                verdict = scorer(cand.text, item.gold)
                if verdict and cand.human_correct:
                    tp += 1
                elif verdict and not cand.human_correct:
                    fp += 1
                elif not verdict and cand.human_correct:
                    fn += 1
                else:
                    tn += 1
            n = tp + fp + fn + tn
            measured_correct = tp + fp
            true_correct = tp + fn
            precision = _rate(tp, tp + fp) if (tp + fp) else None
            reports.append(
                ScorerReport(
                    prompt_style=style,
                    scorer=scorer_name,
                    n=n,
                    measured_correct=measured_correct,
                    measured_accuracy=_rate(measured_correct, n),
                    true_correct=true_correct,
                    true_accuracy=_rate(true_correct, n),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=tn,
                    precision=precision,
                    recall=_rate(tp, tp + fn),
                    agreement=_rate(tp + tn, n),
                )
            )
    return reports


def measured_accuracy_gap(reports: List[ScorerReport]) -> Dict[str, float]:
    """Per scorer, the direct-minus-cot gap in *measured* accuracy (in points).

    A large positive gap means the scorer makes chain-of-thought look worse than
    the terse format even though (per human labels) they are equally correct.
    """
    by_key = {(r.prompt_style, r.scorer): r for r in reports}
    gaps: Dict[str, float] = {}
    for name in SCORERS:
        direct = by_key[("direct", name)].measured_accuracy
        cot = by_key[("cot", name)].measured_accuracy
        gaps[name] = round((direct - cot) * 100, 1)
    return gaps


def format_report_table(reports: List[ScorerReport]) -> str:
    """Render the reports as a fixed-width text table for the CLI and README."""
    header = (
        f"{'style':<7} {'scorer':<12} {'measured_acc':>12} "
        f"{'true_acc':>9} {'prec':>6} {'recall':>7} {'agree':>6} "
        f"{'tp':>3} {'fp':>3} {'fn':>3} {'tn':>3}"
    )
    lines = [header, "-" * len(header)]
    for r in reports:
        prec = "  n/a" if r.precision is None else f"{r.precision:6.2f}"
        lines.append(
            f"{r.prompt_style:<7} {r.scorer:<12} {r.measured_accuracy*100:11.1f}% "
            f"{r.true_accuracy*100:8.1f}% {prec} {r.recall:7.2f} "
            f"{r.agreement:6.2f} {r.tp:3d} {r.fp:3d} {r.fn:3d} {r.tn:3d}"
        )
    return "\n".join(lines)


def reports_as_dicts(reports: List[ScorerReport]) -> List[dict]:
    """Plain-dict view, for JSON/CSV export."""
    return [asdict(r) for r in reports]


def run(path: Path | str | None = None) -> List[ScorerReport]:
    """Convenience entry point: load the default (or given) eval set and evaluate."""
    items = load_items(path) if path is not None else load_items()
    return evaluate(items)

"""Core tests for the analysis layer.

These lock in the exact numbers reported in the README, so the docs can never
drift away from what the code actually computes.
"""
import pytest

from scoring_artifacts.analysis import evaluate, measured_accuracy_gap
from scoring_artifacts.dataset import load_items


@pytest.fixture(scope="module")
def reports():
    return evaluate(load_items())


@pytest.fixture(scope="module")
def by_key(reports):
    return {(r.prompt_style, r.scorer): r for r in reports}


def test_dataset_shape():
    items = load_items()
    assert len(items) == 24
    true_correct = sum(1 for it in items if it.direct.human_correct)
    assert true_correct == 20                       # 20 correct, 4 wrong, by design
    # both prompt styles share the same per-item correctness label
    for it in items:
        assert it.direct.human_correct == it.cot.human_correct


@pytest.mark.parametrize(
    "style, scorer, measured_correct",
    [
        ("direct", "exact", 18),
        ("direct", "normalized", 20),
        ("direct", "contains", 20),
        ("direct", "answer_span", 20),
        ("cot", "exact", 0),
        ("cot", "normalized", 0),
        ("cot", "contains", 22),
        ("cot", "answer_span", 17),
    ],
)
def test_measured_correct_counts(by_key, style, scorer, measured_correct):
    assert by_key[(style, scorer)].measured_correct == measured_correct


def test_true_accuracy_is_identical_across_styles(by_key):
    for scorer in ("exact", "normalized", "contains", "answer_span"):
        assert by_key[("direct", scorer)].true_correct == 20
        assert by_key[("cot", scorer)].true_correct == 20


def test_contains_has_false_positives_only_in_cot(by_key):
    assert by_key[("direct", "contains")].fp == 0
    assert by_key[("cot", "contains")].fp == 2        # rewards wrong-but-mentions


def test_answer_span_is_precise_but_imperfect(by_key):
    cot_span = by_key[("cot", "answer_span")]
    assert cot_span.fp == 0                            # never waves a wrong answer through
    assert cot_span.fn == 3                            # misses 3 unmarked correct answers
    assert cot_span.precision == 1.0


def test_precision_is_none_when_no_positive_calls(by_key):
    assert by_key[("cot", "exact")].precision is None  # 0 positive predictions


def test_measured_gap_is_a_scoring_artifact(by_key):
    gaps = measured_accuracy_gap(list(by_key.values()))
    # exact/normalized match invent a huge gap between prompt styles ...
    assert gaps["exact"] == pytest.approx(75.0, abs=0.1)
    assert gaps["normalized"] == pytest.approx(83.3, abs=0.1)
    # ... answer-span scoring collapses it to a small residual ...
    assert gaps["answer_span"] == pytest.approx(12.5, abs=0.1)
    # ... and contains even flips it negative by over-counting cot outputs.
    assert gaps["contains"] == pytest.approx(-8.3, abs=0.1)

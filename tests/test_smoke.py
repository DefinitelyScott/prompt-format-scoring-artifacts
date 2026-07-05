"""End-to-end smoke test: the whole pipeline runs and stays self-consistent."""
from scoring_artifacts.analysis import evaluate, format_report_table, reports_as_dicts
from scoring_artifacts.dataset import load_items
from scoring_artifacts.scorers import SCORERS
from scoring_artifacts.dataset import PROMPT_STYLES


def test_pipeline_runs_and_is_consistent():
    items = load_items()
    reports = evaluate(items)

    # one report per (style, scorer)
    assert len(reports) == len(PROMPT_STYLES) * len(SCORERS)

    for r in reports:
        assert r.n == len(items)
        assert r.tp + r.fp + r.fn + r.tn == r.n
        assert r.measured_correct == r.tp + r.fp
        assert 0.0 <= r.measured_accuracy <= 1.0
        assert 0.0 <= r.recall <= 1.0

    table = format_report_table(reports)
    assert "answer_span" in table and "measured_acc" in table
    assert len(reports_as_dicts(reports)) == len(reports)

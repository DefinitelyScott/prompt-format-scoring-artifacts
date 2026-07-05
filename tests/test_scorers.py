"""Core unit tests for the four answer-matching strategies."""
import pytest

from scoring_artifacts.scorers import (
    answer_span_match,
    contains_match,
    exact_match,
    extract_answer_span,
    normalize,
    normalized_match,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Paris", "paris"),
        ("the Pacific Ocean", "pacific ocean"),   # article dropped
        ("Jupiter.", "jupiter"),                  # trailing punctuation
        ("100 C", "100 c"),
        ("  A   HEXAGON  ", "hexagon"),           # article + whitespace collapse
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_exact_match_is_strict():
    assert exact_match("Paris", ["Paris"])
    assert not exact_match("Jupiter.", ["Jupiter"])           # trailing period
    assert not exact_match("the Pacific Ocean", ["Pacific Ocean"])
    assert not exact_match("France's capital is Paris.", ["Paris"])


def test_normalized_match_recovers_surface_variation():
    assert normalized_match("Jupiter.", ["Jupiter"])
    assert normalized_match("the Pacific Ocean", ["Pacific", "Pacific Ocean"])
    # but a whole explanatory sentence still is not an exact normalized answer
    assert not normalized_match("France's capital is Paris, so Paris.", ["Paris"])


def test_contains_match_true_positive_and_false_positive():
    # rescues an answer embedded in a sentence
    assert contains_match("The capital is Paris indeed.", ["Paris"])
    # false positive: mentions the gold token but the real answer is wrong
    wrong_cot = "People confuse van Gogh and Monet; I'll go with Monet."
    assert contains_match(wrong_cot, ["van Gogh"])            # this is the trap


@pytest.mark.parametrize(
    "text, expected",
    [
        ("France's capital is Paris, so the answer is Paris.", "Paris"),
        ("12 x 8 = 96.", "96"),
        ("The largest planet is Jupiter. Answer: Jupiter", "Jupiter"),
        ("Gold's symbol is Au. Therefore, Au.", "Au"),
        ("The biggest ocean is the Pacific Ocean. So, Pacific Ocean.", "Pacific Ocean"),
        ("It was painted by Leonardo da Vinci.", "It was painted by Leonardo da Vinci."),
    ],
)
def test_extract_answer_span(text, expected):
    assert extract_answer_span(text) == expected


def test_answer_span_match_handles_cot_and_misses_unmarked():
    assert answer_span_match("Counting up, there are seven. The answer is seven.", ["seven", "7"])
    # no marker + answer embedded mid-sentence -> falls back to the whole line, misses
    assert not answer_span_match("It was painted by Leonardo da Vinci.", ["Leonardo da Vinci"])
    # correctly rejects a wrong final answer even though reasoning names the gold
    assert not answer_span_match(
        "Everest and K2 are famous; I'll answer K2. The answer is K2.", ["Everest"]
    )

"""Loading and validating the fixed evaluation set."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_set.json"

PROMPT_STYLES = ("direct", "cot")


@dataclass(frozen=True)
class Candidate:
    """One model output under one prompt style, with its human correctness label."""

    text: str
    human_correct: bool


@dataclass(frozen=True)
class Item:
    """A single evaluation item: question, gold answers, and both candidates."""

    id: str
    question: str
    gold: List[str]
    direct: Candidate
    cot: Candidate

    def candidate(self, style: str) -> Candidate:
        if style not in PROMPT_STYLES:
            raise ValueError(f"unknown prompt style: {style!r}")
        return self.direct if style == "direct" else self.cot


def load_items(path: Path | str = DEFAULT_DATA_PATH) -> List[Item]:
    """Read the JSON eval set and return validated :class:`Item` objects."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        payload = json.load(fh)

    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("eval set must contain a non-empty 'items' list")

    items: List[Item] = []
    seen_ids: set[str] = set()
    for raw in raw_items:
        item = _parse_item(raw)
        if item.id in seen_ids:
            raise ValueError(f"duplicate item id: {item.id}")
        seen_ids.add(item.id)
        items.append(item)
    return items


def _parse_item(raw: dict) -> Item:
    for key in ("id", "question", "gold", "direct", "cot"):
        if key not in raw:
            raise ValueError(f"item missing required key {key!r}: {raw!r}")
    gold = raw["gold"]
    if not isinstance(gold, list) or not gold:
        raise ValueError(f"item {raw['id']} must have a non-empty gold list")
    return Item(
        id=str(raw["id"]),
        question=str(raw["question"]),
        gold=[str(g) for g in gold],
        direct=_parse_candidate(raw["direct"]),
        cot=_parse_candidate(raw["cot"]),
    )


def _parse_candidate(raw: dict) -> Candidate:
    if "text" not in raw or "human_correct" not in raw:
        raise ValueError(f"candidate missing 'text'/'human_correct': {raw!r}")
    return Candidate(text=str(raw["text"]), human_correct=bool(raw["human_correct"]))

"""Optional real-LLM path: regenerate candidate outputs from an actual model.

This module is NOT needed to reproduce any number in the README -- the committed
`data/eval_set.json` is fixed and hand-authored. It exists so a reviewer with an
OpenAI key can regenerate the two prompt-style outputs from a real model and then
re-run the exact same scoring analysis on genuine outputs.

It imports `openai` lazily so the package has zero hard dependencies and the test
suite never touches the network.
"""
from __future__ import annotations

import os
from typing import Dict, List

from .dataset import Item, load_items

DIRECT_INSTRUCTION = (
    "Answer with the final answer only. No explanation, no punctuation beyond "
    "what the answer itself needs."
)
COT_INSTRUCTION = (
    "Think step by step in one or two short sentences, then end with a line "
    "'The answer is <answer>.'"
)


def _require_openai():
    try:
        import openai  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise RuntimeError(
            "The real-LLM path needs the optional 'openai' package. "
            "Install it with `pip install openai` and set OPENAI_API_KEY."
        ) from exc
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set; cannot call the real model.")
    from openai import OpenAI

    return OpenAI()


def generate_outputs(
    items: List[Item] | None = None,
    model: str = "gpt-4o-mini",
) -> List[Dict]:
    """Query the model once per (item, prompt style) and return raw outputs.

    Returned records mirror the committed schema so they can be scored by the
    same `analysis.evaluate` pipeline. `human_correct` is left as None because a
    human still has to label real outputs -- we never auto-label correctness.
    """
    client = _require_openai()
    items = items if items is not None else load_items()
    records: List[Dict] = []
    for item in items:
        row: Dict = {"id": item.id, "question": item.question, "gold": item.gold}
        for style, instruction in (("direct", DIRECT_INSTRUCTION), ("cot", COT_INSTRUCTION)):
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": item.question},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            row[style] = {"text": text, "human_correct": None}
        records.append(row)
    return records

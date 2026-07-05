#!/usr/bin/env python3
"""Run the scoring-artifact experiment and print + save the results.

Usage:
    python scripts/run_experiment.py            # prints the table to stdout
    python scripts/run_experiment.py --save     # also writes outputs/ files

Everything here is offline and deterministic; no API key is required.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

# Allow running as a bare script (`python scripts/run_experiment.py`) by
# putting the repo root on the import path.
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import csv
import json
from pathlib import Path

from scoring_artifacts.analysis import (
    evaluate,
    format_report_table,
    measured_accuracy_gap,
    reports_as_dicts,
)
from scoring_artifacts.dataset import load_items

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write outputs/ files")
    args = parser.parse_args()

    items = load_items()
    reports = evaluate(items)

    print(f"Loaded {len(items)} items ({2 * len(items)} candidate outputs).\n")
    print(format_report_table(reports))

    gaps = measured_accuracy_gap(reports)
    print("\nApparent prompt-format gap (direct - cot), in measured-accuracy points:")
    for scorer, gap in gaps.items():
        print(f"  {scorer:<12} {gap:+6.1f}")

    if args.save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        rows = reports_as_dicts(reports)
        (OUTPUT_DIR / "results.json").write_text(
            json.dumps({"reports": rows, "gaps": gaps}, indent=2), encoding="utf-8"
        )
        with (OUTPUT_DIR / "results.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {OUTPUT_DIR/'results.json'} and {OUTPUT_DIR/'results.csv'}")


if __name__ == "__main__":
    main()

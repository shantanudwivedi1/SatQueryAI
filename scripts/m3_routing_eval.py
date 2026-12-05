"""Measure the M3 interpreter on the frozen routing evaluation set.

    uv run --project backend python scripts/m3_routing_eval.py [--tag initial]

Reads backend/tests/data/m3_routing_queries.jsonl (frozen in commit b52acab),
runs the rule-based interpreter (no model involved) and writes
results/m3/routing_eval_<tag>.json with accuracy, a confusion table and every
mistake. The first run is tagged "initial" and is the number to report; any
later run after rule changes must use a different tag and is NOT unbiased.
"""

import argparse
import json
from collections import Counter, defaultdict

from satquery.agent.interpreter import interpret
from satquery.agent.schemas import RequestedTask
from satquery.core.config import REPO_ROOT

DATA_DIR = REPO_ROOT / "backend" / "tests" / "data"
BASE_LABELS = ["vqa_single", "caption", "unsupported", "needs_clarification"]
CHANGE_LABELS = ["change_detect", "change_describe"]


def predicted_label(result) -> str:
    if result.outcome == "task":
        return result.task_type.value
    return "unsupported" if result.outcome == "unsupported" else "needs_clarification"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="initial")
    parser.add_argument("--data", default="m3_routing_queries.jsonl",
                        help="file in backend/tests/data (M5.2: m5_routing_queries.jsonl)")
    args = parser.parse_args()
    DATA = DATA_DIR / args.data
    LABELS = BASE_LABELS + (CHANGE_LABELS if args.data.startswith("m5") else [])

    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
    confusion: dict[str, Counter] = defaultdict(Counter)
    mistakes, reason_hits, reason_total = [], 0, 0
    correct = 0
    for row in rows:
        result = interpret(row["query"], RequestedTask.AUTO, row["files"])
        got = predicted_label(result)
        confusion[row["expected"]][got] += 1
        ok = got == row["expected"]
        if ok and got == "unsupported":
            reason_total += 1
            reason_ok = result.unsupported_reason.value == row["reason"]
            reason_hits += reason_ok
            ok = reason_ok
        correct += ok
        if not ok:
            mistakes.append({
                "id": row["id"], "query": row["query"], "expected": row["expected"],
                "expected_reason": row.get("reason"), "got": got,
                "got_reason": result.unsupported_reason.value if result.unsupported_reason else None,
                "rule": result.rule, "matched": result.matched,
            })

    per_label = {
        label: {
            "n": sum(confusion[label].values()),
            "correct": confusion[label][label],
        }
        for label in LABELS
    }
    report = {
        "tag": args.tag,
        "dataset": str(DATA.relative_to(REPO_ROOT)),
        "n": len(rows),
        "accuracy_strict": round(correct / len(rows), 4),  # label (and reason) must match
        "accuracy_label_only": round(
            sum(confusion[label][label] for label in LABELS) / len(rows), 4),
        "unsupported_reason_accuracy": (
            round(reason_hits / reason_total, 4) if reason_total else None),
        "per_label": per_label,
        "confusion": {label: dict(confusion[label]) for label in LABELS},
        "mistakes": mistakes,
    }
    folder = "m5" if args.data.startswith("m5") else "m3"
    out = REPO_ROOT / "results" / folder / f"routing_eval_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"n={report['n']}  strict accuracy={report['accuracy_strict']:.3f}  "
          f"label-only={report['accuracy_label_only']:.3f}")
    print("confusion (rows = expected, columns = predicted):")
    print(f"{'':22}" + "".join(f"{lab[:12]:>14}" for lab in LABELS))
    for label in LABELS:
        print(f"{label:22}" + "".join(f"{confusion[label][c]:>14}" for c in LABELS))
    print(f"\n{len(mistakes)} mistakes:")
    for m in mistakes:
        print(f"  {m['id']} {m['query']!r}: expected {m['expected']}"
              f"{'/' + m['expected_reason'] if m['expected_reason'] else ''}, got {m['got']}"
              f"{'/' + m['got_reason'] if m['got_reason'] else ''} (rule {m['rule']})")
    print("saved", out)


if __name__ == "__main__":
    main()

"""M6: run one benchmark subset through SatQuery (resumable).

    PYTHONPATH=backend uv run --project backend python scripts/m6_run_eval.py \
        --benchmark rsvqa_lr_vqa [--mode pipeline|vlm_only] [--limit N] [--datasets ~/Datasets]

Benchmarks (frozen IDs in eval/subsets/m6_subsets.json):
    rsvqa_lr_vqa, vrsbench_caption, vrsbench_vqa_closed, cdvqa_test1
Results: results/m6/<benchmark>[_vlm_only].jsonl (+ .runs.jsonl with git commit, hashes).
Re-running continues where it stopped. Ollama must be running.

--smoke N: a quick check on N questions per type that are NOT in the frozen subsets
(written to --out, default the scratch folder you pass). Used to test the pipeline end to
end without seeing any frozen-subset answer.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from satquery.core.config import REPO_ROOT
from satquery.evaluation import datasets
from satquery.evaluation.runner import RunAborted, run
from satquery.registry.registry import ModelRegistry

SUBSETS = REPO_ROOT / "eval" / "subsets" / "m6_subsets.json"


def smoke_items(
    root: Path, subsets: dict, benchmark: str, per_type: int
) -> list[datasets.Item]:
    """First `per_type` items of each type that are NOT frozen and whose images are on disk."""
    entry = subsets[benchmark]
    if benchmark == "vrsbench_caption":
        frozen = set(entry["image_ids"])
        on_disk = {p.name for p in (root / "VRSBench" / "images").iterdir()}
        ids = sorted(on_disk - frozen)[:per_type]
        return datasets.vrsbench_caption(root, ids)
    frozen = {i for group in entry["question_ids"].values() for i in group}
    pool = {
        "rsvqa_lr_vqa": lambda: [
            (q["id"], q["type"])
            for q in json.loads(
                (root / "RSVQA_LR" / "LR_split_test_questions.json").read_text()
            )["questions"]
            if q.get("active")
        ],
        "vrsbench_vqa_closed": lambda: [
            (q["question_id"], q["type"])
            for q in json.loads(
                (root / "VRSBench" / "VRSBench_EVAL_vqa.json").read_text()
            )
            if q["type"] in datasets.VRSBENCH_KIND
            and (root / "VRSBench" / "images" / q["image_id"]).exists()
            and (
                q["ground_truth"].strip().lower() in ("yes", "no")
                or q["ground_truth"].strip().isdigit()
            )
        ],
        "cdvqa_test1": lambda: [
            (q["id"], q["type"])
            for q in json.loads((root / "CDVQA" / "Test_questions.json").read_text())[
                "questions"
            ]
            if q.get("active")
        ],
    }[benchmark]()
    chosen: dict[str, list[int]] = defaultdict(list)
    for qid, qtype in sorted(pool):
        if qid not in frozen and len(chosen[qtype]) < per_type:
            chosen[qtype].append(qid)
    ids = [i for _, group in sorted(chosen.items()) for i in group]
    loader = {"rsvqa_lr_vqa": datasets.rsvqa_lr, "vrsbench_vqa_closed": datasets.vrsbench_vqa,
              "cdvqa_test1": datasets.cdvqa}[benchmark]  # fmt: skip
    return loader(root, ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True,
                        choices=["rsvqa_lr_vqa", "vrsbench_caption", "vrsbench_vqa_closed", "cdvqa_test1"])  # fmt: skip
    parser.add_argument("--mode", default="pipeline", choices=["pipeline", "vlm_only"])
    parser.add_argument("--datasets", type=Path, default=Path("~/Datasets"))
    parser.add_argument(
        "--limit", type=int, default=None, help="run at most N more items"
    )
    parser.add_argument(
        "--smoke", type=int, default=None, help="N non-frozen items per type"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = args.datasets.expanduser()
    subsets = json.loads(SUBSETS.read_text())
    if args.smoke:
        if args.out is None:
            sys.exit("--smoke needs --out (keep smoke results out of results/m6)")
        items = smoke_items(root, subsets, args.benchmark, args.smoke)
        out = args.out
    else:
        items = datasets.from_subsets(root, subsets, args.benchmark)
        suffix = "" if args.mode == "pipeline" else f"_{args.mode}"
        out = (
            args.out or REPO_ROOT / "results" / "m6" / f"{args.benchmark}{suffix}.jsonl"
        )

    registry = ModelRegistry.from_file(
        REPO_ROOT / "configs" / "registry.toml"
    )  # no mocks
    try:
        run(
            items, registry, out, mode=args.mode, subsets_path=SUBSETS, limit=args.limit
        )
    except RunAborted as exc:
        sys.exit(
            f"Run stopped: {exc}\nFix the cause and re-run the same command to continue."
        )
    print("results:", out)


if __name__ == "__main__":
    main()

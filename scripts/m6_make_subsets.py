"""M6.1: draw the frozen evaluation subsets (IDs only) before any evaluation code exists.

    PYTHONPATH=backend uv run --project backend python scripts/m6_make_subsets.py \
        --datasets ~/Datasets

Expects (downloaded separately, never committed):
    RSVQA_LR/LR_split_test_{questions,answers,images}.json      Zenodo 6344334, CC-BY-4.0
    VRSBench/VRSBench_EVAL_{Cap,vqa}.json                       HF xiang709/VRSBench
    CDVQA/Test_{questions,answers,images}.json                  GitHub YZHJessica/CDVQA, Apache-2.0

Writes eval/subsets/m6_subsets.json: for each benchmark the source files with their
SHA-256, the selection rule, the seed and the selected IDs. No question or answer text
is stored (it is read from the source files at run time). Re-running this script with
the same files reproduces the same IDs. Once committed, the file must not change.
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "eval" / "subsets" / "m6_subsets.json"
SEED = 0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, key: str | None = None):
    data = json.loads(path.read_text())
    return data[key] if key else data


def draw(ids: list[int | str], n: int, stream: int) -> list:
    """n items from sorted ids, without replacement, with a generator per benchmark/stratum."""
    rng = np.random.default_rng([SEED, stream])
    chosen = rng.choice(sorted(ids), size=n, replace=False).tolist()
    return sorted(chosen)


def quotas(types: list[str], total: int) -> dict[str, int]:
    """Split total as evenly as possible over sorted types (first ones get the remainder)."""
    types = sorted(types)
    base, extra = divmod(total, len(types))
    return {t: base + (i < extra) for i, t in enumerate(types)}


def sources(*paths: Path) -> dict[str, str]:
    return {p.name: sha256(p) for p in paths}


def rsvqa(folder: Path, stream: int) -> dict:
    files = [
        folder / f"LR_split_test_{k}.json" for k in ("questions", "answers", "images")
    ]
    questions = [q for q in load(files[0], "questions") if q.get("active")]
    by_type = defaultdict(list)
    for q in questions:
        by_type[q["type"]].append(q["id"])
    per_type = 75
    selected = {
        t: draw(ids, per_type, stream * 100 + i)
        for i, (t, ids) in enumerate(sorted(by_type.items()))
    }
    return {
        "split": "RSVQA-LR test (LR_split_test_*), active questions only",
        "sources": sources(*files),
        "rule": f"{per_type} questions per type (stratified, equal per type)",
        "pool": {t: len(ids) for t, ids in sorted(by_type.items())},
        "question_ids": selected,
    }


def vrsbench(folder: Path, stream: int) -> tuple[dict, dict]:
    cap_file, vqa_file = (
        folder / "VRSBench_EVAL_Cap.json",
        folder / "VRSBench_EVAL_vqa.json",
    )
    captions = load(cap_file)
    caption_images = draw([c["image_id"] for c in captions], 100, stream * 100)

    vqa = load(vqa_file)
    existence = [
        q["question_id"]
        for q in vqa
        if q["type"] == "object existence"
        and q["ground_truth"].strip().lower() in ("yes", "no")
    ]
    quantity = [
        q["question_id"]
        for q in vqa
        if q["type"] == "object quantity"
        and re.fullmatch(r"\d+", q["ground_truth"].strip())
    ]
    cap = {
        "split": "VRSBench evaluation set (VRSBench_EVAL_Cap.json)",
        "sources": sources(cap_file),
        "rule": "100 images, one reference caption each",
        "pool": len(captions),
        "image_ids": caption_images,
    }
    closed = {
        "split": "VRSBench evaluation set (VRSBench_EVAL_vqa.json)",
        "sources": sources(vqa_file),
        "rule": (
            "closed-form only: 100 'object existence' questions whose answer is yes/no and "
            "100 'object quantity' questions whose answer is a whole number"
        ),
        "pool": {
            "object existence (yes/no)": len(existence),
            "object quantity (number)": len(quantity),
        },
        "question_ids": {
            "object existence": draw(existence, 100, stream * 100 + 1),
            "object quantity": draw(quantity, 100, stream * 100 + 2),
        },
    }
    return cap, closed


def cdvqa(folder: Path, stream: int) -> dict:
    files = [folder / f"Test_{k}.json" for k in ("questions", "answers", "images")]
    questions = [q for q in load(files[0], "questions") if q.get("active")]
    by_type = defaultdict(list)
    for q in questions:
        by_type[q["type"]].append(q["id"])
    want = quotas(list(by_type), 300)
    selected = {
        t: draw(by_type[t], want[t], stream * 100 + i)
        for i, t in enumerate(sorted(by_type))
    }
    return {
        "split": "CDVQA test-1 (Test_*), active questions only; images from SECOND",
        "sources": sources(*files),
        "rule": "300 questions stratified over the 8 types (37 or 38 each)",
        "pool": {t: len(ids) for t, ids in sorted(by_type.items())},
        "question_ids": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=Path, required=True)
    args = parser.parse_args()
    root = args.datasets.expanduser()

    caption, closed = vrsbench(root / "VRSBench", stream=2)
    subsets = {
        "milestone": "M6.1",
        "seed": SEED,
        "note": "Frozen before any M6 evaluation code was written. IDs only; text is read from the sources.",
        "rsvqa_lr_vqa": rsvqa(root / "RSVQA_LR", stream=1),
        "vrsbench_caption": caption,
        "vrsbench_vqa_closed": closed,
        "cdvqa_test1": cdvqa(root / "CDVQA", stream=3),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(subsets, indent=1) + "\n")
    for name, s in subsets.items():
        if isinstance(s, dict):
            ids = s.get("question_ids") or s.get("image_ids")
            count = (
                sum(len(v) for v in ids.values()) if isinstance(ids, dict) else len(ids)
            )
            print(f"{name}: {count} selected")
    print("saved", OUT.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()

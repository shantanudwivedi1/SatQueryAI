"""M5.4 acceptance test 2: change questions on 3 real CDVQA test pairs.

    PYTHONPATH=backend uv run --project backend python scripts/m5_cdvqa_demo.py \
        --second ~/Datasets/SECOND/train --cdvqa ~/Datasets/CDVQA

Data (not in this repository, never commit it):
- CDVQA questions/answers (Apache-2.0): https://github.com/YZHJessica/CDVQA
  (Test_images.json, Test_questions.json, Test_answers.json).
- SECOND images and land-cover labels (no licence stated; used for non-commercial
  evaluation as prescribed by ISRO PS 26167): https://captain-whu.github.io/SCD/
  Folder with im1/, im2/, label1/, label2/.

What it does, per pair (pairs drawn with a fixed seed from the CDVQA test pairs
that have a `change_ratio` question; nothing is tuned):
1. Runs three requests through the real orchestrator with benchmark_mode=True:
   "Has anything changed?", the pair's own CDVQA change_ratio question (verbatim),
   and "What changed between these images?" (uses Qwen3-VL-2B via Ollama).
2. Compares the measured share of changed pixels with the CDVQA reference bucket.
3. Builds the true change mask from SECOND's labels (non-change pixels are white in
   both label images) and reports the detector mask's IoU, precision and recall.

Writes results/m5/cdvqa_demo.json (no image data) and, for viewing only,
results/m5/cdvqa_<pair>_{before,after,truth,detected}.png (gitignored).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio

from satquery.agent.orchestrator import analyze
from satquery.core.config import REPO_ROOT
from satquery.registry.registry import ModelRegistry
from satquery.tools.change import detect_changes

OUT = REPO_ROOT / "results" / "m5"
DETECT = "Has anything changed?"
DESCRIBE = "What changed between these images?"


def load_cdvqa(folder: Path) -> tuple[dict, dict, dict]:
    images = json.loads((folder / "Test_images.json").read_text())["images"]
    questions = json.loads((folder / "Test_questions.json").read_text())["questions"]
    answers = json.loads((folder / "Test_answers.json").read_text())["answers"]
    answer_of = {a["question_id"]: a["answer"] for a in answers}
    file_of = {i["id"]: i["file_name"] for i in images}
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        if q["active"]:
            by_pair[file_of[q["img_id"]]].append(
                {
                    "id": q["id"],
                    "type": q["type"],
                    "question": q["question"],
                    "answer": answer_of[q["id"]],
                }
            )
    return by_pair, answer_of, file_of


def select_pairs(by_pair: dict, n: int, seed: int) -> list[str]:
    eligible = sorted(
        p for p, qs in by_pair.items() if any(q["type"] == "change_ratio" for q in qs)
    )
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(eligible, size=n, replace=False).tolist())


def bucket(percent: float) -> str:
    """CDVQA ratio buckets: 0_to_10, 10_to_20, ..., 90_to_100."""
    low = min(int(percent // 10) * 10, 90)
    return f"{low}_to_{low + 10}"


def read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def true_change(second: Path, name: str) -> np.ndarray:
    """Changed pixels per SECOND's labels: anything not white in the label images."""
    masks = [
        (read(second / d / name)[:3] != 255).any(axis=0) for d in ("label1", "label2")
    ]
    return masks[0] | masks[1]


def save_png(path: Path, array: np.ndarray) -> None:
    array = array.astype("uint8")
    if array.ndim == 2:
        array = array[None]
    with rasterio.open(
        path,
        "w",
        driver="PNG",
        width=array.shape[2],
        height=array.shape[1],
        count=array.shape[0],
        dtype="uint8",
    ) as dst:
        dst.write(array)


def strip(reply: dict) -> dict:
    if reply.get("evidence") and reply["evidence"].get("change_map_png_base64"):
        size = len(reply["evidence"]["change_map_png_base64"])
        reply["evidence"]["change_map_png_base64"] = f"<{size} base64 chars omitted>"
    reply.pop("validation", None)
    return reply


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--second",
        type=Path,
        required=True,
        help="SECOND folder with im1/, im2/, label1/, label2/",
    )
    parser.add_argument(
        "--cdvqa",
        type=Path,
        required=True,
        help="folder with the CDVQA Test_*.json files",
    )
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    by_pair, _, _ = load_cdvqa(args.cdvqa)
    pairs = select_pairs(by_pair, args.n, args.seed)
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "what": "M5.4 acceptance test 2: real CDVQA test pairs through the real orchestrator",
        "data": {
            "cdvqa": "Test split, github.com/YZHJessica/CDVQA (Apache-2.0)",
            "images": "SECOND train set (CDVQA test pairs are drawn from it); no licence stated",
        },
        "selection": {
            "rule": "CDVQA test pairs with a change_ratio question, numpy default_rng",
            "seed": args.seed,
            "n": args.n,
            "pairs": pairs,
        },
        "pairs": [],
    }

    for name in pairs:
        stem = Path(name).stem
        before, after = args.second / "im1" / name, args.second / "im2" / name
        files = [(str(before), f"before_{name}"), (str(after), f"after_{name}")]
        ratio_q = min(
            (q for q in by_pair[name] if q["type"] == "change_ratio"),
            key=lambda q: q["id"],
        )

        replies = {}
        for key, query in (
            ("detect", DETECT),
            ("cdvqa_change_ratio", ratio_q["question"]),
            ("describe", DESCRIBE),
        ):
            reply = strip(
                analyze(files, query, registry, benchmark_mode=True).model_dump(
                    mode="json"
                )
            )
            replies[key] = reply
            model_s = (
                (reply["trace"].get("inference") or {}).get("timings") or {}
            ).get("wall_s")
            print(
                f"\n## {name} · {key} [{reply['status']}] model: {model_s or '-'} s\nQ: {query}\nA: {reply.get('answer') or reply.get('message')}"
            )

        # The same detector on the same pixels, for a mask to compare with the labels.
        a, b = read(before).astype("float32"), read(after).astype("float32")
        result = detect_changes(a, b)
        truth = true_change(args.second, name)
        tp = int((result.mask & truth).sum())
        fp = int((result.mask & ~truth).sum())
        fn = int((~result.mask & truth).sum())
        measured = 100 * result.changed_fraction
        served = replies["detect"].get("evidence") or {}
        entry = {
            "pair": name,
            "cdvqa_change_ratio_question": ratio_q,
            "detector": {
                "changed_percent": round(measured, 2),
                "matches_served_evidence": served.get("changed_pixels")
                == result.changed_pixels,
                "bucket": bucket(measured),
                "regions": result.region_count,
                "threshold": round(float(result.threshold), 4),
                "threshold_source": result.threshold_source,
            },
            "truth_from_labels": {
                "changed_percent": round(100 * truth.mean(), 2),
                "bucket": bucket(100 * truth.mean()),
            },
            "mask_vs_labels": {
                "iou": round(tp / max(tp + fp + fn, 1), 3),
                "precision": round(tp / max(tp + fp, 1), 3),
                "recall": round(tp / max(tp + fn, 1), 3),
            },
            "other_cdvqa_questions_for_this_pair": [
                q
                for q in by_pair[name]
                if q["type"]
                in (
                    "change_to_what",
                    "largest_change",
                    "increase_or_not",
                    "decrease_or_not",
                )
            ][:8],
            "replies": replies,
        }
        report["pairs"].append(entry)
        print(
            f"   detector {measured:.1f}% ({bucket(measured)}) | labels {100 * truth.mean():.1f}% | "
            f"CDVQA answer {ratio_q['answer']} | IoU {entry['mask_vs_labels']['iou']}"
        )

        save_png(OUT / f"cdvqa_{stem}_before.png", a)
        save_png(OUT / f"cdvqa_{stem}_after.png", b)
        save_png(OUT / f"cdvqa_{stem}_truth.png", truth * 255)
        save_png(OUT / f"cdvqa_{stem}_detected.png", result.mask * 255)

    (OUT / "cdvqa_demo.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    print("\nsaved", OUT / "cdvqa_demo.json")


if __name__ == "__main__":
    main()

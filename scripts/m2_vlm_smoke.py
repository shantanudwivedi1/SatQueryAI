"""M2 acceptance: the registry + Ollama adapter on 5 real images (1 caption + 1 question each).

Run from the repository root (Ollama running):

    uv run --project backend python scripts/m2_vlm_smoke.py

Expected answers were written down BEFORE running the model, from looking at
the images ourselves (see EXPECTED below). The script only records answers
and timings; judging is done by people, in docs/milestones/M2_report.md.
Results: results/m2_smoke/results.json
"""

import json
import platform
import statistics

from satquery.core.config import REPO_ROOT
from satquery.core.schemas import Modality
from satquery.geo.raster import open_raster
from satquery.geo.render import render_preview
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import UnsupportedInputError, VLMRequest, VLMTask

SAMPLES = REPO_ROOT / "data" / "samples"
OUT = REPO_ROOT / "results" / "m2_smoke"
MODEL_ID = "qwen3-vl-2b-ollama"

# (file, modality, question, expected answer written before the run, note)
CASES = [
    (
        "m0/hyderabad_city_lake.png",
        Modality.OPTICAL_RGB,
        "Is there a large water body in this image?",
        "yes",
        "S2 true colour PNG; large lake in the centre",
    ),
    (
        "m0/hyderabad_periurban.png",
        Modality.OPTICAL_RGB,
        "Is this area mainly urban or mainly agricultural?",
        "agricultural",
        "S2 true colour PNG; patchwork of fields, small villages",
    ),
    (
        "m1/s2_hyd_lake_2025-12-13.tif",
        Modality.MULTISPECTRAL,
        "Is there an airport runway visible in this image?",
        "no",
        "Hallucination probe: Begumpet airport lies just north of this 5 km crop",
    ),
    (
        "m1/s2_periurban_2019-03-30.tif",
        Modality.MULTISPECTRAL,
        "Is there a river or stream visible in this image?",
        "yes",
        "A narrow winding channel runs north-south through the centre",
    ),
    (
        "m1/s1_hyd_lake_2026-01-11.tif",
        Modality.SAR,
        "Is there a water body in this image?",
        "rejected",
        (
            "SAR input: the VLM card does not list 'sar', so the adapter must refuse it "
            "before calling the model (the pre-review run showed the VLM misreads SAR false colour)."
        ),
    ),
]


def image_bytes(rel_path: str, modality: Modality) -> bytes:
    path = SAMPLES / rel_path
    if path.suffix == ".png":
        return path.read_bytes()
    with open_raster(str(path)) as src:  # GeoTIFF -> rendered 8-bit RGB PNG
        return render_preview(src, modality, max_side=1024)


def main() -> None:
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    vlm = registry.get(MODEL_ID)
    vlm.unload()  # start cold, so the first call shows the real cold-start time
    vlm.load()

    runs, rejected = [], []
    for rel_path, modality, question, expected, note in CASES:
        data = image_bytes(rel_path, modality)
        for task in (VLMTask.CAPTION, VLMTask.VQA):
            request = VLMRequest(
                task=task,
                images=[{"data": data, "modality": modality, "label": rel_path}],
                question=question if task == VLMTask.VQA else None,
            )
            try:
                r = vlm.predict(request)
            except UnsupportedInputError as exc:
                rejected.append({"image": rel_path, "task": task.value, "rejected": str(exc)})
                print(f"[{task.value:7}] {rel_path}: REJECTED ({exc})")
                continue
            runs.append(
                {
                    "image": rel_path,
                    "task": task.value,
                    "question": request.question,
                    "expected": expected if task == VLMTask.VQA else None,
                    "note": note,
                    "answer": r.text,
                    "reasoning_chars": r.reasoning_chars,  # size only; the text is never kept
                    "finish_reason": r.finish_reason,
                    "timings": r.timings.model_dump(),
                }
            )
            print(f"[{task.value:7}] {rel_path}: {r.timings.wall_s:.1f}s | {r.text[:110]!r}")

    walls = [run["timings"]["wall_s"] for run in runs]
    summary = {
        "model_id": MODEL_ID,
        "model_tag": vlm.tag,
        "model_version": vlm.version,
        "machine": platform.platform(),
        "calls": len(runs),
        "median_wall_s": round(statistics.median(walls), 2),
        "median_wall_s_caption": round(
            statistics.median(r["timings"]["wall_s"] for r in runs if r["task"] == "caption"), 2
        ),
        "median_wall_s_vqa_followup": round(
            statistics.median(r["timings"]["wall_s"] for r in runs if r["task"] == "vqa"), 2
        ),
        "max_wall_s": max(walls),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "runs": runs, "rejected": rejected}
    (OUT / "results.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

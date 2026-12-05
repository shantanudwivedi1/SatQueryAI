"""M5.2: two-image requests through the real orchestrator on the Sentinel-2 pair.

    PYTHONPATH=backend uv run --project backend python scripts/m5_change_analyze_demo.py

Runs in-process (no HTTP, so no login needed), with the real registry, the real
change detector and the real Qwen3-VL-2B (Ollama must be running). Saves each reply
(change-map image stripped) to results/m5/analyze_<case>.json.
"""

import json

from satquery.agent.orchestrator import analyze
from satquery.core.config import REPO_ROOT
from satquery.registry.registry import ModelRegistry

S = REPO_ROOT / "data" / "samples" / "m1"
PAIR = [S / "s2_periurban_2019-03-30.tif", S / "s2_periurban_2025-12-28.tif"]
OUT = REPO_ROOT / "results" / "m5"
CASES = {
    "detect_has_anything_changed": "Has anything changed?",
    "detect_how_much": "What percentage of the area changed?",
    "describe_what_changed": "What changed between these images?",
    "describe_new_construction": "Has new construction appeared?",
    "clarify_describe_both": "Describe both images",
}


def main() -> None:
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    OUT.mkdir(parents=True, exist_ok=True)
    files = [(str(p), p.name) for p in PAIR]
    for name, query in CASES.items():
        reply = analyze(files, query, registry).model_dump(mode="json")
        if reply.get("evidence") and reply["evidence"].get("change_map_png_base64"):
            size = len(reply["evidence"]["change_map_png_base64"])
            reply["evidence"]["change_map_png_base64"] = f"<{size} base64 chars omitted>"
        reply.pop("validation", None)  # large and already covered by M1
        (OUT / f"analyze_{name}.json").write_text(json.dumps(reply, indent=2, ensure_ascii=False))
        inference = reply["trace"].get("inference") or {}
        model_s = inference.get("timings", {}).get("wall_s")
        print(f"\n## {name} [{reply['status']}] model: {model_s or '-'} s")
        print("Q:", query)
        print("A:", reply.get("answer") or reply.get("message"))


if __name__ == "__main__":
    main()

"""M3 acceptance demo: real requests through the running API (backend on :8000, Ollama running).

    uv run --project backend python scripts/m3_analyze_demo.py

Needs a login since M4.5: log in once with curl and pass the value of the `satquery_session`
cookie in the environment variable SATQUERY_SESSION (see "API" in the README).

Saves each full reply (answer, status, caveats, trace; preview images stripped)
to results/m3/demo/<case>.json and prints a summary. Also:
- sends two caption requests AT THE SAME TIME to show they queue for the model;
- runs one request in-process with the real Ollama adapter pointed at a closed
  port, to show the "model_unavailable" path without stopping Ollama.
"""

import json
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path

import httpx

from satquery.agent.gate import InferenceGate
from satquery.agent.orchestrator import analyze
from satquery.core.config import REPO_ROOT, get_settings
from satquery.registry.registry import ModelRegistry

API = "http://127.0.0.1:8000/api/analyze"
S = REPO_ROOT / "data" / "samples"
OUT = REPO_ROOT / "results" / "m3" / "demo"

CASES = {
    "01_caption_geotiff": ([S / "m1/s2_hyd_lake_2025-12-13.tif"], {"query": "Describe this image"}),
    "02_vqa_geotiff": ([S / "m1/s2_periurban_2019-03-30.tif"],
                       {"query": "Is there a river or stream visible in this image?"}),
    "03_vqa_png_benchmark": ([S / "m0/hyderabad_city_lake.png"],
                             {"query": "Is there a large water body in this image?",
                              "benchmark_mode": "true"}),
    "04_explicit_caption_with_preview": ([S / "m0/hyderabad_periurban.png"],
                                         {"task": "caption", "benchmark_mode": "true",
                                          "include_preview": "true"}),
    "05_sar_unsupported": ([S / "m1/s1_hyd_lake_2026-01-11.tif"], {"query": "Is there water?"}),
    "06_change_unsupported": ([S / "m1/s2_hyd_lake_2025-12-13.tif"],
                              {"query": "What changed since 2019?"}),
    "07_needs_clarification": ([S / "m1/s2_hyd_lake_2025-12-13.tif"], {"query": "roads"}),
    "08_two_files_unsupported": ([S / "m1/s2_periurban_2019-03-30.tif",
                                  S / "m1/s2_periurban_2025-12-28.tif"],
                                 {"query": "What is different between these images?"}),
    "09_png_without_benchmark_mode": ([S / "m0/hyderabad_city_lake.png"],
                                      {"query": "Is there water?"}),
}


def post(paths: list[Path], data: dict) -> dict:
    files = [("files", (p.name, p.read_bytes(), "application/octet-stream")) for p in paths]
    session = os.environ.get("SATQUERY_SESSION") or sys.exit("Set SATQUERY_SESSION (see above).")
    cookies = {"satquery_session": session}
    response = httpx.post(API, data=data, files=files, cookies=cookies, timeout=600)
    response.raise_for_status()
    body = response.json()
    if body.get("preview_png_base64"):
        body["preview_png_base64"] = f"<{len(body['preview_png_base64'])} base64 chars omitted>"
    return body


def save(name: str, body: dict) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(body, indent=2, ensure_ascii=False))
    inf = (body.get("trace") or {}).get("inference") or {}
    timing = inf.get("timings", {}).get("wall_s")
    print(f"{name:34} {body['status']:20} "
          f"{'model ' + str(timing) + 's' if timing else '':14} "
          f"{(body.get('answer') or body.get('message') or '')[:90]!r}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (paths, data) in CASES.items():
        save(name, post(paths, data))

    # Two requests at the same moment: the inference gate must run them one at a time.
    replies: dict[str, dict] = {}

    def worker(tag: str) -> None:
        replies[tag] = post([S / "m1/s2_periurban_2025-12-28.tif"], {"query": "Describe this image"})

    threads = [threading.Thread(target=worker, args=(t,)) for t in ("10_concurrent_a", "11_concurrent_b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for tag in sorted(replies):
        save(tag, replies[tag])
    waits = {t: replies[t]["trace"]["inference"]["waited_for_model_s"] for t in replies}
    print("waited for model (s):", waits)

    # Real adapter, unreachable Ollama (closed port): must give model_unavailable, no answer.
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    card = registry.card("qwen3-vl-2b-ollama")
    dead = card.model_copy(update={"backend": card.backend.model_copy(
        update={"url": "http://127.0.0.1:9", "timeout_s": 5})})
    dead_registry = ModelRegistry([dead])
    result = analyze([(str(S / "m1/s2_hyd_lake_2025-12-13.tif"), "s2_hyd_lake_2025-12-13.tif")],
                     "Is there water?", dead_registry,
                     settings=replace(get_settings(), save_traces=False), gate=InferenceGate())
    save("12_ollama_unreachable", result.model_dump(mode="json"))

    traces = REPO_ROOT / "data" / "traces"
    print("trace files saved by the server:", len(list(traces.glob("*.json"))) if traces.exists()
          else "none (saving is off by default)")


if __name__ == "__main__":
    main()

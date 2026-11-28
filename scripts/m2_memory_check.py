"""M2 review: does repeated inference leak memory or reload the model?

Run from the repository root (Ollama running):

    uv run --project backend python scripts/m2_memory_check.py

Sends the same VQA request N times through the adapter and records, after
each call: this Python process's resident memory, Ollama's model process
(llama-server) resident memory, system swap used, and Ollama's load_duration.
A leak shows up as steady growth; a reload shows up as load_duration > ~1 s.
Results: results/m2_smoke/memory_check.json
"""

import json
import os
import subprocess

from satquery.core.config import REPO_ROOT
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import VLMRequest, VLMTask

N = 15
IMAGE = REPO_ROOT / "data" / "samples" / "m0" / "hyderabad_city_lake.png"
OUT = REPO_ROOT / "results" / "m2_smoke" / "memory_check.json"


def rss_mb(pid_filter: str) -> float:
    out = subprocess.run(["ps", "-A", "-o", "pid=,rss=,command="], capture_output=True,
                         text=True, check=True).stdout
    total = 0
    for line in out.splitlines():
        pid, rss, cmd = line.split(None, 2)
        if pid_filter == "self" and int(pid) == os.getpid():
            total += int(rss)
        elif pid_filter != "self" and pid_filter in cmd:
            total += int(rss)
    return round(total / 1024, 1)


def swap_used_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True,
                         check=True).stdout
    return float(out.split("used =")[1].split()[0].rstrip("M"))


def main() -> None:
    vlm = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml").get("qwen3-vl-2b-ollama")
    request = VLMRequest(
        task=VLMTask.VQA,
        images=[{"data": IMAGE.read_bytes(), "modality": "optical_rgb"}],
        question="Is there a large water body in this image? Answer yes or no.",
    )
    samples = []
    for i in range(N):
        r = vlm.predict(request)
        samples.append({
            "call": i + 1,
            "answer": r.text,
            "wall_s": r.timings.wall_s,
            "ollama_load_s": r.timings.load_s,
            "python_rss_mb": rss_mb("self"),
            "llama_server_rss_mb": rss_mb("llama-server"),
            "swap_used_mb": swap_used_mb(),
        })
        print(samples[-1])

    first, last = samples[0], samples[-1]
    summary = {
        "calls": N,
        "python_rss_change_mb": round(last["python_rss_mb"] - first["python_rss_mb"], 1),
        "llama_server_rss_change_mb": round(
            last["llama_server_rss_mb"] - first["llama_server_rss_mb"], 1),
        "swap_change_mb": round(last["swap_used_mb"] - first["swap_used_mb"], 1),
        "max_ollama_load_s_after_first": max(s["ollama_load_s"] for s in samples[1:]),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "samples": samples}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

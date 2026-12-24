"""M0: measure Qwen3-VL-2B (via Ollama) on real Sentinel-2 crops.

Not part of the application. macOS only (uses ps, sysctl and sips). Standard library only:

    uv run --no-project --python 3.12 python scripts/m0_vlm_smoke_test.py

Records, for every request: the full answer, wall-clock time, Ollama's own
timing breakdown, peak memory of the Ollama processes, and swap use.
Results go to results/m0/vlm_smoke.json. Answers are saved exactly as returned.
"""

import base64
import json
import platform
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

OLLAMA = "http://127.0.0.1:11434"
MODEL = "qwen3-vl:2b"
SAMPLES = Path("data/samples/m0")
OUT = Path("results/m0/vlm_smoke.json")

PROMPTS = {
    "caption": "Describe this satellite image in 3-4 sentences: main land-cover types, "
    "visible structures, and their spatial layout.",
    "vqa_water": "Is there a water body in this image? Answer yes or no, then one short reason.",
    "vqa_landcover": "What is the dominant land-cover type in this image? Answer in a few words.",
}


def ollama_rss_mb() -> float:
    """Total resident memory (MB) of all processes whose command contains 'ollama'."""
    out = subprocess.run(["ps", "-A", "-o", "rss=,command="], capture_output=True, text=True, check=True)
    total_kb = sum(
        int(line.split(None, 1)[0])
        for line in out.stdout.splitlines()
        if "ollama" in line.lower() and line.strip()
    )
    return total_kb / 1024


def swap_used_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    # e.g. "total = 2048.00M  used = 1093.25M  free = 954.75M  (encrypted)"
    used = out.split("used =")[1].split()[0]
    return float(used.rstrip("M"))


class PeakMemory:
    """Samples Ollama memory in a background thread while a request runs."""

    def __init__(self) -> None:
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, ollama_rss_mb())
            time.sleep(0.3)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def chat(images: list[Path], prompt: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt, "images": [b64(p) for p in images]}],
        "stream": False,
        "think": False,  # ask for a direct answer (ignored if the model has no thinking mode)
        "options": {"temperature": 0, "seed": 0},  # repeatable answers
    }
    req = urllib.request.Request(
        f"{OLLAMA}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    swap_before = swap_used_mb()
    t0 = time.perf_counter()
    with PeakMemory() as mem, urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read())
    wall = time.perf_counter() - t0
    ns = 1e9
    eval_s = data.get("eval_duration", 0) / ns
    return {
        "answer": data["message"]["content"],
        "wall_s": round(wall, 2),
        "load_s": round(data.get("load_duration", 0) / ns, 2),
        "prompt_tokens": data.get("prompt_eval_count"),
        "prompt_eval_s": round(data.get("prompt_eval_duration", 0) / ns, 2),
        "output_tokens": data.get("eval_count"),
        "gen_s": round(eval_s, 2),
        "gen_tokens_per_s": round(data.get("eval_count", 0) / eval_s, 1) if eval_s else None,
        "peak_ollama_rss_mb": round(mem.peak),
        "swap_before_mb": swap_before,
        "swap_after_mb": swap_used_mb(),
    }


def resized(path: Path, max_side: int) -> Path:
    """Downscale with macOS's built-in 'sips' tool (no extra Python packages)."""
    out = path.with_name(f"{path.stem}_{max_side}.png")
    if not out.exists():
        subprocess.run(["sips", "-Z", str(max_side), str(path), "--out", str(out)],
                       check=True, capture_output=True)
    return out


def ollama_ps() -> str:
    exe = "/Applications/Ollama.app/Contents/Resources/ollama"
    return subprocess.run([exe, "ps"], capture_output=True, text=True, check=True).stdout


def main() -> None:
    # Original crops only; skip the resized copies this script creates (e.g. "_512").
    images = sorted(p for p in SAMPLES.glob("*.png") if not re.search(r"_\d+$", p.stem))
    if not images:
        raise SystemExit(f"No sample PNGs in {SAMPLES}. Run m0_fetch_sentinel2_sample.py first.")

    # Unload the model first so the first request measures a true cold start.
    urllib.request.urlopen(urllib.request.Request(
        f"{OLLAMA}/api/generate", data=json.dumps({"model": MODEL, "keep_alive": 0}).encode(),
        headers={"Content-Type": "application/json"}), timeout=60).read()
    time.sleep(2)

    runs = []

    def record(label: str, imgs: list[Path], prompt_key: str, prompt: str) -> None:
        print(f"-> {label} [{prompt_key}] ...", flush=True)
        r = chat(imgs, prompt)
        r.update({"label": label, "images": [p.name for p in imgs], "prompt_key": prompt_key, "prompt": prompt})
        runs.append(r)
        print(f"   {r['wall_s']} s, peak {r['peak_ollama_rss_mb']} MB: {r['answer'][:120]!r}", flush=True)

    # 1) Full 1024 px crops, every prompt. The first call includes the cold model load.
    for img in images:
        for key, prompt in PROMPTS.items():
            record(f"{img.stem} @1024px", [img], key, prompt)
    loaded_snapshot = ollama_ps()

    # 2) Same caption prompt at smaller sizes, to see how image size drives latency.
    for img in images:
        for side in (768, 512):
            record(f"{img.stem} @{side}px", [resized(img, side)], "caption", PROMPTS["caption"])

    # 3) Exploratory: two images in one request (needed later for change analysis, M5).
    if len(images) >= 2:
        two = [resized(images[0], 512), resized(images[1], 512)]
        record("two-image @512px", two, "multi_image",
               "You are given two satellite images. Which one (first or second) contains a large lake? "
               "Answer 'first' or 'second', then one short reason.")

    report = {
        "model": MODEL,
        "machine": {"platform": platform.platform(), "arch": platform.machine()},
        "ollama_ps_while_loaded": loaded_snapshot,
        "runs": runs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()

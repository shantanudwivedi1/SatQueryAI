# Local Mac vs. College GPU (revision 2)

Machine: MacBook Air M1, 8 GB unified memory, 256 GB SSD. Budget ₹0: no paid
APIs, cloud GPUs, subscriptions or hosting.

**Design rule: everything in the MVP runs on the Mac.** The college GPU only
makes some steps faster or allows bigger models. Nothing waits for it.

| Work | Mac M1 (8 GB) | College GPU (if available) |
|---|---|---|
| Backend, frontend, validation, preprocessing, orchestration, tests | ✅ | — |
| VLM inference: Qwen3-VL-2B via Ollama (1.9 GB download) | ✅ (latency measured in M2) | Optional: run Ollama there with `qwen3-vl:4b`/`8b` and point the adapter's URL at it. Same code, a config change |
| Change analysis (CVA + Otsu), SAR and optical tools | ✅ CPU, seconds | — |
| M6 subset evaluation (~700 VLM calls) | ✅ overnight | Faster |
| M8 fine-tune: ResNet-18, ~10k patches of 120×120, 3 runs | ✅ PyTorch MPS, expected 1–3 h per run (to be measured) | Faster; lets us use more data |
| Deferred: VLM LoRA fine-tune | ❌ | ✅ needed |

## Memory budget on the Mac (estimates, checked in M0/M2)
Ollama + Qwen3-VL-2B with one or two images: about 3–4 GB. Backend: < 1 GB.
Browser + Vite: about 1–1.5 GB. Never run training and the VLM at the same time.
Close other apps during demos.

## Disk budget (estimates)
Python environment + PyTorch ≈ 2–3 GB · Ollama model ≈ 2 GB · RSVQA-LR,
CDVQA and VRSBench subsets: a few GB (sizes checked before download) ·
BigEarthNet subset ≈ 2–4 GB · Node modules ≈ 0.5 GB. Total target: < 20 GB.

## Using the college GPU when it appears
1. Ollama on the GPU machine, with network access from the laptop (or the whole app runs there).
2. Training script runs unchanged with `--device cuda`.
3. Results and checkpoints copied back and hashed.

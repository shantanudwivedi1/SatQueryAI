# Architecture Decision Log

Format: ID · date · decision · why · status.

- **ADR-001 · 2026-11-28 · Modular monolith (FastAPI + React) with an optional remote GPU worker running the same adapter code.**
  Why: simple to build and test; the local machine cannot host the VLM. Status: proposed.
- **ADR-002 · 2026-11-28 · Template-based planner driven by registry capability metadata; LLM used for query interpretation fallback and final wording.**
  Why: testable and explainable; satisfies orchestration with real logic rather than prompt-only behaviour. Status: proposed.
- **ADR-003 · 2026-11-28 · Primary adaptation = BigEarthNet v2 S1+S2 fusion classifier; secondary = VLM LoRA on RS train splits.**
  Why: the fusion fine-tune is cheap, clearly measurable and covers R1 and R4 at once. Status: proposed.
- **ADR-004 · 2026-11-28 · VLM choice deferred to an M5 bake-off (Qwen3-VL-4B vs GeoChat vs EarthDial).**
  Why: no claims about compatibility or accuracy before testing. Status: proposed.
- **ADR-005 · 2026-11-28 · Avoid Qwen2.5-VL-3B.** Why: reported non-commercial research license. Status: proposed.

## Revision 2 — MVP scope reduction (2026-11-28)

- **ADR-006 · Replace the M0–M9 research plan with the M0–M8 MVP plan.** Why: ₹0 budget, 8 GB M1, limited time. Supersedes the milestone part of ADR-003. Status: proposed.
- **ADR-007 · VLM = Qwen3-VL-2B-Instruct via Ollama, used zero-shot.** Why: fits 8 GB, free, permissive license (to verify), local HTTP API. Supersedes ADR-004 (bake-off deferred). Status: proposed.
- **ADR-008 · Remove the remote GPU worker.** Ollama already gives HTTP access; the college GPU is used by changing the URL. Amends ADR-001. Status: proposed.
- **ADR-009 · Change detection = CVA + Otsu (classical, our own code) + VLM for semantics.** Why: no checkpoint or license doubt, runs on CPU, explainable. Learned model deferred. Status: proposed.
- **ADR-010 · RS adaptation = ResNet-18 (ImageNet) fine-tuned on a BigEarthNet subset with S2 RGBN + S1 VV/VH.** Why: cheapest genuine adaptation; runs on the Mac; also provides the cross-modal ablation. Replaces the DOFA/TerraMind choice from ADR-003; VLM LoRA deferred. Status: proposed.
- **ADR-011 · Drop the CLIP scene prior, the map view and confidence intervals from the MVP.** Why: redundant or not required. Status: proposed.
- **ADR-012 · Executor runs steps in order** (no concurrency in the MVP). Status: proposed.

## After M0

- **ADR-013 · 2026-11-28 · Keep the Thinking variant `qwen3-vl:2b`; do not download the Instruct variant.**
  Context: M0 showed this variant always produces hidden reasoning (≈ 40–600 tokens) even with `think: false`, adding ~1–15 s per answer.
  Why kept: already downloaded and working on the GPU; avoids another 1.9 GB download on a slow link with ~19 GB free disk; answers were sensible on the M0 images.
  Consequences for M2: the adapter returns only `content` (the answer). The model's private reasoning text is discarded and never returned or stored; only its length (`reasoning_chars`) and timings are kept, because they explain latency (amended in the M2 pre-commit review). Prompts must not depend on the model following "give a reason" instructions in the visible answer. Latency budget in the UI assumes ~15 s for a new image. The Instruct variant stays a documented fallback if M6 shows latency or accuracy problems. Status: **accepted** (decided by the user).

## M2

- **ADR-014 · 2026-11-28 · VLM sampling = the model's packaged defaults (temperature 1, top_p 0.95, top_k 20) with a fixed seed, not temperature 0.**
  Context: with greedy decoding (temperature 0) the Thinking variant looped until it hit the token cap and gave no answer (M2 report §4).
  Consequence: each call is repeatable for a given seed, but different seeds can give different answers on uncertain questions. M6 will measure how often; majority voting is the fallback option. Supersedes the "temperature 0" choice from the M0 test script. Status: accepted (made during M2; open to review).
- **ADR-015 · 2026-11-28 · Registry file is TOML (`configs/registry.toml`), not YAML.**
  Why: Python's built-in `tomllib` reads it, so no extra dependency; equally readable. Status: accepted.

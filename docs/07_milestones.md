# Milestone Plan — MVP (revision 2, 2026-11-28)

This replaces the original M0–M9 research plan (see [DECISIONS.md](DECISIONS.md)
ADR-006). Constraints: MacBook Air M1, 8 GB RAM, 256 GB SSD, ₹0 budget, college
GPU only if and when it becomes available. **No milestone depends on the college GPU.**

Rules that still apply:
- Each milestone ends with its acceptance test passing, plus a short write-up of
  what was built and what we saw. Then you review it. Only then the next milestone.
- Effort is in **focused working days** (about 5–6 hours of actual work). It
  includes time to understand the code, not just to type it. These are estimates,
  not promises; M2 and M5 carry the most uncertainty.

## Roadmap at a glance

| # | Milestone | Capability | Runs on | Effort |
|---|---|---|---|---|
| M0 | Project skeleton | — | Mac | 0.5–1 day |
| M1 | Input validation + preprocessing (single image and pairs) | 1, 2, 4 (inputs) | Mac | 2–3 days |
| M2 | Model registry + VLM adapter (VQA + captioning) | 1 | Mac (Ollama) | 2–3 days |
| M3 | Orchestrator v1: classify → plan → execute → integrate → trace | 3 | Mac | 3 days |
| M4 | Web UI v1: upload, viewer, chat, trace | 1, 3 | Mac | 3–4 days |
| M5 | Bi-temporal change analysis + change VQA + change map | 2 | Mac | 3–4 days |
| — | **MVP core done (Capabilities 1–3)** | | | **≈ 14–18 days** |
| M6 | Small honest benchmark check (RSVQA-LR, CDVQA, VRSBench subsets) | R7 (partial) | Mac (overnight runs) | 2 days |
| M7 | Optical–SAR analysis with deterministic tools | 4 | Mac | 3 days |
| M8 | RS adaptation: fine-tune a fusion classifier on a BigEarthNet subset; S2 / S1 / fused ablation | 5 (+ completes 4) | Mac or college GPU | 3–5 days |
| — | **Full MVP** | | | **≈ 25–32 days** |

## Milestone details and acceptance tests

### M0 — Project skeleton
Build: `git init`; `backend/` Python package (FastAPI, pytest, ruff) using
Python 3.12 via `uv`; `frontend/` (Vite + React + TS + Tailwind + shadcn/ui);
`GET /api/health`; `.gitignore` covering `data/`, models and caches; Ollama installed.
**Acceptance test (demo):**
1. `pytest` passes (one health test).
2. `npm run build` succeeds.
3. Frontend page shows "backend: ok" from the real health endpoint.
4. `ollama run qwen3-vl:2b` answers a question about one real satellite image in the terminal. This proves the model runs on this Mac before we build on it. Peak memory is noted from Activity Monitor.
**Done; see [M0 report](milestones/M0_report.md).**

### M1 — Input validation and preprocessing
Build: `validation/` (single image, bi-temporal pair, optical–SAR pair) and
`geo/` (read, reproject/align, normalise, percentile-stretch render, SAR dB).
Synthetic GeoTIFF fixtures in tests. `POST /api/validate` returns a `ValidationReport`.
**Acceptance test:**
1. The test suite covers ≥ 10 bad-input cases (wrong format, corrupt file,
   no overlap, mismatched shape, SAR mislabelled, 16-bit, mostly nodata,
   PNG outside benchmark mode, …), each giving the expected error or warning.
2. Real files: a Sentinel-2 patch, a Sentinel-1 patch, a real bi-temporal
   Sentinel-2 pair and a real Sentinel-1/2 pair each validate; benchmark-mode PNG
   policy is shown on a real PNG. Their rendered previews look correct when you open them.
   *(Amended 2026-11-28: CDVQA/RSVQA samples moved to M5/M6, when those datasets are downloaded.)*
   **Done; see [M1 report](milestones/M1_report.md).**

### M2 — Registry + VLM adapter
Build: `registry/` (YAML model cards, loader), `ModelAdapter` interface,
`OllamaVLMAdapter` (VQA and caption modes; images resized to a configured max
side), `MockVLMAdapter` (flagged, for tests and UI only).
**Acceptance test:**
1. Unit tests: the registry loads; the mock is rejected when `allow_mocks=false`.
2. Integration test, real model, on 5 real images: one caption + one question
   each. Answers are saved to `results/m2_smoke/` with model name, version tag
   and latency. We read them together and note good and bad answers honestly.
3. Measured median latency per call on the M1 is recorded (this sets UI expectations).
**Done; see [M2 report](milestones/M2_report.md).** Sampling changed from temperature 0 to the model defaults (ADR-014).

### M3 — Orchestrator v1
Build: `agent/interpreter` (rules first; VLM JSON fallback when the rules are
not confident), `planner` (templates per task type, filled from registry),
`executor` (ordered steps, timings, errors), `integrator`, `trace`.
`POST /api/analyze`. Task types now: `vqa_single`, `caption`, plus `unsupported` with a clear message.
**Acceptance test:**
1. A labelled query file (≈ 60 queries, written before tuning the rules) gives a
   measured routing accuracy, reported as a number with its confusion table.
2. Executor tests: a step succeeds; an optional step fails (continue with a
   caveat); a required step fails (stop with a clear error).
3. A `curl` call to `/api/analyze` with a real image returns an answer and a
   complete trace JSON (validation → interpret → plan → steps → answer).
**Done (commit `b5214b4`); see [M3 report](milestones/M3_report.md).** Routing accuracy 81.7 % initial (untuned), 86.7 % after review fix (tuned).

### M4 — Web UI v1
Build: upload panel with validation badges, image viewer (zoom/pan, canvas),
chat panel, trace timeline with expandable steps, MOCK badge support.
**Done (commit `4146575`); see [M4 report](milestones/M4_report.md).**

### M4.5 — Authentication (added after M4)
Sign up, log in, log out; HttpOnly session cookie; scrypt password hashes in SQLite; analysis endpoints require a login.
**Done (commit `2ac36dd`); see [M4.5 report](milestones/M4.5_report.md).**
**Acceptance test (live demo):** upload a real GeoTIFF → see validation → ask a
question → see the answer and the trace steps. Then ask for a description →
the trace shows the caption path was chosen. Upload a broken file → a readable error.

### M5 — Bi-temporal change analysis
Split into four parts (plan reviewed 2026-11-28):
- **M5.1** classical change detector, tool only. **Done (commit `342644d`)**; results in `results/m5/README.md`.
- **M5.2** backend wiring: new frozen routing set first, then interpreter, registry, router, orchestrator, `evidence` in the reply. **Done (commit `053041c`**; frozen set `4ee881b`); see [M5.2 report](milestones/M5.2_report.md). Routing 87.5 % initial (untuned).
- **M5.3** frontend: before/after slots, pair validation, change-map overlay and statistics. **Done (commit `ebe16ca`)**; see [M5.3 report](milestones/M5.3_report.md).
- **M5.4** verification and M5 report. **Done** (all three acceptance tests ran; on 3 real CDVQA pairs the detector's change ratio missed the reference bucket 3/3 and mask IoU was 0.19–0.34: an honest negative result); see [M5.4 report](milestones/M5.4_report.md).

Build: `change` tools: histogram matching between dates → change vector
analysis (CVA) magnitude → Otsu threshold → morphological clean-up →
connected regions with area and % changed. Integration: the change statistics
plus crops of the largest changed regions (before/after) go to the VLM, which
answers the change question. UI: swipe/side-by-side view and change-map overlay.
Task types added: `change_vqa`, `change_describe`.
Note from M1: dates can differ strongly in brightness (season, sun angle), so histogram matching is required, not optional.
**Acceptance test:**
1. Unit tests on synthetic pairs with a known painted change: the detected
   region overlaps the painted region with IoU ≥ 0.8. Identical images → ~0 % change.
2. Demo with 3 real CDVQA pairs: change map shown; "Has anything changed?" and
   "How much of the area changed?" answered with numbers taken from the map; the trace shows both tools.
3. A failure example is shown too (e.g. a seasonal colour change detected as change). We are honest about what the classical method misses.

### M6 — Small benchmark check (honest, not large-scale)
Build: `eval/` runner (refuses mocks), loaders for small subsets: RSVQA-LR
test (300 questions), CDVQA test-1 (300), VRSBench captions (100 images).
Fixed random seed; subset stratified by question type.
- **M6.1** licences and frozen subsets. **Done**: RSVQA-LR CC-BY-4.0; VRSBench non-commercial use (annotation licence stated inconsistently, DOTA images academic only); CDVQA as in M5.4 (see `02_models_and_licenses.md`). Subsets drawn with seed 0 by `scripts/m6_make_subsets.py` and frozen as IDs in `eval/subsets/m6_subsets.json` (RSVQA-LR 4 × 75; VRSBench 100 captions + 100 existence + 100 quantity; CDVQA test-1 300 over 8 types), committed **before** any evaluation code. Data in `~/Datasets` (never committed): RSVQA checksums match Zenodo; VRSBench images fetched selectively (`scripts/m6_fetch_vrsbench_images.py`, 299 of 9,350).
- **M6.2** evaluation code. **Done** (no frozen-subset question run yet): `backend/satquery/evaluation/` with answer normalisation (`normalise.py`, rules fixed before any frozen run), caption metrics (`metrics.py`: BLEU-4, ROUGE-L, CIDEr-D after the COCO toolkit, no Java), loaders (`datasets.py`) and a resumable runner that refuses mocks, records every failure as wrong, stops on model outages and keeps a run record (`runner.py`); CLI `scripts/m6_run_eval.py` (`--mode pipeline|vlm_only`). 59 unit tests. Smoke-checked on 23 questions **outside** the frozen subsets (one per type); that check fixed two evaluation-code bugs (single-image routing not recorded; ratio answers without "%"). It also showed SatQuery behaviour that will cost points and is **not** being changed: CDVQA "Did X increase/decrease?" gets "please rephrase", class-specific ratio questions get the overall %, and the VLM sometimes hits its 2,048-token cap.
- **M6.3** benchmark runs. **Done**: 1,200 answers on commit `75010b4`, saved in `results/m6/`. The CDVQA model-only run was interrupted and resumed, and one missing line break in its file was restored (details in the report).
- **M6.4** report. **Done**: [`results/EVALUATION_REPORT.md`](../results/EVALUATION_REPORT.md), generated by `scripts/m6_report.py` from the saved records, which it checks but never changes. RSVQA-LR 152/300, VRSBench VQA 133/200, CDVQA 25/300 (full pipeline) vs 80/300 (model only); only VRSBench VQA beats the majority-answer baseline. The caption metrics match the official COCO toolkit on the same tokens. The CDVQA result is a routing weakness (yes/no change questions), recorded and **not** fixed here. Not measured, although `DECISIONS.md` and `08_risks_and_dependencies.md` expected it from M6: how often answers change between seeds.
**Acceptance test:** `results/m6/*.json` + a generated `EVALUATION_REPORT.md`
with per-type accuracy (RSVQA, CDVQA) and BLEU/ROUGE-L/CIDEr (VRSBench captions),
each clearly marked **"zero-shot, subset of n=…"**. No comparison with published
full-test numbers except as context, labelled as such.

### M7 — Optical–SAR analysis (deterministic)
- **M7.1** tools only: indices, Lee filter, radar water map, per-pixel comparison on valid pixels, caveats. **Done**; see [M7.1 report](milestones/M7.1_report.md). On the one local real pair the two water maps overlap with IoU 0.917 (agreement, not accuracy). The radar vegetation map is experimental and agrees only modestly with the optical one (IoU 0.400, kappa 0.37).
- **M7.2** backend: sensor-aware rules, comparison steps, `optical_sar` in the reply; no language model. **Done**; see [M7.2 report](milestones/M7.2_report.md). Frozen set `29b8c5f`: 64/68 routes on the first, untuned run; 30/30 input cases.
- **M7.3** web UI: "Optical + radar" mode, maps with legend, area tables, warnings. **Done**; see [M7.3 report](milestones/M7.3_report.md).
- **M7.4** verification and closing report. **Done, M7 closed**: acceptance test met on two real pairs. On the second (Brahmaputra, 2016-08-12, chosen without looking) the water overlap falls to 0.683 and the radar vegetation map takes rough water for plants; settings not tuned. See [M7.4 report](milestones/M7.4_report.md).

Build: SAR tools (dB, Lee filter, VV/VH ratio, Otsu water mask); optical tools
(NDVI, NDWI); a fusion integrator that compares them per pixel (agree / optical-only /
SAR-only) and reports where each modality adds information (e.g. clouds in
optical, SAR still sees the water). Task type `cross_modal`.
**Acceptance test:** demo on a real co-registered S1 + S2 pair (from the
BigEarthNet subset, or a flood scene): water/vegetation maps from each modality,
an agreement map, and an answer that names which modality supported which finding.
Unit tests for each index and the Lee filter on known arrays.

### M8 — Remote-sensing adaptation (Capability 5)
Build: `training/` script that fine-tunes an **ImageNet-pretrained ResNet-18**
(torchvision) on a **BigEarthNet subset** (S2 RGB+NIR and S1 VV/VH, 19 classes,
~10k train / 2k val / 2k test patches). Three runs: S2-only, S1-only, fused (6 channels).
The fused model is added to the registry and used by `cross_modal`.
**Acceptance test:**
1. Training log, config, checkpoint SHA-256 saved in `results/m8/`.
2. Test-set table: micro/macro mAP and F1 for S2-only vs S1-only vs fused,
   plus the untrained baseline (ImageNet weights + only the new head trained).
   The numbers are what they are; if fusion does not help, we say so.
3. In the UI, a cross-modal query shows the fine-tuned model's labels, with
   `adapted: true` and a link to its training run.

## Deferred (not deleted — see compliance checklist)
Text-guided grounding (Qwen3-VL can output boxes; cheap to add after M5) ·
VLM LoRA fine-tuning · model bake-off · learned change-detection model · full
benchmark test sets · VRSBench open-ended VQA with an LLM judge · RSVQA-HR ·
map view (MapLibre) · remote GPU worker · confidence intervals.

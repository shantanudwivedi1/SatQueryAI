# M3 Report — Agentic orchestrator (`POST /api/analyze`)

Date: 2026-11-28 · Status: **implemented and verified; not yet committed** (except the frozen evaluation set, commit `b52acab`).

## 1. What was built

```
backend/satquery/agent/
  schemas.py       TaskType, RequestedTask, AnalyzeStatus, Interpretation, RouteDecision,
                   StepRecord, ValidationSummary, InferenceRecord, Trace, ModelInfo, AnalyzeResponse
  errors.py        one exception per status (InvalidInput, UnsupportedTask, ClarificationNeeded,
                   ModelUnavailable, ModelBusy, InferenceFailed)
  interpreter.py   rule-based request classification (ADR-016)
  router.py        capability + modality -> model card, every candidate with a reason
  inputs.py        image bytes for the VLM (benchmark PNG unchanged; GeoTIFF rendered)
  executor.py      ordered steps: required / optional / skipped; unexpected errors -> internal_error
  gate.py          one model call at a time, bounded queue, wait timeout (ADR-019)
  orchestrator.py  analyze(): the step sequence, trace, optional trace saving
backend/satquery/api/analyze.py   async POST /api/analyze (blocking work in a worker thread)
```

Changes to existing code (all additive):
- `main.py`: registers the new route.
- `core/config.py`: four new settings with defaults (`save_traces=False`, `trace_dir`, `max_waiting=2`, `model_wait_s=300`).
- `.gitignore`: `data/` → `/data/`. The old rule ignored every folder named `data`, including `backend/tests/data`, which blocked committing the evaluation set. The root dataset folder is still ignored (checked).

No M0–M2 behaviour changed; all 94 earlier tests pass unchanged.

## 2. Execution flow

```
POST /api/analyze  (async; run_in_threadpool -> worker thread)
  save upload to a temp folder (deleted after the request)
  analyze():
   1 interpret  (required)  text + file count -> task | unsupported(reason) | clarify
   2 validate   (required)  M1 validate_inputs(SINGLE, with_previews=False)
   3 route      (required)  registry.find(capability, modality) -> first card, or unsupported
   4 prepare    (required)  8-bit RGB PNG/JPEG unchanged; otherwise render_preview(max_side from card)
   5 infer      (required)  gate.slot() -> adapter.predict(); adapter errors -> statuses
   6 integrate  (required)  answer, caveats (zero-shot / MOCK / multispectral rendering / validation warnings)
   7 preview    (optional)  only with include_preview; failure -> caveat
  -> AnalyzeResponse (+ trace saved only if SATQUERY_SAVE_TRACES=1)
```

A failed required step stops the run; later steps are recorded as `skipped`. Interpretation runs before validation (ADR-020). **There is no fallback**: if the chosen model fails, the request fails. A mock is chosen only if mocks are allowed *and* no real model fits.

## 3. API

**Request** (`multipart/form-data`):

| Field | Default | Notes |
|---|---|---|
| `files` | required | 1 image; 2 → `unsupported_task`; 0 or 3 → HTTP 422 |
| `query` | `""` | max 2,000 characters (longer → 422) |
| `task` | `auto` | `auto` \| `vqa` \| `caption`; other values → 422 |
| `benchmark_mode` | `false` | as in `/api/validate` |
| `modality_1` | none | override the detected modality |
| `include_preview` | `false` | adds `preview_png_base64` |

**Response** (always HTTP 200 for understood outcomes, ADR-017): `request_id`, `status`, `task_type`, `answer` (null unless `ok`), `message` (what happened / what to do), `model` {id, version, adapted, is_mock, description}, `caveats`, `validation` (full M1 report, no previews), `preview_png_base64`, `trace`.

**Statuses:** `ok`, `invalid_input`, `unsupported_task`, `needs_clarification`, `model_unavailable`, `model_busy` (new), `inference_failed`, `internal_error` (new). The two new ones are explained in ADR-019.

**Trace:** request id, start time, total ms, query, requested task, file count; interpretation (outcome, task, reason, source, rule id, matched words, message); validation summary (valid, modality, error and warning messages); routing (capability, modality, selected, every candidate with accepted + reason); inference (model id and version, prompt, finish reason, **reasoning length only**, time waited for the model, timings); and every step with status, ms, a small summary and any error. Measured size: 1.2–2.3 KB per request.

## 4. Tests (all actually executed)

| Suite | Result |
|---|---|
| Fast suite (`uv run pytest`) | **197 passed** (94 from M0–M2 unchanged + 103 new, incl. 19 review regression tests), 5 deselected |
| Real-model suite (`uv run pytest -m vlm`) | **5 passed** (2 from M2 + 3 new), 33 s |
| Lint / format (`ruff check`, `ruff format --check`) | clean |

| New file | Tests | Covers |
|---|---|---|
| `unit/test_interpreter.py` | 59 | each rule; rule order (grounding beats question, caption beats question); word boundaries ("exchange", "sarcastic"); no guessing (empty, single words); two files; explicit task; case/spacing |
| `unit/test_router.py` | 6 | project registry → Qwen; SAR/unknown → none with reasons; real before mock; mock only when allowed and alone |
| `unit/test_executor_and_gate.py` | 8 | success; optional failure → caveat; required failure → stop + skipped; unexpected exception → internal_error with no detail leak; gate: one at a time (5 threads), full queue → busy, timeout → busy, wait time reported |
| `unit/test_orchestrator.py` | 18 | ok VQA (GeoTIFF rendered, trace complete), caption sends no question, benchmark PNG sent byte-for-byte, explicit task; **every failure status**; mock only when allowed (and flagged); preview ok / failure as caveat; traces not saved by default / saved when enabled |
| `unit/test_trace_safety.py` | 1 | the **real Ollama adapter** against a fake server returning planted reasoning: the marker text appears in neither the reply, the trace nor the saved file; no temp paths, no image data; reasoning size recorded |
| `integration/test_analyze_api.py` | 11 | HTTP ok; preview + explicit task; 4 understood failures as 200 + status; 4 malformed requests as 422; mock only via explicit override; **concurrency** (below) |
| `integration/test_analyze_real.py` (`vlm`) | 3 | real caption on a GeoTIFF; real VQA "yes" on the lake PNG; real SAR refused with `infer` skipped |

Test doubles: `tests/agent_fakes.py` (`FakeVLM`) exists only in tests and is labelled; it is never registered in `configs/registry.toml`.

## 5. Real inference (live API, `scripts/m3_analyze_demo.py`, outputs in `results/m3/demo/`)

| Case | Status | Model time | Answer / message |
|---|---|---|---|
| 01 caption, S2 GeoTIFF (lake) | ok | 7.6 s | "…a large central body of greenish water surrounded by dense urban…" |
| 02 VQA, S2 GeoTIFF 2019: river? | ok | 8.6 s | Yes |
| 03 VQA, lake PNG (benchmark): water body? | ok | 1.3 s | Yes |
| 04 explicit caption + preview, peri-urban PNG | ok | 20.8 s | "…predominantly features agricultural fields…" (preview returned) |
| 05 single SAR image | unsupported_task | — | "No available model can do vqa_single on sar images yet. Radar (SAR) tools are planned for M7." |
| 06 "What changed since 2019?" | unsupported_task | — | "Change analysis … not available yet (planned for M5)." |
| 07 "roads" | needs_clarification | — | "I could not tell what you want…" |
| 08 two files | unsupported_task | — | "Analysis of two images … planned for M5 and M7" |
| 09 PNG without benchmark mode | invalid_input | — | "PNG/JPEG is only accepted in benchmark mode…" |
| 10 + 11 two captions sent at the same moment | ok, ok | 9.7 s / 16.0 s | identical captions (same seed); **one waited 15.97 s for the other** |
| 12 real adapter, Ollama unreachable (closed port) | model_unavailable | — | "Ollama is not reachable … Start the Ollama app" |

Answers match what is visible in the images (checked against the M2 reference descriptions). These are not accuracy measurements; that is M6.

## 6. Routing evaluation (`scripts/m3_routing_eval.py`, `results/m3/routing_eval_initial.json`)

Procedure: 60 labelled examples written and **committed first** (`b52acab`). Rules were then implemented as specified in the approved plan (section E). The evaluation was run once, **with no tuning before or after**.

| | Value |
|---|---|
| **Initial accuracy (untuned)** | **81.7 % (49/60)** |
| Unsupported reason correct (when labelled unsupported correctly) | 17/17 |

Confusion (rows = expected, columns = predicted):

| | vqa_single | caption | unsupported | needs_clarification |
|---|---|---|---|---|
| vqa_single (18) | **17** | 0 | 0 | 1 |
| caption (14) | 1 | **9** | 0 | 4 |
| unsupported (21) | 3 | 0 | **17** | 1 |
| needs_clarification (7) | 1 | 0 | 0 | **6** |

The 11 mistakes, by consequence:
- **Safe: asked to rephrase (6).** "Tell me about this image"; "Explain what is visible in the image"; "Identify the land use types present"; the Hindi caption request; "Count the ships in the harbour"; "Show me where the farms are".
- **Unsafe: a different task ran (5).**
  - "How many hectares of farmland are there?" → VQA (should be measurement)
  - "Has new construction appeared here recently?" → VQA (implicit change)
  - "What does the VV polarisation tell us?" → VQA (SAR wording the rules lack)
  - "What's going on in this picture?" → VQA instead of caption (harmless)
  - "Do something useful with this" → VQA (starts with "do")

  The first three are the serious ones: out-of-scope requests that reach the VLM as questions. Every VLM answer carries the zero-shot caveat, but the model could still give a number or a change judgement it is not trusted for.

### Review fix and tuned score (after the initial run)

The review asked to fix only the three serious misroutes. Three rules were widened in `interpreter.py` (marked "M3 review"):
- **measurement:** area units anywhere (hectare(s), acre(s), km², km2, sq km, square kilometres/metres) and "how much area";
- **change:** "new construction", "newly built/constructed", "appeared/disappeared";
- **SAR:** polarisation/polarization, VV, VH, HH, HV, Sentinel-1.

19 regression tests were added: the 3 originals, 11 wording variants and 5 tests that pin current behaviour: 4 over-trigger guards ("Does a road appear…", "highway", "Sentinel-2", "built-up area") plus "Are there new roads?" → VQA, which records the known change-wording gap (below); it is not a correct result. The frozen file was not modified (checked against `b52acab`).

| | Score | Status |
|---|---|---|
| Initial (`routing_eval_initial.json`) | **81.7 % (49/60)** | the honest baseline, untuned |
| After the review fix (`routing_eval_tuned.json`) | **86.7 % (52/60)** | **TUNED** on this same set; not an unbiased estimate |

Tuned confusion: unsupported now 20/21 correct, with **no unsupported request in this evaluation set classified as VQA**. Outside the set, other change wording can still reach the VLM (see §8). The 8 remaining mistakes are the 6 safe "asked to rephrase" cases plus "What's going on in this picture?" → VQA (harmless) and "Do something useful with this" → VQA. "Show me where the farms are" remains a safe miss (asked to rephrase). Known gap kept on purpose (minimal change): other change-implying words, e.g. "Are there new roads?", still go to VQA.

**Limitations of this number:**
1. The examples were written by the same person who designed the rules (the rule list predates the file, but the author knew it), so 81.7 % is likely optimistic.
2. 60 examples: one error ≈ 1.7 points.
3. English-centred: Hindi wording is not understood; the Hinglish example passed only because it starts with "Is".
4. The initial run used no tuning. The review fix was tuned on this same set, so 86.7 % is optimistic by construction. An unbiased number needs a held-out set written by someone else (recommended: about 20 of your own examples).

## 7. Trace privacy and concurrency verification

**Privacy**
- **Traces are not saved by default.** A live demo with 12 requests left no `data/traces/` folder. Saving works when enabled (test).
- **Reasoning text cannot leak.** It never reaches the orchestrator: the adapter discards it (M2), and the planted-marker test confirms it appears in neither the reply, the trace nor the saved file.
- **No temp paths or image data in traces.** Checked by test, and by grepping all demo outputs for `/private/`, `/var/folders`, `/Users/`, `satquery_` temp names, `<think>` and `"thinking"`: none found.
- **Unexpected errors don't leak details.** They return a generic message, and the details go to the server log.

**Concurrency** (async route + worker thread + gate)

| Check | Evidence |
|---|---|
| Event loop not blocked | `/api/health` finished at ~0.2 s while a 1 s analysis was running. **Sabotage check:** with the work moved onto the event loop, the test fails ("event loop was blocked: health 1.03 s, analyze 1.03 s"). The first version of this test did *not* catch that (it timed health only after the block ended); it was fixed and re-verified. |
| Never two model calls at once | 3 simultaneous requests → `max_active == 1`, later requests waited ≥ 0.4 s. **Sabotage check:** with the lock removed, the test fails on `max_active == 1`. Live: two real simultaneous captions, one waited 15.97 s. |
| Bounded queue | `SATQUERY_MAX_WAITING=0` + a running call → the second request gets `model_busy` and never reaches the model |
| Wait timeout | gate test: waiting longer than the limit → `model_busy` |
| Memory | Image bytes are dropped right after inference; uploads are deleted after each request; traces stay small |

## 8. Limitations and unresolved risks
1. **Interpreter coverage** (§6). The three serious misroutes were fixed in review (tuned score 86.7 %). Change-implying words outside the added list (e.g. "new roads", "expanded") still reach the VLM as questions.
2. **Rules are English only.**
3. **Waiting requests hold worker threads.** At most 1 + `max_waiting` (default 3) requests can be inside the model path at once; others get `model_busy` straight away. The gate is per process; running several server processes would need a shared limit.
4. **Model answers can still depend on the seed** (M2). M3 adds no voting.
5. **Latency on the M1:** model time 1.3–20.8 s per request in the demo, plus queueing. M4 must show progress.
6. **`include_preview` re-reads the file** to render the preview: a small, measurable extra cost for big GeoTIFFs.
7. **Only one real model is registered**, so routing chooses between one real model and a disabled mock. The router logic is tested with several cards, but real multi-model routing arrives with M5/M7 tools.

## 9. M3 acceptance checklist

| # | Criterion | Evidence | Status |
|---|---|---|---|
| 1 | `/api/analyze` returns `ok` with a real answer for caption and VQA on a real Sentinel-2 GeoTIFF and a PNG | demo 01–04; `test_analyze_real.py` | ✅ |
| 2 | Each failure gives its own status and message: invalid file, two files, SAR, change question, empty/unclear query, Ollama unreachable, model output error | demo 05–09, 12; orchestrator tests (output error via the test double) | ✅ |
| 3 | Trace shows validation → interpretation (rule + matched words) → routing (all candidates + reasons) → steps with timings → model info; no reasoning text, image data or paths; saving optional, off by default | demo JSONs; `test_trace_safety.py`; grep check | ✅ |
| 4 | Executor required / optional / skipped behaviour tested | `test_executor_and_gate.py`, preview-failure test | ✅ |
| 5 | Mock used only when explicitly enabled; no silent fallback | router, orchestrator and API mock tests | ✅ |
| 6 | Routing accuracy on ~60 frozen examples, with confusion table, initial score before tuning | §6: 81.7 % initial (untuned); 86.7 % after the review fix (tuned) | ✅ |
| 7 | All earlier fast tests still pass + new tests; real-model tests pass | 197 / 5 passed | ✅ |
| 8 | Docs updated: M3 report, ADRs, orchestration doc, risks, checklist, README | ADR-016–020; 00/04/07/08; README API section | ✅ |
| 9 | M0–M2 behaviour unchanged; nothing downloaded | 94 earlier tests pass unchanged; changes listed in §1 are additive; no downloads | ✅ |
| + | Non-blocking event loop and concurrency-safe model calls (plan adjustment 3) | §7, with sabotage checks | ✅ |

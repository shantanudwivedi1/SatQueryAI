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

## M3

- **ADR-016 · 2026-11-28 · Rule-based interpreter only; no LLM fallback in M3.**
  Why: an LLM call would add 2–20 s per unclear request on the M1, its answers can depend on the seed, and it could silently guess a task type. Unclear requests return `needs_clarification` with a hint. Consequence: wording the rules do not know is not understood (initial accuracy 81.7 %, see M3 report). An LLM fallback can be added behind the same `Interpretation` shape later. Status: accepted (approved in the M3 plan).
- **ADR-017 · 2026-11-28 · `/api/analyze` returns HTTP 200 with a `status` field for every understood outcome; 422 only for malformed requests.**
  Why: consistent with `/api/validate`; the UI can always show the message and the trace. Status: accepted.
- **ADR-018 · 2026-11-28 · Uploads are not stored; traces are returned in every reply, and saving them to disk is optional and OFF by default (`SATQUERY_SAVE_TRACES=1`).**
  Traces contain decisions, validation messages, prompt and timings only: no image data, no server paths, no model reasoning text (only its length). Status: accepted (adjusted at plan approval: saving disabled by default).
- **ADR-019 · 2026-11-28 · Concurrency: async route + worker thread + one-at-a-time inference gate with a bounded queue.**
  `/api/analyze` is `async` and runs all blocking work through `run_in_threadpool`, so the event loop stays free. Model calls are serialised by a process-wide `threading.Lock` (`agent/gate.py`); at most `SATQUERY_MAX_WAITING` (default 2) requests may wait, each for at most `SATQUERY_MODEL_WAIT_S` (default 300 s); beyond that the reply is `model_busy`. Two statuses were added beyond the plan: `model_busy` (needed for this) and `internal_error` (unexpected exceptions, with details kept in server logs). Status: accepted.
- **ADR-020 · 2026-11-28 · Interpretation runs before validation.**
  It needs only the text and file count, so out-of-scope and two-image requests are answered immediately and no pair-validation mode is needed for requests M3 cannot serve. Small change from the plan's step diagram. Status: accepted.

## M4.5

- **ADR-021 · 2026-11-28 · Authentication with server-side sessions, scrypt and SQLite, using only the Python standard library.**
  Passwords: `hashlib.scrypt` (N=2^17, r=8, p=1, per-password salt). Users and sessions: SQLite in `data/auth.db` (gitignored); only a SHA-256 hash of each session token is stored. Session token in an HttpOnly, SameSite=Lax cookie (`Secure` via `SATQUERY_COOKIE_SECURE=1`). Why: no new packages or infrastructure; a server-side session can be revoked on logout, unlike a stateless token kept in the browser. Analysis endpoints require a login; `/api/health` stays public. Known gaps: no rate limiting, no email verification (out of scope). Status: accepted (implemented in `2ac36dd`).

## M5.2

- **ADR-022 · 2026-12-05 · Two-image requests: numbers from the change map, explanations from the model.**
  `change_detect` (has it changed / how much / where) is answered by the classical detector alone, with no model call. `change_describe` adds Qwen3-VL, which gets both images and the map's facts as text; the answer appends the measured line. Why: the 2B model is not trusted for counts or areas (ADR-014, M2 findings), and the detector's numbers are reproducible. Status: accepted.
- **ADR-023 · 2026-12-05 · The orchestrator runs `interpret` as its own first phase, then picks the step list.**
  The single-image and two-image paths have different steps (`prepare` vs `align` + `detect`, and `infer` only when a model is needed), so traces never show a model step that did not run. The single-image steps are unchanged. Status: accepted.
- **ADR-024 · 2026-12-05 · Change detection is a registry entry (`cva-otsu-change`, backend kind `builtin`).**
  The router finds it by capability like any model, so it can be replaced (e.g. by a learned detector) through `configs/registry.toml`. Status: accepted.
- **ADR-025 · 2026-12-05 · Scope change: two images are no longer "unsupported".**
  Two-image requests with change wording are now tasks; without it, the user is asked to rephrase. The M3 routing set's three two-image labels (q43–q45) encode the old scope; the M3 set is kept frozen as-is and its re-run is reported with that note. Status: accepted.

## M5.3

- **ADR-026 · 2026-12-05 · Two-image UI: a mode switch, Before/After slots, and an evidence panel with tabs.**
  Tabs (Before / After / Change map) instead of a swipe slider (simpler; swipe deferred). The evidence panel is labelled "measured, no AI model" and the change map's measured line is shown apart from the model's text, so users can tell measurement from interpretation. A radar notice is added in the UI rather than changing the M1 validator's message. The Vite proxy target is configurable (`SATQUERY_API_TARGET`, default port 8000). Status: accepted.

## Release review (M0–M7)

- **ADR-027 · 2026-12-24 · Uploads are opened only as TIFF, PNG or JPEG, decided from the file's first bytes.**
  GDAL chooses a reader by content, and some formats (e.g. VRT) only point to other files or web addresses. A VRT named `.tif` made the server read its own files. Status: accepted.
- **ADR-028 · 2026-12-24 · Rotated or flipped images are refused for pairs.**
  Alignment assumes north-up grids; two identical rotated images were reported as 48.8 % changed. Refusing is honest; resampling them first could be added later. Status: accepted.

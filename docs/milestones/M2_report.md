# M2 Report — Model registry and VLM adapter

Date: 2026-11-28 · Status: **acceptance criteria met** (§6), after a pre-commit review (§5) that made five corrections.

## 1. What was built

```
configs/registry.toml          model cards: qwen3-vl-2b-ollama (real) and mock-vlm (flagged)
backend/satquery/
  core/config.py               settings from env: SATQUERY_REGISTRY, SATQUERY_ALLOW_MOCKS (off by default)
  registry/card.py             ModelCard + BackendSpec (Pydantic, extra="forbid": typos fail loudly)
  registry/registry.py         load cards, find(capability, modality), get(id) -> adapter (created once), mock policy
  tools/base.py                adapter Protocol; ImageInput / VLMRequest / VLMResponse / Timings; error types
  tools/prompts.py             caption and VQA prompt templates (one place; the prompt is returned with every answer)
  tools/vlm_ollama.py          Qwen3-VL via Ollama /api/chat
  tools/vlm_mock.py            MOCK: "[MOCK] ..." text, is_mock=true, refused unless mocks are allowed
  api/models.py                GET /api/models  (?check=true pings each real model)
```

Dependency change: `httpx` moved from dev to runtime (the adapter uses it). Nothing new installed.

### How the pieces fit
1. The **card** describes a model: capabilities (`vqa_single`, `caption`), accepted modalities (`optical_rgb`, `multispectral`; **not** `sar`), backend (Ollama URL + tag + sampling options), license (verified), `adapted = false`.
2. The **registry** reads the cards and answers "who can caption a multispectral image?" (`find`). It creates each **adapter** once, on first use (`get`).
3. The **adapter** takes a `VLMRequest` (task; images as PNG bytes, each tagged with the *source* modality from validation; question). It returns a `VLMResponse`:

   | Field | Meaning |
   |---|---|
   | `text` | the answer |
   | `prompt` | exact prompt sent |
   | `finish_reason` | `stop` (normal) |
   | `reasoning_chars` | size of the model's private reasoning; **the reasoning text itself is discarded** |
   | `timings` | load / image+prompt processing / generation, token counts |
   | `model_id`, `model_version` | Ollama digest `0635d9d857d4` |
   | `adapted`, `is_mock` | provenance flags |

### What the adapter refuses or reports (never a made-up answer)

| Situation | Result |
|---|---|
| Image modality not on the card (e.g. SAR) or too many images | `UnsupportedInputError`, **before** the model is called |
| Ollama not running / model not pulled | `ModelUnavailableError` with the fix ("Start the Ollama app" / "Run: ollama pull qwen3-vl:2b") |
| Timeout, HTTP error, non-JSON reply | `ModelOutputError` |
| Output limit hit (`finish_reason = length`), whether still reasoning or mid-answer | `ModelOutputError`; a cut-off answer is not returned as complete |
| Empty answer, or only `<think>` reasoning in the answer text | `ModelOutputError` |
| Reasoning leaked into the answer text between `<think>` tags | stripped; only the answer remains |

### Mock policy
`find()` hides the mock and `get()` refuses it unless `SATQUERY_ALLOW_MOCKS=1`. Its output starts with `[MOCK]` and has `is_mock: true`; it applies the same input rules as the real adapter. `/api/models` lists it as `usable: false`.

### API scope
M2 adds only `GET /api/models`. **There is no VQA or caption HTTP endpoint yet, by design.** Those are reached through the orchestrator's `/api/analyze` in M3, which validates inputs first. In M2 the VLM is used from Python (tests and scripts).

## 2. Tests

Fast suite: **94 passed** (M1: 52 → M2: 94). Real-model suite (`uv run pytest -m vlm`): **2 passed**.

| File | Covers |
|---|---|
| `tests/unit/test_registry.py` (18) | Project `registry.toml` valid; mocks hidden/refused by default; real before mock; SAR not claimed by the VLM; adapter reuse; card typos, `adapted` without a record, Ollama without a tag, duplicate ids, broken TOML; mock output flagged; mock rejects SAR; VQA needs a question |
| `tests/unit/test_vlm_ollama.py` (22) | Using a **fake Ollama server** (httpx.MockTransport) to test our code. **Availability:** digest; not pulled; not running; non-JSON reply; checked once across 3 calls. **Request/response:** exact request body; parsing. **Private reasoning never returned** (not in the serialised response); `<think>` stripping (5 cases). **Failures:** reasoning-only reply; ran out while reasoning; cut-off answer; HTTP 500; non-JSON; timeout. **Input rules:** too many images; SAR rejected without calling Ollama; modality required |
| `tests/integration/test_models_api.py` (2) | `/api/models` lists both cards; mock unusable unless allowed |
| `tests/integration/test_vlm_real.py` (2, marker `vlm`) | **Real model**: caption of a real Sentinel-2 image (≥15 words, >500 image tokens, reasoning size recorded); "large water body?" → yes |

## 3. Real-model smoke test (5 images × caption + question)

Script: `scripts/m2_vlm_smoke.py`. Results: `results/m2_smoke/results.json` (answers, timings and reasoning sizes; no reasoning text). Expected answers were written into the script before the first run. GeoTIFFs are rendered to true colour by `geo.render`.

| Image | Question | Expected | Answer | Caption assessment |
|---|---|---|---|---|
| S2 PNG, city + lake | Large water body? | yes | **Yes** ✅ | Correct: lake, dense city, airport with runway at the top (Begumpet is in this 10 km crop) |
| S2 PNG, peri-urban | Mainly urban or agricultural? | agricultural | **Agricultural** ✅ | Mostly correct; "urban and industrial development" overstates villages + one industrial site |
| S2 GeoTIFF, lake (5 km crop) | Airport runway visible? | no | **No** ✅ ⚠️ | Correct, no runway invented. ⚠️ Seed-dependent: seeds 0/1/2 gave No / **Yes** / No |
| S2 GeoTIFF, peri-urban 2019 | River or stream visible? | yes | **Yes** ✅ | Plausible |
| S1 SAR | Water body? | rejected | **Rejected before the model** ✅ | Pre-review run (adapter did not yet check modality): the VLM read the false colour as natural colour and called the lake a "human-made structure". That is why SAR is now refused at the adapter as well as by the registry |

**Repeatability:** the post-review rerun gave word-for-word the same answers and captions as the pre-review run (seed 0). Different seeds can still differ on uncertain questions (row 3).

**Timing (post-review run, 8 calls):** caption median 17.0 s (15.1–23.9 s); follow-up question median 2.1 s (1.3–18.5 s; the 18.5 s case is the runway question, with ~2,500 characters of reasoning). Image tokens: 1,075 (PNG) / 1,107 (rendered GeoTIFF).

## 4. Findings during M2

1. **Temperature 0 broke the Thinking model (fixed, ADR-014).** With greedy decoding it repeated the same two sentences (~18 and ~16 times) until it hit the 2,048-token cap and returned no answer. The adapter reported this as an error. The model's packaged sampling defaults (temperature 1, top_p 0.95, top_k 20) with a fixed seed stopped the loops in all retries.
2. **The cost: seed-dependence on uncertain questions** (runway: No/Yes/No). Each seed is repeatable. M6 will measure how often answers flip; majority voting (~3× time) is the fallback option, not built.
3. **The VLM misreads SAR.** It is now refused in two places: the registry (card modalities) and the adapter (per-image modality check).

## 5. Pre-commit review (2026-11-28)

| # | Check | Outcome | Change made |
|---|---|---|---|
| 1 | Private reasoning not exposed, stored or returned | **Was exposed:** `VLMResponse.thinking` returned the full text (results files stored only its length; one report line quoted it) | Field replaced by `reasoning_chars`; text discarded in the adapter; `<think>` text stripped from answers; quote removed from this report; test asserts the text never appears in a serialised response |
| 2 | No unnecessary reloads | OK: one adapter per model (registry cache); availability checked once; Ollama `load_duration` ≤ 0.09 s after the first call (4.6 s cold) | Added a test: 3 calls → 1 availability check, 3 model calls |
| 3 | Memory / swap | **No leak found** (15 repeated calls, `results/m2_smoke/memory_check.json`): our Python process 14–29 MB with no trend; Ollama `llama-server` steady at 2.62–2.69 GB. Swap jumped **once**, 6.7 → 9.1 GB, when the model loaded, then grew only 57 MB over 14 calls. The adapter keeps no images or responses. The limitation is structural: a 2.6 GB model on an 8 GB Mac with other apps open (Claude, Mail, ChatGPT, WhatsApp, VS Code were running) | `scripts/m2_memory_check.py` added; limitation documented |
| 4 | Endpoints, schemas, failure handling | Only `GET /api/models` exists (VQA/caption endpoints come with M3's `/api/analyze`, as planned). Gaps found: non-JSON replies crashed with a raw error; a cut-off answer (`length` with partial text) was returned as complete | Non-JSON → `ModelUnavailableError` / `ModelOutputError`; any `length` finish → `ModelOutputError`; timeout test added |
| 5 | No fabricated answers on errors | OK after fix 4: every failure path raises a typed error; no default or fallback text exists; the mock is flagged and refused unless allowed | — |
| 6 | Radar handling | Registry: OK (`find(..., "sar")` → none). **Adapter: gap.** A caller could send a SAR render directly (the smoke test did) | `ImageInput.modality` is now required; adapter and mock refuse modalities not on the card, before calling the model |
| 7 | Tests | 94 fast passed; 2 real-model passed; smoke rerun (SAR rejected, optical answers identical) | — |
| 8 | Git contents | Pending changes: 29 text files (largest `uv.lock`, 40 KB). No `.tif/.png`, weights, `data/`, `.venv`, `node_modules` or secrets; `data/`, previews, `.venv`, `node_modules` confirmed ignored. Existing commits: no tokens or data files | — |

## 6. Acceptance criteria (07_milestones.md)

| Criterion | Result |
|---|---|
| Registry loads; mock rejected when `allow_mocks=false` | ✅ unit tests |
| Real model on 5 real images, 1 caption + 1 question each, saved with model name, version, latency | ✅ `results/m2_smoke/results.json` (4 optical images answered; the SAR image is refused by design) |
| Answers read and judged honestly | ✅ §3, including seed-dependence and the SAR misreading |
| Median latency recorded | ✅ caption 17.0 s; follow-up 2.1 s (post-review run) |

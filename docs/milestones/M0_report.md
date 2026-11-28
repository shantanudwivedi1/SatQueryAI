# M0 Report — Project skeleton and model check

Date: 2026-11-28 · Machine: MacBook Air M1, 8 GB RAM · Status: **acceptance criteria met** (see §5), with open findings in §4.

## 1. What was built

| Part | What | Verified by |
|---|---|---|
| Git | Repository on branch `main`, `.gitignore` (data, weights, caches, secrets excluded) | `git status` |
| Backend | `backend/`: Python 3.12.16 (native arm64) via `uv`; FastAPI app with `GET /api/health`; deps: fastapi, uvicorn; dev deps: pytest, httpx, ruff | 2 tests pass; ruff clean; `curl` returns JSON; unknown route gives 404 |
| Frontend | `frontend/`: Vite + React 19 + TypeScript + Tailwind 4 + shadcn/ui (button, card, badge); dev proxy `/api` → `:8000` | `npm run build` passes; page shows live health data; shows "unreachable" + real HTTP error when backend is stopped |
| Dev servers | `.claude/launch.json` with `backend` (8000) and `frontend` (5173) | Both started and talked to each other |
| Model runtime | Ollama 0.40.19 (signed, notarized, universal binary) in `/Applications`; uses the M1 GPU through Metal (5.3 GiB usable) | `ollama ps`: 100 % GPU |
| Model | `qwen3-vl:2b`: 2.1 B params, Q4_K_M, 1.9 GB on disk, **Apache-2.0 (license text bundled with the model, read)** | `ollama show` |
| Test data | Two real Sentinel-2 L2A true-colour crops over Hyderabad (1024×1024 px, 10 m), fetched by `scripts/m0_fetch_sentinel2_sample.py` from AWS Earth Search; provenance JSON next to each PNG (scenes S2B_43QHV_20251213, S2C_43QHV_20251228, cloud < 0.001 %) | Images inspected by eye |
| Model test | `scripts/m0_vlm_smoke_test.py`: 11 requests, raw results in `results/m0/vlm_smoke.json` | This report |

## 2. Environment findings

- Homebrew, Node and Git on this Mac are **Intel (x86_64) builds running under Rosetta**. They work, but are slower than native. We installed `uv`, Python and Ollama as native arm64 on purpose, because an Intel Ollama would not use the GPU. Migrating Node/Homebrew to native is optional and not needed now.
- Free disk after M0: **~19 GB** (not the ~200 GB the drive size suggests). This is now the binding constraint for datasets.
- The editable-install file `.venv/.../_editable_impl_satquery.pth` got the macOS **hidden** flag, and Python 3.12 skips hidden `.pth` files, so `import satquery` broke in tests. Fixed by setting pytest `pythonpath = ["."]`. If `uv run python -c "import satquery"` ever fails outside tests, this is the cause.
- `npm`'s new "allow-scripts" check reported held-back install scripts; none were needed (build works).
- Starlette warns that its test client wants a newer HTTP client package. We kept the well-known `httpx` and did not install a package suggested only by the warning text. Harmless for now; revisit when FastAPI/Starlette document the change.

## 3. Model performance (measured, 11 requests, temperature 0)

Backend, frontend, browser and the Claude app were running at the same time, as they will be in a real demo.

| Measurement | Value |
|---|---|
| Cold start (model load into memory) | 5.0 s, first request only; unloads after 5 min idle |
| Encoding one new image | 5.8–7.3 s (~1,050 image tokens) |
| Follow-up question on the **same** image | 0.09 s prompt processing (Ollama reuses the cached image) |
| Text generation speed | 34–42 tokens/s (steady) |
| Wall time, new image + caption | 12.5–29.3 s (median ≈ 15 s) |
| Wall time, follow-up short question | 1.4–8.4 s |
| Two images in one request | Works: 2,092 prompt tokens, 8.6 s, correct answer |
| Model process memory (`llama-server`) | ≈ 2.6–2.9 GB resident; `ollama ps` reports 2.2 GB, context 4,096 |
| System swap | 4.5 GB used **before** the test → 7.6–7.8 GB after; 15 % memory free |

## 4. Findings and limitations

1. **The `qwen3-vl:2b` tag is the *Thinking* variant, and `think: false` is ignored.**
   The model always writes hidden reasoning (≈ 40–600 tokens) before its answer.
   Example: the answer "urban" cost 314 output tokens and 8–10 s. This
   causes most of the latency, and it also swallowed the "give one short reason"
   part of the VQA prompt (the reason ended up in the hidden thinking).
   Ollama separates it into a `thinking` field, so it does not leak into answers.
   **Candidate fix (not done):** the *Instruct* variant `qwen3-vl:2b-instruct`, which
   is the model the plan named (Qwen3-VL-2B-Instruct). Same family and size; it
   costs another 1.9 GB download. It needs a side-by-side comparison before switching.
2. **Downscaling images does not reduce cost.** Prompt tokens were 1,058 at
   1024, 768 and 512 px, so Ollama resizes to a fixed token budget itself. The
   planned "max side 768 px" setting only matters for upload size, not speed.
3. **Memory pressure is real.** The Mac was already swapping before the
   model loaded. It still ran at 100 % GPU with steady speed, but demos
   should close other apps. Training (M8) and the VLM must not run together.
4. **Quality on 2 images (anecdotal, not an evaluation)**, judged against
   what we can see in the images:

   | Image | Correct | Wrong / overstated |
   |---|---|---|
   | City + lake | Large central lake; dense urban; airport with runway at the top (real: Begumpet airport); green spaces; "urban" as dominant cover; water = yes | Nothing clearly wrong |
   | Peri-urban | Agricultural fields dominate; rivers and ponds; water = yes; "Agricultural" as dominant cover | At 1024 px it invented an "airport or military facility with runway patterns" in the centre (it is an industrial compound). "Dense clusters of buildings" overstates small villages |
   | Two-image | "first" (the lake image) | — |

   The 2B model can hallucinate structures. This supports the plan's rule that
   numbers and measurements should come from tools, not from the VLM.

## 5. Acceptance criteria

| Criterion | Result |
|---|---|
| Backend starts successfully | ✅ uvicorn on :8000 |
| Health endpoint returns a valid response | ✅ JSON validated by Pydantic; test checks the timestamp format |
| Backend tests pass | ✅ 2/2 |
| Frontend builds and runs | ✅ `npm run build`; dev server on :5173 |
| Frontend displays the actual backend status | ✅ live data; real error shown when the backend is down |
| Qwen3-VL-2B analyses a real satellite image | ✅ Sentinel-2 crops; captions and VQA saved verbatim |
| Actual model performance documented | ✅ §3–§4 |

## 6. Effect on the plan
- Risk "Ollama multi-image may not work" (R3 in the risk table): **resolved**, it works.
- Risk "VLM too slow/heavy on 8 GB": **partly resolved**. It runs on GPU at ~40 tok/s, but thinking overhead and swap remain.
- Decision (2026-11-28, by the user): **keep the Thinking variant** `qwen3-vl:2b`. Recorded as ADR-013 in [DECISIONS.md](../DECISIONS.md), with its consequences for M2.

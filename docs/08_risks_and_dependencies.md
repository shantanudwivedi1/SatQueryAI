# Dependencies, Risks and Fallbacks (revision 2 — MVP)

## 1. Dependencies (all free)

Backend: Python **3.12** via `uv` (the installed 3.13 has weaker wheel support
for rasterio/PyTorch), FastAPI, Pydantic v2, uvicorn, rasterio, numpy,
python-multipart (uploads), httpx (Ollama calls), pytest, ruff. Otsu, clean-up and
filters are our own NumPy/rasterio code. M8 (planned, not installed): PyTorch +
torchvision (MPS), `datasets` (HF streaming).
Model runtime: **Ollama** (free, MIT), model tag `qwen3-vl:2b`.
Frontend: Node 24, React, TypeScript, Vite, Tailwind, shadcn/ui.
Not needed in the MVP: GDAL CLI, MMSegmentation, MapLibre, any cloud account.

## 2. Risks

| # | Risk | Likelihood | Impact | Mitigation / fallback |
|---|---|---|---|---|
| 1 | Qwen3-VL-2B is too slow or too memory-hungry on the 8 GB M1 | **Measured in M0:** runs on GPU at ~40 tok/s, ~2.6 GB; ~15 s for a new image + caption; the Mac swaps | Medium | Compare the Instruct variant (no hidden thinking); close other apps in demos; college GPU as speed-up. Downscaling does not help (fixed token budget) |
| 1c | Swap pressure on 8 GB | **Measured in M2 review:** loading the model (2.6 GB) pushed swap from 6.7 to 9.1 GB once; no leak afterwards (+57 MB over 14 calls) | Medium | Close other apps for demos; unload the model before M8 training; state conditions with every timing |
| 1b | Thinking variant ignores `think: false` | Confirmed in M0; variant kept (ADR-013) | Medium | Adapter returns only the answer, discards the reasoning text and logs its length; switch to `qwen3-vl:2b-instruct` if M6 shows latency or accuracy problems |
| 2b | Greedy decoding makes the Thinking model loop (no answer) | **Confirmed in M2, fixed** (ADR-014) | — | Packaged sampling defaults + fixed seed; token cap + explicit error stay as a safety net |
| 2c | Answers flip between seeds on uncertain questions | Confirmed in M2 (1 of 5 questions) | Medium | M6 measures the flip rate; majority voting as the fallback |
| 2d | VLM misreads SAR false colour | Confirmed in M2 | Medium | Card excludes `sar`; SAR goes to SAR tools (M7) |
| 2 | 2B model gives weak answers (counting, fine detail) | High | Medium | Numeric answers come from tools where possible (change %, areas); M6 measures it; the UI shows "zero-shot general model" |
| 3b | Interpreter misroutes requests | **Measured in M3:** 81.7 % on the frozen set (11/60 wrong): 6 safe (asked to rephrase), 5 unsafe, of which 3 sent out-of-scope requests (hectares, implicit change, VV polarisation) to the VLM as questions | Medium | **Review fix:** the 3 serious misroutes fixed (tuned 86.7 %, no unsupported→VQA left on the set); caveat on every VLM answer; held-out examples from someone else; other change wording (e.g. "new roads") still open |
| 3c | Concurrent requests on 8 GB | Mitigated in M3 (ADR-019) | Medium | One model call at a time, queue of 2, 300 s wait limit, `model_busy` beyond that; event loop never blocked (tested, incl. a sabotage check) |
| 3d | Traces leak private data | Mitigated in M3 (ADR-018) | Medium | No image data, paths or reasoning text in traces (tested); saving off by default |
| 3g | VLM change descriptions echo the detector facts given in the prompt and miss seasonal change (M5.2, real pair) | Observed | Medium | Numbers always from the map; seasonal caveat from rules; describe answers labelled zero-shot; possible later test without positions in the prompt |
| 3e | Auth: no login rate limiting; `Secure` cookie off by default | Known (M4.5) | Medium if deployed publicly | Add rate limiting and set `SATQUERY_COOKIE_SECURE=1` behind HTTPS before any public deployment |
| 3f | M1/M3 demo scripts called the API without logging in (401 since M4.5) | **Fixed** (release review) | Low | They take a session cookie from `SATQUERY_SESSION`; saved results unaffected |
| 3h | Uploads: no size limit while receiving (500 MB is checked after the file is on disk) | Known | Medium if deployed publicly | Limit the request size in the reverse proxy |
| 3 | Ollama multi-image input does not work for this model | **Resolved in M0: works** | — | Tile before/after crops into one image; describe each date separately and compare in the integrator |
| 4 | Classical change detection flags lighting/seasonal differences | High | Medium | Histogram matching first; minimum region size; shown as a known limitation with an example |
| 5 | GFM-Bench BigEarthNet unusable (license, size, missing S1) | Medium | High for M8 | Check in a spike before M7. Fallbacks: a few BigEarthNet v2 tiles; GEO-Bench m-bigearthnet (S2 only; the fusion study would then use separately paired S1) |
| 6 | Dataset licenses unclear (RSVQA, CDVQA, BigEarthNet) | Medium | Medium | Read each before download; research/eval use only; no redistribution of data in the repo |
| 7 | Official PS text differs from the brief | Medium | High | Get it (Q1) and re-check the checklist |
| 8 | College GPU never appears | Medium | Low | Nothing in the MVP depends on it |
| 9 | 256 GB SSD fills up | Low | Medium | < 20 GB budget; subsets only; `data/` cleanup script |
| 10 | Scope creep | High | High | Deferred list in 07_milestones.md; nothing gets added before M8 is done |
| 11 | Python 3.12 vs 3.13 confusion | Low | Low | `uv` pins 3.12 per project; documented in README |

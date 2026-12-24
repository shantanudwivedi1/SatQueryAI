# System Architecture (revision 2 — MVP)

> Updated 2026-12-24 to the code as built in M0–M7. Parts marked *(M8, not built)* are plans.

## 1. Shape of the system

A **modular monolith** that runs entirely on the laptop:

```
 Browser ── React + TS + Vite + Tailwind + shadcn/ui
   │  REST/JSON; pictures come back inside the reply as base64 PNG
   ▼
 FastAPI backend (one Python process)
   api/         routes + request/response schemas
   auth/        users, password hashes, sessions (SQLite)
   validation/  single image + pair checks → ValidationResponse
   geo/         read, align, render previews, SAR dB
   agent/       interpreter → router → step lists → executor, trace
   registry/    model cards (configs/registry.toml) + adapter loading
   tools/       vlm_ollama (Qwen3-VL), change (CVA + Otsu),
                optical_sar (NDWI, NDVI, Lee filter, radar water limit);
                each tool also draws its own map (PNG)
   evaluation/  subset loaders, answer reading, metrics, runner, report
   core/        settings, shared Pydantic schemas
   │ HTTP to localhost:11434
   ▼
 Ollama (separate local program, runs Qwen3-VL-2B)

 training/  (M8, not built) standalone script, Mac MPS or college GPU
```

Ollama is a separate program, but it is not infrastructure we build: it is a
free local model server we install. Pointing the adapter at another machine's
Ollama (e.g. the college GPU) is a config change. The separate "remote GPU
worker" from revision 1 is removed.

## 2. Request lifecycle
Upload → **interpret** (words, number of files, sensor types) → pick a fixed list of steps →
**validate** → **route** (registry) → prepare or align → run the tool and/or the model →
**integrate** (answer, evidence, caveats). Every step is recorded in the trace. Uploads are deleted
when the request ends.

## 3. Task types and steps

| Task type | Inputs | Plan | Milestone |
|---|---|---|---|
| `vqa_single` | 1 optical image | preprocess → VLM VQA | M3 |
| `caption` | 1 optical image | preprocess → VLM caption | M3 |
| `change_detect` | 2 dates | align → histogram match → CVA+Otsu → regions → answer from the map, no VLM | M5 |
| `change_describe` | 2 dates | the same, then the VLM describes both whole images, given the map's facts → integrate | M5 |
| `cross_modal` | optical + SAR | align → NDVI/NDWI + SAR water mask → agreement map (+ fused classifier after M8) → integrate (answer built from the measured maps; no VLM, because it misreads radar, decided for M7.2) | M7, M8 |
| `unsupported` | anything else, incl. a single SAR image | none: clear message | M3 |

## 4. Design rules (kept from revision 1)
- Typed contracts (Pydantic) at every module boundary.
- No hidden fallback: failures appear in the trace and the answer.
- Provenance on every output: `tool_id, version, adapted, is_mock`.
- Lazy loading; only one heavy model in memory at a time.

## 5. Repository layout

```
backend/satquery/{api,auth,validation,geo,agent,registry,tools,evaluation,core}
backend/tests/{unit,integration}
frontend/
scripts/           # demos, sample fetching, evaluation runs
configs/           # registry.toml
eval/subsets/      # frozen benchmark question IDs
data/              # gitignored: samples, login database, optional traces
results/           # run outputs (small JSON kept, large files ignored)
docs/
```

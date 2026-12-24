# System Architecture (revision 2 — MVP)

## 1. Shape of the system

A **modular monolith** that runs entirely on the laptop:

```
 Browser ── React + TS + Vite + Tailwind + shadcn/ui
   │  REST/JSON + image URLs
   ▼
 FastAPI backend (one Python process)
   api/         routes + request/response schemas
   validation/  single image + pair checks → ValidationReport
   geo/         read, align, normalise, render previews, SAR dB
   agent/       interpreter → planner → executor → integrator, trace
   registry/    model cards (YAML) + adapter loading
   tools/       vlm (Ollama adapter), change (CVA+Otsu),
                optical (NDVI/NDWI), sar (Lee, water mask),
                fusion (fine-tuned ResNet-18, from M8)
   evidence/    overlays → PNG (+ GeoJSON when a CRS exists)
   eval/        subset loaders, metrics, runner, report
   core/        config, logging, Pydantic schemas
   │ HTTP to localhost:11434
   ▼
 Ollama (separate local program, runs Qwen3-VL-2B)

 training/  standalone script for M8 (Mac MPS or college GPU)
```

Ollama is a separate program, but it is not infrastructure we build: it is a
free local model server we install. Pointing the adapter at another machine's
Ollama (e.g. the college GPU) is a config change. The separate "remote GPU
worker" from revision 1 is removed.

## 2. Request lifecycle (unchanged)
Upload → **validate** → **interpret** (TaskSpec) → **plan** (ordered steps from
registry) → **execute** (trace each step) → **integrate** (answer + evidence +
caveats) → render evidence → return answer, evidence URLs, trace.

## 3. Task types and plans (MVP)

| Task type | Inputs | Plan | Milestone |
|---|---|---|---|
| `vqa_single` | 1 optical image | preprocess → VLM VQA | M3 |
| `caption` | 1 optical image | preprocess → VLM caption | M3 |
| `change_describe` | 2 dates | align → histogram match → CVA+Otsu → regions → VLM description of top region crops → integrate | M5 |
| `change_vqa` | 2 dates + question | same + VLM answers using the change statistics as context; numeric questions answered from the map | M5 |
| `cross_modal` | optical + SAR | align → NDVI/NDWI + SAR water mask → agreement map (+ fused classifier after M8) → integrate (answer built from the measured maps; no VLM, because it misreads radar, decided for M7.2) | M7, M8 |
| `sar_single` | 1 SAR | dB + Lee + water mask → integrate (VLM only with a caveat) | M7 |
| `unsupported` | anything else | none: clear message | M3 |

## 4. Design rules (kept from revision 1)
- Typed contracts (Pydantic) at every module boundary.
- No hidden fallback: failures appear in the trace and the answer.
- Provenance on every output: `tool_id, version, adapted, is_mock`.
- Lazy loading; only one heavy model in memory at a time.

## 5. Repository layout

```
backend/satquery/{api,validation,geo,agent,registry,tools,evidence,eval,core}
backend/tests/{unit,integration}
frontend/
training/          # M8 only
configs/           # registry.toml, app settings, eval configs
data/              # gitignored
results/           # run outputs (small JSON kept, large files ignored)
docs/
```

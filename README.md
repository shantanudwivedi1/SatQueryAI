# SatQuery AI

An agentic vision-language assistant for multimodal remote-sensing analysis
(ISRO Smart India Hackathon, Problem Statement 26167).

> **Status (2026-12-24): working MVP core with two-image change analysis, now benchmarked.**
> Done: M0–M4 (validation, model registry, agentic orchestrator with
> `POST /api/analyze`, web UI), M4.5 (sign-up/login) and M5 (two-image change
> analysis: classical change detector, backend wiring, web UI, verification;
> see [M5.4 report](docs/milestones/M5.4_report.md)). Demo on 3 real CDVQA pairs:
> runs end to end, but the classical detector agrees poorly with expert labels
> (IoU 0.19–0.34). M6 (small zero-shot benchmark subsets) is also done, and the
> results are weak: RSVQA-LR 50.7 % (n=300), VRSBench VQA 66.5 % (n=200), CDVQA
> 8.3 % for the full pipeline against 26.7 % for the model alone (n=300). Always
> giving the most common answer would score 56.7 %, 58.5 % and 47.3 %. See the
> [evaluation report](results/EVALUATION_REPORT.md). M7 (optical + radar) works in the
> web UI: it measures water and vegetation per sensor and shows where they agree. On two real
> pairs the water maps overlap 0.92 (calm lake) and 0.68 (river in the monsoon); this is agreement,
> not accuracy, and the radar vegetation map is experimental and weak
> ([M7.4 report](docs/milestones/M7.4_report.md)). Next: M8 (remote-sensing fine-tuning). Runs entirely on a MacBook Air M1 (8 GB) at
> zero cost. Plan: [docs/07_milestones.md](docs/07_milestones.md). Honest
> status of every requirement:
> [docs/00_compliance_checklist.md](docs/00_compliance_checklist.md).
>
> Plain statement of what is and isn't adapted: the vision-language model
> (Qwen3-VL-2B) is a general model used **zero-shot**. The planned
> remote-sensing adaptation is a **ResNet-18 optical+SAR classifier fine-tuned on
> a BigEarthNet subset** (milestone M8, not built yet).
>
> No trained model and no full-benchmark score is claimed. Measured results
> (benchmark subsets, latency, routing accuracy, change-detector tests) are logged under `results/` and in
> the milestone reports.

## What it will do

A user uploads one image, two images taken at different times, or an
optical + SAR pair, and asks a question in plain language. The system:

1. Validates the inputs (format, CRS, bands, co-registration).
2. Works out what kind of task the question is.
3. Picks the specialist models and tools that fit.
4. Runs them in a structured plan.
5. Combines the results into an answer with visual evidence (boxes, masks,
   change maps).
6. Shows the full execution trace.

## Running it (development)

One-time tools: `uv` (Python manager, installed in `~/.local/bin`), Node 24,
Ollama (`/Applications/Ollama.app`).

Backend (terminal 1):

```bash
cd backend && uv sync && uv run uvicorn satquery.main:app --reload --port 8000
```

Frontend (terminal 2), then open http://localhost:5173, **create an account** (Sign up), then either upload one image and ask a question, or switch to **Two images (change)**, choose a Before and an After image of the same area, and ask e.g. “What changed?”. If port 8000 is taken, run the backend on another port and start the frontend with `SATQUERY_API_TARGET=http://127.0.0.1:8001 npm run dev`.
The frontend calls the backend through the Vite proxy; set `VITE_API_BASE` in
`frontend/.env.local` only if the backend runs elsewhere (it would then need CORS):

```bash
cd frontend && npm install && npm run dev
```

Tests and checks:

```bash
cd backend && uv run pytest && uv run ruff check .
```

```bash
cd frontend && npm run build && npm run lint
```

Model server: start the Ollama app (menu-bar icon). Check it with:

```bash
curl http://127.0.0.1:11434/api/version
```

## API (backend, port 8000)

| Route | What it does |
|---|---|
| `GET /api/health` | Backend is up |
| `POST /api/validate` | Check 1–2 images (form: `files`, `mode`, `benchmark_mode`, `modality_1/2`) |
| `GET /api/models` | Model registry (`?check=true` pings the real models) |
| `POST /api/auth/register`, `/login`, `/logout`, `GET /api/auth/me` | Accounts and sessions (HttpOnly cookie). **All routes below except `/api/health` need a login.** |
| `POST /api/analyze` | **Two images (M5.2):** change questions: “Has anything changed? / How much? / Where?” are answered from the change map; “What changed?” adds the model's explanation; the reply carries `evidence` (dates, % changed, regions, change-map PNG). **One image:** ask a question or request a description (form: `files`, `query`, `task` = auto/vqa/caption, `benchmark_mode`, `modality_1`, `include_preview`). Returns status, answer, model, caveats and a trace |

Example:

```bash
curl -F files=@data/samples/m1/s2_hyd_lake_2025-12-13.tif -F "query=Is there a large water body?" http://127.0.0.1:8000/api/analyze
```

Note: `curl` calls to protected routes need a session cookie (log in with `curl -c cookies.txt` first, then pass `-b cookies.txt`).

Optional settings (environment variables): `SATQUERY_AUTH_DB` (default `data/auth.db`), `SATQUERY_SESSION_DAYS` (default 7), `SATQUERY_COOKIE_SECURE=1` for HTTPS; `SATQUERY_SAVE_TRACES=1` saves
traces to `data/traces/` (off by default); `SATQUERY_MAX_WAITING`,
`SATQUERY_MODEL_WAIT_S` control the model queue; `SATQUERY_ALLOW_MOCKS=1`
enables the mock model (UI development only).

## Documentation map

| File | What it covers |
|---|---|
| [docs/00_compliance_checklist.md](docs/00_compliance_checklist.md) | Every mandatory requirement, mapped to the component and evidence that satisfies it |
| [docs/01_architecture.md](docs/01_architecture.md) | System architecture and module boundaries |
| [docs/02_models_and_licenses.md](docs/02_models_and_licenses.md) | Candidate models and datasets, licenses, hardware fit, alternatives |
| [docs/03_input_pipeline.md](docs/03_input_pipeline.md) | Input validation and geospatial preprocessing |
| [docs/04_orchestration_and_registry.md](docs/04_orchestration_and_registry.md) | Model registry, adapter interface, planner, executor, trace |
| [docs/05_evaluation_plan.md](docs/05_evaluation_plan.md) | VRSBench, RSVQA, CDVQA, BigEarthNet, orchestrator evaluation |
| [docs/06_frontend_ux.md](docs/06_frontend_ux.md) | User experience and screen design |
| [docs/07_milestones.md](docs/07_milestones.md) | Milestone plan with exit criteria |
| [docs/08_risks_and_dependencies.md](docs/08_risks_and_dependencies.md) | Dependencies, risks, fallbacks |
| [docs/09_cloud_gpu_plan.md](docs/09_cloud_gpu_plan.md) | What runs locally vs. on a cloud GPU |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Architecture decision log |
| [docs/milestones/](docs/milestones/) | One report per finished milestone (what was built, tests, measured results, findings) |
| [docs/OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md) | Things that need an answer before or during build |

## Honesty rules (project-wide)

- A model is called "fine-tuned" only if we trained it and can point to the
  training config, run log and checkpoint.
- Every reported score links to the run that produced it (config, commit,
  data split, sample count).
- Mocks exist only for UI development. They are flagged `is_mock=True`, shown
  with a visible "MOCK" badge, and the evaluation runner refuses to use them.

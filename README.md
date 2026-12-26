# SatQuery AI

Ask questions about satellite images in plain English, and see the evidence behind each answer.

Built for ISRO Smart India Hackathon problem statement 26167. It runs entirely on one laptop (developed on a
MacBook Air M1 with 8 GB RAM), with no paid service and no image leaving the machine.

> **Status (24 December 2026): working prototype, milestones M0–M7 done.** No model has been trained for this project:
> the language model is a general one, used as it is. Benchmark results are [weak](#results), and are reported in full.

## The problem

Satellite images hold answers to everyday questions: *Is there water here? What changed since 2019?* Getting them
usually takes specialist software and training. General AI models accept the questions, but they often invent numbers, and
the small one used here misreads radar images.

SatQuery AI separates the two jobs. **Measuring tools** produce areas, percentages and maps. A **language model**
describes what is visible. The app picks which one to use, says so, and shows every step.

## What it can do

| Mode | You upload | You can ask | Who answers |
|---|---|---|---|
| **One image** | One optical image | “Is there a large water body?”, “Describe this image” | Language model (Qwen3-VL-2B) |
| **Two dates** | Two optical images of the same place | “Has anything changed?”, “How much changed?” | Change detector; no AI model |
| | | “What changed?” | Change detector, then the language model describes it |
| **Optical + radar** | One optical and one radar image of the same place | “Is there water?”, “How much vegetation is there?”, “Compare the two sensors” | Water and vegetation maps; no AI model |

It refuses, with a reason, what it cannot do: object boxes, areas from a single image, change between two different sensors, a
radar image on its own. Unclear questions get a request to rephrase, not a guess.

## How it works

```mermaid
flowchart TD
    U[Browser: images + question] --> A[FastAPI backend, login required]
    A --> I[Interpret: written rules, no AI]
    I -->|unclear or not possible| R[Explain why, stop]
    I --> V[Validate: format, bands, overlap, dates]
    V -->|unusable| R
    V --> T[Route: choose a tool or model from the registry]
    T --> M1[Qwen3-VL-2B through Ollama]
    T --> M2[Change detector: CVA + Otsu]
    T --> M3[Optical + radar maps: NDWI, NDVI, radar limits]
    M2 -->|What changed?| M1
    M1 --> G[Answer + maps + caveats + trace]
    M2 --> G
    M3 --> G
    G --> U
```

- **No silent fallback.** If the chosen tool or model fails, the request fails and says why.
- **Areas and percentages come from tools.** Counts (“How many roads?”) still come from the language model, and are
  usually wrong: 7 of 75 right in the RSVQA-LR test.
- **Private by default.** Uploads are deleted after each request, and traces are not saved unless you switch that on.

## Set it up

You need:

| Tool | Version | Needed for |
|---|---|---|
| Git | any recent | getting the code |
| [uv](https://docs.astral.sh/uv/) | recent (tested with 0.13) | backend; it installs Python 3.12 itself |
| [Node.js](https://nodejs.org) | 22.13 or newer (tested with 24) | web interface |
| [Ollama](https://ollama.com) | recent (tested with 0.40) | the language model |

Tested on macOS (Apple Silicon) only. Allow about 3 GB of disk space, most of it for the model.

**1. Get the code**

```bash
git clone https://github.com/shantanudwivedi1/SatQueryAI.git && cd SatQueryAI
```

**2. Get the language model** (1.9 GB, once). Start the Ollama app first.

```bash
ollama pull qwen3-vl:2b
```

Without it, “How much changed?” and all optical + radar questions still work; other questions report that the model is
unavailable.

**3. Start the backend** (first terminal)

```bash
cd backend && uv sync && uv run uvicorn satquery.main:app --port 8000
```

**4. Start the web interface** (second terminal, from the project folder)

```bash
cd frontend && npm ci && npm run dev
```

**5. Open http://localhost:5173** and create an account. It exists only on your computer, in `data/auth.db`.

If port 8000 is taken, start the backend with `--port 8001` and the web interface with
`SATQUERY_API_TARGET=http://127.0.0.1:8001 npm run dev`.

## Get sample images

No images are included. This command fetches four small crops around Hyderabad (about 7 MB) into `data/samples/m1/`, from free
public archives; no account is needed:

```bash
uv run --project backend python scripts/m1_fetch_real_samples.py
```

| File | What it is |
|---|---|
| `s2_hyd_lake_2025-12-13.tif` | Optical (Sentinel-2): Hussain Sagar lake and city |
| `s1_hyd_lake_2026-01-11.tif` | Radar (Sentinel-1), same place, 29 days later |
| `s2_periurban_2019-03-30.tif` | Optical: edge of the city, 2019 |
| `s2_periurban_2025-12-28.tif` | Optical: the same place, 2025 |

The script asks a live catalogue for the clearest scene, so the dates in your file names may differ.

**Your own images:** GeoTIFF files. The optical + radar mode needs bands named `B03`, `B04` and `B08` (green, red, near-infrared)
and `VV` (ideally also `VH`), with calibrated radar values. Pairs must be north-up, overlap on the ground, and be at most
2048 × 2048 pixels. PNG and JPEG work only when “Benchmark mode” is ticked.

## Try the three modes

**One image.** Upload `s2_hyd_lake_2025-12-13.tif` and ask *“Is there a large water body in this image?”*
Recorded answer: **“Yes”**, from Qwen3-VL-2B in about 12 seconds.

**Two dates.** Upload the 2019 and 2025 files and ask *“Has anything changed?”*

> Yes: about 20.3% of the area covered by both images changed (507 separate regions). The largest change is about
> 0.36 km², in the top of the image.

You also get a change map. Most of this change is **seasonal** (March against December), not construction, and the app warns
about that.

An additional same-season Sentinel-2 comparison over Ayodhya (February 2019 and February 2026) is documented in
[the Ayodhya demo](docs/ayodhya_bitemporal_demo.md), including exact source scenes, measured results and limitations.

**Optical + radar.** Upload the lake's optical and radar files and ask *“Is there water?”*

> Yes: both the optical and the radar image show water. The optical image shows 4.28 km² (16.9%) of water and the radar
> image 4.00 km² (15.8%), as a share of the area both cover. The optical image shows more.

You also get a map of where the two sensors agree.

### Reading a result

Every reply has four parts:

1. **Answer**, or the reason there is none.
2. **Evidence**: maps and tables, marked “measured, no AI model”.
3. **Please note**: the warnings that apply, such as clouds, different dates or an experimental map.
4. **Execution trace**: what was understood, which tool was chosen and why, and the time per step. For the change question above:

```text
✓ interpret   ✓ validate   ✓ route   ✓ align   ✓ detect   ✓ integrate     total 0.5 s
Understood as   change_detect (rule "change_existence", matched "has anything change")
Model choice    ✓ cva-otsu-change   supports change_detect on multispectral
```

The model's private reasoning is never shown or stored, only its length.

## Results

These are first runs on question sets fixed beforehand, unless marked otherwise. Nothing was tuned to improve them.

### Benchmarks (M6): small subsets, model not trained on satellite images

| Benchmark | Questions | SatQuery AI | Always giving the most common answer |
|---|---|---|---|
| RSVQA-LR | 300 | 50.7 % | 56.7 % |
| VRSBench questions | 200 | 66.5 % | 58.5 % |
| CDVQA (two dates), full system | 300 | **8.3 %** | 47.3 % |
| CDVQA, language model alone | 300 | 26.7 % | 47.3 % |

VRSBench captions (100 images): BLEU-4 2.21, ROUGE-L 20.73 (both 0–100), CIDEr-D 0.0796 (0–10).

**These are weak.** Only VRSBench beats the simple baseline. On CDVQA the full system does worse than the model alone, mainly because
yes/no questions about change are sent to a step that writes a description. That is known and not fixed yet. These are
subsets, so do not rank them against published scores. Details: [evaluation report](results/EVALUATION_REPORT.md).

### Change detector (M5)

On 3 real CDVQA pairs its map overlapped the expert labels by only 0.19–0.34 (1 = identical), and it put the amount of change
in the wrong range all three times. It sees colour change, not what kind of land became what.

### Optical + radar (M7)

| Place | Water maps overlap | Vegetation maps overlap |
|---|---|---|
| Hussain Sagar lake, Hyderabad (images 29 days apart) | 0.92 | 0.40 |
| Brahmaputra river, Assam (same day) | 0.68 | 0.30 |

**This is agreement between two sensors, not accuracy:** there is no ground truth for either place. The radar vegetation map is
experimental; on the river it mistook rough water for plants. Details: [M7.4 report](docs/milestones/M7.4_report.md).

### Understanding questions

| Fixed question set | First score |
|---|---|
| One image (60) | 81.7 % (86.7 % after three rules were changed using this same set) |
| Two dates (40) | 87.5 % |
| Optical + radar (68) | 94.1 % |

These are optimistic: the same developer wrote the questions and the rules.

## Known limitations

- **English only**, matched by written rules. Hindi, Hinglish and misspelt questions are asked to rephrase.
- **No flood detection.** The maps show where water is on one date, not whether that is a flood. In one-image mode a flood
  question goes to the language model; do not rely on its answer.
- **Clouds, shadows, seasons and crops count as change.** No cloud mask can be uploaded.
- **Radar seeing water under clouds** was tested only on artificial images.
- **“What changed?” is slow**: 10–75 seconds on the test laptop, and it sometimes runs out of output length.
- **A demo, not a public service.** Login attempts are not limited, upload size is checked only after the file has arrived, and
  the secure-cookie setting is off by default. Run one server process only.
- There are no automated tests for the web interface.

## Done and planned

| | Part | Status |
|---|---|---|
| M0–M4.5 | Input checks, model registry, request handling, web interface, login | Done |
| M5 | Change between two dates | Done |
| M6 | Benchmark subsets | Done |
| M7 | Optical + radar maps | Done |
| **M8** | **Train an image classifier (ResNet-18) on satellite data and add it to the optical + radar mode** | **Not started.** No trained model exists in this project |
| Later | Yes/no change questions, Hindi, cloud masks, object locations, adapting the language model | Not started |

M8 is what the problem statement's “adapted to remote sensing” requirement needs, so that requirement is **not met yet**. Status of every
requirement: [compliance checklist](docs/00_compliance_checklist.md).

## Tests

Backend, under a minute. No model or sample image is needed:

```bash
cd backend && uv run pytest && uv run ruff check . ../scripts
```

Real language model, a few minutes. Needs Ollama and the sample images; a test is skipped if its image is missing:

```bash
cd backend && uv run pytest -m vlm
```

Web interface:

```bash
cd frontend && npm run build && npm run lint
```

In a fresh clone, 16 report tests are skipped: they need the raw benchmark answers, which contain other people's text and are
[not published](results/EVALUATION_REPORT.md#9-reproduce).

## Folders

```text
SatQueryAI/
├── backend/
│   ├── satquery/
│   │   ├── api/          web routes: analyse, validate, models, login
│   │   ├── agent/        understands the question, picks and runs the steps, builds the trace
│   │   ├── tools/        language model, change detector, optical + radar maps
│   │   ├── registry/     what each tool can do, read from configs/registry.toml
│   │   ├── validation/   checks on files and pairs
│   │   ├── geo/          reading, aligning and drawing images
│   │   ├── evaluation/   benchmark runs and scores
│   │   ├── auth/         accounts and sessions
│   │   └── core/         settings and shared data shapes
│   └── tests/            includes the fixed question sets (tests/data/)
├── frontend/             web interface (React + TypeScript)
├── configs/              registry.toml: the list of models and tools
├── scripts/              sample download, demos, evaluation runs
├── eval/subsets/         IDs of the benchmark questions used
├── results/              recorded results, one folder per milestone
└── docs/                 plans, decisions, one report per milestone
```

`data/` (samples, login database) is created on your computer and never committed.

## API

The interactive description is at http://127.0.0.1:8000/docs while the backend runs.

| Route | What it does |
|---|---|
| `POST /api/analyze` | Ask about 1–2 images: `files`, `query`; optional `task` (`auto`, `vqa`, `caption`), `benchmark_mode`, `modality_1`, `modality_2`, `include_preview` |
| `POST /api/validate` | Check 1–2 images: `files`, `mode` (`single`, `bitemporal`, `optical_sar`), `benchmark_mode`, `modality_1`, `modality_2` |
| `GET /api/models` | Models and tools; `?check=true` tests whether they can be reached |
| `POST /api/auth/register`, `login`, `logout`; `GET /api/auth/me` | Accounts |
| `GET /api/health` | Is the backend running? |

All routes except health and accounts need a login. Log in with the account you made (this keeps the session in a file in your home folder):

```bash
curl -c "$HOME/.satquery-cookies" -H "Content-Type: application/json" -d '{"email":"YOUR_EMAIL","password":"YOUR_PASSWORD"}' http://127.0.0.1:8000/api/auth/login
```

Then ask, from the project folder:

```bash
curl -b "$HOME/.satquery-cookies" -F files=@data/samples/m1/s2_hyd_lake_2025-12-13.tif -F files=@data/samples/m1/s1_hyd_lake_2026-01-11.tif -F "query=Is there water?" http://127.0.0.1:8000/api/analyze
```

Some older demo scripts need the session value itself:

```bash
export SATQUERY_SESSION=$(awk '/satquery_session/ {print $7}' "$HOME/.satquery-cookies")
```

<details>
<summary>Settings (environment variables)</summary>

| Variable | Default | Meaning |
|---|---|---|
| `SATQUERY_AUTH_DB` | `data/auth.db` | Login database |
| `SATQUERY_SESSION_DAYS` | `7` | How long a login lasts |
| `SATQUERY_COOKIE_SECURE` | off | Set to `1` when served over HTTPS |
| `SATQUERY_SAVE_TRACES` | off | Set to `1` to save traces; they include the question text |
| `SATQUERY_TRACE_DIR` | `data/traces` | Where saved traces go |
| `SATQUERY_MAX_WAITING` | `2` | Requests that may wait for the model |
| `SATQUERY_MODEL_WAIT_S` | `300` | Longest wait, in seconds |
| `SATQUERY_REGISTRY` | `configs/registry.toml` | Model and tool list |
| `SATQUERY_ALLOW_MOCKS` | off | Placeholder model for interface work; its output is marked MOCK |

</details>

## Documentation

- [Local demo runbook](docs/demo_runbook.md): preflight, three modes, and troubleshooting
- [Architecture](docs/01_architecture.md) and [decisions, with reasons](docs/DECISIONS.md)
- [Milestone plan](docs/07_milestones.md) and [one report per milestone](docs/milestones/)
- [Models, datasets and licences](docs/02_models_and_licenses.md)
- [Risks and dependencies](docs/08_risks_and_dependencies.md) and [open questions](docs/OPEN_QUESTIONS.md)

## Credits and licences

- **Language model:** Qwen3-VL-2B (Apache-2.0), run through Ollama (MIT).
- **Sample images:** Copernicus Sentinel-2 data (free and open) through AWS Earth Search; Sentinel-1 RTC (CC-BY-4.0) through
  Microsoft Planetary Computer.
- **Benchmarks:** RSVQA-LR (CC-BY-4.0, Lobry et al.); VRSBench (non-commercial use); CDVQA questions (Apache-2.0). CDVQA's images come
  from SECOND, which states no licence; they were used for non-commercial evaluation only. No benchmark image is in this repository.
- **Interface parts:** shadcn/ui (MIT), Geist font (OFL-1.1).

**This project's own code has no licence yet**, so for now all rights are reserved.

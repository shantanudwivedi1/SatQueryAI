# Model Registry and Agentic Orchestration

> **Design document**, with "as built" notes. The real model cards are in
> [`configs/registry.toml`](../configs/registry.toml); `resnet18-ben-fused` below is a plan for M8 and **does not exist**.

## 1. Model registry

**Purpose:** a single place that knows which models exist, what they can do,
what inputs they accept and how to run them. The planner asks the registry
"who can answer a change-VQA question on RGB pairs within 8 GB?". It never
hard-codes a model name. Swapping models means editing `configs/registry.toml`
and adding an adapter, not rewriting the agent.

### 1.1 ModelCard (metadata, in `configs/registry.toml`, ADR-015)

MVP example (revision 2). Tools that are plain algorithms (CVA, NDVI, Lee
filter) are registered the same way, with `family: algorithm`.

```yaml
- id: qwen3-vl-2b-ollama
  family: vlm
  capabilities: [vqa_single, caption, change_describe, change_vqa, explain]
  modalities: [optical_rgb]
  max_images: 2                       # to be verified in M5
  input: {max_side_px: 768, channels: rgb, range: uint8}
  backend: {kind: ollama, url: "http://localhost:11434", tag: "qwen3-vl:2b"}  # Thinking variant (ADR-013)
  produces_thinking: true             # adapter discards the reasoning text, keeps only its size
  license: apache-2.0
  license_verified: true              # read in the Ollama model's bundled license (M0)
  adapted: false                      # zero-shot general model
  is_mock: false

- id: cva-otsu-change
  family: algorithm
  capabilities: [change_map]
  modalities: [optical_rgb, multispectral]
  adapted: false
  is_mock: false

- id: resnet18-ben-fused          # added in M8
  family: classifier
  capabilities: [landcover_multilabel]
  modalities: [s2_rgbn+s1_vvvh]
  adapted: true
  adaptation: {method: full_finetune, base: torchvision/resnet18-imagenet, data: bigearthnet_subset, run_id: ...}
  checkpoint_sha256: ...
  is_mock: false
```

### 1.2 Adapter interface (Python)

```python
class ModelAdapter(Protocol):
    card: ModelCard
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def predict(self, request: ModelRequest) -> ModelResponse: ...
```

`ModelRequest` / `ModelResponse` are typed unions per capability:
`VQARequest → VQAAnswer`, `CaptionRequest → Caption`,
`GroundingRequest → BoxList`, `ChangeRequest → ChangeMap`,
`FusionRequest → LabelScores`, etc. The adapter converts between our standard
schema and the model's native format. Model-specific code stays inside the adapter.

*(Revision 2: the separate `RemoteAdapter` / GPU worker is removed. The VLM is
already reached over HTTP through Ollama, so using the college GPU means
changing `backend.url`.)*

### 1.3 Mock policy

`MockAdapter`s exist only for frontend development. They have `is_mock: true`,
their responses carry `"mock": true`, the UI shows a red **MOCK** badge, and the
evaluation runner raises an error if a mock is selected.

## 2. Orchestration pipeline

```
query + inputs
   │
   ▼
[1] Validate ──────────► ValidationReport (errors stop here)
   ▼
[2] Interpret ─────────► TaskSpec
   ▼
[3] Plan ──────────────► Plan (DAG of ToolCalls)
   ▼
[4] Execute ───────────► step outputs + Trace
   ▼
[5] Integrate ─────────► Answer {text, evidence[], caveats[]}
```

> **As built in M3 (see [M3 report](milestones/M3_report.md)):** the interpreter is
> rule-based only (ADR-016); unclear requests return `needs_clarification`.
> Interpretation runs *before* validation (it needs only text + file count).
> Statuses: ok, invalid_input, unsupported_task, needs_clarification,
> model_unavailable, model_busy, inference_failed, internal_error (ADR-017, ADR-019, ADR-020).
> The text below is the original design; the LLM fallback and `TaskSpec` sub-tasks are deferred.

### [2] Interpreter
- Input: query text + `ValidationReport` (what was uploaded matters: two dated
  images make "what changed" far more likely).
- Rule classifier first (keywords, question patterns, input shape). It returns
  a task type plus a confidence.
- Below a confidence threshold → LLM/VLM call with JSON output constrained to
  the `TaskSpec` schema. The output is checked against the schema; invalid → retry once → ask the user to clarify.
- `TaskSpec`: `task_type`, `sub_tasks` (a compound query like "what changed and
  is the new area built-up?" splits into steps), `targets` (objects/classes
  mentioned), `answer_form` (yes/no, count, free text, region).

### [3] Planner
- Deterministic templates per task type (see the table in 01_architecture §3),
  filled with registry lookups by capability + modality + resource budget.
- Each `ToolCall` records *why* it was chosen (`reason` field). That reason shows up in the trace.
- If a required capability has no available model → the plan fails with a clear message. No silent substitution.

Why templates rather than a free-form LLM planner: they are testable,
predictable and easy to explain. The LLM is used where language understanding
is actually needed (interpreting the query, writing the final explanation).
An LLM planner can be added later behind the same `Plan` interface if needed.

### [4] Executor
- MVP: steps run in order, one at a time (simpler to follow, and the 8 GB machine gains nothing from running in parallel). Plans are still stored as a list of steps with declared inputs, so concurrency can be added later.
- Per step: timeout, error capture, input/output summaries, timing, model id and version.
- A failure in an optional step (e.g. CLIP prior) → continue with a caveat;
  a failure in a required step → stop and report.

### [5] Integrator
- Combines structured outputs. Example for `change_vqa`: change map →
  changed-area %, connected regions, semantic classes → passed as text context
  to the VLM together with both images → VLM answer.
- Consistency checks, e.g. VLM says "no change" but the change map shows 12 %
  changed pixels → the answer includes a caveat, and both outputs are shown.
- Output evidence: `BoxOverlay`, `MaskOverlay`, `ChangeMap`, `IndexMap`, `Table`,
  each with georeferencing when available (GeoJSON for vectors).

## 3. Trace format (one JSON per request, stored and returned)

```json
{
  "request_id": "...",
  "validation": {...},
  "task_spec": {..., "interpreter": "rules|llm", "confidence": 0.82},
  "plan": [{"step": "change_detect", "tool": "changeformer-levir", "reason": "..."}],
  "steps": [{"step": "...", "status": "ok", "ms": 412, "model_version": "...",
             "inputs_summary": {...}, "outputs_summary": {...}}],
  "integration": {"caveats": [...]},
  "answer": {...}
}
```

## 4. Tests
- Interpreter: labelled query set (≈60 queries in the MVP, written before tuning the rules) → routing accuracy.
- Planner: for each task type × modality, the expected plan.
- Executor: success, optional-step failure, required-step failure, timeout.
- End-to-end with real tools (indices, CVA change) on fixtures; the real VLM in a separate, slower integration test marked `@pytest.mark.vlm`.

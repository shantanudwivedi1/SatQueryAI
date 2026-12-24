"""Build results/EVALUATION_REPORT.md from the saved M6.3 records (M6.4).

Read-only: this module never calls a model, never reads the datasets and never writes to
results/m6/. Every number in the report is computed here from the saved records. There is
no timestamp in the output, so the same inputs always give the same report, byte for byte.

`check()` compares the records with the frozen inputs. Problems are listed in the report,
not repaired.
"""

import hashlib
import json
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from satquery.evaluation import metrics, metrics_check, normalise

# (results file stem, benchmark key in the subset file, mode, title)
RUNS = [
    ("rsvqa_lr_vqa", "rsvqa_lr_vqa", "pipeline", "RSVQA-LR"),
    ("vrsbench_vqa_closed", "vrsbench_vqa_closed", "pipeline", "VRSBench VQA (closed-form)"),
    ("vrsbench_caption", "vrsbench_caption", "pipeline", "VRSBench captions"),
    ("cdvqa_test1", "cdvqa_test1", "pipeline", "CDVQA test-1, full pipeline"),
    ("cdvqa_test1_vlm_only", "cdvqa_test1", "vlm_only", "CDVQA test-1, model only"),
]
HASHED_CODE = {
    "prompts_sha256": "backend/satquery/tools/prompts.py",
    "normalise_sha256": "backend/satquery/evaluation/normalise.py",
    "metrics_sha256": "backend/satquery/evaluation/metrics.py",
}
SUBSETS = "eval/subsets/m6_subsets.json"
OFFICIAL = "results/m6_official_metrics.json"  # written by scripts/m6_official_metrics.py
METRIC_TOLERANCE = 1e-6


@dataclass
class Run:
    stem: str
    benchmark: str
    mode: str
    title: str
    records: list[dict]
    starts: list[dict]  # one run record per start; more than one means it was resumed
    hashes: dict[str, str]  # repo path -> sha256


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}, line {n}: not one JSON record ({exc})") from exc
    return rows


def load(root: Path) -> list[Run]:
    runs = []
    for stem, benchmark, mode, title in RUNS:
        paths = [f"results/m6/{stem}.jsonl", f"results/m6/{stem}.runs.jsonl"]
        records, starts = (_jsonl(root / p) for p in paths)
        hashes = {p: sha256(root / p) for p in paths}
        runs.append(Run(stem, benchmark, mode, title, records, starts, hashes))
    return runs


def rescore(record: dict) -> tuple[str | None, bool]:
    """Score a saved answer again with the frozen rules (same steps as the runner)."""
    kind = normalise.AnswerKind(record["kind"])
    found = normalise.extract(kind, record["answer"]) if record["answer"] else None
    return found, found is not None and found in _references(record)


def _references(record: dict) -> set[str]:
    kind = normalise.AnswerKind(record["kind"])
    return {normalise.reference(kind, r) for r in record["references"]}


def _frozen_types(entry: dict) -> dict[str, str]:
    """item id -> question type, from the frozen subset file."""
    if "image_ids" in entry:
        return {str(i): "caption" for i in entry["image_ids"]}
    return {str(i): qtype for qtype, ids in entry["question_ids"].items() for i in ids}


def check(root: Path, runs: list[Run]) -> list[str]:
    """Every disagreement between the records and the frozen inputs. Empty = none."""
    subsets = json.loads((root / SUBSETS).read_text())
    expected = {"subsets_sha256": sha256(root / SUBSETS)}
    expected |= {key: sha256(root / path) for key, path in HASHED_CODE.items()}
    problems = []
    for run in runs:
        frozen = _frozen_types(subsets[run.benchmark])
        ids = [r["item_id"] for r in run.records]
        if len(ids) != len(set(ids)):
            problems.append(f"{run.stem}: duplicate item IDs")
        if set(ids) != set(frozen):
            problems.append(
                f"{run.stem}: {len(set(frozen) - set(ids))} frozen items missing, "
                f"{len(set(ids) - set(frozen))} not in the frozen subset"
            )
        if any(frozen.get(r["item_id"], r["qtype"]) != r["qtype"] for r in run.records):
            problems.append(f"{run.stem}: question types differ from the frozen subset")
        if any(r["mode"] != run.mode for r in [*run.records, *run.starts]):
            problems.append(f"{run.stem}: records with another mode than {run.mode}")
        if not run.starts:
            problems.append(f"{run.stem}: no run record")
        for key, value in expected.items():
            if any(s[key] != value for s in run.starts):
                problems.append(f"{run.stem}: {key} differs from the file on disk")
        if any((r.get("model") or {}).get("is_mock") for r in run.records):
            problems.append(f"{run.stem}: contains mock answers")
        wrong = sum(rescore(r) != (r["extracted"], r["correct"]) for r in run.records if r["kind"])
        if wrong:
            problems.append(f"{run.stem}: {wrong} saved scores differ when scored again")
    if len({s["git"]["commit"] for run in runs for s in run.starts}) > 1:
        problems.append("the runs were made on different commits")
    if len(vlm_versions(runs)) > 1:
        problems.append("the runs used different model versions")
    official = json.loads((root / OFFICIAL).read_text())
    if official["captions_sha256"] != sha256(root / "results/m6/vrsbench_caption.jsonl"):
        problems.append("the official-toolkit scores were made from other captions")
    if official["examples_sha256"] != metrics_check.examples_sha256():
        problems.append("the official-toolkit scores were made from other fixed sentences")
    for name, metric, *values in metric_rows(runs, official):
        if max(values) - min(values) > METRIC_TOLERANCE:
            problems.append(f"{metric} differs between implementations on '{name}'")
    return problems


def metric_rows(runs: list[Run], official: dict) -> list[tuple[str, str, float, float, float]]:
    """(text set, metric, metrics.py, second implementation, official toolkit on our tokens)."""
    captions = next(run for run in runs if run.stem == "vrsbench_caption").records
    sets = metrics_check.EXAMPLES | {
        "VRSBench captions": [(r["answer"] or "", r["references"]) for r in captions]
    }
    return [
        (name, metric, ours, other, official["scores"][name]["same_tokens"][metric])
        for name, pairs in sets.items()
        for metric, ours, other in metrics_check.compare(pairs)
    ]


def vlm_versions(runs: list[Run]) -> set[tuple[str, str]]:
    models = [r["model"] for run in runs for r in run.records if r.get("model")]
    return {(m["id"], m["version"]) for m in models if m["version"]}


# --- Numbers ------------------------------------------------------------------------------------


def outcome(record: dict) -> str:
    """Exactly one label per record; the five labels add up to n."""
    if record["correct"]:
        return "correct"
    if record["status"] == "ok":
        return "wrong" if record["extracted"] is not None else "unreadable"
    return "failed" if record["status"] == "inference_failed" else "refused"


def by_type(records: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["qtype"], []).append(r)
    return groups


def correct(records: list[dict]) -> int:
    return sum(bool(r["correct"]) for r in records)


def majority(records: list[dict]) -> tuple[str, int]:
    """The most common reference answer in these records, and how many it gets right."""
    counts = Counter(ref for r in records for ref in _references(r))
    return min(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def majority_total(records: list[dict]) -> int:
    return sum(majority(rs)[1] for rs in by_type(records).values())


def always_no(records: list[dict]) -> int | None:
    """Score of answering 'no' every time; None when the type is not a yes/no question."""
    if any(r["kind"] != normalise.AnswerKind.YES_NO for r in records):
        return None
    return sum("no" in _references(r) for r in records)


def paired(a: list[dict], b: list[dict]) -> Counter:
    """Same questions, two modes: (a correct, b correct) -> count."""
    other = {r["item_id"]: bool(r["correct"]) for r in b}
    return Counter((bool(r["correct"]), other[r["item_id"]]) for r in a)


# --- Text ---------------------------------------------------------------------------------------


def _score(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f} %)"


def _table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def _clip(text: str | None, limit: int = 220) -> str:
    """Model text on one table-safe line."""
    flat = " ".join((text or "").split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[:limit].rstrip() + " …"


OUTCOMES = ["correct", "wrong", "unreadable", "refused", "failed"]


def _vqa_table(records: list[dict]) -> str:
    rows = []
    for qtype, rs in by_type(records).items():
        label, hits = majority(rs)
        no = always_no(rs)
        rows.append(
            [qtype, len(rs), _score(correct(rs), len(rs)), f"{_score(hits, len(rs))}, `{label}`",
             "–" if no is None else _score(no, len(rs))]
        )  # fmt: skip
    n = len(records)
    rows.append(
        ["**All**", n, f"**{_score(correct(records), n)}**", _score(majority_total(records), n), ""]
    )
    return _table(["Question type", "n", "Exact match", "Majority answer", 'Always "no"'], rows)


def _outcome_table(records: list[dict]) -> str:
    rows = []
    for qtype, rs in [*by_type(records).items(), ("**All**", records)]:
        counts = Counter(outcome(r) for r in rs)
        rows.append([qtype, len(rs), *(counts[o] for o in OUTCOMES)])
    return _table(["Question type", "n", *(o.capitalize() for o in OUTCOMES)], rows)


def _first(records: list[dict], rule: Callable[[dict], bool]) -> dict | None:
    return next((r for r in records if rule(r)), None)


def _example_rows(runs: dict[str, Run]) -> list[list]:
    """The FIRST record in run order that fits each rule, so nothing is hand-picked."""

    def typed(qtype: str, label: str) -> Callable[[dict], bool]:
        return lambda r: r["qtype"] == qtype and outcome(r) == label

    rules = [
        ("cdvqa_test1", "Yes/no question answered with a description",
         typed("change_or_not", "unreadable")),
        ("cdvqa_test1", '"Did … increase?" refused', typed("increase_or_not", "refused")),
        ("cdvqa_test1", "Ran out of output tokens", typed("smallest_change", "failed")),
        ("cdvqa_test1", '"No" read from a negation in a description',
         typed("change_or_not", "wrong")),
        ("cdvqa_test1", "Measured change ratio in the wrong bucket",
         typed("change_ratio", "wrong")),
        ("cdvqa_test1_vlm_only", "Model only: wrong yes/no", typed("change_or_not", "wrong")),
        ("rsvqa_lr_vqa", "Wrong count", typed("count", "wrong")),
        ("vrsbench_vqa_closed", "Existence question refused", typed("object existence", "refused")),
        ("vrsbench_vqa_closed", "Wrong count", typed("object quantity", "wrong")),
    ]  # fmt: skip
    rows = []
    for stem, what, rule in rules:
        r = _first(runs[stem].records, rule)
        if r:
            said = _clip(r["answer"]) or f"*({r['status']})* {_clip(r['message'])}"
            rows.append(
                [what, f"`{stem}` {r['item_id']}", _clip(r["query"]),
                 ", ".join(sorted(_references(r))), said]
            )  # fmt: skip
    return rows


def _compare_word(a: int, b: int) -> str:
    return "above" if a > b else "below" if a < b else "equal to"


def _provenance(runs: list[Run], root: Path) -> str:
    rows = []
    for run in runs:
        dirty = "yes" if any(s["git"]["dirty"] for s in run.starts) else "no"
        rows.append(
            [f"`{run.stem}`", len(run.records), len(run.starts),
             ", ".join(sorted({f"`{s['git']['commit'][:7]}`" for s in run.starts})), dirty,
             run.starts[0]["started_at"][:19] + "Z",
             max(r["recorded_at"] for r in run.records)[:19] + "Z",
             f"{statistics.median(r['total_ms'] for r in run.records) / 1000:.1f} s"]
        )  # fmt: skip
    table = _table(
        ["Run", "Records", "Starts", "Commit", "Dirty tree", "First start", "Last record",
         "Median time per item"], rows,
    )  # fmt: skip
    files = {p: h for run in runs for p, h in run.hashes.items()}
    files |= {p: sha256(root / p) for p in [SUBSETS, *HASHED_CODE.values(), OFFICIAL]}
    hashes = _table(["File", "SHA-256"], [[f"`{p}`", f"`{h}`"] for p, h in files.items()])
    return table + "\n\n" + hashes


def _resumed(runs: list[Run]) -> str:
    notes = []
    for run in runs:
        for start in run.starts[1:]:
            before = sum(r["recorded_at"] < start["started_at"] for r in run.records)
            notes.append(
                f"`{run.stem}` was resumed at {start['started_at'][:19]}Z: {before} records were "
                f"made before that start and {len(run.records) - before} after it. "
                "Finished items were skipped, not asked again."
            )
    return " ".join(notes) or "No run was resumed."


def build(root: Path) -> tuple[str, list[str]]:
    """Returns (report text, problems found)."""
    runs = load(root)
    problems = check(root, runs)
    by_stem = {run.stem: run for run in runs}
    rsvqa, vrs, cap, pipe, vlm = (by_stem[stem].records for stem, *_ in RUNS)

    commits = sorted({s["git"]["commit"] for run in runs for s in run.starts})
    versions = ", ".join(f"`{i}` version `{v}`" for i, v in sorted(vlm_versions(runs)))

    summary = [
        [title, len(rs), _score(correct(rs), len(rs)), _score(majority_total(rs), len(rs))]
        for title, rs in [(by_stem[s].title, by_stem[s].records) for s, *_ in RUNS]
        if rs[0]["kind"]
    ]

    cands, refs = [r["answer"] or "" for r in cap], [r["references"] for r in cap]
    bleu4, rouge = metrics.bleu(cands, refs), metrics.rouge_l_corpus(cands, refs)
    cider = metrics.cider_d(cands, refs)
    cand_len = statistics.mean(len(metrics.tokenize(c)) for c in cands)
    ref_len = statistics.mean(len(metrics.tokenize(r)) for rs in refs for r in rs)
    official = json.loads((root / OFFICIAL).read_text())
    check_rows = [
        [name, metric, *(f"{v:.6f}" for v in values),
         "agree" if max(values) - min(values) <= METRIC_TOLERANCE else "**DISAGREE**"]
        for name, metric, *values in metric_rows(runs, official)
    ]  # fmt: skip
    ptb = official["scores"]["VRSBench captions"]["ptb_tokens"]

    pipe_types, vlm_types = by_type(pipe), by_type(vlm)
    ablation = []
    for qtype, rs in pipe_types.items():
        a, b = correct(rs), correct(vlm_types[qtype])
        ablation.append(
            [qtype, len(rs), _score(a, len(rs)), _score(b, len(rs)), f"{b - a:+d}",
             _score(majority(rs)[1], len(rs))]
        )  # fmt: skip
    n = len(pipe)
    p_ok, v_ok = correct(pipe), correct(vlm)
    ablation.append(["**All**", n, f"**{_score(p_ok, n)}**", f"**{_score(v_ok, n)}**",
                     f"{v_ok - p_ok:+d}", _score(majority_total(pipe), n)])  # fmt: skip
    pairs = paired(pipe, vlm)

    yn = normalise.AnswerKind.YES_NO
    p_yn, v_yn = [r for r in pipe if r["kind"] == yn], [r for r in vlm if r["kind"] == yn]
    p_out, v_out = (Counter(outcome(r) for r in rs) for rs in (pipe, vlm))
    yn_out = Counter(outcome(r) for r in p_yn)
    yn_task = Counter(r["task_type"] for r in p_yn)
    token_limit = [
        sum("output limit" in (r["message"] or "") for r in rs if outcome(r) == "failed")
        for rs in (pipe, vlm)
    ]
    best_case = p_ok + p_out["unreadable"]
    verb = _table(
        ["Wording", "n", "Refused", "Sent to change description"],
        [
            [f'"{w} …"', len(rs), sum(outcome(r) == "refused" for r in rs),
             sum(r["task_type"] == "change_describe" for r in rs)]
            for w in ("Did", "Have")
            for rs in [[r for r in p_yn if r["qtype"] != "change_or_not"
                        and r["query"].split()[0] == w]]
        ],
    )  # fmt: skip

    status = (
        "**Checks: no discrepancy found.**" if not problems
        else "**DISCREPANCIES FOUND (nothing was altered):**\n" + "\n".join(f"- {p}" for p in problems)
    )  # fmt: skip

    text = f"""# SatQuery AI: Evaluation Report (M6)

> Generated by `scripts/m6_report.py` from the saved records in `results/m6/`. Do not edit by hand.
> All scores are **zero-shot, on frozen subsets** (n is always shown). They are not full-test-set
> scores and must not be ranked against published ones.

## 1. Result in short

{_table(["Benchmark", "Subset n", "SatQuery (exact match)", "Majority-answer baseline"], summary)}

VRSBench captions (n = {len(cap)}): BLEU-4 {bleu4:.2f}, ROUGE-L {rouge:.2f} (both 0–100), \
CIDEr-D {cider:.4f} (0–10).

- **These are weak results.** RSVQA-LR is {_compare_word(correct(rsvqa), majority_total(rsvqa))} \
its majority-answer baseline, VRSBench VQA is {_compare_word(correct(vrs), majority_total(vrs))} \
its own, and both CDVQA runs are far {_compare_word(v_ok, majority_total(pipe))} theirs.
- **On CDVQA the full pipeline does worse than the model alone**: {p_ok}/{n} vs {v_ok}/{n}. \
Section 4 explains why. It is how the system behaves, not a scoring bug.

The majority-answer baseline always gives the most common reference answer of each question type.
It is worked out from this subset's own answers, so it is a yardstick, not a usable system.
Giving **no answer** at all scores 0 on every question.

## 2. What was run

- Model: {versions}, used zero-shot (not adapted to remote sensing), sampling settings and seed
  as in `configs/registry.toml`. Change detector: `cva-otsu-change`, a classical algorithm.
- Hardware: MacBook Air M1, 8 GB RAM, model served locally by Ollama.
- `pipeline` = the full system (interpret, validate, route, tools or model, integrate).
  `vlm_only` = the images and the question go straight to the model, with no routing or detector.
- Items: the frozen IDs in `{SUBSETS}` (seed 0, equal or near-equal numbers per question type),
  committed before any evaluation code existed.

### Provenance

{_provenance(runs, root)}

{status}

Checked by the generator: the item IDs and question types equal the frozen subset with no
duplicates; the subset, prompt, answer-reading and metric hashes stored with every start equal the
files on disk; there is one commit, one model version and no mock answer; scoring every saved
answer again with the frozen rules gives the saved score.

- **Commit:** {", ".join(f"`{c}`" for c in commits)}.
- **Dirty-tree flag:** the runner marks a tree dirty for *any* uncommitted file, including its own
  untracked output in `results/m6/`. That folder was the only entry in `git status` when it was
  looked at during the runs and again for this report. The records do not store the list of files,
  so this is an observation, not something the records prove. Only the hashed files above are
  proven unchanged; the routing code and
  `configs/registry.toml` are not hashed.
- **Resumed run:** {_resumed(runs)}

Notes from the operator (not derivable from the records):
- The model-only run first hung at start-up because iCloud had offloaded Python packages; that
  attempt recorded nothing. It was run from a new environment outside iCloud, installed from the same
  `uv.lock`. The other four runs used `backend/.venv`.
- That run was later killed with 289 records and then resumed (above). Before resuming, **one missing line break**
  between items 8308 and 8750 (line 80) was put back. The file was compared before and after:
  one byte longer, otherwise identical. How the line break was lost is not known. The backup
  copy was in a temporary folder that has since been cleaned, so this cannot be re-checked. The hashes
  above are for the repaired file.

## 3. Scores by benchmark

Exact match: a short answer is read from the reply by rules fixed before the runs
(`normalise.py`) and must equal the reference. Failed, refused and unreadable replies count as wrong.

### RSVQA-LR (zero-shot, subset of n={len(rsvqa)})

{_vqa_table(rsvqa)}

### VRSBench closed-form VQA (zero-shot, subset of n={len(vrs)})

{_vqa_table(vrs)}

### CDVQA test-1, full pipeline (zero-shot, subset of n={len(pipe)})

{_vqa_table(pipe)}

### CDVQA test-1, model only (zero-shot, same n={len(vlm)} questions)

{_vqa_table(vlm)}

### VRSBench captions (zero-shot, subset of n={len(cap)} images, one reference each)

{
        _table(
            ["Metric", "Score", "Scale"],
            [
                ["BLEU-4", f"{bleu4:.2f}", "0–100, whole corpus"],
                ["ROUGE-L", f"{rouge:.2f}", "0–100, F-score with β = 1.2, mean over images"],
                [
                    "CIDEr-D",
                    f"{cider:.4f}",
                    f"0–10 (10 = identical); × 100 as often printed: {100 * cider:.2f}",
                ],
            ],
        )
    }

CIDEr-D is low because it rewards sharing the reference's *distinctive* phrases, and it was
computed with word statistics from only these {len(cap)} references. The captions average
{cand_len:.0f} words against {ref_len:.0f} in the references, and CIDEr-D also penalises length
differences. These metrics compare wording. They do not check whether a caption is factually right.

**Metric check.** `metrics.py` against (a) a separately written second implementation
(`metrics_check.py`) and (b) the official COCO toolkit, `{
        official["toolkit"]
    }`, given the same tokens.
The first four sets are invented sentences:

{
        _table(
            [
                "Text set",
                "Metric",
                "metrics.py",
                "Second implementation",
                "Official toolkit",
                "Result",
            ],
            check_rows,
        )
    }

**Tokeniser effect.** The official toolkit normally splits text with its own PTB tokeniser, which treats
hyphens and apostrophes differently from ours. Run that way on the same {len(cap)} captions it
gives BLEU-4 {ptb["BLEU-4"]:.2f}, ROUGE-L {ptb["ROUGE-L"]:.2f} and CIDEr-D {
        ptb["CIDEr-D"]:.4f}. The headline scores stay those of the frozen
`metrics.py`; quote the PTB values when comparing with work that used the official toolkit.

## 4. CDVQA ablation: full pipeline vs model only

{
        _table(
            [
                "Question type",
                "n",
                "Full pipeline",
                "Model only",
                "Difference (items)",
                "Majority answer",
            ],
            ablation,
        )
    }

Question by question: both right {pairs[True, True]}, only the pipeline right
{pairs[True, False]}, only the model right {pairs[False, True]}, both wrong {pairs[False, False]}.

### Why the pipeline loses

The three yes/no types (change, increase, decrease) account for {correct(v_yn) - correct(p_yn)} of
the {v_ok - p_ok} items between the two modes: {correct(p_yn)}/{
        len(p_yn)
    } for the pipeline against \
{correct(v_yn)}/{len(v_yn)} for the model alone.

- **Routing.** {yn_task["change_describe"]} of these {
        len(p_yn)
    } questions were sent to the *change description* \
task, and {yn_out["refused"]} were refused with a request to rephrase. None reached a step that
  answers yes or no. Of the described ones, {yn_out["failed"]} failed and {
        yn_out["unreadable"]
    } came back as a \
paragraph with no yes or no in it.
- **Small wording changes flip the route.** For the increase and decrease questions:

{verb}

- **Why this is not a scoring bug.** Re-scoring reproduces every saved score, and the same rules
  read the model-only answers. Some paragraphs do hint at an answer that the strict rules do not
  credit. As an upper limit, if *every* unreadable pipeline reply of any type were counted
  right, the pipeline would reach {best_case}/{n}, still {
        _compare_word(best_case, v_ok)
    } the model alone at {v_ok}/{n}.
- **A known limit of the rules.** When a reply has no yes or no, a negation counts as "no". That
  read {yn_out["wrong"]} pipeline descriptions as "no" where the reference is "yes"; crediting
  those too would give {best_case + yn_out["wrong"]}/{
        n
    }. The rules were frozen before the runs and were not changed.

**The model alone is not good either.** On the {len(v_yn)} yes/no questions it gets {
        correct(v_yn)
    } right; always \
saying "no" would get {always_no(v_yn)}. The pipeline scores higher only on \
{
        ", ".join(f"`{q}`" for q, rs in pipe_types.items() if correct(rs) > correct(vlm_types[q]))
    }, by a few items, \
too few to call a real advantage.

## 5. Failures and refusals

Every item falls in exactly one column. *Wrong*: an answer was read but does not match.
*Unreadable*: a reply without the expected kind of answer. *Refused*: the system asked to rephrase
or said the task is unsupported. *Failed*: the model gave no usable reply.

**CDVQA, full pipeline**

{_outcome_table(pipe)}

**CDVQA, model only**

{_outcome_table(vlm)}

**RSVQA-LR**

{_outcome_table(rsvqa)}

**VRSBench VQA**

{_outcome_table(vrs)}

VRSBench captions: {sum(r["status"] == "ok" for r in cap)} of {len(cap)} produced a caption.

- Of the CDVQA failures, {token_limit[0]} of {p_out["failed"]} (pipeline) and {token_limit[1]} of {
        v_out["failed"]
    } \
(model only) hit the 2,048-token output limit; any others timed out after 300 s.
- The {
        Counter(outcome(r) for r in vrs)["refused"]
    } VRSBench refusals are "is there a …?" questions that mention a \
position or an "area" of the image, and were taken for grounding or measurement requests.

### Examples

Each row is the **first** record in run order that fits the description, so none is hand-picked.
Text only: no benchmark image is included, and long replies are cut.

{
        _table(
            ["What went wrong", "Run and item", "Question", "Reference", "Reply"],
            _example_rows(by_stem),
        )
    }

## 6. Limitations

- **Small subsets.** With 300 questions a score is uncertain by up to about ±6 points (95 %), and
  with 37 or 38 per type by up to about ±16. Small gaps between types mean little.
- **Equal numbers per question type** differ from the benchmarks' natural mix, so the "All" rows are
  not estimates of full-test scores.
- **One model, one seed, one run.** Run-to-run variation was not measured.
- **Exact match is strict**, and the answer-reading rules have known gaps (section 4).
- **The ablation changes several things at once** (routing, prompts, detector evidence), so it shows
  that the pipeline as a whole hurts here, not the effect of each part.
- **Not covered:** RSVQA-HR, CDVQA test-2, VRSBench grounding and open-ended questions, SAR.
- Caption scores have one reference per image and use our own tokeniser (section 3).

## 7. Data licences

Details and sources: `docs/02_models_and_licenses.md` (checked 2026-12-10).

- **RSVQA-LR:** CC-BY-4.0; attribution needed (Lobry et al.).
- **VRSBench:** used non-commercially only. Its sources disagree on the annotation licence (CC-BY-4.0
  or CC BY-NC 4.0), and some images come from DOTA (academic use only).
- **CDVQA:** questions and answers are Apache-2.0. **The images come from SECOND, which states no
  licence.** They were used for non-commercial evaluation because ISRO PS 26167 prescribes CDVQA; the authors'
  permission was requested on 2026-12-10, and no reply is recorded in this repository.
- No image is stored in this repository or shown here. **The files in `results/m6/` do contain benchmark
  questions and reference answers, including {
        len(cap)
    } VRSBench reference captions.** Anyone publishing them
  should keep the attribution and the non-commercial condition.

## 8. Recommended future work (separate from this milestone; nothing below has been done)

1. **Answer yes/no change questions.** Send "did/have X change, increase or decrease?" to a step that
   must reply yes or no first. This addresses the largest measured gap.
2. **Treat "Did … increase?" and "Have … increased?" the same**, and stop taking "is there a … in the
   area/located …?" for a measurement or grounding request.
3. **Reduce output-limit failures**, for example with a non-thinking model variant.
4. **Evaluate any fix on new questions.** These subsets have now been looked at. Draw and freeze a fresh
   subset first, and report both; re-scoring only on these would be tuning on the test set.
5. **Tooling:** have the runner ignore its own output in the dirty flag, and hash all application code.

## 9. Reproduce

From the repository folder. No model, network or dataset is needed, but the saved records are.
They contain third-party benchmark text and are **not in the public repository** (`results/m6/` is
gitignored), so a fresh clone cannot rebuild this report. The hashes in section 2 identify them.

Rebuild this report:

```bash
PYTHONPATH=backend uv run --project backend python scripts/m6_report.py
```

Check that the committed report matches the saved records (exit code 1 if not):

```bash
PYTHONPATH=backend uv run --project backend python scripts/m6_report.py --check
```

The official-toolkit values are read from `results/m6_official_metrics.json`. To redo them, see
`scripts/m6_official_metrics.py` (needs Java and a 104 MB download, SHA-256
`{official["toolkit_sha256"]}`).

The answers themselves came from `scripts/m6_run_eval.py --benchmark <name> [--mode vlm_only]`, which
needs Ollama and the datasets.
"""
    return text, problems

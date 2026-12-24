"""M7.2: run the frozen optical + radar questions and input cases through the real orchestrator.

    PYTHONPATH=backend uv run --project backend python scripts/m7_routing_eval.py [--tag initial]

Reads backend/tests/data/m7_routing_queries.jsonl and m7_input_cases.jsonl (frozen in commit
29b8c5f) and writes results/m7/routing_eval_<tag>.json. The "initial" run is the number to report;
later runs after a rule change need another tag and are NOT unbiased.

The language model is never called: its adapter is replaced by one that always reports "not
available", so questions meant for it are scored on the chosen task only.
"""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from satquery.agent.optical_sar import CONFIG
from satquery.agent.orchestrator import analyze
from satquery.agent.schemas import AnalyzeResponse
from satquery.core.config import REPO_ROOT
from satquery.evaluation.m7_cases import build_case
from satquery.registry.registry import ModelRegistry, _default_factories
from satquery.tools.base import ModelUnavailableError

DATA = REPO_ROOT / "backend" / "tests" / "data"
M1 = REPO_ROOT / "data" / "samples" / "m1"
OPTICAL, SAR = M1 / "s2_hyd_lake_2025-12-13.tif", M1 / "s1_hyd_lake_2026-01-11.tif"
UPLOADS = {
    "optical_sar": [OPTICAL, SAR],
    "sar_sar": [SAR, SAR],
    "optical_optical": [M1 / "s2_periurban_2019-03-30.tif", M1 / "s2_periurban_2025-12-28.tif"],
    "optical": [OPTICAL],
    "sar": [SAR],
}


class ModelNotCalled:
    def __init__(self, card) -> None:
        self.card = card

    def predict(self, request):
        raise ModelUnavailableError("not called in the routing evaluation")


def label(reply: AnalyzeResponse) -> tuple[str, str | None]:
    """(what happened, reason or topic) in the words of the frozen labels."""
    asked = reply.trace.interpretation
    status = reply.status.value
    if status in ("ok", "model_unavailable"):
        return reply.task_type.value, asked.topic
    if status == "unsupported_task":
        if asked.unsupported_reason:
            return "unsupported", asked.unsupported_reason.value
        radar = reply.trace.validation and reply.trace.validation.modality == "sar"
        return "unsupported", "sar" if radar else None
    return status, None


def sensor_water(reply: AnalyzeResponse) -> dict[str, bool]:
    topic = reply.optical_sar.topics[0]
    counts = topic.counts
    seen = {
        "optical": topic.optical_pixels + counts["optical_without_sar"],
        "radar": topic.radar_pixels + counts["sar_without_optical"],
    }
    return {k: v >= CONFIG.min_region_px for k, v in seen.items()}


def check_question(row: dict, reply: AnalyzeResponse) -> dict:
    got, detail = label(reply)
    ok = got == row["expected"] and detail == (row.get("reason") or row.get("topic"))
    out = {"id": row["id"], "pair": row["pair"], "query": row["query"], "route_ok": ok,
           "expected": [row["expected"], row.get("reason") or row.get("topic")],
           "got": [got, detail], "answer": reply.answer or reply.message}  # fmt: skip
    if row["expected"] == "cross_modal" and got == "cross_modal":
        evidence = reply.optical_sar
        maps = {m for t in evidence.topics for m in t.maps}
        needed = set(row["caveats"])
        # Rules for the sample pair, from backend/tests/data/README.md.
        optical = any(m.startswith("optical") for m in row["evidence"])
        radar = any(m.startswith("radar") for m in row["evidence"])
        needed |= {"no_cloud_mask"} if optical else set()
        needed |= {"fixed_threshold"} if "radar_water" in row["evidence"] else set()
        needed |= {"date_gap", "missing_data"} if optical and radar else set()
        out |= {
            "form_ok": reply.trace.interpretation.form == row["form"],
            "missing_maps": sorted(set(row["evidence"]) - maps),
            "missing_caveats": sorted(needed - set(evidence.caveat_ids)),
        }
        if "answer" in row:
            out["yes_no_ok"] = reply.answer.lower().startswith(row["answer"])
    return out


def check_case(case: dict, reply: AnalyzeResponse) -> dict:
    problems = []
    if reply.status.value != case["expected_status"]:
        problems.append(f"status {reply.status.value}")
    for word in case.get("mentions", []):
        if word.lower() not in (reply.message or "").lower():
            problems.append(f"message does not mention '{word}'")
    if reply.optical_sar:
        have = set(reply.optical_sar.caveat_ids)
        problems += [f"caveat {c} missing" for c in case.get("caveats", []) if c not in have]
        problems += [f"caveat {c} present" for c in case.get("absent_caveats", []) if c in have]
        if "water" in case:
            seen = sensor_water(reply)
            problems += [
                f"{k} water is {seen[k]}"
                for k, v in case["water"].items()
                if v is not None and seen[k] != v
            ]
            differ = True in case["water"].values() and set(case["water"].values()) != {True}
            if differ and reply.answer.lower().startswith(("yes", "no")):
                problems.append("plain yes/no although the sensors differ")
        if case.get("area_unit") == "pixels" and (
            "pixels" not in reply.answer or "km²" in reply.answer
        ):
            problems.append("area not given in pixels")
    return {"id": case["id"], "note": case["note"], "ok": not problems, "problems": problems,
            "answer": reply.answer or reply.message}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="initial")
    tag = parser.parse_args().tag
    out = REPO_ROOT / "results" / "m7" / f"routing_eval_{tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; use another --tag (first scores are never overwritten).")

    registry = ModelRegistry.from_file(
        REPO_ROOT / "configs" / "registry.toml",
        factories=_default_factories() | {"ollama": ModelNotCalled},
    )
    files = {n: DATA / f"m7_{n}.jsonl" for n in ("routing_queries", "input_cases")}
    rows, cases = (
        [json.loads(line) for line in f.read_text().splitlines()] for f in files.values()
    )

    def ask(paths: list[Path], query: str) -> AnalyzeResponse:
        return analyze([(str(p), p.name) for p in paths], query, registry)

    questions = [check_question(r, ask(UPLOADS[r["pair"]], r["query"])) for r in rows]
    with tempfile.TemporaryDirectory() as tmp:
        inputs = [check_case(c, ask(build_case(c, Path(tmp)), c["query"])) for c in cases]

    compared = [q for q in questions if "form_ok" in q]
    yes_no = [q for q in compared if "yes_no_ok" in q]
    per_label = {
        k: [sum(q["route_ok"] for q in questions if q["expected"][0] == k), n]
        for k, n in Counter(q["expected"][0] for q in questions).items()
    }
    summary = {
        "tag": tag,
        "data_sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files.values()
        },
        "route_correct": [sum(q["route_ok"] for q in questions), len(questions)],
        "route_correct_per_label": per_label,
        "on_comparisons_that_ran": {
            "form": [sum(q["form_ok"] for q in compared), len(compared)],
            "yes_no_answer": [sum(q["yes_no_ok"] for q in yes_no), len(yes_no)],
            "all_maps": [sum(not q["missing_maps"] for q in compared), len(compared)],
            "all_caveats": [sum(not q["missing_caveats"] for q in compared), len(compared)],
        },
        "input_cases_correct": [sum(c["ok"] for c in inputs), len(inputs)],
    }
    out.write_text(
        json.dumps(summary | {"questions": questions, "input_cases": inputs}, indent=1,
                   ensure_ascii=False) + "\n"
    )  # fmt: skip
    print(json.dumps(summary, indent=1))
    for q in questions:
        bad = not q["route_ok"] or not q.get("form_ok", True) or not q.get("yes_no_ok", True)
        if bad or q.get("missing_maps") or q.get("missing_caveats"):
            print("MISS", {k: v for k, v in q.items() if k != "pair"})
    for c in inputs:
        if not c["ok"]:
            print("MISS", c)
    print("saved", out)


if __name__ == "__main__":
    main()

"""M7.2: optical + radar requests through the real orchestrator, registry and tool.

No language model is involved. The 30 frozen input cases are used as regression tests.
"""

import base64
import json
from dataclasses import replace

import pytest

from satquery.agent.gate import InferenceGate
from satquery.agent.orchestrator import analyze
from satquery.agent.schemas import AnalyzeStatus, StepStatus, TaskType
from satquery.core.config import REPO_ROOT, get_settings
from satquery.core.schemas import Modality
from satquery.evaluation.m7_cases import build_case
from satquery.registry.registry import ModelRegistry

CASES = [
    json.loads(line)
    for line in (REPO_ROOT / "backend/tests/data/m7_input_cases.jsonl").read_text().splitlines()
]


@pytest.fixture
def ask(tmp_path):
    settings = replace(get_settings(), save_traces=False, trace_dir=tmp_path / "traces")
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")

    def run(query="Is there water?", **case):
        spec = {"id": "case", "optical": {}, "sar": {}} | case
        extra = spec.pop("extra", {})
        files = [(str(p), p.name) for p in build_case(spec, tmp_path)]
        return analyze(files, query, registry, settings=settings, gate=InferenceGate(), **extra)

    return run


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_frozen_input_case(ask, case):
    keys = ("optical", "sar", "upload_order")
    reply = ask(case["query"], **{k: case[k] for k in keys if k in case})
    assert reply.status.value == case["expected_status"], reply.message
    for word in case.get("mentions", []):
        assert word.lower() in reply.message.lower()
    if reply.status == AnalyzeStatus.OK:
        have = set(reply.optical_sar.caveat_ids)
        assert set(case.get("caveats", [])) <= have
        assert not set(case.get("absent_caveats", [])) & have
    else:
        assert reply.answer is None
        assert reply.optical_sar is None


def test_a_full_reply(ask):
    r = ask()
    assert r.task_type == TaskType.CROSS_MODAL
    assert r.answer.startswith("Yes: both the optical and the radar image show water.")
    assert r.model.id == "optical-sar-compare"
    assert not r.model.is_mock
    assert r.trace.inference is None  # no language model
    assert [s.name for s in r.trace.steps] == [
        "interpret", "validate", "route", "align", "compare", "integrate",
    ]  # fmt: skip
    topic = r.optical_sar.topics[0]
    assert topic.maps == ["optical_water", "radar_water", "water_agreement"]
    assert topic.optical_pixels == pytest.approx(1600, rel=0.05)
    assert "0.16 km²" in r.answer
    assert base64.b64decode(topic.map_png_base64).startswith(b"\x89PNG")
    assert "both sensors" in topic.legend
    assert r.evidence is None  # that field is for two dates


def test_trace_holds_no_image_data(ask):
    assert "iVBORw0KGgo" not in ask().trace.model_dump_json()


def test_upload_order_does_not_change_the_answer(ask):
    assert ask().answer == ask(upload_order=["sar", "optical"]).answer


def test_disagreement_names_the_sensor(ask):
    r = ask(sar={"lake": False})
    assert r.answer.startswith("The sensors disagree: only the optical image shows water")
    r = ask(optical={"lake": False})
    assert r.answer.startswith("The sensors disagree: only the radar image shows water")


def test_radar_water_without_optical_data_is_not_called_agreement(ask):
    r = ask(optical={"no_data": "lake"})
    assert "cannot confirm" in r.answer
    assert r.optical_sar.topics[0].counts["both"] == 0


def test_no_water(ask):
    r = ask(optical={"lake": False}, sar={"lake": False})
    assert r.answer == "No: neither the optical nor the radar image shows water."


def test_one_sensor_question_uses_one_map_and_its_caveats(ask):
    r = ask("Does the radar show water? Can you see it?")
    assert r.optical_sar.topics[0].maps == ["radar_water"]
    assert r.optical_sar.topics[0].optical_pixels is None
    assert "no_cloud_mask" not in r.optical_sar.caveat_ids


def test_vegetation_answer_rests_on_the_optical_map(ask):
    r = ask("Is there vegetation?")
    assert r.answer.startswith("Yes: the optical image shows vegetation.")
    assert "experimental" in r.answer
    assert r.optical_sar.topics[0].experimental_radar


def test_radar_vegetation_without_vh_is_refused(ask):
    r = ask("Map the vegetation in the radar image", sar={"bands": ["VV"]})
    assert r.status == AnalyzeStatus.INVALID_INPUT
    assert "VH" in r.message


def test_the_kind_of_water_is_not_claimed(ask):
    r = ask("Is there a river?")
    assert not r.answer.startswith(("Yes", "No"))
    assert "not which kind" in r.answer


def test_overview_covers_both_topics(ask):
    r = ask("Compare the two sensors")
    assert [t.topic for t in r.optical_sar.topics] == ["water", "vegetation"]
    assert any("not how accurate" in c for c in r.caveats)


def test_the_sensor_of_the_second_image_can_be_set(ask):
    sar = {"bands": [None], "dtype": "uint16"}
    assert "modality_2" in ask(sar=sar).message
    r = ask(sar=sar, extra={"modality_override_2": Modality.SAR})
    assert "band names" in r.message  # accepted as radar, then refused for unnamed bands


def test_unclear_request_runs_nothing(ask):
    r = ask("hello there")
    assert r.status == AnalyzeStatus.NEEDS_CLARIFICATION
    assert {s.status for s in r.trace.steps[1:]} == {StepStatus.SKIPPED}

"""M6 loaders and runner on tiny fake datasets (no real model, no real benchmark data)."""

import json

import pytest

from satquery.evaluation import datasets
from satquery.evaluation.normalise import AnswerKind
from satquery.evaluation.runner import RunAborted, run
from satquery.registry.card import ModelCard
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import ModelOutputError, ModelUnavailableError
from satquery.tools.vlm_mock import MockVLMAdapter

from ..agent_fakes import MOCK_CARD, REAL_CARD, FakeVLM

VLM = REAL_CARD["id"]


def registry_with(**fake_kwargs):
    card = ModelCard.model_validate(REAL_CARD)
    fake = FakeVLM(card, **fake_kwargs)
    return ModelRegistry([card], factories={"ollama": lambda c: fake}), fake


@pytest.fixture
def rsvqa_root(tmp_path, make_raster):
    folder = tmp_path / "RSVQA_LR"
    (folder / "Images_LR").mkdir(parents=True)
    make_raster("x.tif", width=64, height=64).rename(folder / "Images_LR" / "7.tif")
    questions = [
        {"id": 0, "active": False},
        {"id": 1, "active": True, "img_id": 7, "type": "presence", "question": "Is there a road?", "answers_ids": [1]},
        {"id": 2, "active": True, "img_id": 7, "type": "count", "question": "How many roads?", "answers_ids": [2]},
    ]  # fmt: skip
    answers = [{"id": 0}, {"id": 1, "answer": "yes"}, {"id": 2, "answer": "3"}]
    (folder / "LR_split_test_questions.json").write_text(json.dumps({"questions": questions}))
    (folder / "LR_split_test_answers.json").write_text(json.dumps({"answers": answers}))
    return tmp_path


def test_rsvqa_loader_builds_items(rsvqa_root):
    items = datasets.rsvqa_lr(rsvqa_root, [1, 2])
    assert [(i.item_id, i.qtype, i.kind, i.references) for i in items] == [
        ("1", "presence", AnswerKind.YES_NO, ["yes"]),
        ("2", "count", AnswerKind.NUMBER, ["3"]),
    ]
    assert items[0].files[0][0].endswith("Images_LR/7.tif")
    assert items[0].benchmark_mode is False  # RSVQA-LR images are GeoTIFFs


def test_cdvqa_loader_pairs_im1_before_im2(tmp_path):
    folder = tmp_path / "CDVQA"
    folder.mkdir()
    (folder / "Test_questions.json").write_text(json.dumps({"questions": [
        {"id": 5, "img_id": 9, "type": "change_to_what", "question": "Changed to what?", "active": True}]}))  # fmt: skip
    (folder / "Test_answers.json").write_text(
        json.dumps({"answers": [{"question_id": 5, "answer": "buildings"}]})
    )
    (folder / "Test_images.json").write_text(
        json.dumps({"images": [{"id": 9, "file_name": "00042.png"}]})
    )
    (item,) = datasets.cdvqa(tmp_path, [5])
    assert [name for _, name in item.files] == ["before_00042.png", "after_00042.png"]
    assert item.files[0][0].endswith("SECOND/train/im1/00042.png")
    assert item.kind == AnswerKind.CDVQA_TARGET_CLASS and item.benchmark_mode


def test_run_records_scores_and_resumes(rsvqa_root, tmp_path):
    registry, fake = registry_with(answer="Yes, there is one road.")
    items = datasets.rsvqa_lr(rsvqa_root, [1, 2])
    out = tmp_path / "results" / "rsvqa.jsonl"

    assert run(items, registry, out, log=lambda *_: None, vlm_id=VLM) == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["item_id"], r["extracted"], r["correct"]) for r in rows] == [
        ("1", "yes", True),  # presence: "Yes, ..." -> yes == yes
        ("2", "1", False),  # count: "one road" -> 1, reference 3
    ]
    assert rows[0]["status"] == "ok" and rows[0]["model"]["is_mock"] is False
    assert rows[0]["routes"] == [VLM]  # single-image choice is recorded too
    assert len(fake.requests) == 2

    # Resume: nothing left to do, nothing re-asked, one more run record.
    assert run(items, registry, out, log=lambda *_: None, vlm_id=VLM) == 0
    assert len(fake.requests) == 2
    assert len(out.with_suffix(".runs.jsonl").read_text().splitlines()) == 2


def test_failures_are_recorded_and_scored_wrong(rsvqa_root, tmp_path):
    registry, _ = registry_with(error=ModelOutputError("hit its output limit"))
    out = tmp_path / "r.jsonl"
    run(datasets.rsvqa_lr(rsvqa_root, [1]), registry, out, log=lambda *_: None, vlm_id=VLM)
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert row["status"] == "inference_failed" and row["answer"] is None
    assert row["correct"] is False and row["extracted"] is None


def test_model_outage_stops_the_run_without_recording(rsvqa_root, tmp_path):
    registry, _ = registry_with(error=ModelUnavailableError("Ollama is not running"))
    out = tmp_path / "r.jsonl"
    with pytest.raises(RunAborted):
        run(datasets.rsvqa_lr(rsvqa_root, [1, 2]), registry, out, log=lambda *_: None, vlm_id=VLM)
    assert not out.exists() or out.read_text() == ""


def test_mocks_are_refused(rsvqa_root, tmp_path):
    card = ModelCard.model_validate(MOCK_CARD)
    registry = ModelRegistry([card], allow_mocks=True, factories={"mock": MockVLMAdapter})
    with pytest.raises(RunAborted, match="mock"):
        run(datasets.rsvqa_lr(rsvqa_root, [1]), registry, tmp_path / "r.jsonl",
            log=lambda *_: None, vlm_id="mock-vlm")  # fmt: skip


def test_vlm_only_mode_sends_images_and_question_straight_to_the_model(rsvqa_root, tmp_path):
    registry, fake = registry_with(answer="No.")
    out = tmp_path / "r.jsonl"
    run(datasets.rsvqa_lr(rsvqa_root, [1]), registry, out, mode="vlm_only",
        log=lambda *_: None, vlm_id=VLM)  # fmt: skip
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert row["task_type"] == "vlm_only" and row["extracted"] == "no" and row["correct"] is False
    (request,) = fake.requests
    assert request.question == "Is there a road?" and len(request.images) == 1

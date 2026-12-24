"""M6.4 report: tampering tests on a temporary copy, and the real saved records (read-only).

The records in results/m6/ hold third-party text and are not in the repository, so in a fresh
clone the tests that read them are skipped. The metric and counting tests always run.
"""

import json
import shutil

import pytest

from satquery.core.config import REPO_ROOT
from satquery.evaluation import metrics, metrics_check, report

SAVED = REPO_ROOT / "results" / "m6"
needs_records = pytest.mark.skipif(
    not (SAVED / "cdvqa_test1.jsonl").exists(), reason="saved M6.3 records not present"
)


@pytest.fixture
def copy(tmp_path):
    """The report's inputs in a temporary folder, safe to damage."""
    if not SAVED.exists():
        pytest.skip("saved M6.3 records not present")
    shutil.copytree(SAVED, tmp_path / "results" / "m6")
    for rel in [report.SUBSETS, report.OFFICIAL, *report.HASHED_CODE.values()]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / rel, tmp_path / rel)
    return tmp_path


def edit(root, stem, change):
    """Apply `change` to the list of records of one file."""
    path = root / "results" / "m6" / f"{stem}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def problems(root):
    return report.check(root, report.load(root))


# --- Metric check --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", metrics_check.EXAMPLES)
def test_both_metric_implementations_agree(name):
    for metric, ours, other in metrics_check.compare(metrics_check.EXAMPLES[name]):
        assert ours == pytest.approx(other, abs=report.METRIC_TOLERANCE), metric


def test_second_implementation_on_hand_computed_values():
    bleu = metrics_check.reference_bleu4([("the cat sat on a mat", ["the cat sat on the mat"])])
    assert bleu == pytest.approx(100 * (5 / 6 * 3 / 5 * 2 / 4 * 1 / 3) ** 0.25)
    rouge = metrics_check.reference_rouge_l([("red roof", ["a red roof house"])])
    assert rouge == pytest.approx(100 * 2.44 * 0.5 / (0.5 + 1.44))
    assert metrics_check.reference_cider_d(metrics_check.EXAMPLES["identical"]) == pytest.approx(10)


def test_metric_disagreement_is_flagged(copy, monkeypatch):
    monkeypatch.setattr(metrics, "cider_d", lambda *a, **k: 5.0)
    assert any("CIDEr-D differs between implementations" in p for p in problems(copy))


def test_official_scores_from_other_text_are_flagged(copy, monkeypatch):
    path = copy / report.OFFICIAL
    saved = json.loads(path.read_text())
    path.write_text(json.dumps(saved | {"captions_sha256": "0", "examples_sha256": "0"}))
    found = problems(copy)
    assert any("other captions" in p for p in found)
    assert any("other fixed sentences" in p for p in found)


# --- Discrepancies are found, not hidden -----------------------------------------------------------


def test_untouched_copy_has_no_problem(copy):
    assert problems(copy) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: rows.pop(), "1 frozen items missing"),
        (lambda rows: rows.append(rows[0]), "duplicate item IDs"),
        (lambda rows: rows[0].update(correct=not rows[0]["correct"]), "1 saved scores differ"),
        (lambda rows: rows[0].update(qtype="other"), "question types differ"),
        (lambda rows: rows[0]["model"].update(is_mock=True), "mock"),
        (lambda rows: rows[0]["model"].update(version="other"), "different model versions"),
    ],
)
def test_changed_records_are_flagged(copy, change, message):
    edit(copy, "rsvqa_lr_vqa", change)
    text, found = report.build(copy)
    assert any(message in p for p in found)
    assert "DISCREPANCIES FOUND" in text
    assert "no discrepancy found" not in text


@pytest.mark.parametrize("path", [report.SUBSETS, "backend/satquery/evaluation/normalise.py"])
def test_changed_frozen_file_is_flagged(copy, path):
    with (copy / path).open("a") as f:
        f.write("\n")
    assert any("differs from the file on disk" in p for p in problems(copy))


def test_two_records_on_one_line_are_refused(copy):
    path = copy / "results" / "m6" / "cdvqa_test1.jsonl"
    path.write_text(path.read_text().replace("}\n{", "}{", 1))
    with pytest.raises(ValueError, match="line 1"):
        report.load(copy)


# --- Counting ------------------------------------------------------------------------------------


def row(**kw):
    base = {"kind": "yes_no", "references": ["no"], "correct": False, "status": "ok",
            "extracted": None, "qtype": "q"}  # fmt: skip
    return base | kw


@pytest.mark.parametrize(
    ("fields", "label"),
    [
        ({"correct": True, "extracted": "no"}, "correct"),
        ({"extracted": "yes"}, "wrong"),
        ({}, "unreadable"),
        ({"status": "needs_clarification"}, "refused"),
        ({"status": "unsupported_task"}, "refused"),
        ({"status": "inference_failed"}, "failed"),
    ],
)
def test_outcome(fields, label):
    assert report.outcome(row(**fields)) == label


def test_baselines():
    rows = [row(), row(), row(references=["Yes"]), row(qtype="n", kind="number", references=["2"])]
    assert report.majority(rows[:3]) == ("no", 2)
    assert report.always_no(rows[:3]) == 2
    assert report.always_no(rows[3:]) is None
    assert report.majority_total(rows) == 3  # 2 of type q + 1 of type n


# --- The real records -------------------------------------------------------------------------------


@needs_records
def test_real_report_numbers():
    text, found = report.build(REPO_ROOT)
    assert found == []
    for expected in [
        "152/300 (50.7 %)", "133/200 (66.5 %)", "25/300 (8.3 %)", "80/300 (26.7 %)",
        "BLEU-4 2.21, ROUGE-L 20.73", "CIDEr-D 0.0796",
        "289 records were made before that start and 11 after it",
    ]:  # fmt: skip
        assert expected in text


@needs_records
def test_report_is_repeatable_and_embeds_no_image():
    text, _ = report.build(REPO_ROOT)
    assert text == report.build(REPO_ROOT)[0]
    assert "![" not in text
    assert "<img" not in text


@needs_records
def test_report_does_not_quote_reference_captions():
    text, _ = report.build(REPO_ROOT)
    captions = json.loads("[" + ",".join((SAVED / "vrsbench_caption.jsonl").read_text().splitlines()) + "]")  # fmt: skip
    assert not any(ref in text for r in captions for ref in r["references"])


@needs_records
def test_building_leaves_saved_records_unchanged():
    before = {p.name: report.sha256(p) for p in SAVED.iterdir()}
    report.build(REPO_ROOT)
    assert before == {p.name: report.sha256(p) for p in SAVED.iterdir()}

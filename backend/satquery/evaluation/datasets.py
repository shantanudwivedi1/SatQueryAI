"""Load benchmark items for M6 from the downloaded datasets (outside the repository).

Each loader returns `Item`s for a list of IDs (normally the frozen IDs in
eval/subsets/m6_subsets.json). Expected layout under one root folder (e.g. ~/Datasets):

    RSVQA_LR/LR_split_test_{questions,answers,images}.json, RSVQA_LR/Images_LR/<id>.tif
    VRSBench/VRSBench_EVAL_{Cap,vqa}.json, VRSBench/images/<image_id>
    CDVQA/Test_{questions,answers,images}.json, SECOND/train/{im1,im2}/<file_name>
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from satquery.evaluation.normalise import AnswerKind


@dataclass(frozen=True)
class Item:
    benchmark: str
    item_id: str  # unique within the benchmark
    qtype: str  # question type, for per-type accuracy
    files: list[tuple[str, str]]  # (path, name given to the system)
    query: str
    references: list[str]  # one or more reference answers / captions
    kind: AnswerKind | None  # None for captions (scored with caption metrics)
    benchmark_mode: bool = False  # PNG/JPEG inputs need it
    extra: dict = field(default_factory=dict)


def _json(path: Path, key: str | None = None):
    data = json.loads(path.read_text())
    return data[key] if key else data


RSVQA_KIND = {
    "presence": AnswerKind.YES_NO,
    "comp": AnswerKind.YES_NO,
    "count": AnswerKind.NUMBER,
    "rural_urban": AnswerKind.RURAL_URBAN,
}


def rsvqa_lr(root: Path, question_ids: list[int]) -> list[Item]:
    folder = root / "RSVQA_LR"
    questions = {q["id"]: q for q in _json(folder / "LR_split_test_questions.json", "questions")}
    answers = {a["id"]: a for a in _json(folder / "LR_split_test_answers.json", "answers")}
    items = []
    for qid in question_ids:
        q = questions[qid]
        answer = answers[q["answers_ids"][0]]["answer"]
        image = folder / "Images_LR" / f"{q['img_id']}.tif"
        items.append(
            Item(
                "rsvqa_lr_vqa", str(qid), q["type"], [(str(image), image.name)], q["question"],
                [answer], RSVQA_KIND[q["type"]], benchmark_mode=False,
            )
        )  # fmt: skip
    return items


def vrsbench_caption(root: Path, image_ids: list[str]) -> list[Item]:
    folder = root / "VRSBench"
    by_image: dict[str, list[dict]] = {}
    for c in _json(folder / "VRSBench_EVAL_Cap.json"):
        by_image.setdefault(c["image_id"], []).append(c)
    items = []
    for image_id in image_ids:
        entries = by_image[image_id]
        image = folder / "images" / image_id
        items.append(
            Item(
                "vrsbench_caption", image_id, "caption", [(str(image), image_id)],
                entries[0]["question"], [e["ground_truth"] for e in entries], None,
                benchmark_mode=True,
            )
        )  # fmt: skip
    return items


VRSBENCH_KIND = {"object existence": AnswerKind.YES_NO, "object quantity": AnswerKind.NUMBER}


def vrsbench_vqa(root: Path, question_ids: list[int]) -> list[Item]:
    folder = root / "VRSBench"
    questions = {q["question_id"]: q for q in _json(folder / "VRSBench_EVAL_vqa.json")}
    items = []
    for qid in question_ids:
        q = questions[qid]
        image = folder / "images" / q["image_id"]
        items.append(
            Item(
                "vrsbench_vqa_closed", str(qid), q["type"], [(str(image), q["image_id"])],
                q["question"], [q["ground_truth"]], VRSBENCH_KIND[q["type"]], benchmark_mode=True,
            )
        )  # fmt: skip
    return items


CDVQA_KIND = {
    "change_or_not": AnswerKind.YES_NO,
    "increase_or_not": AnswerKind.YES_NO,
    "decrease_or_not": AnswerKind.YES_NO,
    "change_ratio": AnswerKind.RATIO_BUCKET,
    "change_ratio_types": AnswerKind.RATIO_OR_ZERO,
    "change_to_what": AnswerKind.CDVQA_TARGET_CLASS,
    "largest_change": AnswerKind.CDVQA_CLASS,
    "smallest_change": AnswerKind.CDVQA_CLASS,
}


def cdvqa(root: Path, question_ids: list[int]) -> list[Item]:
    folder, second = root / "CDVQA", root / "SECOND" / "train"
    questions = {q["id"]: q for q in _json(folder / "Test_questions.json", "questions")}
    answers = {
        a["question_id"]: a["answer"] for a in _json(folder / "Test_answers.json", "answers")
    }
    images = {i["id"]: i["file_name"] for i in _json(folder / "Test_images.json", "images")}
    items = []
    for qid in question_ids:
        q = questions[qid]
        name = images[q["img_id"]]
        files = [
            (str(second / "im1" / name), f"before_{name}"),  # upload order = date order
            (str(second / "im2" / name), f"after_{name}"),
        ]
        items.append(
            Item(
                "cdvqa_test1", str(qid), q["type"], files, q["question"], [answers[qid]],
                CDVQA_KIND[q["type"]], benchmark_mode=True, extra={"pair": name},
            )
        )  # fmt: skip
    return items


def from_subsets(root: Path, subsets: dict, benchmark: str) -> list[Item]:
    """All items of one benchmark from the frozen subset file, in a stable order."""
    entry = subsets[benchmark]
    if benchmark == "vrsbench_caption":
        return vrsbench_caption(root, entry["image_ids"])
    ids = [i for _, group in sorted(entry["question_ids"].items()) for i in group]
    loader = {"rsvqa_lr_vqa": rsvqa_lr, "vrsbench_vqa_closed": vrsbench_vqa, "cdvqa_test1": cdvqa}
    return loader[benchmark](root, ids)

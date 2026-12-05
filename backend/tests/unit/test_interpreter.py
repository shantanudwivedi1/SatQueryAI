"""Rule-based interpreter: each rule, rule order, explicit tasks, and refusing to guess.

These are behaviour tests of the rules as specified in the approved plan. The
accuracy number comes from scripts/m3_routing_eval.py on the frozen set.
"""

import pytest

from satquery.agent.interpreter import interpret
from satquery.agent.schemas import RequestedTask, TaskType, UnsupportedReason

AUTO = RequestedTask.AUTO


def run(query: str, files: int = 1, requested: RequestedTask = AUTO):
    return interpret(query, requested, files)


@pytest.mark.parametrize(
    "query",
    [
        "Is there a river?",
        "what is the dominant land cover",
        "Are fields visible",
        "How many buildings are there?",
        "Could this be farmland?",
        "trees?",
    ],
)
def test_questions_become_vqa(query):
    result = run(query)
    assert (result.outcome, result.task_type) == ("task", TaskType.VQA_SINGLE)


@pytest.mark.parametrize(
    "query",
    [
        "Describe this image",
        "Give me a caption",
        "Summarize the scene",
        "summarise it",
        "What does this image show?",
        "Provide an overview",
        "Can you describe the area?",
    ],
)
def test_description_requests_become_caption(query):
    result = run(query)
    assert (result.outcome, result.task_type) == ("task", TaskType.CAPTION)


@pytest.mark.parametrize(
    "query, reason",
    [
        ("What changed here?", UnsupportedReason.CHANGE),
        ("Show me the before and after", UnsupportedReason.CHANGE),
        ("Compare with 2019", UnsupportedReason.CHANGE),
        ("Has it grown over time?", UnsupportedReason.CHANGE),
        ("What happened since 2015?", UnsupportedReason.CHANGE),
        ("Is this a SAR image?", UnsupportedReason.SAR),
        ("Explain the radar backscatter", UnsupportedReason.SAR),
        ("Where is the lake?", UnsupportedReason.GROUNDING),
        ("Locate the stadium", UnsupportedReason.GROUNDING),
        ("Draw a bounding box around it", UnsupportedReason.GROUNDING),
        ("Highlight the roads", UnsupportedReason.GROUNDING),
        ("What is the area of the lake?", UnsupportedReason.MEASUREMENT),
        ("How many km² is urban?", UnsupportedReason.MEASUREMENT),
        ("how many square kilometres of water", UnsupportedReason.MEASUREMENT),
        ("What percentage of it is forest?", UnsupportedReason.MEASUREMENT),
    ],
)
def test_out_of_scope_requests_are_unsupported_with_a_reason(query, reason):
    result = run(query)
    assert result.outcome == "unsupported"
    assert result.unsupported_reason == reason
    assert result.message and result.matched


def test_unsupported_beats_question_form():
    # "Where is ...?" is a question, but grounding must win (rule order).
    assert run("Where is the river?").unsupported_reason == UnsupportedReason.GROUNDING


def test_caption_beats_question_form():
    assert run("Could you describe this?").task_type == TaskType.CAPTION


def test_word_boundaries_prevent_false_matches():
    # "exchange" contains "change"; "sarcastic" contains "sar"
    assert run("Is there a currency exchange building?").task_type == TaskType.VQA_SINGLE
    assert run("Is this sarcastic?").task_type == TaskType.VQA_SINGLE


@pytest.mark.parametrize("query", ["", "   ", "roads", "hello", "Hyderabad"])
def test_no_guessing_when_nothing_matches(query):
    result = run(query)
    assert result.outcome == "clarify"
    assert "Ask a question" in result.message


def test_two_files_without_change_wording_ask_to_rephrase():
    # M5.2: two images are now supported for change questions only.
    result = run("Describe this image", files=2)
    assert result.outcome == "clarify" and "changes between them" in result.message


def test_explicit_task_skips_the_rules():
    result = run("roads", requested=RequestedTask.CAPTION)
    assert (result.task_type, result.source) == (TaskType.CAPTION, "user")
    result = run("what changed?", requested=RequestedTask.VQA)
    assert (result.task_type, result.source) == (TaskType.VQA_SINGLE, "user")


def test_explicit_vqa_without_question_asks_for_one():
    assert run("  ", requested=RequestedTask.VQA).outcome == "clarify"


def test_case_and_spacing_do_not_matter():
    assert run("  DESCRIBE   this   IMAGE ").task_type == TaskType.CAPTION


# --- M3 review: regression tests for the three serious misroutes -----------------


@pytest.mark.parametrize(
    "query, reason",
    [
        # measurement (original: "How many hectares of farmland are there?")
        ("How many hectares of farmland are there?", UnsupportedReason.MEASUREMENT),
        ("What is the extent in hectares?", UnsupportedReason.MEASUREMENT),
        ("How many acres are cultivated?", UnsupportedReason.MEASUREMENT),
        ("How much area is covered by water?", UnsupportedReason.MEASUREMENT),
        ("Is the lake bigger than 4 km²?", UnsupportedReason.MEASUREMENT),
        ("Is the city larger than 100 square kilometres?", UnsupportedReason.MEASUREMENT),
        # change (original: "Has new construction appeared here recently?")
        ("Has new construction appeared here recently?", UnsupportedReason.CHANGE),
        ("Are there newly built houses?", UnsupportedReason.CHANGE),
        ("Has any building disappeared?", UnsupportedReason.CHANGE),
        ("Is there new construction near the lake?", UnsupportedReason.CHANGE),
        # SAR (original: "What does the VV polarisation tell us?")
        ("What does the VV polarisation tell us?", UnsupportedReason.SAR),
        ("Explain the polarization of this image", UnsupportedReason.SAR),
        ("What does the VH band show?", UnsupportedReason.SAR),
        ("Is this Sentinel-1 data?", UnsupportedReason.SAR),
    ],
)
def test_review_misroutes_are_unsupported(query, reason):
    result = run(query)
    assert (result.outcome, result.unsupported_reason) == ("unsupported", reason)


@pytest.mark.parametrize(
    "query",
    [
        "Does a road appear in this image?",  # "appear" (present) is not a change
        "Is there a highway?",  # contains "hv"-like letters but not the token
        "Is this a Sentinel-2 image?",  # optical satellite, not SAR
        "Is the built-up area dense?",  # "area" alone is not a measurement
        "Are there new roads?",  # only "new construction/newly built" were added
    ],
)
def test_review_rules_do_not_over_trigger(query):
    assert run(query).task_type == TaskType.VQA_SINGLE

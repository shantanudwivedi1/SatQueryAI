"""M7.2 rules for optical + radar questions. Own examples, not the frozen set."""

import pytest

from satquery.agent.interpreter import interpret
from satquery.agent.schemas import RequestedTask, TaskType, UnsupportedReason
from satquery.core.schemas import Modality

O, S, U = Modality.MULTISPECTRAL, Modality.SAR, Modality.UNKNOWN


def ask(query, sensors=(O, S)):
    return interpret(query, RequestedTask.AUTO, 2, list(sensors) if sensors else None)


@pytest.mark.parametrize(
    ("query", "topic", "form", "sensors"),
    [
        ("Can you see water in either picture?", "water", "yes_no", ["optical", "radar"]),
        ("Percentage of vegetation in the radar image", "vegetation", "amount", ["radar"]),
        ("Is the optical water map confirmed by SAR?", "water", "agreement", ["optical", "radar"]),
        ("Mark the forest on the map", "vegetation", "where", ["optical", "radar"]),
        ("Give me an overview of the pair", "overview", "describe", ["optical", "radar"]),
        ("Is there more water than vegetation?", "overview", "amount", ["optical", "radar"]),
    ],
)
def test_comparison_questions(query, topic, form, sensors):
    r = ask(query)
    assert r.task_type == TaskType.CROSS_MODAL
    assert (r.topic, r.form, r.sensors) == (topic, form, sensors)


@pytest.mark.parametrize("query", ["Did water {}?", "Has water {}?", "Have the water areas {}?"])
@pytest.mark.parametrize("verb", ["increase", "increased", "change", "changed"])
def test_did_and_have_wording_get_the_same_route(query, verb):
    """M6 found that small wording changes flipped the route; here they must not."""
    assert ask(query.format(verb)).unsupported_reason == UnsupportedReason.CHANGE


@pytest.mark.parametrize(
    "query", ["Is there a river?", "Are there trees?", "Is the lake bigger than the park?"]
)
def test_no_yes_or_no_for_claims_the_maps_cannot_support(query):
    assert ask(query).form != "yes_no"


def test_first_image_follows_the_upload_order():
    assert ask("Is there water in the first image?", (O, S)).sensors == ["optical"]
    assert ask("Is there water in the first image?", (S, O)).sensors == ["radar"]
    assert ask("Is there water in the second image?", (O, S)).sensors == ["radar"]


def test_out_of_scope_and_unclear():
    assert ask("How tall are the towers?").unsupported_reason == UnsupportedReason.NOT_MEASURED
    assert ask("Outline the pond").unsupported_reason == UnsupportedReason.GROUNDING
    assert ask("Is this place flooding?").outcome == "clarify"
    assert ask("Is there a harbour?").outcome == "clarify"
    assert ask("Describe the first image").outcome == "clarify"


def test_the_same_words_depend_on_the_sensors():
    q = "Is there water?"
    assert ask(q, (O, O)).outcome == "clarify"
    assert ask(q, (S, S)).unsupported_reason == UnsupportedReason.SAR
    assert ask(q, (O, U)).unsupported_reason == UnsupportedReason.UNKNOWN_SENSOR
    assert ask(q, None).outcome == "clarify"  # sensors not known to the caller: M5 rules


def test_change_rules_are_untouched_for_two_optical_images():
    for sensors in ((O, O), (O, U), None):
        assert ask("What changed?", sensors).task_type == TaskType.CHANGE_DESCRIBE
    assert ask("What changed?", (U, S)).unsupported_reason == UnsupportedReason.UNKNOWN_SENSOR

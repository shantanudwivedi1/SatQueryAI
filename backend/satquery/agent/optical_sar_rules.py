"""Rules for a question about one optical and one radar image (M7.2). No AI model.

Written after the question set was frozen (commit 29b8c5f). First match wins:

  1 flooding                      -> clarify (one pair shows water, not whether it is a flood)
  2 change over time              -> unsupported (two different sensors cannot show it)
  3 boxes, outlines, coordinates  -> unsupported
  4 things the maps don't measure -> unsupported (buildings, depth, crops, accuracy, ...)
  5 water and/or vegetation words -> cross_modal on that topic
  6 comparing or describing both  -> cross_modal, overview (water and vegetation)
  7 anything else                 -> clarify
"""

import re

from satquery.agent.schemas import Interpretation, TaskType, UnsupportedReason

_FLOOD = re.compile(r"\bflood(s|ed|ing)?\b")
_CHANGE = re.compile(
    r"\bchang(e|es|ed|ing)\b|\bover time\b|\bbefore and after\b|\bsince\b|\bbetween the two dates\b"
    r"|\bnew(ly)? (construction|built|constructed|buildings?|roads?)\b|\b(dis)?appeared\b"
    r"|\b(shr(ink|inks|ank|unk|inking)|grow(s|n|ing)?|grew|expand(s|ed|ing)?|reced(e|es|ed|ing))\b"
    r"|\b(in|de)creas(e|es|ed|ing)\b|\bdried up\b"
)
_GROUNDING = re.compile(r"\bbounding box(es)?\b|\bdraw\b|\boutline\b|\bcoordinates\b")
_NOT_MEASURED = re.compile(
    r"\b(buildings?|houses?|roads?|streets?|bridges?|railways?|airports?|runways?|factor(y|ies)|"
    r"urban|city|built[- ]?up|ships?|boats?|vehicles?|cars?|people|population|"
    r"crops?|species|soil|moist(ure)?|biomass|health(y)?|"
    r"deep|depth|pollut(ed|ion)|quality|temperature|height|tall|elevation|"
    r"accura(te|cy)|cloudy|cloud cover|covered (by|in|with) clouds?)\b"
    r"|\bwhich (sensor|image|one) is (right|correct|better|wrong)\b"
)
_WATER = re.compile(
    r"\b(water|lakes?|reservoirs?|ponds?|rivers?|canals?|streams?|sea|ocean|ndwi)\b"
)
_VEGETATION = re.compile(
    r"\b(vegetation|vegetated|green(ery| cover| areas?)|plants?|trees?|forests?|grass(land)?|ndvi)\b"
)
_ONE_IMAGE = re.compile(r"\b(first|second|1st|2nd) (image|picture|photo|file)\b")
_OVERVIEW = re.compile(
    r"\bcompar(e|es|ed|ing|ison)\b|\bdifferen(t|ce|ces)\b|\banaly[sz](e|es|ed|ing|is)\b"
    r"|\bdescri(be|bes|bed|bing|ption)\b|\bsummar(y|i[sz]e)\b|\boverview\b"
    r"|\bboth (images?|sensors?)\b|\b(optical|radar|sar) (and|vs|versus|\+|with) "
    r"|\b(radar|sar|optical)\b.*\b(add|adds|contribute|contributes)\b"
)

_RADAR = re.compile(r"\b(radar|sar|sentinel-?1|vv|vh|backscatter)\b")
_OPTICAL = re.compile(r"\b(optical|sentinel-?2|ndvi|ndwi)\b")

_AGREEMENT = re.compile(
    r"\b(dis)?agree(s|ment)?\b|\bconfirm(s|ed)?\b|\bonly\b|\bmiss(es|ed)?\b|\btrust\b|\breliable\b"
    r"|\bhidden\b|\bunder (the )?clouds?\b|\bcompar(e|es|ed|ing|ison)\b|\bdifferen(t|ce|ces)\b"
    r"|\b(add|adds|contribute|contributes)\b"
)
_AMOUNT = re.compile(
    r"\bhow (much|many|big|large|extensive)\b|\bpercent(age)?\b|\b(share|fraction|proportion)\b"
    r"|\barea of\b|\bhectares?\b|\bkm2\b|\bkm²|\bsquare (kilo)?met(re|er)s?\b"
    r"|\b(more|most|less|larger|bigger|smaller)\b"
)
_WHERE = re.compile(r"\bwhere\b|\bshow\b|\bmap\b|\bhighlight\b|\blocat(e|ion|ed)\b|\bmark\b")
# "Yes" or "No" is given only to questions about PRESENCE. Any other yes/no question ("Is the lake
# bigger than the park?") gets the measured facts without a yes or no.
_YES_NO = re.compile(
    r"^(is|are) there\b|^(is|are|do|does|did|has|have|can|could)\b.*"
    r"\b(visible|present|see|sees|seen|detect(s|ed)?|find|finds|found|contain|contains)\b"
)
# The maps show water or vegetation, not which kind. A lake or reservoir is open water, so "yes" is
# fair; a river or a forest is a claim about the kind.
KIND = re.compile(
    r"\b(ponds?|rivers?|canals?|streams?|sea|ocean|trees?|forests?|grass(land)?|lakes?|reservoirs?)\b"
)
_KIND_NEEDS_MORE = re.compile(
    r"\b(ponds?|rivers?|canals?|streams?|sea|ocean|trees?|forests?|grass(land)?)\b"
)

CLARIFY = (
    "With an optical and a radar image you can ask about water or vegetation, e.g. 'Is there "
    "water?', 'How much vegetation is there?' or 'Do the two sensors agree on the water?'. "
    "To ask about one image, upload only that image."
)
FLOOD_CLARIFY = (
    "One optical and one radar image can show where there is water, but not whether it is flooding "
    "or normal water. Ask 'Where is the water?', or compare two dates from the same sensor type."
)
MESSAGES = {
    UnsupportedReason.CHANGE: (
        "An optical and a radar image cannot show change over time: they measure different things. "
        "Upload two optical images from different dates for that. With this pair you can ask about "
        "water or vegetation."
    ),
    UnsupportedReason.GROUNDING: (
        "Drawing boxes or outlines and giving coordinates is not available. You can ask for a "
        "water or vegetation map instead."
    ),
    UnsupportedReason.NOT_MEASURED: (
        "The optical and radar maps measure only water and vegetation, so this cannot be answered "
        "from them. They also have no ground truth, so they cannot say which sensor is right."
    ),
}


def _task(topic: str, form: str, sensors: list[str], rule: str, matched: str) -> Interpretation:
    return Interpretation(
        outcome="task", task_type=TaskType.CROSS_MODAL, source="rules", rule=rule,
        matched=matched, topic=topic, form=form, sensors=sensors,
    )  # fmt: skip


def _clarify(rule: str, message: str = CLARIFY, matched: str | None = None) -> Interpretation:
    return Interpretation(
        outcome="clarify", source="rules", rule=rule, message=message, matched=matched
    )


def _form(text: str) -> str:
    if _AGREEMENT.search(text):
        return "agreement"
    if _AMOUNT.search(text):
        return "amount"
    if _WHERE.search(text):
        return "where"
    if _YES_NO.search(text) and not _KIND_NEEDS_MORE.search(text) and " no " not in text:
        return "yes_no"
    return "describe"


def _sensors(text: str, form: str, radar_first: bool) -> list[str]:
    """Which maps the reply needs. One sensor only when the question names just that one."""
    radar, optical = bool(_RADAR.search(text)), bool(_OPTICAL.search(text))
    if match := _ONE_IMAGE.search(text):
        is_first = match.group(1) in ("first", "1st")
        radar, optical = (is_first == radar_first) or radar, (is_first != radar_first) or optical
    if form == "agreement" or radar == optical:
        return ["optical", "radar"]
    return ["radar"] if radar else ["optical"]


def interpret_optical_sar(text: str, radar_first: bool) -> Interpretation:
    """`text` is lower-case with single spaces."""
    if match := _FLOOD.search(text):
        return _clarify("flood", FLOOD_CLARIFY, match.group(0))
    for reason, pattern in (
        (UnsupportedReason.CHANGE, _CHANGE),
        (UnsupportedReason.GROUNDING, _GROUNDING),
        (UnsupportedReason.NOT_MEASURED, _NOT_MEASURED),
    ):
        if match := pattern.search(text):
            return Interpretation(
                outcome="unsupported", unsupported_reason=reason, source="rules",
                rule=f"optical_sar_{reason.value}", matched=match.group(0), message=MESSAGES[reason],
            )  # fmt: skip

    form = _form(text)
    sensors = _sensors(text, form, radar_first)
    water, vegetation = _WATER.search(text), _VEGETATION.search(text)
    if water or vegetation:
        topic = "overview" if water and vegetation else "water" if water else "vegetation"
        matched = " + ".join(m.group(0) for m in (water, vegetation) if m)
        return _task(topic, form, sensors, "optical_sar_topic", matched)
    if (match := _OVERVIEW.search(text)) and not _ONE_IMAGE.search(text):
        form = form if form in ("agreement", "where", "amount") else "describe"
        return _task("overview", form, ["optical", "radar"], "optical_sar_overview", match.group(0))
    return _clarify("optical_sar_no_topic")

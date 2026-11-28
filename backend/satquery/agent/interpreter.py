"""Rule-based task interpreter (ADR-016: no LLM fallback in M3).

Decides what the user wants from their text and the number of uploaded files.
Rules are checked top to bottom; the first match wins:

  1. task set explicitly by the caller           -> that task
  2. two files                                    -> unsupported (two_images)
  3. recognised but not built yet                 -> unsupported (change, sar, grounding, measurement)
  4. description wording                          -> caption
  5. question form                                -> vqa_single
  6. anything else (including empty text)         -> needs clarification

It never guesses: if nothing matches, it asks the user to rephrase.
The rules come from the approved M3 plan (section E), written after the routing
evaluation set was frozen (commit b52acab); initial score 81.7 %. After review,
three rules were widened to fix serious misroutes found on that set (marked
"M3 review" below), so later scores on it are TUNED, not unbiased.
"""

import re

from satquery.agent.schemas import (
    Interpretation,
    RequestedTask,
    TaskType,
    UnsupportedReason,
)

# (rule id, reason, pattern). Word boundaries (\b) avoid matching inside other words.
_UNSUPPORTED: list[tuple[str, UnsupportedReason, re.Pattern[str]]] = [
    (
        "change",
        UnsupportedReason.CHANGE,
        re.compile(
            r"\b(chang(e|es|ed|ing)|before and after|compar(e|ed|es|ing|ison)|over time|"
            r"since (19|20)\d\d|"
            # M3 review: wording that implies a change without saying "change"
            r"new(ly)? (construction|built|constructed)|(dis)?appeared)\b"
        ),
    ),
    (
        "sar",
        UnsupportedReason.SAR,
        re.compile(
            r"\b(sar|radar|backscatter|"
            # M3 review: polarisation and radar-specific terms
            r"polari[sz]ations?|vv|vh|hh|hv|sentinel-?1)\b"
        ),
    ),
    (
        "grounding",
        UnsupportedReason.GROUNDING,
        re.compile(
            r"\b(where (is|are)|locate[sd]?|locating|bounding box(es)?|highlight(s|ed|ing)?)\b"
        ),
    ),
    (
        "measurement",
        UnsupportedReason.MEASUREMENT,
        re.compile(
            r"(\barea of\b|\bhow many (km²|km2|sq\.? ?km|square (kilo)?met(er|re)s?)|"
            r"\bpercentage of\b|"
            # M3 review: area units and "how much area", wherever they appear
            r"\b(hectares?|acres?|how much area)\b|(km²|\bkm2\b|\bsq\.? ?km\b|"
            r"\bsquare (kilo)?met(er|re)s?\b))"
        ),
    ),
]

_UNSUPPORTED_MESSAGES = {
    UnsupportedReason.CHANGE: "Change analysis between two dates is not available yet (planned for M5).",
    UnsupportedReason.SAR: "Radar (SAR) analysis is not available yet (planned for M7).",
    UnsupportedReason.GROUNDING: (
        "Locating or highlighting objects in the image is not available yet (grounding is deferred)."
    ),
    UnsupportedReason.MEASUREMENT: (
        "Area and percentage measurements need measurement tools, which are not available yet; "
        "the language model is not trusted to produce such numbers."
    ),
    UnsupportedReason.TWO_IMAGES: (
        "Analysis of two images (change over time, or optical + radar) is not available yet "
        "(planned for M5 and M7). Upload one image."
    ),
}

_CAPTION = re.compile(
    r"\b(describe[sd]?|describing|description|caption(s)?|summari[sz]e[sd]?|summary|"
    r"what does (this|the) (image|picture|scene) show|overview)\b"
)

_QUESTION_START = re.compile(
    r"^(what|which|who|why|when|how|is|are|was|were|does|do|did|can|could|has|have|"
    r"will|would|should)\b"
)

CLARIFY_MESSAGE = (
    "I could not tell what you want. Ask a question about the image "
    "(e.g. 'Is there a river?') or ask for a description (e.g. 'Describe this image')."
)


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def interpret(query: str, requested: RequestedTask, file_count: int) -> Interpretation:
    if requested == RequestedTask.CAPTION:
        return Interpretation(
            outcome="task", task_type=TaskType.CAPTION, source="user", rule="user_task"
        )
    if requested == RequestedTask.VQA:
        if not query.strip():
            return Interpretation(
                outcome="clarify",
                source="user",
                rule="user_task_no_question",
                message="A question is required for the VQA task.",
            )
        return Interpretation(
            outcome="task", task_type=TaskType.VQA_SINGLE, source="user", rule="user_task"
        )

    if file_count != 1:
        return Interpretation(
            outcome="unsupported",
            unsupported_reason=UnsupportedReason.TWO_IMAGES,
            source="rules",
            rule="file_count",
            matched=f"{file_count} files",
            message=_UNSUPPORTED_MESSAGES[UnsupportedReason.TWO_IMAGES],
        )

    text = _normalise(query)
    for rule_id, reason, pattern in _UNSUPPORTED:
        if match := pattern.search(text):
            return Interpretation(
                outcome="unsupported",
                unsupported_reason=reason,
                source="rules",
                rule=rule_id,
                matched=match.group(0),
                message=_UNSUPPORTED_MESSAGES[reason],
            )

    if match := _CAPTION.search(text):
        return Interpretation(
            outcome="task",
            task_type=TaskType.CAPTION,
            source="rules",
            rule="caption_wording",
            matched=match.group(0),
        )

    if text.endswith("?"):
        return Interpretation(
            outcome="task",
            task_type=TaskType.VQA_SINGLE,
            source="rules",
            rule="question_mark",
            matched="?",
        )
    if match := _QUESTION_START.search(text):
        return Interpretation(
            outcome="task",
            task_type=TaskType.VQA_SINGLE,
            source="rules",
            rule="question_word",
            matched=match.group(0),
        )

    return Interpretation(
        outcome="clarify", source="rules", rule="no_match", message=CLARIFY_MESSAGE
    )

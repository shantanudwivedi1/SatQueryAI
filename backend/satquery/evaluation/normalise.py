"""Turn SatQuery's sentence answers into the short answers benchmarks expect.

The system answers in sentences ("Yes: about 31% of the area changed ...", "There are
two roads."). Benchmarks score short answers ("yes", "2", "urban", "buildings",
"10_to_20"). These rules were written and frozen BEFORE any frozen-subset question was
run (M6.2); changing them after seeing results would be tuning on the test set.

Every extractor returns None when it cannot find an answer; None is scored as wrong.
"""

import re
from enum import StrEnum


class AnswerKind(StrEnum):
    YES_NO = "yes_no"
    NUMBER = "number"
    RURAL_URBAN = "rural_urban"
    RATIO_BUCKET = "ratio_bucket"  # CDVQA change_ratio: "0_to_10" ... "90_to_100"
    RATIO_OR_ZERO = "ratio_or_zero"  # CDVQA change_ratio_types: "0" or a bucket
    CDVQA_CLASS = "cdvqa_class"  # CDVQA land-cover class names (largest/smallest change)
    CDVQA_TARGET_CLASS = "cdvqa_target_class"  # CDVQA change_to_what: the class it became


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
}  # fmt: skip

# CDVQA's six land-cover classes. Checked in this order at each position of the text;
# the class mentioned FIRST in the answer wins.
_CLASS_PATTERNS = {
    "NVG_surface": r"non[- ]?vegetated|bare (soil|land|ground)|ground surface|impervious|"
    r"pavement|paved|concrete|asphalt|\broads?\b|parking",
    "low_vegetation": r"low vegetation|grass(land|es)?|\bcrops?\b|cropland|farmland|"
    r"\bfields?\b|meadow|shrubs?",
    "trees": r"\btrees?\b|forest(ed)?|woods|woodland",
    "water": r"\bwater\b|\blakes?\b|\brivers?\b|\bponds?\b|reservoir|canal",
    "buildings": r"\bbuildings?\b|houses?|built[- ]up|construction|structures?|"
    r"factor(y|ies)|warehouses?|residential|urban",
    "playgrounds": r"playgrounds?|sports? (field|ground|court)s?|stadiums?|\btracks?\b|"
    r"courts?\b",
}

_NEGATION = re.compile(r"\b(not|none|nothing|no\s+\w+)\b|n't\b")


def _clean(text: str | None) -> str:
    return (text or "").lower().strip()


def yes_no(text: str | None) -> str | None:
    """First 'yes' or 'no' word. Without one: a negation ('not', "isn't", 'none') -> 'no'."""
    t = _clean(text)
    match = re.search(r"\b(yes|no)\b", t)
    if match:
        return match.group(1)
    if _NEGATION.search(t):
        return "no"
    return None


def number(text: str | None) -> str | None:
    """First whole number (digits or a word up to twenty). 'no'/'none' alone -> '0'."""
    t = _clean(text)
    digits = re.search(r"\b\d+\b", t.replace(",", ""))
    words = re.search(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", t)
    candidates = [m for m in (digits, words) if m]
    if candidates:
        first = min(candidates, key=lambda m: m.start())
        value = first.group(0)
        return str(_NUMBER_WORDS[value]) if value in _NUMBER_WORDS else str(int(value))
    if re.search(r"\b(no|none|zero)\b", t):
        return "0"
    return None


def rural_urban(text: str | None) -> str | None:
    """Whichever of 'rural' / 'urban' appears first ('suburban' does not count as urban)."""
    match = re.search(r"\b(rural|urban)\b", _clean(text))
    return match.group(1) if match else None


def percent(text: str | None) -> float | None:
    """First percentage in the text; for a range ('10-20%', '10 to 20 %') its lower end.
    A bare number as the whole answer ('0', '35.5') counts as a percentage (the question
    asked for one). 'No change was detected' -> 0.0."""
    t = _clean(text)
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|(?:-|–|to)\s*\d+(?:\.\d+)?\s*%)", t)
    if match:
        return float(match.group(1))
    bare = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(percent)?\.?", t)
    if bare:
        return float(bare.group(1))
    if re.search(r"\bno change\b", t):
        return 0.0
    return None


def ratio_bucket(value: float | None) -> str | None:
    """CDVQA buckets: [0,10) -> '0_to_10', ..., [90,100] -> '90_to_100'."""
    if value is None:
        return None
    low = min(int(value // 10) * 10, 90)
    return f"{low}_to_{low + 10}"


def cdvqa_class(text: str | None) -> str | None:
    """The CDVQA land-cover class mentioned first in the text."""
    t = _clean(text)
    best: tuple[int, str] | None = None
    for name, pattern in _CLASS_PATTERNS.items():
        match = re.search(pattern, t)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), name)
    return best[1] if best else None


_TARGET_CUE = re.compile(r"\b(to|into|by|with|became|become|becomes|now)\b")


def cdvqa_target_class(text: str | None) -> str | None:
    """For 'what did X change to?': the first class named AFTER a cue word ('to', 'into',
    'replaced by', 'became', 'now'). Without such a class: the first class mentioned."""
    t = _clean(text)
    for cue in _TARGET_CUE.finditer(t):
        found = cdvqa_class(t[cue.end() :])
        if found:
            return found
    return cdvqa_class(t)


def extract(kind: AnswerKind, text: str | None) -> str | None:
    if kind == AnswerKind.YES_NO:
        return yes_no(text)
    if kind == AnswerKind.NUMBER:
        return number(text)
    if kind == AnswerKind.RURAL_URBAN:
        return rural_urban(text)
    if kind == AnswerKind.RATIO_BUCKET:
        return ratio_bucket(percent(text))
    if kind == AnswerKind.RATIO_OR_ZERO:
        value = percent(text)
        return "0" if value == 0 else ratio_bucket(value)
    if kind == AnswerKind.CDVQA_CLASS:
        return cdvqa_class(text)
    if kind == AnswerKind.CDVQA_TARGET_CLASS:
        return cdvqa_target_class(text)
    raise ValueError(f"Unknown answer kind: {kind}")


def reference(kind: AnswerKind, answer: str) -> str:
    """Normalise a benchmark's reference answer the same way (case, spaces)."""
    a = answer.strip()
    if kind in (AnswerKind.CDVQA_CLASS, AnswerKind.CDVQA_TARGET_CLASS):
        return a  # class names are compared exactly, e.g. 'NVG_surface'
    a = a.lower()
    if kind == AnswerKind.NUMBER and a.isdigit():
        return str(int(a))
    return a

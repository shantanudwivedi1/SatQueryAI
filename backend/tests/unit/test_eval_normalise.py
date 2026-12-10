"""Answer normalisation for M6 (frozen before any frozen-subset question was run)."""

import pytest

from satquery.evaluation.normalise import AnswerKind, extract, reference

YN, NUM, RU = AnswerKind.YES_NO, AnswerKind.NUMBER, AnswerKind.RURAL_URBAN
BUCKET, OR_ZERO, CLS = AnswerKind.RATIO_BUCKET, AnswerKind.RATIO_OR_ZERO, AnswerKind.CDVQA_CLASS
TARGET = AnswerKind.CDVQA_TARGET_CLASS


@pytest.mark.parametrize(
    ("kind", "text", "expected"),
    [
        # yes / no
        (YN, "Yes.", "yes"),
        (YN, "No, there is no water body.", "no"),
        (YN, "Yes: about 30.6% of the area covered by both images changed.", "yes"),
        (YN, "No change was detected between the two images.", "no"),
        (YN, "There isn't a road visible.", "no"),
        (YN, "The image shows a road.", None),  # no yes/no and no negation: not guessed
        (YN, None, None),
        # numbers
        (NUM, "There are 3 roads.", "3"),
        (NUM, "Two buildings are visible.", "2"),
        (NUM, "No, there are two.", "2"),
        (NUM, "There are no roads.", "0"),
        (NUM, "1,200 trees", "1200"),
        (NUM, "Several buildings.", None),
        # rural / urban
        (RU, "It is an urban area.", "urban"),
        (RU, "Rural, with farmland.", "rural"),
        (RU, "A suburban area.", None),
        # CDVQA ratios
        (BUCKET, "About 30.6% of the area changed.", "30_to_40"),
        (BUCKET, "About 9.99% changed", "0_to_10"),
        (BUCKET, "100% changed", "90_to_100"),
        (BUCKET, "No change was detected.", "0_to_10"),
        (BUCKET, "Some areas changed.", None),
        (BUCKET, "0", "0_to_10"),  # bare number as the whole answer
        (BUCKET, "35.5 percent.", "30_to_40"),
        (BUCKET, "Between 10-20% changed.", "10_to_20"),  # range: lower end
        (BUCKET, "About 10 to 20 % of it", "10_to_20"),
        (BUCKET, "There are 3 changed areas.", None),  # a number that is not a percentage
        (OR_ZERO, "No change was detected.", "0"),
        (OR_ZERO, "About 0% changed", "0"),
        (OR_ZERO, "About 4.2% changed", "0_to_10"),
        (OR_ZERO, "0", "0"),
        # CDVQA classes: first mentioned wins
        (CLS, "Mostly new buildings and some roads.", "buildings"),
        (CLS, "Bare soil was replaced by buildings.", "NVG_surface"),
        (CLS, "The fields turned into a lake.", "low_vegetation"),
        (CLS, "A new sports field appeared.", "playgrounds"),
        (CLS, "Trees were cleared.", "trees"),
        (CLS, "Something changed.", None),
        # CDVQA change_to_what: the class AFTER a cue word
        (TARGET, "Bare soil was replaced by buildings.", "buildings"),
        (TARGET, "The fields were turned into a lake.", "water"),
        (TARGET, "Mainly to low vegetation.", "low_vegetation"),
        (TARGET, "Buildings.", "buildings"),  # no cue: first class
        (TARGET, "It changed to something else.", None),
    ],
)
def test_extract(kind, text, expected):
    assert extract(kind, text) == expected


def test_reference_normalisation():
    assert reference(YN, " Yes ") == "yes"
    assert reference(NUM, "007") == "7"
    assert reference(RU, "Urban") == "urban"
    assert reference(CLS, "NVG_surface") == "NVG_surface"
    assert reference(BUCKET, "10_to_20") == "10_to_20"

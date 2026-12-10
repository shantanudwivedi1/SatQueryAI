"""Caption metrics for M6, checked on hand-computed examples."""

import math

import pytest

from satquery.evaluation.metrics import bleu, caption_scores, cider_d, rouge_l, tokenize


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("The Cat, sat. On-the mat!") == ["the", "cat", "sat", "on", "the", "mat"]


def test_identical_caption_gets_full_bleu_and_rouge():
    text = "a large building next to a parking lot with many cars"
    assert bleu([text], [[text]]) == pytest.approx(100)
    assert rouge_l(text, [text]) == pytest.approx(1.0)


def test_bleu_hand_computed():
    # cand "the cat sat on a mat" vs ref "the cat sat on the mat":
    # 1-gram 5/6, 2-gram 3/5, 3-gram 2/4, 4-gram 1/3; same length, so no brevity penalty.
    expected = 100 * (5 / 6 * 3 / 5 * 2 / 4 * 1 / 3) ** 0.25
    assert bleu(["the cat sat on a mat"], [["the cat sat on the mat"]]) == pytest.approx(
        expected, rel=1e-6
    )


def test_bleu_brevity_penalty():
    # cand is a 4-token exact prefix of a 6-token ref: all precisions 1, BP = exp(1 - 6/4).
    assert bleu(["the cat sat on"], [["the cat sat on the mat"]]) == pytest.approx(
        100 * math.exp(1 - 6 / 4), rel=1e-6
    )


def test_bleu_uses_closest_reference_length():
    cand = "the cat sat on"
    short_ref, long_ref = "the cat sat on", "the cat sat on the mat today"
    assert bleu([cand], [[long_ref, short_ref]]) == pytest.approx(100)


def test_rouge_l_hand_computed():
    # LCS("the cat sat on the mat", "the cat is on the mat") = 5; P = R = 5/6, so F = 5/6.
    assert rouge_l("the cat sat on the mat", ["the cat is on the mat"]) == pytest.approx(5 / 6)


def test_rouge_l_beta_weights_recall():
    # cand 2 tokens fully inside a 4-token ref: P = 1, R = 0.5, beta = 1.2.
    f = (1 + 1.44) * 1 * 0.5 / (0.5 + 1.44 * 1)
    assert rouge_l("red roof", ["a red roof house"]) == pytest.approx(f)


def test_cider_exact_match_scores_10_and_unrelated_scores_0():
    refs = [["a red house near a road"], ["green fields and a river"]]
    cands = ["a red house near a road", "cars parked in a lot"]
    # Image 1: identical caption -> cosine 1 at every n, no length penalty -> 10.
    # Image 2: no shared n-gram ("a" is shared? -> "a" occurs in both refs, so idf = 0).
    assert cider_d(cands, refs) == pytest.approx((10.0 + 0.0) / 2)


def test_cider_is_zero_when_every_ngram_occurs_in_all_references():
    # With one image, every reference n-gram has idf log(1/1) = 0: the toolkit gives 0 too.
    assert cider_d(["a house"], [["a house"]]) == 0.0


def test_caption_scores_keys():
    out = caption_scores(["a house"], [["a house"]])
    assert set(out) == {"BLEU-4", "ROUGE-L", "CIDEr"}

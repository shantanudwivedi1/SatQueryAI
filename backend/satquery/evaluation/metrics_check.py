"""Cross-check of metrics.py (M6.4): a second implementation, compared on fixed sentences.

This is NOT the official COCO toolkit (pycocoevalcap); scripts/m6_official_metrics.py
compares with that one, on the same sentences. This module needs no download. It is written
separately from the published formulas (Papineni et al. 2002; Lin 2004; Vedantam et al.
2015, CIDEr-D) and shares no code with metrics.py, not even the tokeniser: BLEU uses
exact fractions, ROUGE-L a recursive LCS, CIDEr-D dense NumPy vectors over the whole
vocabulary. Agreement shows metrics.py computes these formulas. It cannot show that
toolkit-specific details (above all the PTB tokeniser) agree with the official package.
"""

import hashlib
import json
import math
from fractions import Fraction
from functools import cache

import numpy as np

from satquery.evaluation import metrics

# Invented sentences (no benchmark text): (candidate, references).
EXAMPLES: dict[str, list[tuple[str, list[str]]]] = {
    "single reference": [
        ("a large airport with two runways", ["a large airport with two long runways"]),
        ("green fields beside a river", ["a river runs beside green fields and a road"]),
        ("many cars are parked near the tall building",
         ["many cars are parked in a lot near the building"]),
    ],
    "several references": [
        ("a harbour with several small boats",
         ["several small boats in a harbour", "a harbour with many boats and a pier"]),
        ("the stadium is next to a wide road",
         ["a stadium next to a wide road", "the stadium is near a road", "a sports ground"]),
    ],
    "repeated words, length gap": [
        ("houses houses houses houses and trees", ["rows of houses and some trees"]),
        ("a bridge", ["a long bridge crosses the wide river near the old town centre"]),
        ("dense forest covers the whole area with a small clearing in the middle of it",
         ["dense forest covers the area"]),
    ],
    "identical": [
        ("two ships in the open sea", ["two ships in the open sea"]),
        ("a round storage tank", ["a round storage tank"]),
    ],
}  # fmt: skip


def examples_sha256() -> str:
    return hashlib.sha256(json.dumps(EXAMPLES, sort_keys=True).encode()).hexdigest()


def _words(text: str) -> tuple[str, ...]:
    """Own tokeniser: keep letters and digits, everything else separates words."""
    return tuple("".join(ch if ch.isalnum() else " " for ch in text.casefold()).split())


def _grams(words: tuple[str, ...], n: int) -> list[tuple[str, ...]]:
    return list(zip(*(words[i:] for i in range(n)), strict=False))


def reference_bleu4(pairs: list[tuple[str, list[str]]]) -> float:
    precisions = []
    for n in range(1, 5):
        hit = total = 0
        for cand, refs in pairs:
            grams = _grams(_words(cand), n)
            total += len(grams)
            for g in set(grams):
                best = max(_grams(_words(r), n).count(g) for r in refs)
                hit += min(grams.count(g), best)
        precisions.append(Fraction(hit, total) if total else Fraction(0))
    if 0 in precisions:
        return 0.0
    c = sum(len(_words(cand)) for cand, _ in pairs)
    r = 0
    for cand, refs in pairs:
        n_cand = len(_words(cand))
        r += min((len(_words(x)) for x in refs), key=lambda n: (abs(n - n_cand), n))
    brevity = min(1.0, math.exp(1 - r / c))
    return 100 * brevity * float(math.prod(precisions)) ** 0.25


def reference_rouge_l(pairs: list[tuple[str, list[str]]]) -> float:
    def lcs(a: tuple[str, ...], b: tuple[str, ...]) -> int:
        @cache
        def go(i: int, j: int) -> int:
            if i == len(a) or j == len(b):
                return 0
            return 1 + go(i + 1, j + 1) if a[i] == b[j] else max(go(i + 1, j), go(i, j + 1))

        return go(0, 0)

    scores = []
    for cand, refs in pairs:
        c, rs = _words(cand), [_words(r) for r in refs]
        p = max(lcs(c, r) / len(c) for r in rs)
        q = max(lcs(c, r) / len(r) for r in rs)
        scores.append(2.44 * p * q / (q + 1.44 * p) if p and q else 0.0)  # beta = 1.2
    return 100 * float(np.mean(scores))


def reference_cider_d(pairs: list[tuple[str, list[str]]]) -> float:
    per_n = []
    for n in range(1, 5):
        ref_grams = [[_grams(_words(r), n) for r in refs] for _, refs in pairs]
        vocab = {g for refs in ref_grams for r in refs for g in r}
        vocab |= {g for cand, _ in pairs for g in _grams(_words(cand), n)}
        index = {g: i for i, g in enumerate(sorted(vocab))}
        df = np.zeros(len(index))
        for refs in ref_grams:
            for g in {g for r in refs for g in r}:
                df[index[g]] += 1
        idf = np.log(len(pairs)) - np.log(np.maximum(df, 1))

        def vector(grams: list, index: dict = index, idf: np.ndarray = idf) -> np.ndarray:
            counts = np.zeros(len(index))
            for g in grams:
                counts[index[g]] += 1
            return counts * idf

        images = []
        for (cand, refs), grams in zip(pairs, ref_grams, strict=True):
            v, sims = vector(_grams(_words(cand), n)), []
            for ref, rg in zip(refs, grams, strict=True):
                w = vector(rg)
                norm = np.linalg.norm(v) * np.linalg.norm(w)
                gap = len(_words(cand)) - len(_words(ref))
                sim = np.minimum(v, w) @ w / norm if norm else 0.0
                sims.append(sim * np.exp(-(gap**2) / 72))  # 2 * sigma^2, sigma = 6
            images.append(10 * np.mean(sims))
        per_n.append(np.mean(images))
    return float(np.mean(per_n))


def compare(pairs: list[tuple[str, list[str]]]) -> list[tuple[str, float, float]]:
    """(metric, value from metrics.py, value from this module)."""
    cands, refs = [c for c, _ in pairs], [r for _, r in pairs]
    return [
        ("BLEU-4", metrics.bleu(cands, refs), reference_bleu4(pairs)),
        ("ROUGE-L", metrics.rouge_l_corpus(cands, refs), reference_rouge_l(pairs)),
        ("CIDEr-D", metrics.cider_d(cands, refs), reference_cider_d(pairs)),
    ]

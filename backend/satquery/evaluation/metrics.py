"""Caption metrics: BLEU-4, ROUGE-L and CIDEr-D, following the COCO caption toolkit.

We do not use pycocoevalcap because its tokenizer needs Java. These are small Python
implementations of the same formulas (Papineni et al. 2002; Lin 2004; Vedantam et al.
2015, CIDEr-D variant as in the COCO toolkit). Differences from the toolkit, stated so
numbers are not over-read:
- Tokenisation: lowercase, punctuation removed, split on spaces (the toolkit uses the
  Stanford PTB tokenizer, which mostly does the same for plain English sentences).
- Scores are reported on a 0-100 scale for BLEU/ROUGE-L and the usual scale for CIDEr.
Each candidate may have one or more references.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

_PUNCT = re.compile(r"[^\w\s]")


def tokenize(text: str) -> list[str]:
    return _PUNCT.sub(" ", text.lower()).split()


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


# --- BLEU-4 (corpus level, as in the COCO toolkit) -------------------------------------------


def bleu(candidates: list[str], references: list[list[str]], max_n: int = 4) -> float:
    """Corpus BLEU-max_n: clipped n-gram precisions summed over the corpus, geometric mean,
    brevity penalty with the closest reference length. Tiny smoothing as in the toolkit."""
    tiny, small = 1e-15, 1e-9
    correct = [0] * max_n
    total = [0] * max_n
    cand_len = ref_len = 0
    for cand, refs in zip(candidates, references, strict=True):
        c = tokenize(cand)
        rs = [tokenize(r) for r in refs]
        cand_len += len(c)
        ref_len += min((abs(len(r) - len(c)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            counts = _ngrams(c, n)
            max_ref = Counter()
            for r in rs:
                max_ref |= _ngrams(r, n)
            correct[n - 1] += sum(min(k, max_ref[g]) for g, k in counts.items())
            total[n - 1] += max(len(c) - n + 1, 0)
    log_p = sum(math.log((correct[i] + tiny) / (total[i] + small)) for i in range(max_n)) / max_n
    ratio = (cand_len + tiny) / (ref_len + small)
    bp = 1.0 if ratio >= 1 else math.exp(1 - 1 / ratio)
    return 100 * bp * math.exp(log_p)


# --- ROUGE-L (sentence level, averaged) ---------------------------------------------------------


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(candidate: str, refs: list[str], beta: float = 1.2) -> float:
    """ROUGE-L F-score with beta = 1.2 (COCO toolkit): best precision and best recall over refs."""
    c = tokenize(candidate)
    if not c:
        return 0.0
    precisions, recalls = [], []
    for r in refs:
        rt = tokenize(r)
        lcs = _lcs(c, rt)
        precisions.append(lcs / len(c))
        recalls.append(lcs / len(rt) if rt else 0.0)
    p, r = max(precisions), max(recalls)
    if p == 0 or r == 0:
        return 0.0
    return (1 + beta**2) * p * r / (r + beta**2 * p)


def rouge_l_corpus(candidates: list[str], references: list[list[str]]) -> float:
    scores = [rouge_l(c, r) for c, r in zip(candidates, references, strict=True)]
    return 100 * sum(scores) / len(scores)


# --- CIDEr-D (COCO toolkit) ---------------------------------------------------------------------


def cider_d(
    candidates: list[str], references: list[list[str]], n: int = 4, sigma: float = 6.0
) -> float:
    """CIDEr-D: tf-idf weighted n-gram cosine similarity (n = 1..4), document frequency
    over the references of THIS corpus, Gaussian length penalty (sigma = 6), candidate
    counts clipped by reference counts, times 10, averaged over n and over images."""
    cands = [tokenize(c) for c in candidates]
    refs = [[tokenize(r) for r in rs] for rs in references]
    doc_freq: Counter = Counter()
    for rs in refs:
        seen = set()
        for r in rs:
            for k in range(1, n + 1):
                seen.update(_ngrams(r, k))
        doc_freq.update(seen)
    log_n_docs = math.log(float(len(refs)))

    def vector(tokens: list[str]) -> tuple[list[dict], list[float], int]:
        vec, norms = [], []
        for k in range(1, n + 1):
            v = {
                g: tf * (log_n_docs - math.log(max(1.0, doc_freq[g])))
                for g, tf in _ngrams(tokens, k).items()
            }
            vec.append(v)
            norms.append(math.sqrt(sum(x * x for x in v.values())))
        return vec, norms, len(tokens)

    scores = []
    for c, rs in zip(cands, refs, strict=True):
        vc, nc, lc = vector(c)
        total = [0.0] * n
        for r in rs:
            vr, nr, lr = vector(r)
            for k in range(n):
                dot = sum(
                    min(val, vr[k].get(g, 0.0)) * vr[k].get(g, 0.0) for g, val in vc[k].items()
                )
                if nc[k] and nr[k]:
                    total[k] += dot / (nc[k] * nr[k]) * math.exp(-((lc - lr) ** 2) / (2 * sigma**2))
        per_n = [t / len(rs) * 10.0 for t in total]
        scores.append(sum(per_n) / n)
    return sum(scores) / len(scores)


def caption_scores(candidates: list[str], references: list[list[str]]) -> dict[str, float]:
    return {
        "BLEU-4": round(bleu(candidates, references), 2),
        "ROUGE-L": round(rouge_l_corpus(candidates, references), 2),
        "CIDEr": round(cider_d(candidates, references), 4),
    }

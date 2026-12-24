"""M6.4: score with the official COCO caption toolkit and save the values for the report.

    PYTHONPATH=backend python scripts/m6_official_metrics.py --wheel <pycocoevalcap-1.2 .whl> \
        --unpacked <folder the wheel was unzipped into>

Needed only to redo the check: scripts/m6_report.py reads the saved JSON. The toolkit
(104 MB, needs Java for its tokeniser) is not a project dependency and is not committed.

Two comparisons per text set:
    same_tokens    official scorers on OUR tokens: do the formulas agree?
    ptb_tokens     official scorers on the official PTB tokens: what would the toolkit print?
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from satquery.core.config import REPO_ROOT
from satquery.evaluation import metrics, metrics_check

OUT = REPO_ROOT / "results" / "m6_official_metrics.json"
CAPTIONS = REPO_ROOT / "results" / "m6" / "vrsbench_caption.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--unpacked", type=Path, required=True)
    args = parser.parse_args()
    sys.path.append(str(args.unpacked))
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    def score(refs: dict, cands: dict) -> dict[str, float]:
        return {
            "BLEU-4": 100 * float(Bleu(4).compute_score(refs, cands, verbose=0)[0][3]),
            "ROUGE-L": 100 * float(Rouge().compute_score(refs, cands)[0]),
            "CIDEr-D": float(Cider().compute_score(refs, cands)[0]),
        }

    def ours(texts: dict) -> dict:
        return {k: [" ".join(metrics.tokenize(t)) for t in v] for k, v in texts.items()}

    def ptb(texts: dict) -> dict:
        return PTBTokenizer().tokenize(
            {k: [{"caption": t} for t in v] for k, v in texts.items()}
        )

    records = [json.loads(line) for line in CAPTIONS.read_text().splitlines()]
    sets = dict(metrics_check.EXAMPLES)
    sets["VRSBench captions"] = [(r["answer"], r["references"]) for r in records]
    scores = {}
    for name, pairs in sets.items():
        cands = {i: [c] for i, (c, _) in enumerate(pairs)}
        refs = {i: r for i, (_, r) in enumerate(pairs)}
        scores[name] = {
            "same_tokens": score(ours(refs), ours(cands)),
            "ptb_tokens": score(ptb(refs), ptb(cands)),
        }

    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    result = {
        "toolkit": args.wheel.name,
        "toolkit_sha256": sha256(args.wheel),
        "captions_sha256": sha256(CAPTIONS),
        "examples_sha256": metrics_check.examples_sha256(),
        "scores": scores,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

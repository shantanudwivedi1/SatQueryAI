"""M6.4: write results/EVALUATION_REPORT.md from the saved records in results/m6/.

    PYTHONPATH=backend uv run --project backend python scripts/m6_report.py [--check]

Reads only; runs no model and changes nothing in results/m6/. --check writes nothing and
fails if the existing report is not what the saved records give. Exit code 1 also means a
discrepancy was found; it is listed in the report.
"""

import argparse
import sys

from satquery.core.config import REPO_ROOT
from satquery.evaluation.report import build

REPORT = REPO_ROOT / "results" / "EVALUATION_REPORT.md"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare only, write nothing")
    args = parser.parse_args()

    text, problems = build(REPO_ROOT)
    for problem in problems:
        print("DISCREPANCY:", problem)
    if args.check:
        if not REPORT.exists() or REPORT.read_text() != text:
            sys.exit(f"{REPORT} does not match the saved records; run without --check.")
        print("report matches the saved records")
    else:
        REPORT.write_text(text)
        print("wrote", REPORT)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

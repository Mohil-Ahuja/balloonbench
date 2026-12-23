"""Score answers on the NIST drawings, which were not made by this project.

    python scripts/nist_real.py                      # the text-only baseline
    python scripts/nist_real.py --predictions p.json # your own answers

The predictions file maps each test case to the callouts found on any of its pages:

    {"06": ["4X ⌀.281 ±.008", "⌖|⌀.015|E|A|B"], "07": []}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from balloonbench.baselines.grammar import ParseError, parse_callout
from balloonbench.baselines.vector_hybrid import cluster_words, extract_words
from balloonbench.realset import nist


def text_baseline(case: str) -> list[str]:
    """Everything in the PDF's text that the grammar accepts as a callout."""
    import pdfplumber

    path = nist.drawing(case)
    with pdfplumber.open(str(path)) as document:
        pages = len(document.pages)
    found = []
    for page in range(pages):
        words, _ = extract_words(path, page)
        for cluster in cluster_words(words):
            try:
                parse_callout(cluster.text)
            except ParseError:
                continue
            found.append(cluster.text)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--rebuild", action="store_true", help="Read the answers again.")
    args = parser.parse_args()

    if args.rebuild:
        text = json.dumps(nist.rebuild(), indent=1, ensure_ascii=False)
        (nist.FOLDER / "answers.json").write_text(text + "\n", encoding="utf-8")
    if args.predictions:
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    else:
        predictions = {case: text_baseline(case) for case in nist.CASES}
    for case, row in nist.score(predictions).items():
        print(case, row)


if __name__ == "__main__":
    main()

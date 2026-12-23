"""Score the text-only baseline on generated drawings. No model is called.

This is the run behind the baseline table in the README:

    python scripts/vector_baseline.py --count 40
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from balloonbench.baselines.cache import ResponseCache
from balloonbench.baselines.vector_hybrid import predict
from balloonbench.drawgen.generate import generate_drawing
from balloonbench.evalkit.metrics import aggregate, evaluate_drawing
from balloonbench.partgen.registry import families, load_families


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=40, help="Drawings per part family.")
    parser.add_argument("--dpi", type=float, default=150)
    parser.add_argument("--out", type=Path, help="Write the table as JSON.")
    args = parser.parse_args()

    load_families()
    scores: dict[str, list] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for family in families():
            for seed in range(args.count):
                folder = Path(tmp) / family
                bundle = generate_drawing(family, seed, folder, dpi=args.dpi)
                result = predict(
                    bundle.paths["png"],
                    drawing_id=bundle.drawing_id,
                    cache=ResponseCache(root=Path(tmp) / "cache"),
                    fallback=False,
                    units=bundle.drawing.units,
                )
                score = evaluate_drawing(bundle.drawing, result.prediction)
                scores.setdefault(family, []).append(score)
                for path in bundle.paths.values():
                    path.unlink(missing_ok=True)

    table = {}
    for name, group in [*scores.items(), ("all", [s for g in scores.values() for s in g])]:
        summary = aggregate(group)
        table[name] = {
            "drawings": len(group),
            "precision": round(summary.precision, 3),
            "recall": round(summary.recall, 3),
            "f1": round(summary.f1, 3),
            # Of the callouts it found, how many it read exactly.
            **{
                key: round(summary.tier2[key].value, 3)
                for key in ("nominal_exact", "tolerance_exact", "datum_ref_exact")
                if key in summary.tier2 and summary.tier2[key].total
            },
        }
        print(f"{name:14s}", table[name])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

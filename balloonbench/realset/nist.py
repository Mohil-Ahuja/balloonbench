"""Drawings made by other people: NIST's fully toleranced test cases.

Every other drawing in this repository was made by the same code that wrote its answers.
These were drawn by GD&T specialists for NIST, and the answers are NIST's own index of what
each drawing specifies, so neither side can share a mistake with the generator.

The index has no positions, so a prediction is a list of strings for each test case and is
scored on whether it says the right thing, not on where it found it. A callout counts only
if every part of it is right: count, symbols, value, tolerance, modifiers and datums.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "real_drawings" / "nist"
CASES = ("06", "07", "08", "09", "10", "11")

#: Characters NIST's index draws with a symbol font, as they come out of the PDF.
_FONT = {
    "\uf023": "↔", "\uf024": "Ⓣ", "\uf03f": "ST", "\uf040": "Ⓕ", "\uf05e": "⌒",
    "\uf060": "±", "\uf06c": "Ⓛ", "\uf06d": "Ⓜ", "\uf06e": "⌀", "\uf06f": "□",
    "\uf070": "Ⓟ", "\uf076": "⌴", "\uf078": "↧", "\uf079": "⌲", "\uf07a": "⌳",
}  # fmt: skip

SYMBOLS = {
    "Flatness": "⏥", "Straightness": "⏤", "Circularity": "○", "Cylindricity": "⌭",
    "Perpendicularity": "⟂", "Parallelism": "∥", "Position": "⌖", "Symmetry": "⌯",
    "Circular Runout": "↗", "Profile Surface": "⌓", "Profile": "⌓",
}  # fmt: skip

#: Rows checked by eye against the drawing. The first three lose or misplace a symbol when
#: the PDF is read. The last is a slip in NIST's index, which says .08 where the drawing
#: says 0.8, and the drawing is what a reader sees.
_CORRECTIONS = {
    ("06", "D10"): "2X ⌀.562 ±.008",
    ("06", "D11-1"): "2X ⌴⌀.812 ±.020",
    ("06", "D17"): "2X ⌲ 1.00 : 3.00",
    ("10", "T18"): "Position ⌀0.8|D|EⓂ-FⓂ-GⓂ",
}

_ALIASES = {
    "Ø": "⌀", "∅": "⌀", "ø": "⌀", "DIA": "⌀", "×": "X", "(M)": "Ⓜ", "(L)": "Ⓛ",
    "(P)": "Ⓟ", "(F)": "Ⓕ", "(T)": "Ⓣ", "<ST>": "ST", "⟨ST⟩": "ST",
    "+/-": "±", "−": "-", "–": "-",
    "⊥": "⟂", "⫽": "∥", "//": "∥", "⏊": "⟂", "◯": "○", "▱": "⏥", "—": "-",
}  # fmt: skip


def normalise(text: str) -> str:
    """One spelling per callout: ``Ø0.25`` and ``⌀ .25`` say the same thing.

    The bars between the boxes of a frame carry no meaning, so ``⌖|⌀.02|A|B`` and
    ``⌖ ⌀.02 A B`` are the same. A bar between two digits stays, because without it
    they would read as one number.
    """
    for name in sorted(SYMBOLS, key=len, reverse=True):
        text = re.sub(rf"\b{name}\b", SYMBOLS[name], text, flags=re.IGNORECASE)
    text = text.upper()
    for old, new in _ALIASES.items():
        text = text.replace(old.upper(), new)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"(?<![\d.])0+(?=\.\d)", "", text)
    return re.sub(r"(?<!\d)\||\|(?!\d)", "", text)


def read_index(path: Path, case: str) -> list[dict[str, str]]:
    """The dimensions and tolerances in one Feature and Specification Index."""
    import pdfplumber

    answers: dict[str, dict[str, str]] = {}
    with pdfplumber.open(str(path)) as document:
        rows = [r for page in document.pages for t in page.extract_tables() for r in t]
    for row in rows:
        if len(row) != 5:
            continue
        text, name = row[2] or "", (row[3] or "").strip()
        # D is a dimension and T a tolerance. Notes, datum letters and coordinate systems
        # are not scored, apart from the notes that are dimensions in all but name.
        note = name.startswith("LDN") and re.match(r"\d+X R[\d.]+ MAX", text)
        if not (re.match(r"[DT]\d", name) or note):
            continue
        for old, new in _FONT.items():
            text = text.replace(old, new)
        text = _CORRECTIONS.get((case, name), text)
        kind = "tolerance" if name.startswith("T") else "dimension"
        for n, part in enumerate(_segments(text) if kind == "tolerance" else [text]):
            key = name if n == 0 else f"{name}.{n + 1}"
            part = part.replace("\n", "").strip()
            answers[key] = {"id": key, "kind": kind, "text": part}
    return list(answers.values())


def _segments(text: str) -> list[str]:
    """The separate frames of a composite tolerance, without what is not in the frame."""
    names = "|".join(sorted(SYMBOLS, key=len, reverse=True))
    text = re.sub(r"\n?\|?(All[ -]Around|∅)\s*$", "", text.strip())
    return [s.strip("\n| ") for s in re.split(rf"\n(?=(?:\d+X )?(?:{names}) )", text)]


def rebuild(folder: Path = FOLDER) -> dict[str, list[dict[str, str]]]:
    """Read the answers from NIST's indexes again."""
    indexes = {case: next(folder.glob(f"nist_ftc_{case}_*_fsi.pdf")) for case in CASES}
    return {case: read_index(path, case) for case, path in indexes.items()}


def answers(folder: Path = FOLDER) -> dict[str, list[dict[str, str]]]:
    return json.loads((folder / "answers.json").read_text(encoding="utf-8"))


def drawing(case: str, folder: Path = FOLDER) -> Path:
    return next(p for p in folder.glob(f"nist_ftc_{case}_*.pdf") if "fsi" not in p.name)


def score(
    predictions: dict[str, list[str]], folder: Path = FOLDER
) -> dict[str, dict[str, int]]:
    """How many of NIST's callouts were read exactly, and how many extra ones were given."""
    table: dict[str, dict[str, int]] = {}
    for case, wanted in answers(folder).items():
        given = Counter(normalise(t) for t in predictions.get(case, []))
        left = given.copy()
        found: Counter[str] = Counter()
        for item in wanted:
            text = normalise(item["text"])
            if left[text] > 0:
                left[text] -= 1
                found[item["kind"]] += 1
        kinds = Counter(item["kind"] for item in wanted)
        table[case] = {
            "dimensions": kinds["dimension"],
            "dimensions_found": found["dimension"],
            "tolerances": kinds["tolerance"],
            "tolerances_found": found["tolerance"],
            "extra": sum(left.values()),
        }
    columns = next(iter(table.values()))
    table["all"] = {k: sum(row[k] for row in table.values()) for k in columns}
    return table

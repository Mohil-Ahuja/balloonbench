"""The NIST drawings: the answers are NIST's, and the scorer is strict."""

import pytest

from balloonbench.realset import nist


def test_answers_are_what_the_index_says():
    assert nist.rebuild() == nist.answers()


def test_every_answer_was_read_cleanly():
    for case, items in nist.answers().items():
        assert nist.drawing(case).exists()
        for item in items:
            text = item["text"]
            assert text, item
            assert not any("\ue000" <= c <= "\uf8ff" for c in text), item
            if item["kind"] == "tolerance":
                symbol = nist.normalise(text).lstrip("0123456789X")[0]
                assert symbol in nist.SYMBOLS.values(), item


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Position ⌀.015|E|A|B", "⌖ | Ø0.015 | E | A | B"),
        ("4X ⌀.281 ±.008", "4x Ø 0.281 +/- 0.008"),
        ("Profile Surface .05|A|B|C", "⌓|.05|A|B|C"),
        ("Position ⌀.02Ⓜ|F", "⌖|⌀.02(M)|F"),
        ("Position ⌀.025Ⓜ|A|B|C", "⌖|⌀.025ⓂA|B|C"),
        ("Position ⌀.023Ⓟ.425|A|B|C", "⌖ ⌀.023 Ⓟ .425 ABC"),
        ("3X ⌀.875 ±.020 ST", "3X ⌀.875 ±.020 ⟨ST⟩"),
    ],
)
def test_the_same_callout_in_two_spellings(a, b):
    assert nist.normalise(a) == nist.normalise(b)


def test_different_callouts_stay_different():
    seen = [".25", ".025", "2.5", "10.5", "⌀.25", "⌖|⌀.02|A|B", "⌖|⌀.02|B|A", "⌖|⌀.02Ⓜ|A|B"]
    seen += ["⏤|.2|15", "⏤|.215", "⌖|⌀.02|A-B", "⌖|⌀.02|D|E|F", "⌓|⌀.02|A|B", ".02|A|B"]
    assert len({nist.normalise(t) for t in seen}) == len(seen)


def test_the_right_answers_score_full_marks_and_nothing_scores_nothing():
    perfect = {c: [i["text"] for i in items] for c, items in nist.answers().items()}
    row = nist.score(perfect)["all"]
    assert row["dimensions_found"] == row["dimensions"] > 0
    assert row["tolerances_found"] == row["tolerances"] > 0
    assert row["extra"] == 0
    row = nist.score({"06": ["99.9"]})["all"]
    assert (row["dimensions_found"], row["tolerances_found"], row["extra"]) == (0, 0, 1)


def test_the_published_model_scores_match_their_answers():
    import json

    readme = (nist.FOLDER.parents[1] / "README.md").read_text(encoding="utf-8")
    files = sorted((nist.FOLDER / "model_answers").glob("*.json"))
    assert files
    for path in files:
        row = nist.score(json.loads(path.read_text(encoding="utf-8")))["all"]
        found = f"{row['dimensions_found']} of 108 | {row['tolerances_found']} of 161"
        assert f"| {found} |" in readme, path.name
        assert f"| {row['extra']} |" in readme, path.name


def test_the_model_instructions_give_no_answer_away():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "nist_model.py"
    spec = importlib.util.spec_from_file_location("nist_model", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    examples = "3X ⌀.710 ±.004;⌀.330 +.002/-.000;R.09 ±.01;(2.450);↧.85 ±.03;⌴⌀.920 ±.015;"
    examples += "⌖|⌀.034Ⓜ|D|E|F;⏥|.007;⌓|.09|D|E"
    wanted = {nist.normalise(i["text"]) for items in nist.answers().values() for i in items}
    for example in examples.split(";"):
        assert example in script.PROMPT
        assert nist.normalise(example) not in wanted
    reply = "```\n1. ⌀.710 ±.004\n- ⏥|.007\n* 4X R\nVIEW A\n.281 ±.008\n```"
    assert script.callouts(reply) == ["⌀.710 ±.004", "⏥|.007", "4X R", ".281 ±.008"]

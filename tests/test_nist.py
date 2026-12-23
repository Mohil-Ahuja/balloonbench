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
    ],
)
def test_the_same_callout_in_two_spellings(a, b):
    assert nist.normalise(a) == nist.normalise(b)


def test_different_callouts_stay_different():
    seen = [".25", ".025", "2.5", "10.5", "⌀.25", "⌖|⌀.02|A|B", "⌖|⌀.02|B|A", "⌖|⌀.02Ⓜ|A|B"]
    assert len({nist.normalise(t) for t in seen}) == len(seen)


def test_the_right_answers_score_full_marks_and_nothing_scores_nothing():
    perfect = {c: [i["text"] for i in items] for c, items in nist.answers().items()}
    row = nist.score(perfect)["all"]
    assert row["dimensions_found"] == row["dimensions"] > 0
    assert row["tolerances_found"] == row["tolerances"] > 0
    assert row["extra"] == 0
    row = nist.score({"06": ["99.9"]})["all"]
    assert (row["dimensions_found"], row["tolerances_found"], row["extra"]) == (0, 0, 1)

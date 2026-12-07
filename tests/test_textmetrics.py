import csv

import pytest

from pilot import textmetrics as tm
from pilot.common import DATA

PROTOCOL_WORDS = {  # protocol §4 word counts
    ("promise", "P1", "A"): 23, ("promise", "P1", "B"): 27, ("promise", "P2", "A"): 23,
    ("bigcodebench", "P1", "A"): 22, ("bigcodebench", "P1", "B"): 23,
    ("bigcodebench", "P2", "A"): 24, ("bigcodebench", "P2", "B"): 23,
    ("bugsinpy", "P1", "A"): 23, ("bugsinpy", "P1", "B"): 25,
    ("bugsinpy", "P2", "A"): 23, ("bugsinpy", "P2", "B"): 25,
}


def cands():
    return list(csv.DictReader(open(DATA / "instructions" / "candidates.csv")))


def test_word_counts_match_protocol():
    for r in cands():
        k = (r["dataset"], r["pair"], r["version"])
        if r["revision"] == "1" and k in PROTOCOL_WORDS:
            assert tm.fre(r["text"])["words"] == PROTOCOL_WORDS[k], k


def test_revised_promise_p2b():
    r = next(r for r in cands() if r["candidate_id"] == "promise-P2-B-r2")
    assert tm.fre(r["text"])["words"] == 28
    assert tm.word_diff_pct(23, 28) == pytest.approx(19.6078, abs=1e-3)
    assert tm.word_diff_pct(23, 31) == pytest.approx(29.6296, abs=1e-3)  # protocol: 29.6 -> rejected


def test_hyphenated_compound_is_one_word_and_sums_syllables():
    assert tm.words("a non-functional requirement.") == ["a", "non-functional", "requirement"]
    assert tm.syllables("non-functional") == tm.syllables("non") + tm.syllables("functional")


def test_sentences_and_abbreviations():
    assert tm.sentences("Do this. Then that!") == 2
    assert tm.sentences("Use tools, e.g. pandas, here.") == 1
    assert tm.sentences("no terminal punctuation") == 1


def test_fre_formula():
    f = tm.fre("The cat sat.")  # 3 words, 1 sentence, 3 syllables
    assert (f["words"], f["sentences"], f["syllables"]) == (3, 1, 3)
    assert f["fre"] == pytest.approx(206.835 - 1.015 * 3 - 84.6 * 1)


def test_all_active_pairs_pass_auto_checks():
    act = [r for r in cands() if not r["status"].startswith("rejected")]
    by = {(r["dataset"], r["pair"], r["version"]): r["text"] for r in act}
    for ds, p, v in by:
        if v == "A":
            a, b = tm.fre(by[(ds, p, "A")]), tm.fre(by[(ds, p, "B")])
            assert tm.word_diff_pct(a["words"], b["words"]) <= 20
            assert b["fre"] - a["fre"] >= 20

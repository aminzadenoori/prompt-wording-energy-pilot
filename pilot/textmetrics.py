"""Fixed, documented implementation of word/sentence/syllable counts and FRE.

Rules (documented in README, do NOT tune to make pairs pass):
  * Words: whitespace-separated tokens after stripping leading/trailing punctuation;
    a token counts as a word if it contains at least one letter or digit.
    Hyphenated compounds ("non-functional") count as ONE word.
  * Sentences: runs of [.!?] followed by whitespace or end of text. A period that ends
    a known abbreviation (ABBREVIATIONS) does not end a sentence. Minimum 1.
  * Syllables: per word, split hyphenated compounds into parts and sum the parts.
    Each part: CMUdict (cmudict package, first pronunciation, count of stress digits);
    if absent, the rule-based fallback `rule_syllables`. Numerals: one syllable per
    digit group character is NOT attempted; numbers get len(digits) syllables.
    Abbreviations in ABBREVIATIONS use their listed syllable count.
  * FRE = 206.835 - 1.015 * (W/S) - 84.6 * (Y/W), on the task instruction alone.
"""
from __future__ import annotations

import re
from functools import lru_cache

import cmudict

ABBREVIATIONS = {"e.g.": 3, "i.e.": 2, "etc.": 4, "vs.": 2}  # syllables when spoken
_PUNCT = "\"'“”‘’()[]{}.,;:!?…"


@lru_cache(maxsize=1)
def _cmu() -> dict:
    return cmudict.dict()


def words(text: str) -> list[str]:
    out = []
    for tok in text.split():
        if tok.lower() in ABBREVIATIONS:
            out.append(tok)
            continue
        t = tok.strip(_PUNCT)
        if re.search(r"[A-Za-z0-9]", t):
            out.append(t)
    return out


def sentences(text: str) -> int:
    t = text
    for ab in ABBREVIATIONS:
        t = re.sub(re.escape(ab), ab.replace(".", ""), t, flags=re.I)
    n = len(re.findall(r"[.!?]+(?=\s|$)", t.strip()))
    return max(n, 1)


def rule_syllables(word: str) -> int:
    """Deterministic fallback for out-of-dictionary words."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    if w.endswith("le") and len(w) > 2 and w[-3] not in "aeiouy":
        n = max(n, 1)  # 'le' after consonant keeps its syllable (already counted)
    if re.search(r"(ed)$", w) and not re.search(r"[td]ed$", w) and n > 1:
        n -= 1
    return max(n, 1)


def part_syllables(part: str) -> tuple[int, str]:
    p = part.lower().strip(_PUNCT)
    if p.isdigit():
        return len(p), "digits"
    pron = _cmu().get(p)
    if pron:
        return sum(ph[-1].isdigit() for ph in pron[0]), "cmudict"
    # possessive / plural of an in-dictionary stem
    for suf, extra in (("'s", 0), ("s", 0)):
        if p.endswith(suf) and _cmu().get(p[: -len(suf)]):
            return sum(ph[-1].isdigit() for ph in _cmu()[p[: -len(suf)]][0]) + extra, "cmudict-stem"
    return rule_syllables(p), "rule"


def syllables(word: str) -> int:
    if word.lower() in ABBREVIATIONS:
        return ABBREVIATIONS[word.lower()]
    return sum(part_syllables(p)[0] for p in word.split("-") if p)


def oov_parts(text: str) -> list[str]:
    out = []
    for w in words(text):
        for p in w.split("-"):
            if p and part_syllables(p)[1] == "rule":
                out.append(p)
    return out


def fre(text: str) -> dict:
    ws = words(text)
    W, S = len(ws), sentences(text)
    Y = sum(syllables(w) for w in ws)
    return {
        "words": W,
        "sentences": S,
        "syllables": Y,
        "syll_per_word": Y / W,
        "fre": 206.835 - 1.015 * (W / S) - 84.6 * (Y / W),
    }


def word_diff_pct(wa: int, wb: int) -> float:
    return 100 * abs(wb - wa) / ((wa + wb) / 2)

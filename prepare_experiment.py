#!/usr/bin/env python
"""Pilot preparation: dataset selection, instruction checks, metrics, eval sheets, manifest.

Subcommands (run in this order):
  promise               PROMISE eligibility + seed-42 within-class sample
  bcb                   BigCodeBench v0.1.4 candidate list (eligibility needs bcb.sif)
  bugsinpy-candidates   single-function BugsInPy bugs via diff->AST mapping
  metrics               automatic checks + descriptive metrics (Table 1 inputs)
  eval-sheet            blinded evaluator sheets E1/E2 (+ separate A/B key)
  lock-validation       merge returned sheets, write validation_log.csv
  manifest              2,880-call main manifest + reference manifest (seed 42)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import random
import re
import sys

from pilot.common import DATA, ROOT, load_config, sha256, write_json

MOJIBAKE = re.compile(r"â€|Ã.|Â")


# ----------------------------------------------------------------------------- PROMISE
def repair_mojibake(text: str) -> tuple[str, str]:
    """Reverse a UTF-8 -> single-byte-codepage misdecoding. Returns (text, method)."""
    if not MOJIBAKE.search(text):
        return text, ""
    for cp in ("cp1252", "cp1256"):
        try:
            fixed = text.encode(cp).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if not MOJIBAKE.search(fixed):
            return fixed, f"{cp}->utf-8 round trip"
    raise ValueError(f"unrepairable mojibake: {text!r}")


def cmd_promise(args) -> None:
    cfg = load_config()["datasets"]["promise"]
    src = ROOT / cfg["source_file"]
    rows, repairs = [], []
    with open(src, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quotechar='"')
        header = next(reader)
        assert header == ["RequirementText", "NFR"], header
        for rec in reader:
            line = reader.line_num
            if not rec:
                continue
            raw = rec[0]
            r = {"item_id": f"PROMISE-{line}", "line": line, "text_raw": raw, "label": "",
                 "text": "", "mojibake_repair": "", "eligible": False, "reason": "", "selected": False}
            if len(rec) != 2 or rec[1].strip() not in ("0", "1"):
                r["reason"] = "malformed row (label lost: field separator inside text)"
                rows.append(r)
                continue
            r["label"] = "NF" if rec[1].strip() == "1" else "F"
            fixed, method = repair_mojibake(raw)
            if method:
                r["mojibake_repair"] = method
                repairs.append({"item_id": r["item_id"], "line": line, "method": method,
                                "before": " ".join(raw.split()), "after": " ".join(fixed.split())})
            r["text"] = " ".join(fixed.split())  # collapse whitespace; commas NOT restored
            r["eligible"] = True
            rows.append(r)

    # duplicates / label conflicts on normalised text
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r["eligible"]:
            groups.setdefault(r["text"], []).append(r)
    for text, g in groups.items():
        if len(g) < 2:
            continue
        if len({r["label"] for r in g}) > 1:
            for r in g:
                r["eligible"], r["reason"] = False, "label conflict (identical text, labels " + "/".join(
                    f"{x['item_id']}={x['label']}" for x in g) + ")"
        else:
            for r in g[1:]:
                r["eligible"], r["reason"] = False, f"duplicate of {g[0]['item_id']}"
    for r in rows:
        if r["eligible"]:
            r["reason"] = "eligible"

    rng = random.Random(load_config()["study"]["seed"])
    for cls in ("F", "NF"):  # F sampled first, then NF, from one seed-42 RNG
        pool = sorted((r for r in rows if r["eligible"] and r["label"] == cls), key=lambda r: r["line"])
        for r in rng.sample(pool, cfg["n_per_class"][cls]):
            r["selected"] = True

    out = DATA / "items_promise.csv"
    cols = ["item_id", "line", "label", "eligible", "reason", "selected", "mojibake_repair", "text", "text_raw"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(DATA / "provenance" / "promise_mojibake_repairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "line", "method", "before", "after"])
        w.writeheader()
        w.writerows(repairs)

    elig = [r for r in rows if r["eligible"]]
    summary = {
        "rows": len(rows),
        "labelled_rows": {c: sum(r["label"] == c for r in rows) for c in ("F", "NF")},
        "malformed": [r["item_id"] for r in rows if r["reason"].startswith("malformed")],
        "duplicates_dropped": [r["item_id"] for r in rows if r["reason"].startswith("duplicate")],
        "label_conflicts": [r["item_id"] for r in rows if r["reason"].startswith("label conflict")],
        "mojibake_repaired": len(repairs),
        "mojibake_methods": {m: sum(x["method"] == m for x in repairs) for m in {x["method"] for x in repairs}},
        "eligible": {c: sum(r["label"] == c for r in elig) for c in ("F", "NF")},
        "selected": sorted((r["item_id"] for r in rows if r["selected"]), key=lambda s: int(s.split("-")[1])),
    }
    write_json(DATA / "provenance" / "promise.json", {
        "source": "Promise_NFR_dataset.csv supplied by the authors (tab-separated)",
        "sha256": sha256(src),
        "known_defects": ["commas stripped in source (0 commas; double spaces in their place) - not restored",
                          "mojibake (UTF-8 decoded as cp1252/cp1256) - repaired, see promise_mojibake_repairs.csv"],
        "project_distribution": "unavailable (no project ID column in the supplied file)",
        "sampling": "seed 42, random.Random; F sampled first then NF from same RNG; pools sorted by line",
        "created": dt.datetime.now(dt.timezone.utc).isoformat(),
        **summary,
    })
    print({k: v for k, v in summary.items() if k != "selected"})


# ----------------------------------------------------------------------------- BugsInPy
BUGSINPY = ROOT / "external" / "BugsInPy"
BUGSINPY_CACHE = ROOT / "external" / "bugsinpy_buggy_files"


def bugsinpy_bugs():
    from pilot.bugsinpy import read_kv
    for proj in sorted((BUGSINPY / "projects").iterdir()):
        info = read_kv(proj / "project.info")
        for bug in sorted((proj / "bugs").iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 1e9):
            if bug.is_dir() and (bug / "bug.info").exists():
                yield proj.name, bug.name, info, read_kv(bug / "bug.info"), bug


def cmd_bugsinpy_candidates(args) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from pilot.bugsinpy import analyse_patch, fetch_buggy_file
    from pilot.common import git_head

    def one(t):
        proj, bug, pinfo, binfo, bdir = t
        res = analyse_patch((bdir / "bug_patch.txt").read_text(errors="replace"),
                            lambda rel: fetch_buggy_file(pinfo["github_url"], binfo["buggy_commit_id"], rel,
                                                         BUGSINPY_CACHE))
        return {"item_id": f"BugsInPy-{proj}-{bug}", "project": proj, "bug": bug,
                "python_version": binfo.get("python_version", ""), "buggy_commit": binfo.get("buggy_commit_id", ""),
                "fixed_commit": binfo.get("fixed_commit_id", ""), "test_file": binfo.get("test_file", ""),
                "candidate": res["eligible"], "candidate_reason": res["reason"],
                **{k: res.get(k, "") for k in ("file", "qualname", "start", "end", "nested_in", "n_hunks",
                                               "changed_old_lines", "added_lines")}}

    import warnings
    warnings.filterwarnings("ignore", category=SyntaxWarning)  # invalid escapes in old buggy sources
    with ThreadPoolExecutor(1) as ex:  # sequential: SHA cache file is not thread-safe; files are cached
        rows = list(ex.map(one, list(bugsinpy_bugs())))
    out = DATA / "bugsinpy_candidates.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(DATA / "provenance" / "bugsinpy.json", {
        "repo": "https://github.com/soarsmu/BugsInPy", "commit": git_head(BUGSINPY),
        "bugs_total": len(rows), "single_function_candidates": sum(r["candidate"] for r in rows),
        "candidate_rule": "bug_patch.txt touches exactly one non-test .py file and all removed lines / insertion "
                          "points fall inside one function (deepest common enclosing def, decorators included) "
                          "of the buggy file at buggy_commit_id, parsed with Python 3.12 ast",
        "created": dt.datetime.now(dt.timezone.utc).isoformat()})
    from collections import Counter
    print("candidates:", sum(r["candidate"] for r in rows), "/", len(rows))
    print(Counter(r["project"] for r in rows if r["candidate"]))
    print(Counter(re.sub(r":.*|\d+ files.*", "", r["candidate_reason"]) for r in rows if not r["candidate"]))


# ----------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        sub.add_parser(name)
    args = ap.parse_args(argv)
    (DATA / "provenance").mkdir(parents=True, exist_ok=True)
    COMMANDS[args.cmd](args)


COMMANDS = {
    "promise": cmd_promise,
    "bugsinpy-candidates": cmd_bugsinpy_candidates,
}


if __name__ == "__main__":
    sys.exit(main())

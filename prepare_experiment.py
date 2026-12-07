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
import json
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


# ----------------------------------------------------------------------------- BigCodeBench
BCB_REVISION = "b74c0d0bf70d2c0bc459be537895cca163007f1a"


def cmd_bcb(args) -> None:
    """Download the pinned v0.1.4 parquet and list all tasks. Eligibility (canonical solution passes its
    tests twice in bcb.sif; prompt fits every context) is filled in by `run_experiment.py eligibility`."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("bigcode/bigcodebench", "data/v0.1.4-00000-of-00001.parquet", repo_type="dataset",
                           revision=BCB_REVISION)
    df = pd.read_parquet(path)
    raw = DATA / "raw" / "bigcodebench_v0.1.4.parquet"
    raw.write_bytes(open(path, "rb").read())
    df[["task_id", "instruct_prompt"]].assign(instruct_chars=df.instruct_prompt.str.len()).drop(
        columns="instruct_prompt").to_csv(DATA / "bcb_tasks.csv", index=False)
    write_json(DATA / "provenance" / "bigcodebench.json", {
        "hf_repo": "bigcode/bigcodebench", "split": "v0.1.4", "revision": BCB_REVISION,
        "file": "data/v0.1.4-00000-of-00001.parquet", "sha256": sha256(raw), "n_tasks": len(df),
        "task_input": "instruct_prompt verbatim (contains BigCodeBench's own short instruction text)",
        "created": dt.datetime.now(dt.timezone.utc).isoformat()})
    print(len(df), "tasks; columns", list(df.columns))


# ----------------------------------------------------------------------------- instructions
CRITERIA = {
    "C1_same_meaning": "Both texts have the same meaning, objective, constraints, class definitions and output "
                       "format (protocol §2 criterion 1). yes/no",
    "C2_grammar_text1": "Text 1 is grammatically correct and naturally worded (criterion 2). yes/no",
    "C2_grammar_text2": "Text 2 is grammatically correct and naturally worded (criterion 2). yes/no",
    "C5_zero_shot": "Both texts are zero-shot: no examples, no request for a reasoning trace, final answer only "
                    "(criterion 5). yes/no",
    "C6_only_instruction_varies": "Inserted into the fixed prompt shown in 'fixed_context', only the task "
                                  "instruction differs; input, role and output-format blocks are unchanged "
                                  "(criterion 6). yes/no",
}
DATASET_CONTEXT = {
    "promise": "Task input: one software requirement sentence (PROMISE NFR). Classes: functional = system "
               "functions; non-functional = quality attributes or constraints.",
    "bigcodebench": "Task input: a BigCodeBench-Instruct Python specification (native text, signature, libraries).",
    "bugsinpy": "Task input: file path, repair-location header and full source of one buggy function (BugsInPy).",
}


def load_candidates(active_only=True) -> list[dict]:
    rows = list(csv.DictReader(open(DATA / "instructions" / "candidates.csv", encoding="utf-8")))
    return [r for r in rows if not r["status"].startswith("rejected")] if active_only else rows


def active_pairs() -> dict:
    pairs: dict = {}
    for r in load_candidates():
        pairs.setdefault((r["dataset"], r["pair"]), {})[r["version"]] = r
    for k, v in pairs.items():
        assert set(v) == {"A", "B"}, (k, v.keys())
    return pairs


def cmd_metrics(args) -> None:
    from pilot import metrics as M
    from pilot import textmetrics as tm
    cfg = load_config()["instructions"]
    wu, reps = cfg["metric_runtime"]["warmup_runs"], cfg["metric_runtime"]["timed_repetitions"]
    syn, toks, mis = M.Syntax(), M.load_tokenizers(), M.MISScorer()
    tm._cmu()  # load CMUdict outside timing
    M.mean_zipf("warm up wordfreq")  # load wordfreq lists outside timing

    form_rows = []
    for r in load_candidates(active_only=False):
        t = r["text"]
        f, ms_fre = M.timed(lambda: tm.fre(t), wu, reps)
        mdd, ms_mdd = M.timed(lambda: syn.mean_dependency_distance(t), wu, reps)
        zipf, ms_zipf = M.timed(lambda: M.mean_zipf(t), wu, reps)
        row = {"candidate_id": r["candidate_id"], "dataset": r["dataset"], "pair": r["pair"],
               "version": r["version"], "revision": r["revision"], "status": r["status"], "text": t,
               "words": f["words"], "sentences": f["sentences"], "syllables": f["syllables"],
               "mean_syll_per_word": round(f["syll_per_word"], 4), "fre": round(f["fre"], 2),
               "mean_dep_distance": round(mdd, 4), "mean_zipf_freq": round(zipf, 4),
               "oov_syllable_parts": ";".join(tm.oov_parts(t)),
               "runtime_ms_fre_counts": round(ms_fre, 4), "runtime_ms_dep_distance": round(ms_mdd, 4),
               "runtime_ms_lexfreq": round(ms_zipf, 4)}
        for key, tk in toks.items():
            n, ms = M.timed(lambda: len(tk["tok"].encode(t, add_special_tokens=False)), wu, reps)
            row[f"tokens_{key}"], row[f"runtime_ms_tokens_{key}"] = n, round(ms, 4)
        form_rows.append(row)

    by_id = {r["candidate_id"]: r for r in form_rows}
    pair_rows = []
    for r in load_candidates(active_only=False):
        if r["version"] != "B":
            continue
        a = next(x for x in load_candidates() if (x["dataset"], x["pair"], x["version"]) == (r["dataset"], r["pair"], "A"))
        fa, fb = by_id[a["candidate_id"]], by_id[r["candidate_id"]]
        s, ms_mis = M.timed(lambda: mis.score(a["text"], r["text"]), wu, reps)
        dw = tm.word_diff_pct(fa["words"], fb["words"])
        dfre = fb["fre"] - fa["fre"]
        ok_w, ok_f = dw <= cfg["thresholds"]["max_word_diff_pct"], dfre >= cfg["thresholds"]["min_delta_fre"]
        pair_rows.append({"dataset": r["dataset"], "pair": r["pair"], "A_id": a["candidate_id"],
                          "B_id": r["candidate_id"], "B_status": r["status"],
                          "words_A": fa["words"], "words_B": fb["words"], "delta_words_pct": round(dw, 2),
                          "fre_A": fa["fre"], "fre_B": fb["fre"], "delta_fre": round(dfre, 2),
                          "mis": round(s, 4), "runtime_ms_mis": round(ms_mis, 2),
                          "check3_wordcount_pass": ok_w, "check4_fre_pass": ok_f, "auto_pass": ok_w and ok_f,
                          **{f"delta_tokens_{k}": by_id[r["candidate_id"]][f"tokens_{k}"] - fa[f"tokens_{k}"]
                             for k in toks}})
    out = DATA / "metrics"
    out.mkdir(exist_ok=True)
    for name, rows in (("formulations.csv", form_rows), ("pairs_auto.csv", pair_rows)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    import importlib.metadata as md
    write_json(out / "metrics_provenance.json", {
        "machine": M.machine(),
        "runtime_protocol": f"{wu} untimed warm-up + {reps} timed repetitions; median ms; one-time loading excluded",
        "one_time_loading_s": {"spacy": round(syn.load_s, 3), "mis": round(mis.load_s, 3),
                               **{f"tokenizer_{k}": round(v["load_s"], 3) for k, v in toks.items()}},
        "fre_implementation": "pilot/textmetrics.py (rules in module docstring); cmudict "
                              f"{md.version('cmudict')}; rule-based fallback for OOV parts",
        "dependency_distance": syn.version,
        "lexical_frequency": f"wordfreq {md.version('wordfreq')}, zipf_frequency(lang='en', wordlist='best')",
        "tokenizers": {k: v["source"] + f"; transformers {md.version('transformers')}; add_special_tokens=False"
                       for k, v in toks.items()},
        "mis": mis.version,
        "created": dt.datetime.now(dt.timezone.utc).isoformat()})
    for p in pair_rows:
        print(p["dataset"], p["pair"], p["B_id"], "dW", p["delta_words_pct"], "dFRE", p["delta_fre"],
              "MIS", p["mis"], "auto", p["auto_pass"])


def cmd_eval_sheet(args) -> None:
    from pilot.prompts import fixed_blocks
    val = DATA / "validation"
    val.mkdir(exist_ok=True)
    if (val / "ab_key.csv").exists() and not getattr(args, "force", False):
        sys.exit("eval sheets already generated; refusing to regenerate (would change blinding order)")
    fb = fixed_blocks()
    rng = random.Random(load_config()["study"]["seed"])
    pairs = active_pairs()
    key_rows = []
    for ev in ("E1", "E2"):
        order = sorted(pairs)
        rng.shuffle(order)
        rows = []
        for i, (ds, p) in enumerate(order, 1):
            v = ["A", "B"]
            rng.shuffle(v)
            rid = f"{ev}-{i:02d}"
            rows.append({"row_id": rid, "fixed_context": (
                f"{DATASET_CONTEXT[ds]} | Prompt = [task input] + [TEXT] + 'Solve the task.' + "
                f"'{fb['output_format'][ds]}'"),
                "text_1": pairs[(ds, p)][v[0]]["text"], "text_2": pairs[(ds, p)][v[1]]["text"],
                **{c: "" for c in CRITERIA}, "comments": ""})
            key_rows.append({"sheet": ev, "row_id": rid, "dataset": ds, "pair": p,
                             "text_1_version": v[0], "text_2_version": v[1],
                             "text_1_candidate": pairs[(ds, p)][v[0]]["candidate_id"],
                             "text_2_candidate": pairs[(ds, p)][v[1]]["candidate_id"]})
        with open(val / f"eval_sheet_{ev}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(val / "ab_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0]))
        w.writeheader()
        w.writerows(key_rows)
    lines = ["# Instructions for evaluators (E1, E2)", "",
             "Fill ONLY your own sheet, independently. Do not open any other file in this repository, the "
             "protocol PDF section 4, or any readability/similarity score before your sheet is locked.", "",
             "Each row shows two task instructions (Text 1, Text 2) that would be inserted into the fixed prompt "
             "described in `fixed_context`. Answer `yes` or `no` in each criterion column; explain any `no` in "
             "`comments`.", ""] + [f"- **{k}**: {v}" for k, v in CRITERIA.items()] + [
             "", "Return the sheet as CSV with the same columns. Also state whether you had seen any FRE, MIS or "
             "word-count values, or the A/B labels, for these texts before judging."]
    (val / "EVALUATOR_INSTRUCTIONS.md").write_text("\n".join(lines) + "\n")
    print("wrote", [p.name for p in sorted(val.iterdir())])


def cmd_lock_validation(args) -> None:
    val = DATA / "validation"
    key = {r["row_id"]: r for r in csv.DictReader(open(val / "ab_key.csv"))}
    judg: dict = {}
    locks = {}
    for ev in ("E1", "E2"):
        f = val / "returned" / f"eval_sheet_{ev}.csv"
        if not f.exists():
            sys.exit(f"missing returned sheet {f}")
        locks[ev] = sha256(f)
        for r in csv.DictReader(open(f, encoding="utf-8")):
            vals = [r[c].strip().lower() for c in CRITERIA]
            if any(v not in ("yes", "no") for v in vals):
                sys.exit(f"{ev} row {r['row_id']}: every criterion must be yes/no")
            k = key[r["row_id"]]
            judg.setdefault((k["dataset"], k["pair"]), {})[ev] = {
                "approve": all(v == "yes" for v in vals),
                "failed": [c for c, v in zip(CRITERIA, vals) if v == "no"], "comments": r["comments"]}
    auto = {(r["dataset"], r["pair"]): r for r in csv.DictReader(open(DATA / "metrics" / "pairs_auto.csv"))
            if not r["B_status"].startswith("rejected")}
    out = []
    for (ds, p), a in sorted(auto.items()):
        j = judg[(ds, p)]
        auto_ok = a["auto_pass"] == "True"
        accepted = auto_ok and j["E1"]["approve"] and j["E2"]["approve"]
        out.append({"pair": f"{ds} {p}", "A_id": a["A_id"], "B_id": a["B_id"],
                    "words_A_B": f"{a['words_A']} / {a['words_B']}", "delta_words_pct": a["delta_words_pct"],
                    "delta_fre": a["delta_fre"], "mis": a["mis"],
                    "E1": "approve" if j["E1"]["approve"] else "reject: " + ";".join(j["E1"]["failed"]),
                    "E2": "approve" if j["E2"]["approve"] else "reject: " + ";".join(j["E2"]["failed"]),
                    "auto_pass": auto_ok, "decision": "accepted" if accepted else "revise",
                    "E1_comments": j["E1"]["comments"], "E2_comments": j["E2"]["comments"]})
    with open(val / "validation_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    write_json(val / "lock.json", {"returned_sheet_sha256": locks,
                                   "locked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                                   "note": "A/B mapping restored only after both sheets were locked"})
    for r in out:
        print(r["pair"], r["decision"], r["E1"], r["E2"])


def cmd_bcb_eligibility(args) -> None:
    """Combine the in-container ground-truth check (containers/bcb_gt_check.py, run on a compute node,
    network disabled) with the input-length check; sample n_items with seed 42 from the eligible pool."""
    from collections import Counter, defaultdict

    import pandas as pd

    from pilot import eligibility as E
    cfg = load_config()["datasets"]["bigcodebench"]
    gt_file = DATA / "eligibility" / "bcb_gt.jsonl"
    lines = [json.loads(l) for l in open(gt_file)]
    meta, recs = lines[0]["_meta"], lines[1:]
    gt = defaultdict(dict)
    for r in recs:
        gt[r["task_id"]][r["pass"]] = r
    df = pd.read_parquet(DATA / "raw" / "bigcodebench_v0.1.4.parquet")
    rows = []
    for t in df.to_dict("records"):
        g = gt.get(t["task_id"], {})
        passes = [g[p]["gt_time"] is not None for p in sorted(g)]
        L = E.length_check("bigcodebench", {"instruct_prompt": t["instruct_prompt"]})
        if len(passes) != meta["passes"]:
            ok, reason = False, "ground-truth check incomplete"
        elif not any(passes):
            ok, reason = False, "canonical solution fails its tests (both runs; network disabled)"
        elif not all(passes):
            ok, reason = False, "flaky: canonical solution passed in only one of two runs"
        elif not L["length_ok"]:
            ok, reason = False, "input length: " + L["length_reason"]
        else:
            ok, reason = True, "eligible"
        rows.append({"item_id": f"BCB-{t['task_id'].split('/')[-1]}", "task_id": t["task_id"],
                     "gt_pass_run1": passes[0] if passes else "", "gt_pass_run2": passes[1] if len(passes) > 1 else "",
                     "prompt_tokens_max": L["prompt_tokens_max"], "eligible": ok, "reason": reason, "selected": False})
    pool = [r["item_id"] for r in rows if r["eligible"]]
    order = E.seeded_order(pool)
    chosen = set(order[:cfg["n_items"]])
    for r in rows:
        r["selected"] = r["item_id"] in chosen
    with open(DATA / "items_bigcodebench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sel = df[df.task_id.isin([r["task_id"] for r in rows if r["selected"]])]
    with open(DATA / "items_bigcodebench_inputs.jsonl", "w") as f:
        for t in sel.sort_values("task_id").to_dict("records"):  # model-visible fields ONLY
            f.write(json.dumps({"item_id": f"BCB-{t['task_id'].split('/')[-1]}", "task_id": t["task_id"],
                                "instruct_prompt": t["instruct_prompt"]}) + "\n")
    prov = json.loads((DATA / "provenance" / "bigcodebench.json").read_text())
    prov["eligibility"] = {
        "ground_truth": "official bigcodebench.gen.util.trusted_check (as --check_gt_only) in bcb.sif "
                        f"(bigcodebench-evaluate v0.2.4), network disabled, compute node; {meta}",
        "gt_file_sha256": sha256(gt_file),
        "note": "first attempt on the login node failed for every task (hard RLIMIT_STACK 8 MB < harness "
                "10 MB); kept as external/bcb_gt_work/bcb_gt_attempt1_*; rerun on a compute node",
        "verdicts": dict(Counter(r["reason"].split(":")[0] for r in rows)),
        "eligible": len(pool), "sampling": "seed-42 random.Random shuffle of sorted eligible IDs; first 30",
        "selected": sorted(chosen), "updated": dt.datetime.now(dt.timezone.utc).isoformat()}
    write_json(DATA / "provenance" / "bigcodebench.json", prov)
    print(prov["eligibility"]["verdicts"], "eligible", len(pool), "selected", len(chosen))


def cmd_accept_by_authors(args) -> None:
    """Record acceptance of the active pairs by the authors' decision WITHOUT blinded evaluation.
    DEVIATION from protocol §2/§5 (two blinded independent evaluators). E1/E2 are recorded as
    'not performed'; no evaluator judgement is invented."""
    val = DATA / "validation"
    auto = [r for r in csv.DictReader(open(DATA / "metrics" / "pairs_auto.csv"))
            if not r["B_status"].startswith("rejected")]
    out = []
    for a in auto:
        ok = a["auto_pass"] == "True"
        out.append({"pair": f"{a['dataset']} {a['pair']}", "A_id": a["A_id"], "B_id": a["B_id"],
                    "words_A_B": f"{a['words_A']} / {a['words_B']}", "delta_words_pct": a["delta_words_pct"],
                    "delta_fre": a["delta_fre"], "mis": a["mis"],
                    "E1": "not performed", "E2": "not performed", "auto_pass": ok,
                    "decision": "accepted" if ok else "revise",
                    "decision_basis": f"authors' decision ({args.date}); blinded two-evaluator validation not "
                                      "performed (deviation from protocol §2/§5)",
                    "E1_comments": "", "E2_comments": ""})
    with open(val / "validation_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    write_json(val / "lock.json", {"mode": "accepted by authors without blinded evaluation",
                                   "date": args.date, "eval_sheets_returned": False,
                                   "locked_at": dt.datetime.now(dt.timezone.utc).isoformat()})
    for r in out:
        print(r["pair"], r["decision"])


def load_items() -> dict[str, list[dict]]:
    items = {"promise": [], "bigcodebench": [], "bugsinpy": []}
    for r in csv.DictReader(open(DATA / "items_promise.csv", encoding="utf-8")):
        if r["selected"] == "True":
            items["promise"].append({"item_id": r["item_id"], "label": r["label"], "text": r["text"]})
    for name, ds in (("items_bigcodebench_inputs.jsonl", "bigcodebench"), ("items_bugsinpy_inputs.jsonl", "bugsinpy")):
        items[ds] = [json.loads(l) for l in open(DATA / name)]
    for ds in items:
        items[ds].sort(key=lambda x: x["item_id"])
    return items


def cmd_manifest(args) -> None:
    """Freeze prompts, main manifest (2,880 calls) and reference workload (protocol §6 Step 4, §7)."""
    import hashlib

    from pilot.prompts import render
    cfg = load_config()
    out = DATA / "manifest"
    if (out / "manifest_main.csv").exists() and not args.force:
        sys.exit("manifest already frozen; it is never regenerated (use --force only before any inference)")
    items = load_items()
    assert {k: len(v) for k, v in items.items()} == {"promise": 30, "bigcodebench": 30, "bugsinpy": 30}, \
        {k: len(v) for k, v in items.items()}
    log = {(r["pair"]): r for r in csv.DictReader(open(DATA / "validation" / "validation_log.csv"))}
    pairs = active_pairs()
    for (ds, p) in pairs:
        assert log[f"{ds} {p}"]["decision"] == "accepted", f"{ds} {p} not accepted"

    # prompts: one file per (item, pair, version); diff check on every A/B pair
    pdir = out / "prompts"
    prompt_rows = {}
    for ds, its in items.items():
        for it in its:
            for p in ("P1", "P2"):
                rendered = {}
                for v in ("A", "B"):
                    msg, span = render(ds, it, pairs[(ds, p)][v]["text"])
                    pid = f"{it['item_id']}__{p}-{v}"
                    f = pdir / ds / f"{pid}.txt"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(msg, encoding="utf-8")
                    rendered[v] = (msg, span)
                    prompt_rows[pid] = {"prompt_id": pid, "dataset": ds, "item_id": it["item_id"], "pair": p,
                                        "formulation": v, "candidate_id": pairs[(ds, p)][v]["candidate_id"],
                                        "instr_start": span[0], "instr_end": span[1],
                                        "sha256": hashlib.sha256(msg.encode()).hexdigest(),
                                        "path": str(f.relative_to(ROOT))}
                (ma, sa), (mb, sb) = rendered["A"], rendered["B"]
                assert ma[:sa[0]] == mb[:sb[0]] and ma[sa[1]:] == mb[sb[1]:], f"prompt diff check {it['item_id']} {p}"
    with open(out / "prompts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(prompt_rows.values()))))
        w.writeheader()
        w.writerows(prompt_rows.values())

    # main manifest: sessions model by model (config order); dataset blocks in fixed order; within each
    # dataset-model block, item/pair order shuffled separately per repetition round, A/B order shuffled
    # within each matched pair. One seed-42 RNG drives everything, in this loop order.
    rng = random.Random(cfg["study"]["seed"])
    rows, seq = [], 0
    for m in cfg["models"]:
        for ds in ("promise", "bigcodebench", "bugsinpy"):
            for rep in (1, 2):
                units = [(it["item_id"], p) for it in items[ds] for p in ("P1", "P2")]
                rng.shuffle(units)
                for iid, p in units:
                    ab = ["A", "B"]
                    rng.shuffle(ab)
                    for v in ab:
                        seq += 1
                        pid = f"{iid}__{p}-{v}"
                        rows.append({"seq": seq, "call_id": f"{m['key']}__{pid}__r{rep}", "dataset": ds,
                                     "item_id": iid, "checkpoint": m["ollama_tag"], "model_key": m["key"],
                                     "pair": p, "formulation": v, "workflow": "D1", "repetition": rep,
                                     "prompt_id": pid, "prompt_sha256": prompt_rows[pid]["sha256"]})
    assert len(rows) == cfg["study"]["planned_main_calls"] == 2880, len(rows)
    assert len({r["call_id"] for r in rows}) == 2880
    with open(out / "manifest_main.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # reference workload: fixed items (seed 42, chosen now, before any measurement), P1-A
    rrng = random.Random(cfg["study"]["seed"])
    ref_items = {"promise": rrng.choice([i["item_id"] for i in items["promise"]]),
                 "bigcodebench": rrng.choice([i["item_id"] for i in items["bigcodebench"]])}
    segments = {}
    for m in cfg["models"]:
        for boundary in ("start", "end"):
            seg = ["promise_individual", "bcb_individual", "promise_block"]
            rrng.shuffle(seg)  # randomised individual vs block order per boundary
            segments[f"{m['key']}:{boundary}"] = seg
    write_json(out / "reference_plan.json", {
        "items": ref_items, "pair": "P1", "formulation": "A",
        "prompt_ids": {k: f"{v}__P1-A" for k, v in ref_items.items()},
        "individual_calls_per_item": 5, "block_size": 5, "segment_order": segments,
        "note": "segment order is used for the first session of each model; extra sessions (resume) reuse "
                "the same order for their start/end boundaries"})
    write_json(out / "manifest_meta.json", {
        "planned_main_calls": len(rows), "sha256_manifest_main": sha256(out / "manifest_main.csv"),
        "sha256_prompts": sha256(out / "prompts.csv"), "seed": cfg["study"]["seed"],
        "model_order": [m["key"] for m in cfg["models"]], "dataset_block_order": ["promise", "bigcodebench", "bugsinpy"],
        "created": dt.datetime.now(dt.timezone.utc).isoformat()})
    print("manifest", len(rows), "calls; reference items", ref_items)


def bugsinpy_function_source(row: dict) -> str:
    from pilot.bugsinpy import fetch_buggy_file, read_kv
    info = read_kv(BUGSINPY / "projects" / row["project"] / "project.info")
    src = fetch_buggy_file(info["github_url"], row["buggy_commit"], row["file"], BUGSINPY_CACHE).splitlines()
    return "\n".join(src[int(row["start"]) - 1:int(row["end"])])


def cmd_bugsinpy_eligibility(args) -> None:
    import threading
    from collections import Counter
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    from pilot import eligibility as E
    cfg = load_config()["datasets"]["bugsinpy"]
    target, repeats = cfg["n_items"], cfg["test_repeats"]
    outdir = DATA / "eligibility" / "bugsinpy"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(DATA / "bugsinpy_candidates.csv")))
    cands = {r["item_id"]: r for r in rows if r["candidate"] == "True"}

    # 1) cheap input-length check on every candidate
    for iid, r in cands.items():
        r["function_source"] = bugsinpy_function_source(r)
        r.update(E.length_check("bugsinpy", r))
    order = E.seeded_order([i for i, r in cands.items() if r["length_ok"]])
    print(f"length-ok {len(order)}/{len(cands)}")

    # 2) harness along the seed-42 order until the first `target` eligible (prefix rule)
    def done(iid):
        """Stored raw harness results; verdict always recomputed with the current rule."""
        f = outdir / f"{iid}.json"
        if not f.exists():
            return None
        rec = json.loads(f.read_text())
        rec["eligible"], rec["reason"] = E.bugsinpy_verdict(rec["buggy"], rec["fixed"], repeats)
        return rec

    lock = threading.Lock()

    def check(iid):
        r = cands[iid]
        buggy = E.run_bug_version(r["project"], r["bug"], 0, f"{iid}-v0", repeats)
        fixed = E.run_bug_version(r["project"], r["bug"], 1, f"{iid}-v1", repeats)
        ok, reason = E.bugsinpy_verdict(buggy, fixed, repeats)
        rec = {"item_id": iid, "eligible": ok, "reason": reason, "buggy": buggy, "fixed": fixed,
               "checked_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        import shutil
        for v in ("v0", "v1"):  # keep result.json + logs; drop checkout/venv (eval uses fresh checkouts)
            shutil.rmtree(E.WS / "runs" / f"{iid}-{v}" / "co", ignore_errors=True)
        with lock:
            write_json(outdir / f"{iid}.json", rec)
            print(f"{iid}: {reason}", flush=True)
        return rec

    def prefix_count():
        n = 0
        for iid in order:
            rec = done(iid)
            if rec is None:
                return n, False
            n += rec["eligible"]
            if n >= target:
                return n, True
        return n, True

    pending = iter([i for i in order if done(i) is None])
    with ThreadPoolExecutor(args.workers) as ex:
        running = set()
        while True:
            enough = prefix_count()[1]
            while not enough and len(running) < args.workers:
                nxt = next(pending, None)
                if nxt is None:
                    break
                running.add(ex.submit(check, nxt))
            if not running:
                break
            fin, running = wait(running, return_when=FIRST_COMPLETED)
            for f in fin:
                f.result()

    # 3) selection = first `target` eligible in seed order; write items file
    selected, n = set(), 0
    for iid in order:
        rec = done(iid)
        if rec and rec["eligible"] and n < target:
            selected.add(iid)
            n += 1
    out_rows = []
    for r in rows:
        iid = r["item_id"]
        c = cands.get(iid)
        rec = done(iid)
        if c is None:
            verdict, reason = "ineligible", "not a single-function candidate: " + r["candidate_reason"]
        elif not c["length_ok"]:
            verdict, reason = "ineligible", "input length: " + c["length_reason"]
        elif rec is None:
            verdict, reason = "not evaluated", "after the seed-42 stopping point (30 eligible reached)"
        else:
            verdict, reason = ("eligible" if rec["eligible"] else "ineligible"), rec["reason"]
        out_rows.append({
            "item_id": iid, "project": r["project"], "bug": r["bug"], "file": r["file"], "qualname": r["qualname"],
            "start": r["start"], "end": r["end"], "python_requested": r["python_version"],
            "python_used": (rec or {}).get("buggy", {}).get("python_used", ""),
            "seed_order": order.index(iid) + 1 if iid in order else "",
            "prompt_tokens_max": (c or {}).get("prompt_tokens_max", ""),
            "function_tokens_max": (c or {}).get("function_tokens_max", ""),
            "verdict": verdict, "reason": reason, "selected": iid in selected})
    with open(DATA / "items_bugsinpy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    with open(DATA / "items_bugsinpy_inputs.jsonl", "w") as f:
        for iid in sorted(selected):
            c = cands[iid]
            f.write(json.dumps({k: c[k] for k in ("item_id", "project", "bug", "file", "qualname", "start", "end",
                                                  "buggy_commit", "function_source")}) + "\n")
    prov = json.loads((DATA / "provenance" / "bugsinpy.json").read_text())
    prov.update({"eligibility": {
        "rule": "buggy (-v 0): every run_test.sh repeat has >=1 failing command, same set in both repeats; "
                "fixed (-v 1): all commands exit 0 in both repeats; judged by exit code",
        "sampling": E.__doc__.strip(), "length_ok": len(order), "evaluated": sum(done(i) is not None for i in order),
        "eligible_found": sum(bool(done(i) and done(i)["eligible"]) for i in order),
        "verdicts": dict(Counter(r["verdict"] for r in out_rows)),
        "selected": sorted(selected),
        "project_distribution": dict(Counter(cands[i]["project"] for i in selected)),
        "updated": dt.datetime.now(dt.timezone.utc).isoformat()}})
    write_json(DATA / "provenance" / "bugsinpy.json", prov)
    print("selected", len(selected), dict(Counter(cands[i]["project"] for i in selected)))


# ----------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        sp = sub.add_parser(name)
        if name.endswith("eligibility"):
            sp.add_argument("--workers", type=int, default=6)
        if name in ("manifest", "eval-sheet"):
            sp.add_argument("--force", action="store_true")
        if name == "accept-by-authors":
            sp.add_argument("--date", required=True)
    args = ap.parse_args(argv)
    (DATA / "provenance").mkdir(parents=True, exist_ok=True)
    COMMANDS[args.cmd](args)


COMMANDS = {
    "promise": cmd_promise,
    "bcb": cmd_bcb,
    "bugsinpy-candidates": cmd_bugsinpy_candidates,
    "bugsinpy-eligibility": cmd_bugsinpy_eligibility,
    "bcb-eligibility": cmd_bcb_eligibility,
    "metrics": cmd_metrics,
    "eval-sheet": cmd_eval_sheet,
    "lock-validation": cmd_lock_validation,
    "accept-by-authors": cmd_accept_by_authors,
    "manifest": cmd_manifest,
}


if __name__ == "__main__":
    sys.exit(main())

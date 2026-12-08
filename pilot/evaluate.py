"""Effectiveness evaluation of the main calls (protocol §8). Runs AFTER all inference, on a compute node
(CPU only; Apptainer harnesses). Resumable: harness results are cached by content.

Per call, the record used is the last attempt with status "ok"; a call with no ok attempt is a technical
failure (reported separately, not scored).

* PROMISE      correct = response is exactly "F"/"NF" and equals the gold label.
* BigCodeBench correct = exactly one fenced code block AND official pass@1 == 1
                (containers/bcb_eval_check.py in bcb.sif, network disabled; sanitize + untrusted_check).
* BugsInPy     correct (plausible) = exactly one fenced code block AND the block contains a function named
                like the repair location AND the buggy file with that function's span (decorators included)
                replaced, re-indented to the original indentation, still parses AND every run_test.sh
                command of the bug exits 0 in a fresh buggy checkout (bugsinpy.sif harness).
Invalid outputs are failures (correct = 0). Harness errors are "unavailable" (correct empty).

Writes results/evaluation/outcomes.csv and results/evaluation/evaluation_meta.json.
"""
from __future__ import annotations

import ast
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pilot.common import DATA, RESULTS, ROOT, load_config, sha256, write_json

RAW = RESULTS / "raw"
EVAL = RESULTS / "evaluation"
BCB_SIF = ROOT / "containers" / "bcb.sif"
BCB_PARQUET = DATA / "raw" / "bigcodebench_v0.1.4.parquet"
BUGSINPY = ROOT / "external" / "BugsInPy"
BUGSINPY_CACHE = ROOT / "external" / "bugsinpy_buggy_files"
CHECKOUT_RACE = "mv: cannot stat"  # bugsinpy-checkout failed to move the fixed-version test file


# ---------------------------------------------------------------------------- records
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def final_records() -> dict[str, dict]:
    """call_id -> record used for evaluation (last ok attempt, else last attempt flagged as failure)."""
    out: dict[str, dict] = {}
    for r in read_jsonl(RAW / "main_calls.jsonl"):
        prev = out.get(r["call_id"])
        if prev is None or prev.get("status") != "ok" or r.get("status") == "ok":
            out[r["call_id"]] = r
    return out


# ---------------------------------------------------------------------------- BugsInPy replacement
def build_replacement(original: str, start: int, end: int, qualname: str, model_code: str) -> tuple[str | None, str]:
    """Replace lines start..end (1-based, inclusive; decorators included) of `original` with the function of the
    same name taken from `model_code`, re-indented to the original indentation. Returns (new_source, reason)."""
    code = textwrap.dedent(model_code)
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return None, f"model code does not parse: {e.msg} (line {e.lineno})"
    name = qualname.split(".")[-1]
    cands = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    if not cands:
        return None, f"no function named {name!r} in model code"
    node = cands[0]  # ast.walk is breadth-first: the outermost definition of that name
    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
    seg = textwrap.dedent("\n".join(code.splitlines()[first - 1:node.end_lineno]))
    lines = original.splitlines(keepends=True)
    orig_first = lines[start - 1]
    indent = orig_first[:len(orig_first) - len(orig_first.lstrip())]
    new_func = "".join((indent + ln if ln.strip() else ln) + "\n" for ln in seg.splitlines())
    new = "".join(lines[:start - 1]) + new_func + "".join(lines[end:])
    try:
        ast.parse(new)
    except SyntaxError as e:
        return None, f"file with replaced function does not parse: {e.msg} (line {e.lineno})"
    return new, "ok"


_LABEL_STATEMENT = re.compile(r"(?i)\blabel\b[^:\n]*:\s*\**\s*(F|NF)\s*\**\.?\s*$")


def _bare_label(line: str) -> str | None:
    t = line.strip().strip("*").strip().rstrip(".:").strip("*").strip()
    return t if t in ("F", "NF") else None


def promise_label(content: str) -> str | None:
    """Scoring rule for PROMISE (authors' decision 2026-12-08, all models): the explanation around the label is
    ignored and the label is scored when EITHER the first non-empty line is the bare label (F/NF, optionally in
    ** or followed by . or :) OR the last non-empty line is the bare label or an explicit label statement
    ("Label: F", "Therefore, the label is: NF"). No label is inferred from wording. Strict format compliance
    (exactly F/NF) is reported separately (valid_output). Anything else is invalid."""
    lines = [x for x in content.splitlines() if x.strip()]
    if not lines:
        return None
    first = _bare_label(lines[0])
    if first:
        return first
    last = _bare_label(lines[-1])
    if last:
        return last
    m = _LABEL_STATEMENT.search(lines[-1].strip())
    return m.group(1).upper() if m else None


def plausible(result: dict) -> bool | None:
    if result.get("status") != "ok" or not result.get("tests"):
        return None
    return all(t["exit_code"] == 0 for t in result["tests"])


# ---------------------------------------------------------------------------- evaluators
def eval_bcb(jobs: list[dict], workers: int) -> dict[str, dict]:
    """jobs: {key, task_id, code}. Returns key -> {status, details}."""
    gt = {}
    for r in read_jsonl(DATA / "eligibility" / "bcb_gt.jsonl"):
        if r.get("pass") == 1:
            gt[r["task_id"]] = r["gt_time"]  # the official evaluate() runs the ground truth once: pass 1
    EVAL.mkdir(parents=True, exist_ok=True)
    inp, out = EVAL / "bcb_jobs.jsonl", EVAL / "bcb_results.jsonl"
    with open(inp, "w") as f:
        for j in jobs:
            f.write(json.dumps({**j, "gt_time": gt.get(j["task_id"])}) + "\n")
    shutil.copy(ROOT / "containers" / "bcb_eval_check.py", EVAL / "bcb_eval_check.py")
    shutil.copy(BCB_PARQUET, EVAL / "bigcodebench_v0.1.4.parquet")
    if jobs:
        cmd = ["apptainer", "exec", "--cleanenv", "--net", "--network", "none", "-B", f"{EVAL}:/work", "--pwd", "/work",
               str(BCB_SIF), "python", "/work/bcb_eval_check.py", "/work/bigcodebench_v0.1.4.parquet",
               "/work/bcb_jobs.jsonl", "/work/bcb_results.jsonl", str(workers)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        (EVAL / "bcb_harness.log").write_text(p.stdout + "\n" + p.stderr)
        if p.returncode != 0:
            print(f"WARNING: bcb harness exited {p.returncode}; see results/evaluation/bcb_harness.log")
    (EVAL / "bigcodebench_v0.1.4.parquet").unlink(missing_ok=True)
    return {r["key"]: r for r in read_jsonl(out) if "key" in r}


def eval_bugsinpy(jobs: list[dict], workers: int, repeats: int) -> dict[str, dict]:
    """jobs: {key, project, bug, relpath, source}. Cached in results/evaluation/bugsinpy_results.jsonl."""
    from pilot import eligibility as E
    cache_file = EVAL / "bugsinpy_results.jsonl"
    cache = {r["key"]: r for r in read_jsonl(cache_file)}
    todo = [j for j in jobs if j["key"] not in cache]
    repl_dir = EVAL / "bugsinpy_replacements"
    repl_dir.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    done_n = [0]

    def run_one(j, f):
        p = repl_dir / f"{j['key']}.py"
        p.write_text(j["source"], encoding="utf-8")
        rid = f"eval-{j['key']}"
        # bugsinpy-checkout stages the fixed test files in projects/<p>/bugs/<id>/ of the framework folder and
        # mv's them into the checkout, so two runs of the same bug sharing that folder race. Each run gets a
        # private copy of the (4.6 MB) framework folder; runs are then independent and fully parallel.
        fw = E.WS / "frameworks" / rid
        shutil.rmtree(fw, ignore_errors=True)
        shutil.copytree(E.WS / "BugsInPy", fw, symlinks=True)
        try:
            res = E.run_bug_version(j["project"], j["bug"], 0, rid, repeats, replacement=p, relpath=j["relpath"],
                                    framework=fw)
        finally:
            shutil.rmtree(fw, ignore_errors=True)
        if CHECKOUT_RACE in (res.get("checkout_log_tail") or ""):
            res = {**res, "status": "error", "failed_stage": "checkout: test file not copied from fixed commit"}
        shutil.rmtree(E.WS / "runs" / rid / "co", ignore_errors=True)
        r = {"key": j["key"], "project": j["project"], "bug": j["bug"], "result": res}
        with lock:
            f.write(json.dumps(r) + "\n")
            f.flush()
            cache[r["key"]] = r
            done_n[0] += 1
            print(f"  bugsinpy {done_n[0]}/{len(todo)} {r['key']}: {plausible(res)}", flush=True)

    # slowest bugs (pandas builds from source) first, so they do not finish last
    todo.sort(key=lambda j: j["project"] != "pandas")
    with ThreadPoolExecutor(workers) as ex, open(cache_file, "a") as f:
        for fu in as_completed([ex.submit(run_one, j, f) for j in todo]):
            fu.result()
    return cache


# ---------------------------------------------------------------------------- main
def evaluate_all(bcb_workers: int | None = None, bugsinpy_workers: int | None = None) -> None:
    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 8)
    # BigCodeBench keeps 8 workers: its time limits derive from measured ground-truth times, and extra load
    # could cause spurious timeouts. BugsInPy uses 3/4 of the cores, leaving headroom for timing-sensitive tests.
    bcb_workers = bcb_workers or int(os.environ.get("RR437_BCB_WORKERS", 8))
    bugsinpy_workers = bugsinpy_workers or int(os.environ.get("RR437_BIP_WORKERS", max(1, ncpu * 3 // 4)))
    print(f"evaluation workers: bigcodebench {bcb_workers}, bugsinpy {bugsinpy_workers}", flush=True)
    from run_experiment import check_output
    from pilot.bugsinpy import fetch_buggy_file, read_kv

    cfg = load_config()
    repeats = int(cfg["datasets"]["bugsinpy"].get("eval_test_repeats", 1))
    manifest = list(csv.DictReader(open(DATA / "manifest" / "manifest_main.csv")))
    final = final_records()
    gold = {r["item_id"]: r["label"] for r in csv.DictReader(open(DATA / "items_promise.csv")) if r["selected"] == "True"}
    bcb_task = {r["item_id"]: r["task_id"] for r in csv.DictReader(open(DATA / "items_bigcodebench.csv"))}
    bip = {r["item_id"]: r for r in csv.DictReader(open(DATA / "bugsinpy_candidates.csv"))}

    rows, bcb_jobs, bip_jobs = [], {}, {}
    for m in manifest:
        rec = final.get(m["call_id"])
        row = {k: m[k] for k in ("seq", "call_id", "dataset", "item_id", "model_key", "pair", "formulation",
                                 "workflow", "repetition", "prompt_id")}
        if rec is None:
            rows.append({**row, "eval_status": "not_run", "valid_output": "", "correct": "", "detail": ""})
            continue
        if rec.get("status") != "ok":
            rows.append({**row, "eval_status": "technical_failure", "valid_output": "", "correct": "",
                         "detail": rec.get("technical_failure_reason", "")})
            continue
        chk = check_output(m["dataset"], rec.get("response") or "", rec.get("thinking") or "")
        row["valid_output"] = int(chk["valid_output"])          # strict format compliance (reported)
        if m["dataset"] == "promise" and not chk["valid_output"]:
            lab = promise_label(rec.get("response") or "")
            if lab is not None:                                    # label + appended text: scored on the label
                rows.append({**row, "eval_status": "evaluated", "correct": int(lab == gold[m["item_id"]]),
                             "prediction": lab, "gold": gold[m["item_id"]], "label_with_extra_text": 1,
                             "detail": "label with extra text (explanation ignored for scoring)"})
                continue
        if not chk["valid_output"]:
            if m["dataset"] == "promise":
                row.update(prediction="INVALID", gold=gold[m["item_id"]])
            rows.append({**row, "eval_status": "invalid_output", "correct": 0,
                         "detail": f"code blocks: {chk['n_code_blocks']}" if chk["n_code_blocks"] is not None else
                         "label not exactly F/NF"})
            continue
        if m["dataset"] == "promise":
            rows.append({**row, "eval_status": "evaluated", "correct": int(chk["parsed"] == gold[m["item_id"]]),
                         "prediction": chk["parsed"], "gold": gold[m["item_id"]], "detail": ""})
        elif m["dataset"] == "bigcodebench":
            key = hashlib.sha256((bcb_task[m["item_id"]] + "\0" + chk["parsed"]).encode()).hexdigest()[:20]
            bcb_jobs[key] = {"key": key, "task_id": bcb_task[m["item_id"]], "code": chk["parsed"]}
            rows.append({**row, "eval_status": "pending", "correct": "", "detail": "", "_key": key})
        else:
            it = bip[m["item_id"]]
            info = read_kv(BUGSINPY / "projects" / it["project"] / "project.info")
            orig = fetch_buggy_file(info["github_url"], it["buggy_commit"], it["file"], BUGSINPY_CACHE)
            new, why = build_replacement(orig, int(it["start"]), int(it["end"]), it["qualname"], chk["parsed"])
            if new is None:
                rows.append({**row, "eval_status": "evaluated", "correct": 0, "detail": why})
                continue
            key = hashlib.sha256((m["item_id"] + "\0" + new).encode()).hexdigest()[:20]
            bip_jobs[key] = {"key": key, "project": it["project"], "bug": it["bug"], "relpath": it["file"],
                             "source": new}
            rows.append({**row, "eval_status": "pending", "correct": "", "detail": "", "_key": key})

    print(f"BigCodeBench: {len(bcb_jobs)} distinct solutions; BugsInPy: {len(bip_jobs)} distinct patched files")
    bcb_res = eval_bcb(list(bcb_jobs.values()), bcb_workers)
    bip_res = eval_bugsinpy(list(bip_jobs.values()), bugsinpy_workers, repeats)

    for row in rows:
        key = row.pop("_key", None)
        if key is None:
            continue
        if row["dataset"] == "bigcodebench":
            r = bcb_res.get(key)
            if r is None or r["status"] == "harness_error":
                row.update(eval_status="unavailable", detail=(r or {}).get("details", "no harness result")[:300])
            else:
                row.update(eval_status="evaluated", correct=int(r["status"] == "pass"), detail=r["status"])
        else:
            r = bip_res.get(key)
            ok = plausible(r["result"]) if r else None
            if ok is None:
                row.update(eval_status="unavailable",
                           detail=f"harness: {(r or {}).get('result', {}).get('failed_stage', 'no result')}")
            else:
                fails = [t["index"] for t in r["result"]["tests"] if t["exit_code"] != 0]
                row.update(eval_status="evaluated", correct=int(ok), detail="all tests pass" if ok else f"failing commands {fails}")
        row["solution_key"] = key

    EVAL.mkdir(parents=True, exist_ok=True)
    cols = ["seq", "call_id", "dataset", "item_id", "model_key", "pair", "formulation", "workflow", "repetition",
            "prompt_id", "eval_status", "valid_output", "label_with_extra_text", "correct", "prediction", "gold",
            "detail", "solution_key"]
    with open(EVAL / "outcomes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    write_json(EVAL / "evaluation_meta.json", {
        "finished": dt.datetime.now(dt.timezone.utc).isoformat(),
        "main_calls_sha256": sha256(RAW / "main_calls.jsonl"),
        "counts": {ds: dict(Counter(r["eval_status"] for r in rows if r["dataset"] == ds))
                   for ds in ("promise", "bigcodebench", "bugsinpy")},
        "bcb": {"image": "containers/bcb.sif (bigcodebench-evaluate v0.2.4)", "network": "none",
                "procedure": "sanitize(block, entry_point) + untrusted_check, limits as bigcodebench.evaluate; "
                             "gt_time from data/eligibility/bcb_gt.jsonl pass 1 (default 20 s)"},
        "bugsinpy": {"image": "containers/bugsinpy.sif", "test_repeats": repeats,
                     "procedure": "function span (decorators included) replaced, re-indented; plausible = all "
                                  "run_test.sh commands exit 0; identical patched files evaluated once"},
    })
    print(json.dumps(json.loads((EVAL / "evaluation_meta.json").read_text())["counts"], indent=1))

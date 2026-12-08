"""Eligibility checks (decided before inference; never on energy or effectiveness).

Sampling design for BugsInPy (expensive harness): candidates passing the cheap input-length check are
put in one seed-42 random order; the harness is run along that order and the sample is the FIRST 30
eligible items in that order. This is a simple random sample of 30 from the eligible pool (each
eligible item is equally likely to be among the first 30 eligible of a uniform random permutation),
without running the harness on every candidate. Candidates beyond the stopping point are recorded
as "not evaluated". BigCodeBench (cheap harness) is checked exhaustively and then sampled.
"""
from __future__ import annotations

import json
import random
import subprocess
from functools import lru_cache
from pathlib import Path

from pilot.common import DATA, ROOT, load_config
from pilot.prompts import render

WS = ROOT / "external" / "bugsinpy_workspace"
SIF = ROOT / "containers" / "bugsinpy.sif"


@lru_cache(maxsize=1)
def tokenizers():
    from pilot.metrics import load_tokenizers
    return {k: v["tok"] for k, v in load_tokenizers().items()}


def ntok(text: str) -> dict:
    return {k: len(t.encode(text, add_special_tokens=False)) for k, t in tokenizers().items()}


def longest_instructions(dataset: str) -> list[str]:
    from prepare_experiment import load_candidates  # noqa: circular-safe at call time
    return [r["text"] for r in load_candidates() if r["dataset"] == dataset]


def length_check(dataset: str, item: dict) -> dict:
    cfg = load_config()
    g, lim = cfg["generation"], cfg["input_limits"]
    worst = {}
    for ins in longest_instructions(dataset):
        msg, _ = render(dataset, item, ins)
        for k, n in ntok(msg).items():
            worst[k] = max(worst.get(k, 0), n)
    max_prompt = max(worst.values())
    ok = max_prompt + lim["chat_template_margin_tokens"] + g["num_predict"] <= g["num_ctx"]
    out = {"prompt_tokens_max": max_prompt, "prompt_tokens_by_model": worst, "length_ok": ok,
           "length_reason": "" if ok else f"prompt {max_prompt} tok + margin + num_predict > num_ctx"}
    if dataset == "bugsinpy":
        ft = max(ntok(item["function_source"]).values())
        out["function_tokens_max"] = ft
        if ft > lim["bugsinpy_max_function_tokens"]:
            out["length_ok"] = False
            out["length_reason"] = (out["length_reason"] + "; " if out["length_reason"] else "") + \
                f"function {ft} tok > {lim['bugsinpy_max_function_tokens']} (cannot be returned within num_predict)"
    return out


def seeded_order(ids: list[str]) -> list[str]:
    order = sorted(ids)
    random.Random(load_config()["study"]["seed"]).shuffle(order)
    return order


# ------------------------------------------------------------------ BugsInPy harness
def apptainer(args: list[str], timeout: int, framework: Path | None = None) -> subprocess.CompletedProcess:
    # framework: a private copy of the BugsInPy folder for this run (bugsinpy-checkout writes into it)
    fw = framework if framework is not None else WS / "BugsInPy"
    cmd = ["apptainer", "exec", "--cleanenv", "-B", f"{WS}:/workspace", "-B", f"{fw}:/home/bugsinpy",
           str(SIF), "bash", *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def run_bug_version(project: str, bug: str, version: int, run_id: str, repeats: int,
                    replacement: Path | None = None, relpath: str = "", framework: Path | None = None) -> dict:
    extra = []
    if replacement is not None:
        dest = WS / "replacements" / f"{run_id}.py"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(replacement.read_bytes())
        extra = [f"/workspace/replacements/{run_id}.py", relpath]
    try:
        apptainer(["/workspace/bugsinpy_harness.sh", project, bug, str(version), run_id, str(repeats), *extra],
                  timeout=4 * 3600, framework=framework)
    except subprocess.TimeoutExpired:
        return {"status": "error", "failed_stage": "harness timeout (4 h)", "tests": []}
    res = WS / "runs" / run_id / "result.json"
    if not res.exists():
        return {"status": "error", "failed_stage": "harness produced no result.json", "tests": []}
    return json.loads(res.read_text(errors="replace"), strict=False)


def failing_sets(result: dict) -> dict[int, frozenset]:
    out: dict[int, set] = {}
    for t in result.get("tests", []):
        out.setdefault(t["repeat"], set())
        if t["exit_code"] != 0:
            out[t["repeat"]].add(t["index"])
    return {k: frozenset(v) for k, v in out.items()}


def bugsinpy_verdict(buggy: dict, fixed: dict, repeats: int) -> tuple[bool, str]:
    for name, r in (("buggy", buggy), ("fixed", fixed)):
        if r.get("status") != "ok":
            return False, f"{name} version: {r.get('failed_stage') or 'harness error'}"
        if not r.get("tests"):
            return False, f"{name} version: no test commands ran"
    for name, r in (("buggy", buggy), ("fixed", fixed)):
        if any(t["exit_code"] == 127 for t in r["tests"]):
            return False, (f"{name} version: test command not found (exit 127); BugsInPy provides no "
                           "environment for this bug (empty requirements.txt and no setup.sh)"
                           if "not found" in " ".join(t["output_tail"] for t in r["tests"]) else
                           f"{name} version: exit 127")
    fb, ff = failing_sets(buggy), failing_sets(fixed)
    if len(fb) != repeats or len(ff) != repeats:
        return False, "incomplete test repeats"
    if any(ff.values()):
        return False, "fixed version: bug's tests do not all pass (" + \
            "; ".join(f"repeat {k}: failing cmd {sorted(v)}" for k, v in ff.items() if v) + ")"
    if not all(fb.values()):
        return False, "buggy version: bug's tests pass (bug not reproduced)"
    if len(set(fb.values())) != 1:
        return False, "buggy version: failing tests differ between repeats (flaky)"
    return True, "eligible (tests fail on buggy, pass on fixed, both repeats)"

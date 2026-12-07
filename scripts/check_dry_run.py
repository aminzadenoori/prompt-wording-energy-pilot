"""Verify a dry run (RR437_RESULTS=<dir>): exits non-zero on any problem. Usage: check_dry_run.py <stage> <dir>
stage = inference | evaluation | analysis"""
import csv, json, sys
from pathlib import Path

stage, d = sys.argv[1], Path(sys.argv[2])
rd = lambda p: [json.loads(x) for x in (d / p).read_text().splitlines() if x.strip()] if (d / p).exists() else []
problems = []
if stage == "inference":
    smoke = rd("raw/smoke.jsonl")
    models = {s.get("model") or s.get("model_key") for s in smoke}
    if len(smoke) < 4 or not all(s.get("passed") for s in smoke):
        problems.append(f"smoke: {[(s.get('model') or s.get('model_key'), s.get('passed')) for s in smoke]}")
    calls = rd("raw/main_calls.jsonl")
    ok = [c for c in calls if c.get("status") == "ok"]
    by = {}
    for c in ok:
        by[(c["model_key"], c["dataset"])] = by.get((c["model_key"], c["dataset"]), 0) + 1
    print("ok main calls per (model, dataset):", by)
    if len(by) != 12:
        problems.append(f"expected ok calls for 4 models x 3 datasets, got {len(by)} cells")
    for c in calls:
        if c.get("status") != "ok":
            problems.append(f"technical failure {c['call_id']}: {c.get('technical_failure_reason')}")
        if c.get("reasoning_trace"):
            problems.append(f"reasoning trace in {c['call_id']}")
        if c.get("cache_full_prompt_eval") is False:
            problems.append(f"input tokens != expected (cache?) in {c['call_id']}: {c.get('input_tokens')}")
    ind, blk = rd("raw/reference_individual.jsonl"), rd("raw/reference_blocks.jsonl")
    if sum(r.get("status") == "ok" for r in ind) < 16 or sum(r.get("status") == "ok" for r in blk) < 8:
        problems.append(f"reference: {sum(r.get('status') == 'ok' for r in ind)} individual ok, "
                        f"{sum(r.get('status') == 'ok' for r in blk)} blocks ok")
    for c in ok:
        print(f"  {c['model_key']:9} {c['dataset']:12} in={c.get('input_tokens')} out={c.get('output_tokens')} "
              f"lat={c['latency_s']:.1f}s E={c['total_energy_j']:.0f}J valid={c.get('valid_output')} trunc={c.get('truncated')}")
elif stage == "evaluation":
    rows = list(csv.DictReader(open(d / "evaluation" / "outcomes.csv")))
    ran = [r for r in rows if r["eval_status"] != "not_run"]
    from collections import Counter
    print("evaluation statuses of run calls:", Counter((r["dataset"], r["eval_status"]) for r in ran))
    for r in ran:
        print(f"  {r['model_key']:9} {r['dataset']:12} {r['eval_status']:15} correct={r['correct']} {r['detail'][:80]}")
        if r["eval_status"] in ("unavailable", "pending", "technical_failure"):
            problems.append(f"{r['call_id']}: {r['eval_status']} {r['detail'][:200]}")
    if len(ran) < 24:
        problems.append(f"only {len(ran)} evaluated rows")
elif stage == "analysis":
    need = ["table1_instructions.csv", "table2_conditions.csv", "table3_reference.csv", "table4_contrasts.csv",
            "figure1_cv_vs_duration.pdf", "figure2_adjusted_vs_unadjusted.pdf", "figure3_contrast_distributions.pdf",
            "item_contrasts.csv", "summary.json"]
    miss = [n for n in need if not (d / "analysis" / n).exists()]
    if miss:
        problems.append(f"missing analysis outputs: {miss}")
print("PROBLEMS:" if problems else f"dry run {stage}: OK", *problems, sep="\n  ")
sys.exit(1 if problems else 0)

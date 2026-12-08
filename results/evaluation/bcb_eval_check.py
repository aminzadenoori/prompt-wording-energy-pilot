"""Run INSIDE bcb.sif (official BigCodeBench evaluation image v0.2.4), network disabled, on a compute node.

Model-output evaluation, identical to `bigcodebench.evaluate` for one sample per task:
  solution = bigcodebench.sanitize.sanitize(code_block, entry_point)     (as bigcodebench.generate does)
  status   = bigcodebench.eval.untrusted_check(solution, test, entry_point,
                 max_as_limit=30*1024, max_data_limit=30*1024, max_stack_limit=10,
                 min_time_limit=1, gt_time_limit=<ground-truth time of the task, or 20 if none>)[0]
  pass@1 (n=1) = 1 if status == "pass" else 0.

usage: python bcb_eval_check.py <parquet> <in.jsonl> <out.jsonl> <workers>
  in.jsonl lines: {"key", "task_id", "code", "gt_time"}   (gt_time may be null)
  out.jsonl lines: {"key", "task_id", "status", "details", "sanitized_sha256", "wall_s"}
Keys already present in out.jsonl are skipped (resumable).
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from bigcodebench.eval import untrusted_check
from bigcodebench.sanitize import sanitize

LIMITS = dict(max_as_limit=30 * 1024, max_data_limit=30 * 1024, max_stack_limit=10, min_time_limit=1)
DEFAULT_GT_TIME = 20  # bigcodebench.evaluate: expected_time[task_id] if expected_time[task_id] else 20


def one(job, task):
    t0 = time.time()
    try:
        sol = sanitize(job["code"], task["entry_point"])
        stat, details = untrusted_check(sol, task["test"], task["entry_point"], LIMITS["max_as_limit"],
                                        LIMITS["max_data_limit"], LIMITS["max_stack_limit"],
                                        LIMITS["min_time_limit"], job["gt_time"] or DEFAULT_GT_TIME)
        return {"key": job["key"], "task_id": job["task_id"], "status": stat,
                "details": json.dumps(details, default=str)[:2000],
                "sanitized_sha256": hashlib.sha256(sol.encode()).hexdigest(), "wall_s": time.time() - t0}
    except Exception as e:  # noqa: BLE001
        return {"key": job["key"], "task_id": job["task_id"], "status": "harness_error", "details": repr(e)[:2000],
                "sanitized_sha256": None, "wall_s": time.time() - t0}


def main():
    parquet, inp, out, workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    tasks = {t["task_id"]: t for t in pd.read_parquet(parquet).to_dict("records")}
    done = set()
    if os.path.exists(out):
        done = {json.loads(x)["key"] for x in open(out) if x.strip() and not x.startswith('{"_meta"')}
    jobs = [j for j in map(json.loads, open(inp)) if j["key"] not in done]
    with open(out, "a") as f:
        if not done:
            f.write(json.dumps({"_meta": {"limits": LIMITS, "default_gt_time": DEFAULT_GT_TIME,
                                          "workers": workers}}) + "\n")
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(one, j, tasks[j["task_id"]]) for j in jobs]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + "\n")
                f.flush()
    print(f"evaluated {len(jobs)} (skipped {len(done)} already done)", flush=True)


if __name__ == "__main__":
    main()

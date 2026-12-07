"""Run INSIDE bcb.sif (official BigCodeBench evaluation image), network disabled.

Ground-truth eligibility: for every task of the pinned v0.1.4 parquet, run the official
`bigcodebench.gen.util.trusted_check` on complete_prompt + "\n" + canonical_solution against the
task's own tests -- exactly what `bigcodebench.evaluate --check_gt_only` does -- with evaluate()'s
default limits. Repeated PASSES times (separate passes over all tasks). A task passes a pass when
trusted_check returns a non-None time.

usage: python bcb_gt_check.py <parquet> <out.jsonl> <passes> <workers>
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from bigcodebench.gen.util import trusted_check

LIMITS = dict(max_as_limit=30 * 1024, max_data_limit=30 * 1024, max_stack_limit=10, min_time_limit=1)


def one(task):
    t0 = time.time()
    try:
        r = trusted_check(task["complete_prompt"] + "\n" + task["canonical_solution"], task["test"],
                          task["task_id"], LIMITS["max_as_limit"], LIMITS["max_data_limit"],
                          LIMITS["max_stack_limit"], LIMITS["min_time_limit"])
        return {"task_id": task["task_id"], "gt_time": r["time"], "error": "", "wall_s": time.time() - t0}
    except Exception as e:  # noqa: BLE001
        return {"task_id": task["task_id"], "gt_time": None, "error": repr(e)[:500], "wall_s": time.time() - t0}


def main():
    parquet, out, passes, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    tasks = pd.read_parquet(parquet).to_dict("records")
    with open(out, "w") as f:
        f.write(json.dumps({"_meta": {"limits": LIMITS, "passes": passes, "workers": workers,
                                      "n_tasks": len(tasks)}}) + "\n")
        for p in range(1, passes + 1):
            with ProcessPoolExecutor(workers) as ex:
                futs = [ex.submit(one, t) for t in tasks]
                for fu in as_completed(futs):
                    f.write(json.dumps({"pass": p, **fu.result()}) + "\n")
                    f.flush()
            print(f"pass {p} done", flush=True)


if __name__ == "__main__":
    main()

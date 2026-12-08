#!/bin/bash
#SBATCH --job-name=rr437-main
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=30:00:00
#SBATCH --signal=B:USR1@1200
#SBATCH --output=logs/main_run_%j.log
# Pilot inference (protocol §6-7). Resumable: resubmit this script to continue; completed calls (status ok in
# results/raw/main_calls.jsonl) are skipped, the frozen manifest order is kept, and every new session
# measures its own start/end reference boundaries. SIGUSR1 20 min before the limit -> clean stop.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
python run_experiment.py run "$@" &
PID=$!
trap 'kill -USR1 $PID' USR1
wait $PID; rc=$?
# `wait` returns early when the trap fires; wait again for the clean shutdown
while kill -0 $PID 2>/dev/null; do wait $PID; rc=$?; done
# Chaining (authors' instruction: 20 h requests, ask for more if needed). Only after a CLEAN exit:
# a non-zero exit (e.g. failed smoke gate = protocol STOP) never resubmits.
if [ "$rc" -eq 0 ]; then
  left=$(python - <<'P'
import csv, json
rows = list(csv.DictReader(open("data/manifest/manifest_main.csv")))
recs = [json.loads(l) for l in open("results/raw/main_calls.jsonl") if l.strip()]
ok = {r["call_id"] for r in recs if r.get("status") == "ok"}
att = {}
for r in recs:
    att[r["call_id"]] = att.get(r["call_id"], 0) + 1
# calls that failed all 3 attempts are final technical failures, not "remaining"
print(sum(r["call_id"] not in ok and att.get(r["call_id"], 0) < 3 for r in rows))
P
)
  n=${RR437_RESUBMITS:-0}
  echo "[chain] remaining main calls: $left (resubmissions so far: $n)"
  if [ "$left" -gt 0 ] && [ "$n" -lt 4 ]; then
    sbatch --export=ALL,RR437_RESUBMITS=$((n+1)) slurm/main_run.sbatch
  elif [ "$left" -eq 0 ]; then
    sbatch slurm/evaluate.sbatch
  else
    echo "[chain] resubmission cap reached; resubmit manually"
  fi
fi
exit $rc

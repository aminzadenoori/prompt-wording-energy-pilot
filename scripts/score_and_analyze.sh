#!/bin/bash
# Waits for inference (rr437-main) and scoring (rr437-eval, submitted by main_run.sbatch) to finish,
# then runs the analysis. Meant to run unattended in tmux:  tmux new -s rr437-score scripts/score_and_analyze.sh
set -u
cd "$(dirname "$0")/.."
export PATH=/cm/local/apps/slurm/current/bin:$PATH
export SLURM_CONF=/cm/shared/apps/slurm/etc/slurm/slurm.conf
export LD_LIBRARY_PATH=/cm/local/apps/slurm/current/lib64:${LD_LIBRARY_PATH:-}
log() { echo "[$(date '+%F %T')] $*"; }

log "waiting for rr437-main / rr437-eval jobs"
while true; do
  jobs=$(squeue -u "$USER" -h -o "%i %j %T %M" 2>/dev/null); rc=$?
  if [ $rc -ne 0 ]; then log "squeue failed (rc=$rc); retrying"; sleep 60; continue; fi
  active=$(echo "$jobs" | grep " rr437-" || true)
  if [ -n "$active" ]; then
    echo "$active" | while read -r line; do log "  $line"; done
    if [ -f results/evaluation/bugsinpy_results.jsonl ]; then
      log "  bugsinpy runs scored: $(wc -l < results/evaluation/bugsinpy_results.jsonl)"
    fi
    sleep 300; continue
  fi
  break
done

log "no rr437 jobs left"
sacct -u "$USER" -S 2026-12-08 -n -X --format=JobID,JobName%20,State,Elapsed,ExitCode | grep rr437
if [ ! -f results/evaluation/outcomes.csv ] || [ results/evaluation/outcomes.csv -ot results/raw/main_calls.jsonl ]; then
  log "STOP: results/evaluation/outcomes.csv missing or older than the raw calls; see logs/main_run_*.log and logs/evaluate_*.log"
  exit 1
fi

log "running analysis"
source .venv/bin/activate
python analyze_results.py 2>&1 | tee logs/analysis_$(date +%Y%m%d_%H%M%S).log
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then log "STOP: analysis exited $rc"; exit 1; fi
log "analysis done; outputs in results/analysis/"
ls -1 results/analysis/
log "finished"

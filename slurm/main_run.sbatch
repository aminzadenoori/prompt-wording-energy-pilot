#!/bin/bash
#SBATCH --job-name=rr437-main
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=20:00:00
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
exit $rc

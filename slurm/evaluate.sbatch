#!/bin/bash
# Effectiveness evaluation (protocol §8): CPU only, after ALL inference. Resumable (harness results cached).
#SBATCH --job-name=rr437-eval
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=128
#SBATCH --mem=800G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/evaluate_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
cp containers/bugsinpy_harness.sh external/bugsinpy_workspace/bugsinpy_harness.sh
python run_experiment.py evaluate

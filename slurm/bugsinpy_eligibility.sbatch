#!/bin/bash
#SBATCH --job-name=rr437-bugsinpy-elig
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/bugsinpy_eligibility_%j.log
# CPU-only job. Resumable: rerunning skips items that already have data/eligibility/bugsinpy/<id>.json.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
cp containers/bugsinpy_harness.sh external/bugsinpy_workspace/
python prepare_experiment.py bugsinpy-eligibility --workers 8

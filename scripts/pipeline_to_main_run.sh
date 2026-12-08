#!/bin/bash
# Unattended chain (2026-12-07): BugsInPy eligibility job -> finalize items -> manifest (2,880 asserted)
# -> tests -> commit -> submit the 20 h main run (which resubmits itself and then starts evaluation).
# Any failure stops the chain (nothing is submitted). Log: logs/pipeline_to_main_run.log
set -euo pipefail
cd "$(dirname "$0")/.."
module load slurm 2>/dev/null || true
# environment of `module load slurm` (the module command is not available in non-interactive shells)
export PATH="/cm/local/apps/slurm/current/bin:$PATH" LD_LIBRARY_PATH="/cm/local/apps/slurm/current/lib64:/cm/local/apps/slurm/current/lib64/slurm:${LD_LIBRARY_PATH:-}"
export SLURM_CONF=/cm/shared/apps/slurm/etc/slurm/slurm.conf CMD_WLM_CLUSTER_NAME=slurm
squeue -h -j 1 >/dev/null 2>&1 || squeue -h >/dev/null || { echo "slurm not usable"; exit 1; }
command -v squeue >/dev/null && command -v srun >/dev/null || { echo "slurm commands not found"; exit 1; }
source .venv/bin/activate
say() { echo "[$(date '+%F %T')] $*"; }

ELIG_JOB=${1:-91454}
say "waiting for BugsInPy eligibility job $ELIG_JOB"
while true; do
  st=$(sacct -j "$ELIG_JOB" -o State -n -X | tr -d ' ') || { say "sacct failed; retrying"; sleep 120; continue; }
  case "$st" in PENDING|RUNNING|REQUEUED|SUSPENDED|"") sleep 120 ;; *) break ;; esac
done
say "job $ELIG_JOB ended: $(sacct -j "$ELIG_JOB" -o State -n -X | tr -d ' ')"

if [ -f data/items_bugsinpy_inputs.jsonl ] && [ "$(wc -l < data/items_bugsinpy_inputs.jsonl)" -eq 30 ]; then
  say "BugsInPy items already finalized"
else
say "finalizing BugsInPy items (compute node; continues harness checks only if the prefix is incomplete)"
cp containers/bugsinpy_harness.sh external/bugsinpy_workspace/bugsinpy_harness.sh
srun -p gpuq -c 32 --mem=128G -t 1-00:00:00 bash -c \
  "source .venv/bin/activate && python prepare_experiment.py bugsinpy-eligibility --workers 8"
fi
n=$(python -c "import csv;print(sum(r.get('selected')=='True' for r in csv.DictReader(open('data/items_bugsinpy.csv'))))")
say "BugsInPy selected items: $n"
[ "$n" -eq 30 ] || { say "STOP: expected 30 BugsInPy items, got $n"; exit 1; }

if [ -f data/manifest/manifest_main.csv ]; then
  say "manifest already frozen; verifying only"
else
  say "building manifest"
  python prepare_experiment.py manifest
fi
rows=$(python -c "import csv;print(len(list(csv.DictReader(open('data/manifest/manifest_main.csv')))))")
[ "$rows" -eq 2880 ] || { say "STOP: manifest has $rows rows, expected 2880"; exit 1; }

say "unit tests"
python -m pytest -q tests

say "commit"
git add -A data/ README.md config.yaml slurm/ scripts/ prepare_experiment.py run_experiment.py
git -c user.name=pilot -c user.email=pilot@localhost commit -q -m "BugsInPy items finalized (30, seed-42 prefix rule); frozen manifest (2,880 calls); run chaining

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || say "nothing to commit"
git log -1 --oneline

DRY="$PWD/external/dryrun_$(date +%Y%m%d_%H%M%S)"
say "DRY RUN on one H200 -> $DRY (2 real calls per dataset per model, short reference, then evaluation + analysis)"
srun -p gpuq --gres=gpu:h200:1 -c 16 --mem=96G -t 3:00:00 bash -c \
  "source .venv/bin/activate && RR437_RESULTS=$DRY python run_experiment.py run --dry-run 2"
python scripts/check_dry_run.py inference "$DRY"
say "dry run (inference) passed"

say "submitting main run (30 h; resubmits itself while calls remain, then submits evaluation)"
sbatch slurm/main_run.sbatch
squeue -u "$USER"
say "done. Follow: tail -f logs/main_run_<jobid>.log ; status: python run_experiment.py status"

# Non-blocking: evaluation + analysis of the dry-run outputs (CPU; the main run is already queued)
set +e
say "dry-run evaluation + analysis (does not affect the submitted main run)"
cp containers/bugsinpy_harness.sh external/bugsinpy_workspace/bugsinpy_harness.sh
srun -p gpuq -c 16 --mem=64G -t 6:00:00 bash -c \
  "source .venv/bin/activate && RR437_RESULTS=$DRY python run_experiment.py evaluate"
python scripts/check_dry_run.py evaluation "$DRY"
RR437_RESULTS="$DRY" python analyze_results.py > "$DRY/analysis.log" 2>&1
python scripts/check_dry_run.py analysis "$DRY"
say "pipeline finished"

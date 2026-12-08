#!/bin/bash
# Re-scores BugsInPy patches whose harness failed (checkout/clone error: the patch was never tested), then re-runs
# the analysis. Scoring is resumable: only patches missing from results/evaluation/bugsinpy_results.jsonl run.
set -u
cd "$(dirname "$0")/.."
export PATH=/cm/local/apps/slurm/current/bin:$PATH SLURM_CONF=/cm/shared/apps/slurm/etc/slurm/slurm.conf
export LD_LIBRARY_PATH=/cm/local/apps/slurm/current/lib64:${LD_LIBRARY_PATH:-}
echo "[$(date '+%F %T')] re-scoring missing BugsInPy patches on aiq"
srun -p aiq --qos=quota_aqua_aiq -c 16 --mem=64G -t 02:00:00 bash -c \
  "source .venv/bin/activate && cp containers/bugsinpy_harness.sh external/bugsinpy_workspace/bugsinpy_harness.sh && python run_experiment.py evaluate" \
  2>&1 | grep -v SyntaxWarning | tee logs/evaluate_retry_$(date +%Y%m%d_%H%M%S).log
echo "[$(date '+%F %T')] running analysis"
source .venv/bin/activate
python analyze_results.py 2>&1 | tee logs/analysis_$(date +%Y%m%d_%H%M%S).log
echo "[$(date '+%F %T')] finished"

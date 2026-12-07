#!/bin/bash
# Pull the four pinned checkpoints into a shared OLLAMA_MODELS dir (login node; CPU only).
set -euo pipefail
cd "$(dirname "$0")/.."
export OLLAMA_MODELS=$PWD/external/ollama_models OLLAMA_HOST=127.0.0.1:11555
apptainer exec --cleanenv --env OLLAMA_MODELS=$OLLAMA_MODELS,OLLAMA_HOST=$OLLAMA_HOST containers/ollama.sif ollama serve > external/ollama_pull_serve.log 2>&1 &
SRV=$!; trap "kill $SRV" EXIT; sleep 5
for tag in $(python3 -c "import yaml;print(' '.join(m['ollama_tag'] for m in yaml.safe_load(open('config.yaml'))['models']))"); do
  apptainer exec --cleanenv --env OLLAMA_HOST=$OLLAMA_HOST containers/ollama.sif ollama pull "$tag"
done
apptainer exec --cleanenv --env OLLAMA_HOST=$OLLAMA_HOST containers/ollama.sif ollama list

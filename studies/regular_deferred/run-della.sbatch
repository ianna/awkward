#!/bin/bash
#SBATCH --job-name=regular-boundary
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=regular-boundary-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY="${1:-/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python}"
export CONDA_PREFIX="$(dirname "$(dirname "$PY")")"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
export PYTHONPATH="$PWD/src"
OUT="$PWD/results/${SLURM_JOB_ID:-manual}/regular-deferred"
mkdir -p "$OUT"
trap 'rc=$?; echo "$rc" > "$OUT/exit-code.txt"' EXIT
git diff --quiet HEAD
git rev-parse HEAD > "$OUT/candidate-sha.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -c 'import sys; import cupy; import awkward; print(sys.executable, awkward.__file__); cupy.show_config()' > "$OUT/environment.txt"
"$PY" -m pytest -x -q -rs --tb=short \
  tests/test_4485_regular_deferred.py \
  tests/test_4485_regulararray_compute.py \
  tests/test_4484_cuda_deferred_status.py \
  tests/test_4573_cuda_index_guard.py \
  tests-cuda/test_4485_regular_deferred.py \
  tests-cuda/test_4485_regulararray_compute.py \
  --junitxml="$OUT/focused.xml" 2>&1 | tee "$OUT/focused.log"
"$PY" studies/regular_deferred/compare.py --source "$PWD" \
  --pairs 3 --samples 100 --warmup 5 --output "$OUT/timing"
"$PY" studies/regular_deferred/compare.py --source "$PWD" \
  --diagnostics --pairs 1 --samples 100 --warmup 5 --output "$OUT/diagnostics"
cat "$OUT/timing/comparison.md"

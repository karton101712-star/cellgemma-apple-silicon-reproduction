#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=${PYTHON:-.venv/bin/python}
mode=${1:-replay}
work=${2:-work/$mode}
n=experiment/norman
case "$mode" in replay|generate) ;; *) echo "usage: sh reproduce.sh [replay|generate] [new-work-directory]" >&2; exit 2;; esac
if [ -e "$work" ]; then echo "Choose a new work directory to preserve previous measurements." >&2; exit 2; fi
mkdir -p "$work"
"$py" "$n/prepare.py" --out "$work/observed"
"$py" "$n/check_arc.py" "$work/observed"
if [ "$mode" = replay ]; then
  "$py" scripts/replay.py "$work"
else
  for seed in 42 7 31415; do
    for backend in mps mlx; do
      for pair in 0 1; do
        label="$backend-$pair"
        if [ "$seed" != 42 ]; then label="$label-seed$seed"; fi
        "$py" scripts/predict.py --backend "$backend" --dataset norman --norman-fixture "$work/observed/fixture-$pair.npz" --seed "$seed" --out "$work/runs/$label"
      done
    done
  done
  for pair in 0 1; do
    "$py" scripts/predict.py --backend mps --attention eager --dataset norman --norman-fixture "$work/observed/fixture-$pair.npz" --seed 42 --out "$work/eager-runs/mps-$pair"
  done
  for cell in 0 1 2; do
    "$py" scripts/predict.py --backend mps --dataset tahoe --condition-file experiment/dex.txt --cell "$cell" --out "$work/dex/cell-$cell"
  done
  "$py" scripts/predict.py --backend mps --dataset tahoe --condition-file experiment/dex.txt --seed 7 --out "$work/dex/seed7-cell0"
  "$py" scripts/predict.py --backend mps --dataset tahoe --out "$work/examples/mps-tahoe"
  "$py" scripts/predict.py --backend mps --dataset k562 --out "$work/examples/mps-sampled"
  "$py" scripts/predict.py --backend mps --dataset k562 --greedy --limit 256 --out "$work/examples/mps-greedy"
fi
"$py" "$n/check_reference.py" --records "$work/examples" --out "$work/reference-replay.json"
"$py" "$n/analyze_runs.py" --fixture-dir "$work/observed" --runs "$work/runs" --out "$work/diagnostics"
"$py" "$n/analyze_runs.py" --fixture-dir "$work/observed" --runs "$work/eager-runs" --out "$work/eager-diagnostics" --tables-only
"$py" "$n/compare_attention.py" "$work"
"$py" experiment/analyze.py --predictions "$work/dex" --comparator "$work/examples/mps-tahoe/run-1/expression.npz" --out "$work/dex-analysis"
"$py" "$n/prepare.py" --first-gem-source "$n/data/GSE133344_filtered_matrix.mtx.gz" --out "$work/pilot-observed"
"$py" scripts/secondary.py "$work"

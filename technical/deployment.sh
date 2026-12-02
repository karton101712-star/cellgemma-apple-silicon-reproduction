#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
w=${1:-work/deployment}
for backend in mps mlx; do
  "$py" scripts/predict.py --backend "$backend" --dataset k562 --greedy --limit 256 --repeats 2 --out "$w/$backend-greedy"
  "$py" scripts/predict.py --backend "$backend" --dataset k562 --out "$w/$backend-sampled"
done
"$py" scripts/predict.py --backend cpu --dataset k562 --greedy --limit 12 --out "$w/cpu-greedy"
"$py" scripts/predict.py --backend mps --dataset tahoe --out "$w/mps-tahoe"
"$py" scripts/predict.py --backend mps --dataset tahoe --seed 7 --out "$w/mps-tahoe-seed7"
"$py" scripts/predict.py --backend mlx --dataset tahoe --limit 24576 --out "$w/mlx-tahoe-extended"
"$py" scripts/compare_backends.py "$w"

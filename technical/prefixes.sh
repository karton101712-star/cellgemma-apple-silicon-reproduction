#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
w=${1:-work/replay}
code=experiment/norman/prefix_check.py
for name in k562 norman norman-genes; do
  rec="$w/runs/mps-0"; set --
  if [ "$name" = k562 ]; then rec="$w/examples/mps-greedy"; fi
  if [ "$name" = norman-genes ]; then set -- --gene-positions; fi
  for device in cpu mps mlx; do
    "$py" "$code" "$device" --input "$rec/input_ids.npy" --suffix "$rec/run-1/output_ids.npy" --out "$w/prefix-$name" "$@"
  done
  if [ "$name" != k562 ]; then
    "$py" "$code" mps --attention eager --input "$rec/input_ids.npy" --suffix "$rec/run-1/output_ids.npy" --out "$w/prefix-$name" "$@"
  fi
  "$py" "$code" compare --input "$rec/input_ids.npy" --suffix "$rec/run-1/output_ids.npy" --out "$w/prefix-$name" "$@"
done
"$py" technical/model_mask_control.py --model model --input "$w/runs/mps-0/input_ids.npy" --suffix "$w/runs/mps-0/run-1/output_ids.npy" --cpu-logits "$w/prefix-norman-genes/cpu.npy" > "$w/mask-intervention.json"
"$py" technical/model_mask_control.py --prefix-only --model model --input "$w/runs/mps-0/input_ids.npy" --suffix "$w/runs/mps-0/run-1/output_ids.npy" --cpu-logits "$w/prefix-norman-genes/cpu.npy" > "$w/mask-prefix-only.json"

#!/bin/bash
# Usage: ./run_sweep.sh smoke|full  model1 model2 ...
set -u; cd "$(dirname "$0")"; P=$1; shift
for M in "$@"; do
  tag=$(echo $M | tr / _)
  echo "=== $M ($P) ==="
  .venv/bin/python -u loop_eval.py --preset $P --model $M --batch-size 16 --out results/$P/$tag.json 2>&1 | grep -vE 'PAIRED_ROWS' | tee logs/$P-$tag.log
done

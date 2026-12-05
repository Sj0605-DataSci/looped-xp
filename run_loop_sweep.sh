#!/bin/bash
# Loop-config sweep over every model (baseline + 8 damped-Euler variants each).
cd "$(dirname "$0")"; mkdir -p results/sweep logs
for M in ${MODELS:-Qwen/Qwen3-0.6B-Base Qwen/Qwen3.5-0.8B-Base Qwen/Qwen3.5-2B-Base Qwen/Qwen3.5-4B-Base Qwen/Qwen3.5-9B-Base models/Nemotron-Nano-9B-v2-Base}; do
  if [[ $M == models/* ]]; then until [ -f $M/model-00004-of-00004.safetensors ]; do echo "waiting for $M download"; sleep 60; done; fi
  tag=$(basename $M)
  echo "=== $M $(date +%T) ==="
  .venv/bin/python -u sweep_eval.py --model $M --out results/sweep/$tag.json 2>&1 \
    | tee logs/sweep-$tag.log | grep -E '^(SWEEP_|Traceback)|Error'
done
echo SWEEP_ALL_DONE

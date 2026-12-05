#!/bin/bash
# Held-out confirmation: candidate arms picked on ARC, scored on PIQA (full val) + HellaSwag (2000-doc fixed sample).
cd "$(dirname "$0")"; mkdir -p results/holdout logs
T=piqa,hellaswag
run() { echo "=== $1 [$2] $(date +%T) ==="; .venv/bin/python -u sweep_eval.py --model $1 --arms $2 --tasks $T --max-docs 2000 --out results/holdout/$(basename $1).json 2>&1 | tee logs/holdout-$(basename $1).log | grep -E '^(SWEEP_TASK|Traceback)|Error'; }
run Qwen/Qwen3.5-4B-Base mid,mid_a025_k2
run Qwen/Qwen3.5-9B-Base mid,mid_a025_k2
run models/Nemotron-Nano-9B-v2-Base mid,early
run Qwen/Qwen3-0.6B-Base mid,mid_2xwide
echo HOLDOUT_DONE

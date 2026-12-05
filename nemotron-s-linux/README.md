# nemotron.s

NVIDIA-Nemotron-Nano-9B-v2-Base (nemotron_h: 27 Mamba-2 + 25 MLP + 4 attention blocks)
inference in hand-written AArch64 assembly for Linux (DGX Spark / Grace). No libc and no C.
It makes raw syscalls only and links as a static ELF. Derived from ../qwen3s-linux.

## Build and run
    make links && make
    ./nemotron -i -t 0 -n 24 -j 10 "1,1784,8961,1307,5498,1395"   # ids in, ids out
    ./nemotron -i -t 0 -n 24 -j 10 --loop "..."                     # arm early: blocks 11..18 x2, alpha 0.5
    ./nemotron -i -t 0 -n 24 -j 10 -q8 "..."                        # int8 weights + per-row fp32 scale
    ../.venv/bin/python -I nemotron.py -t 0 -n 24 -j 10 "The capital of France is"  # text wrapper (tokenizer only)
Flags: -n, -t, -j, -p (pin to cores 5-9,15-19 then the A725 cores), --loop, -q8, -i.

## Verify
    CUDA_VISIBLE_DEVICES= ../.venv/bin/python -I gen_ref.py   # once: HF fp32 CPU cache-free greedy -> ref.json
    python3 verify.py [-j 10] [-p] [--loop] [-q8]             # compares against ref.json (no model loaded)
Results: base 96/96 (-j 1 and -j 10), --loop 96/96, -q8 59/96 (diverges at near-ties, gaps 0.19 and 0.04).

## Notes
- The tokenizer is a Python wrapper: Nemotron's pre-tokenizer uses Unicode-category regex classes.
  Only text<->ids happens in Python. The forward pass is entirely asm.
- dt is clamped at time_step_min = 0.001 after softplus. The cache-free (chunk-scan) reference does this.
- Each looped pass has its own Mamba conv+SSM state slot and its own KV slot (_slots in load.s).

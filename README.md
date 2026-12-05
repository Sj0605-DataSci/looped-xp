# looped-xp: training-free layer looping + LLMs in bare Linux assembly

Two experiments run on a single **NVIDIA DGX Spark** (GB10: Grace CPU + Blackwell GPU, unified memory):

1. **Training-free looped transformers.** Run a few layers twice with damped updates and no weight changes. Does the gain hold beyond the original model and benchmark?
2. **LLMs in hand-written AArch64 assembly.** Port [gpt2.s](https://github.com/ArneshBanerjee/gpt2.s) to Linux, then write Qwen3-0.6B and Nemotron-Nano-9B-v2 (the looped version included) in the same no-libc style, and see how close they get to the hardware's limit.

---

## Part 1: layer looping

The damped-Euler loop from *Training-Free Looped Transformers* (Chen et al.), applied to a window of decoder layers `L`:

```
mid = x   + 0.5 * (L(x)   - x)
out = mid + 0.5 * (L(mid) - mid)
```

### Reproduction (Qwen3-0.6B-Base, ARC-Easy, acc_norm, n=2376)

| | acc_norm |
|---|---|
| baseline | 58.08 |
| looped (reference window) | 61.32 |
| **delta** | **+3.24 pp, 95% CI [+2.31, +4.17]** (paired bootstrap) |

This matches the public result almost exactly.

### Sweep: 8 loop settings × 9 models

Settings: `mid` (reference), `early`, `late`, `mid_1layer`, `mid_2xwide`, `mid_a025_k2` (half step), `mid_a025_k4` (same total step, finer), `attn_only_mid` (hybrids only).
Models: Qwen3 0.6B/1.7B/4B/8B, Qwen3.5 0.8B/2B/4B/9B (hybrid Gated DeltaNet + attention), Nemotron-Nano-9B-v2-Base (hybrid Mamba-2 + attention). Qwen3-8B was run on ARC-Challenge only, so it is not in the table below.

![loop heatmap](images/1_loop_heatmap.png)

Best setting per model on ARC-Easy:

| model | baseline | best setting | Δ pp | 95% CI |
|---|---|---|---|---|
| Qwen3-0.6B-Base | 58.08 | mid_2xwide | +4.67 | [3.49, 5.85] |
| Qwen3-1.7B | 70.16 | early | +2.15 | [0.84, 3.45] |
| Qwen3-4B | 78.07 | mid_2xwide | +1.14 | [0.17, 2.10] |
| Qwen3.5-0.8B-Base | 67.51 | mid | +0.38 | [-0.21, 0.97] |
| Qwen3.5-2B-Base | 71.55 | early | +0.76 | [0.00, 1.52] |
| Qwen3.5-4B-Base | 76.52 | mid_a025_k2 | +2.15 | [1.22, 3.11] |
| Qwen3.5-9B-Base | 78.03 | mid_a025_k2 | +2.78 | [1.85, 3.75] |
| Nemotron-Nano-9B-v2-Base | 79.80 | early | +1.47 | [0.67, 2.27] |

### Held-out check

These "best settings" were chosen on the ARC test set, so each one was re-tested on **PIQA** and **HellaSwag** (up to 2000 docs each, fixed seed). Neither task was used to choose them.

![holdout](images/2_holdout.png)

| model | setting | PIQA Δ pp [CI] | HellaSwag Δ pp [CI] |
|---|---|---|---|
| **Nemotron-Nano-9B-v2** | **early** | **+1.03 [0.22, 1.90]** | **+1.50 [0.65, 2.35]** |
| Qwen3-0.6B | mid_2xwide | -0.44 [-1.20, 0.33] | +0.30 [-0.45, 1.05] |
| Qwen3.5-4B | mid_a025_k2 | -0.76 [-1.63, 0.11] | -0.55 [-1.30, 0.25] |
| Qwen3.5-9B | mid_a025_k2 | -0.65 [-1.41, 0.11] | -0.25 [-1.05, 0.55] |

**Takeaway:** only Nemotron's early loop holds up on both held-out tasks. The rest only win on the task they were chosen on. Qwen3.5 hybrids barely react to the reference setting.

---

## Part 2: LLMs in bare Linux AArch64 assembly

All three programs are static ELFs with no libc. They make raw syscalls (`svc #0`), read safetensors directly, use their own math, tokenizer (except Nemotron, see below) and sampler, and split work across forked workers that wait on futexes.

| dir | model | check vs HF fp32 (greedy) |
|---|---|---|
| [`gpt2s-linux/`](gpt2s-linux) | GPT-2 124M (Linux port of gpt2.s) | upstream `verify.py`: ALL PASS |
| [`qwen3s-linux/`](qwen3s-linux) | Qwen3-0.6B-Base | 240/240 tokens |
| [`nemotron-s-linux/`](nemotron-s-linux) | Nemotron-Nano-9B-v2-Base (Mamba-2 + MLP + attention), `--loop`, `-q8` | base 96/96, `--loop` 96/96 |

**gpt2.s port.** `linuxify.py` rewrites the macOS source automatically:
- Darwin syscalls become Linux ones (`openat`, `clone(SIGCHLD)`, `pselect6`). Each is followed by `cmn x0,#4095` so the carry-flag error checks still work.
- `.zerofill` becomes ELF `nobits` sections, and a `_start` entry point is added.
- The SME paths are stubbed out.

### Speed: the memory wall

Decoding one token streams every weight once, so the speed ceiling is memory bandwidth divided by model bytes. `bench/bw.c` measures about **104 GB/s** of CPU read bandwidth on the Grace CPU (34 GB/s on one thread).

![roofline](images/3_asm_roofline.png)

| program | measured | ceiling (bandwidth ÷ bytes per token) |
|---|---|---|
| qwen3.s, bf16, `-j 10` | **88 tok/s** | ~88 |
| nemotron.s, bf16 | ~6 tok/s* | ~6.3 |
| nemotron.s `--loop` (blocks 11–18 ×2) | ~5.5 tok/s* | — |
| nemotron.s `-q8` | 8–13 tok/s* | — (59/96 tokens match; differs at near-ties) |

\* Measured while a GPU job was running (unified memory), so treat these as preliminary.

**Takeaway:** the assembly versions run at the bandwidth ceiling. Going faster means reading fewer bytes per token (quantization) or making fewer passes over the weights per output token, not writing tighter code.

---

## Layout

```
loop_eval.py, sweep_eval.py      lm-eval 0.4.11 harness, loop install, paired bootstrap
run_sweep.sh, run_loop_sweep.sh, run_holdout.sh
results/{smoke,full,sweep,holdout}/*.json
make_charts.py                   regenerates images/ from results/
bench/bw.c                       CPU read-bandwidth probe
gpt2s-linux/ qwen3s-linux/ nemotron-s-linux/   assembly runtimes (each has its own README/Makefile)
pget_repo.sh                     parallel ranged-curl HF downloader (export HF_TOKEN)
```

Reproduce the loop evals (needs CUDA, `uv venv && uv pip install torch transformers lm-eval==0.4.11`):

```bash
python sweep_eval.py --model Qwen/Qwen3-0.6B-Base --out results/sweep/Qwen3-0.6B-Base.json
python sweep_eval.py --model <model> --arms early --tasks piqa,hellaswag --max-docs 2000 --out results/holdout/x.json
```

Build the assembly runtimes (AArch64 Linux, binutils):

```bash
cd qwen3s-linux && make links && make && ./qwen3 -t 0 -n 40 "The capital of France is"
```

## Credits

- *Training-Free Looped Transformers*, Chen et al. (arXiv 2605.23872), and the public qwen-arc-loop eval bucket.
- [gpt2.s](https://github.com/ArneshBanerjee/gpt2.s) by Arnesh Banerjee (MIT; see `gpt2s-linux/LICENSE.upstream-gpt2.s`).

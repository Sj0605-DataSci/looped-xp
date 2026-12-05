# qwen3.s

Qwen3-0.6B-Base inference in hand-written AArch64 assembly for Linux (DGX Spark /
Grace: Cortex-X925 + A725, NEON). It is the Qwen3 counterpart of `../gpt2s-linux`
(gpt2.s), and it reuses that program's structure.

No libc and no C. The program makes raw Linux syscalls (`svc #0`) and links as a
static ELF. It reads the time from `cntvct_el0`. It has its own exp, sin/cos, RMSNorm,
RoPE, SiLU, softmax, NEON matvec, byte-level BPE tokenizer and sampler. It reads
`model.safetensors`, `vocab.json` and `merges.txt` from the Hugging Face cache as
they are, through symlinks.

## Build and run

```bash
make links    # symlink model.safetensors, vocab.json, merges.txt from ~/.cache/huggingface
make
./qwen3 -t 0 -n 40 "The capital of France is"            # text in, text out
./qwen3 -i -t 0 -n 40 "785,6722,315,9625,374"            # ids in, ids out
./qwen3 -e "Hello, world!"                               # tokenize only
taskset -c 5-9,15-19 ./qwen3 -j 10 -t 0 -n 64 "..."     # 10 processes on the X925 cores
```

Options:
- `-n N`: tokens to generate (default 64).
- `-t T`: temperature, where 0 means greedy (default 0.8).
- `-j N`: processes (default 1).
- `-i`: the prompt is a list of ids, and output line 1 is the prompt ids and line 2 the generated ids.
- `-e`: print the prompt's token ids and exit.

Stats go to stderr as `[qwen3.s] P prompt + G generated tokens, X tok/s]`. The tok/s
figure counts only the generation phase. The context is 4096 positions (the KV cache
is fp32, 2 x 28 layers x 8 heads x 4096 x 128; it lives in `.bss` and its pages are
only touched when used).

## Verify

```bash
CUDA_VISIBLE_DEVICES= ../.venv/bin/python -I verify.py -n 40 --tok        # add -j 10 to test workers
```

The script runs 6 prompts x 40 greedy tokens against HF `AutoModelForCausalLM` in
fp32 on CPU (its own KV-cache greedy loop). It prints the match count per prompt and,
at a first divergence, the HF top-2 logit gap. `--tok` compares `./qwen3 -e` with the
HF tokenizer on 11 strings. Result: 240/240 tokens exact with `-j 1` and with `-j 10`,
and 11/11 tokenizations identical. A 2100-token prompt (+16 generated) also matched HF
exactly.

## Design

- **Weights stay bf16, re-tiled at load.** Each `[out][in]` matrix is copied once
  into tiles of 64 outputs, `[out/64][in][64]` (an 8x8 `trn1`/`trn2` transpose). This
  is gpt2.s's layout, but the values are still bf16. q|k|v share one matrix
  (4096x1024), as do gate|up (6144x1024). The tied output head is a tiled copy of
  `embed_tokens`. The kernel widens bf16 with `shll #16`, which is exact, so all
  products and sums are fp32. bf16 beats converting to fp32 at load because decode is
  bound by memory bandwidth: bf16 streams 1.19 GB per token, and fp32 would stream
  2.4 GB. A `madvise(MADV_HUGEPAGE)` hint is given for the 1.19 GB copy.
- **Same math as HF.** RMSNorm is computed as `w * (x * 1/sqrt(mean(x^2)+eps))`.
  q_norm/k_norm are per-head RMSNorms applied before RoPE. RoPE uses rotate_half,
  which pairs `i` with `i+64` (not interleaved). Its two products and one add match
  torch's op order. `inv_freq` uses the exact fp32 bit patterns torch computes. cos
  and sin are computed in double precision from the fp32 angle (Cody-Waite reduction
  and Taylor series), then rounded. GQA maps query head `h` to kv head `h/2`. Scores
  are scaled by `128^-0.5`, and SiLU is `g / (1 + exp(-g))`.
- **`-j`**: the fork-based workers from gpt2.s's `par.s`. Activations, the KV cache
  and the job block sit in a section that is remapped `MAP_SHARED`. Rows are claimed
  64 at a time by CAS, and attention is split one head per claim. The output is
  bit-identical for every `-j`.
- **Tokenizer**: pure asm. It builds tables from `vocab.json` (raw UTF-8) and
  `merges.txt`, with 64-bit merge keys because ids exceed 16 bits. Pre-tokenizing
  follows Qwen2's regex alternatives in order.
  - Exact for ASCII.
  - Bytes >= 0x80 count as letters. Non-ASCII digits, spaces and punctuation are not
    recognised as such.
  - No NFC normalisation.
  - Special tokens in the text (`<|endoftext|>` and others) are encoded as plain text.
  - Generated ids >= 151643 print as `<|endoftext|>` (151643) or nothing.

## Speed (preliminary)

Measured while a GPU job was running on the same unified memory, so treat these as
rough. Greedy, 5-token prompt, 64 generated tokens:

| setting | tok/s |
|---|---|
| `taskset -c 5 ... -j 1` (one X925 core) | ~12 |
| `-j 4` on X925 cores | ~24 |
| `-j 10` on the 10 X925 cores | ~40 |
| `-j 20` (all cores, X925 + A725) | ~45-47 |

At ~12 tok/s, one core streams ~14 GB/s of weights. Software prefetch in the matvec
loop made it slower, so it is not used. Startup, which parses the files and tiles
1.2 GB, takes about 1 s with the file in the page cache.

## Files

`src/main.s` (args, loop, sampling, output), `src/load.s` (safetensors, tiling,
tokenizer tables), `src/tok.s` (pre-tokenizer + BPE), `src/model.s` (forward,
attention), `src/math.s` (kernels), `src/par.s` (workers, shared buffers),
`src/macros.inc`. 2,875 lines of assembly, 10.8 KB of machine code.

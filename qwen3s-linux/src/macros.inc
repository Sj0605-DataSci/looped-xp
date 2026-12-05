// Shared macros and constants. AArch64 Linux (ELF), raw syscalls only.

.macro ADDR reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
.endm

// Load a 32-bit constant (works for w and x registers).
.macro MOV32 reg, val
    movz    \reg, #((\val) & 0xFFFF)
    movk    \reg, #(((\val) >> 16) & 0xFFFF), lsl #16
.endm

// Load a float constant from its IEEE-754 bit pattern. Clobbers w9.
.macro FCONST sreg, bits
    MOV32   w9, \bits
    fmov    \sreg, w9
.endm

// Raw Linux syscall: number in x8, svc #0, -errno in x0. The cmn sets carry
// on error, so callers test b.cs / b.cc.
.macro SYSCALL num
    mov     x8, #\num
    svc     #0
    cmn     x0, #4095
.endm

.equ SYS_EXIT,   94                 // exit_group
.equ SYS_WRITE,  64
.equ SYS_OPEN,   56                 // openat
.equ SYS_MMAP,   222
.equ SYS_LSEEK,  62
.equ SYS_SCHED_GETAFFINITY, 123

// Qwen3-0.6B-Base (config.json)
.equ N_VOCAB,  151936               // embedding / output rows (2374 tiles of 64)
.equ N_TOKV,   151643               // entries in vocab.json (ids >= are special)
.equ EOT,      151643               // <|endoftext|>
.equ N_CTX,    4096                 // KV cache positions
.equ N_EMBD,   1024
.equ N_LAYER,  28
.equ N_HEAD,   16                   // query heads
.equ N_KV,     8                    // key/value heads (GQA: 2 query heads each)
.equ HD,       128                  // head_dim
.equ Q_DIM,    N_HEAD*HD            // 2048
.equ KV_DIM,   N_KV*HD              // 1024
.equ QKV_DIM,  Q_DIM + 2*KV_DIM     // 4096 (fused q|k|v)
.equ N_FF,     3072
.equ ROW,      N_EMBD*4             // bytes in one fp32 activation row
.equ HEADB,    HD*4                 // bytes in one fp32 head vector (512)
.equ KV_LAYER, N_KV*N_CTX*HEADB     // bytes of K (or V) cache per layer

// _tensors (src/load.s): pointers into model.safetensors (bf16).
//   0 embed_tokens, 1 norm, then 11 per layer:
//   0 input_layernorm, 1 q_proj, 2 k_proj, 3 v_proj, 4 o_proj, 5 q_norm,
//   6 k_norm, 7 post_attention_layernorm, 8 gate_proj, 9 up_proj, 10 down_proj
.equ N_PER_LAYER, 11
.equ LSTRIDE,  N_PER_LAYER*8
.equ N_TENSORS, 2 + N_PER_LAYER*N_LAYER

// _tiled (src/load.s): per layer 4 pointers to tiled bf16 matrices:
//   0 qkv [4096 x 1024], 1 o [1024 x 2048], 2 gate|up [6144 x 1024], 3 down [1024 x 3072]

// Tokenizer tables, built at startup by src/load.s.
.equ T_BYTE2ID, 16
.equ T_TABLE,   T_BYTE2ID + 256*4    // merge table: 16-byte slots {u64 key, u32 rank, u32 id}
.equ T_HBITS,   19
.equ T_OFFS,    T_TABLE + (1 << T_HBITS)*16
.equ T_BLOB,    T_OFFS + (N_TOKV+1)*4

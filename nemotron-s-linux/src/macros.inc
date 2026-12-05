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
.equ SYS_MADVISE, 233
.equ SYS_MLOCK,  228
.equ SYS_FUTEX,  98
.equ SYS_SCHED_SETAFFINITY, 122
.equ SYS_SCHED_GETAFFINITY, 123

// NVIDIA-Nemotron-Nano-9B-v2-Base (config.json, model_type nemotron_h)
.equ N_VOCAB,  131072               // embeddings / lm_head rows (untied)
.equ N_CTX,    4096                 // KV cache positions
.equ N_EMBD,   4480                 // hidden_size
.equ N_LAYER,  56                   // blocks (hybrid_override_pattern)
// Mamba-2 mixer
.equ M_NH,     128                  // mamba_num_heads
.equ M_HD,     80                   // mamba_head_dim
.equ M_DI,     M_NH*M_HD            // 10240 intermediate
.equ M_NG,     8                    // n_groups
.equ M_NS,     128                  // ssm_state_size
.equ M_HPG,    M_NH/M_NG            // 16 heads per group
.equ M_GDI,    M_DI/M_NG            // 1280 channels per group (= gated-norm group)
.equ M_CONV,   M_DI + 2*M_NG*M_NS   // 12288 conv channels (x | B | C)
.equ M_INP,    M_DI + M_CONV + M_NH // 22656 in_proj outputs (z | xBC | dt)
.equ M_K,      4                    // conv_kernel
// MLP
.equ N_FF,     15680                // intermediate_size, relu2
// attention (no RoPE in nemotron_h)
.equ N_HEAD,   40
.equ N_KV,     8
.equ HD,       128
.equ Q_DIM,    N_HEAD*HD            // 5120
.equ KV_DIM,   N_KV*HD              // 1024
.equ QKV_DIM,  Q_DIM + 2*KV_DIM     // 7168 (fused q|k|v)
.equ HEADB,    HD*4
.equ KV_SLOT,  N_KV*N_CTX*HEADB     // bytes of K (or V) per attention state slot

// state slots: one per Mamba / attention block, plus one more per looped block
.equ N_MSLOT,  31                   // 27 Mamba blocks + 4 looped (11, 13, 16, 18)
.equ N_ASLOT,  5                    // 4 attention blocks + 1 looped (14)
.equ CONVST,   M_CONV*(M_K-1)*4     // conv state bytes: [12288][3] fp32
.equ SSMST,    M_NH*M_HD*M_NS*4     // ssm state bytes: [128][80][128] fp32 (5 MB)
.equ MSLOT,    CONVST + SSMST
.equ LOOP_LO,  11                   // arm `early`: blocks 11..18, alpha 0.5, k 2
.equ LOOP_HI,  18

// _tensors (src/load.s): pointers into the mapped shards (bf16).
//   0 embeddings, 1 norm_f, 2 lm_head, then 15 per block:
.equ T_NORM, 0
.equ T_INPROJ, 1
.equ T_CONVW, 2
.equ T_CONVB, 3
.equ T_DTB, 4
.equ T_ALOG, 5
.equ T_D, 6
.equ T_MNORM, 7
.equ T_OUTPROJ, 8
.equ T_UP, 9
.equ T_DOWN, 10
.equ T_Q, 11
.equ T_K, 12
.equ T_V, 13
.equ T_O, 14
.equ N_PER_LAYER, 15
.equ LSTRIDE,  N_PER_LAYER*8
.equ N_TENSORS, 341                 // 3 + 27*9 + 25*3 + 4*5

// _mpar (src/load.s): fp32 Mamba parameters per block, made at load:
//   A = -exp(A_log) [128], dt_bias [128], D [128], conv w [12288][4], conv b [12288]
.equ MP_A, 0
.equ MP_DTB, M_NH*4
.equ MP_D, 2*M_NH*4
.equ MP_CW, 3*M_NH*4
.equ MP_CB, MP_CW + M_CONV*M_K*4
.equ MPAR, MP_CB + M_CONV*4

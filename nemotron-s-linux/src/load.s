// Startup: read Hugging Face's original files, with no conversion step.
//
// load_model: map the four safetensors shards, parse each JSON header and fill
//             _tensors with a pointer to every bf16 tensor. Then copy the big
//             matrices into tiles of 64 outputs (_tiled, _head_w): bf16
//             [out/64][in][64], or with -q8 int8 [out/64]{[in][64] int8, 64 fp32
//             scales}. Widen the small Mamba parameters to fp32 (_mpar), and
//             number the recurrent / KV state slots (_slots).
.include "macros.inc"

.macro MOV64 reg, val
    movz    \reg, #((\val) & 0xFFFF)
    movk    \reg, #(((\val) >> 16) & 0xFFFF), lsl #16
    movk    \reg, #(((\val) >> 32) & 0xFFFF), lsl #32
.endm

// matrix bytes (bf16): per kind of block, plus the output head
.equ M_BYTES, (M_INP*N_EMBD + N_EMBD*M_DI)*2
.equ F_BYTES, (2*N_FF*N_EMBD)*2
.equ A_BYTES, (QKV_DIM*N_EMBD + N_EMBD*Q_DIM)*2
.equ H_BYTES, N_VOCAB*N_EMBD*2
.equ TILED_BYTES, 27*M_BYTES + 25*F_BYTES + 4*A_BYTES + H_BYTES   // 16.6 GB

.text
.p2align 2

// ---------------------------------------------------------------------------
// load_model()
.globl _load_model
_load_model:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ADDR    x22, _tensors
    mov     x21, #0                  // tensors found
    mov     x27, #0                  // shard
.Lshard:
    ADDR    x0, path_shard
    add     w1, w27, #'1'
    strb    w1, [x0, #10]            // model-0000N-of-00004.safetensors
    bl      _map_file
    ldr     x2, [x0]                 // header length
    add     x3, x2, #8
    cmp     x3, x1
    b.hs    .Lmodel_bad
    add     x19, x0, #8              // cursor in the JSON header
    add     x20, x19, x2             // end of header = start of tensor data
.Lnext_key:
    cmp     x19, x20                 // find the next key: "name"
    b.hs    .Lheader_done
    ldrb    w0, [x19], #1
    cmp     w0, #'"'
    b.ne    .Lnext_key
    mov     x23, x19
1:  ldrb    w0, [x19], #1
    cmp     w0, #'"'
    b.ne    1b
    sub     x1, x19, x23
    sub     x1, x1, #1
    mov     x0, x23
    bl      tensor_slot
    mov     x25, x0                  // slot, or -1 for a key we do not use
    mov     x26, #-1                 // byte offset of the data
    mov     x24, #0                  // saw "BF16"
2:  ldrb    w0, [x19], #1            // walk the value object up to its '}'
    cmp     w0, #'}'
    b.eq    4f
    cmp     w0, #'6'                 // "BF16"
    b.ne    21f
    ldurb   w1, [x19, #-2]
    cmp     w1, #'1'
    b.ne    2b
    ldurb   w1, [x19, #-3]
    cmp     w1, #'F'
    b.ne    2b
    mov     x24, #1
    b       2b
21: cmp     w0, #'['                 // only "data_offsets":[ is preceded by ts":
    b.ne    2b
    ldurb   w1, [x19, #-5]
    cmp     w1, #'t'
    b.ne    2b
    ldurb   w1, [x19, #-4]
    cmp     w1, #'s'
    b.ne    2b
    ldurb   w1, [x19, #-3]
    cmp     w1, #'"'
    b.ne    2b
    mov     x26, #0
    mov     x1, #10
3:  ldrb    w0, [x19]                // first number = start offset
    sub     w0, w0, #'0'
    cmp     w0, #9
    b.hi    2b
    madd    x26, x26, x1, x0
    add     x19, x19, #1
    b       3b
4:  tbnz    x25, #63, .Lnext_key
    tbnz    x26, #63, .Lmodel_bad
    cbz     x24, .Lmodel_bad         // every tensor we use must be bf16
    ldr     x0, [x22, x25, lsl #3]
    cbnz    x0, .Lmodel_bad          // twice?
    add     x0, x20, x26
    str     x0, [x22, x25, lsl #3]
    add     x21, x21, #1
    b       .Lnext_key
.Lheader_done:
    add     x27, x27, #1
    cmp     x27, #4
    b.lt    .Lshard
    cmp     x21, #N_TENSORS
    b.ne    .Lmodel_bad

    // state slots: block l uses _slots[2l] (first pass) and _slots[2l+1]
    // (second pass, looped blocks only). Mamba and attention count apart.
    ADDR    x0, pattern
    ADDR    x1, _slots
    mov     x2, #0                   // next Mamba slot
    mov     x3, #0                   // next attention slot
    mov     x4, #0
5:  ldrb    w5, [x0, x4]
    add     x6, x1, x4, lsl #1
    cmp     w5, #'M'
    b.ne    51f
    strb    w2, [x6]
    add     x2, x2, #1
51: cmp     w5, #'*'
    b.ne    52f
    strb    w3, [x6]
    add     x3, x3, #1
52: add     x4, x4, #1
    cmp     x4, #N_LAYER
    b.lt    5b
    mov     x4, #LOOP_LO
6:  ldrb    w5, [x0, x4]
    add     x6, x1, x4, lsl #1
    cmp     w5, #'M'
    b.ne    61f
    strb    w2, [x6, #1]
    add     x2, x2, #1
61: cmp     w5, #'*'
    b.ne    62f
    strb    w3, [x6, #1]
    add     x3, x3, #1
62: add     x4, x4, #1
    cmp     x4, #LOOP_HI
    b.le    6b

    // fp32 Mamba parameters: A = -exp(A_log), dt_bias, D, conv weight / bias
    mov     x26, #0                  // block
    add     x24, x22, #24            // its 15 tensor pointers
.Lmpar:
    ADDR    x0, pattern
    ldrb    w0, [x0, x26]
    cmp     w0, #'M'
    b.ne    .Lmpar_next
    ADDR    x25, _mpar
    MOV32   x0, MPAR
    madd    x25, x26, x0, x25
    ldr     x19, [x24, #(T_ALOG*8)]
    mov     x20, #0
7:  ldrh    w0, [x19, x20, lsl #1]
    lsl     w0, w0, #16
    fmov    s0, w0
    bl      _expf
    fneg    s0, s0
    str     s0, [x25, x20, lsl #2]
    add     x20, x20, #1
    cmp     x20, #M_NH
    b.lt    7b
    add     x0, x25, #MP_DTB
    ldr     x1, [x24, #(T_DTB*8)]
    mov     x2, #M_NH
    bl      _bf16_row
    add     x0, x25, #MP_D
    ldr     x1, [x24, #(T_D*8)]
    mov     x2, #M_NH
    bl      _bf16_row
    add     x0, x25, #MP_CW
    ldr     x1, [x24, #(T_CONVW*8)]
    mov     x2, #(M_CONV*M_K)
    bl      _bf16_row
    MOV32   x0, MP_CB
    add     x0, x25, x0
    ldr     x1, [x24, #(T_CONVB*8)]
    mov     x2, #M_CONV
    bl      _bf16_row
.Lmpar_next:
    add     x24, x24, #LSTRIDE
    add     x26, x26, #1
    cmp     x26, #N_LAYER
    b.lt    .Lmpar

    // The tiled copy, in memory we map for ourselves (q8 needs about half).
    mov     x0, #0
    MOV64   x1, TILED_BYTES
    ADDR    x2, _q8
    ldr     x2, [x2]
    cbz     x2, 8f
    lsr     x1, x1, #1
    MOV32   x2, 64 << 20             // room for the scales
    add     x1, x1, x2
8:  mov     x28, x1                  // length
    mov     x2, #3                   // PROT_READ | PROT_WRITE
    mov     x3, #0x22                // MAP_ANONYMOUS | MAP_PRIVATE (no MAP_POPULATE:
    mov     x4, #-1                  // it would fault in 4 KB pages before the
    mov     x5, #0                   // hint below)
    SYSCALL SYS_MMAP
    b.cs    .Lno_memory
    mov     x23, x0                  // next free byte
    mov     x1, x28                  // madvise(MADV_HUGEPAGE): 2 MB pages, far
    mov     x2, #14                  // fewer TLB misses while streaming
    SYSCALL SYS_MADVISE
    ADDR    x1, _thp_ok
    str     x0, [x1]                 // 0 = accepted
    ADDR    x0, _tiled_base
    stp     x23, x28, [x0]

    add     x24, x22, #24            // this block's 15 pointers
    ADDR    x25, _tiled
    mov     x26, #0
.Ltile:
    ADDR    x0, pattern
    ldrb    w27, [x0, x26]
    cmp     w27, #'M'
    b.ne    10f
    str     x23, [x25]               // in_proj [22656 x 4480]
    mov     x0, x23
    ldr     x1, [x24, #(T_INPROJ*8)]
    MOV32   x2, M_INP
    MOV32   x3, N_EMBD
    bl      tile_mat
    str     x0, [x25, #8]            // out_proj [4480 x 10240]
    ldr     x1, [x24, #(T_OUTPROJ*8)]
    MOV32   x2, N_EMBD
    MOV32   x3, M_DI
    bl      tile_mat
    b       12f
10: cmp     w27, #'-'
    b.ne    11f
    str     x23, [x25]               // up [15680 x 4480]
    mov     x0, x23
    ldr     x1, [x24, #(T_UP*8)]
    MOV32   x2, N_FF
    MOV32   x3, N_EMBD
    bl      tile_mat
    str     x0, [x25, #8]            // down [4480 x 15680]
    ldr     x1, [x24, #(T_DOWN*8)]
    MOV32   x2, N_EMBD
    MOV32   x3, N_FF
    bl      tile_mat
    b       12f
11: str     x23, [x25]               // q|k|v [7168 x 4480]
    mov     x0, x23
    ldr     x1, [x24, #(T_Q*8)]
    MOV32   x2, Q_DIM
    MOV32   x3, N_EMBD
    bl      tile_mat
    ldr     x1, [x24, #(T_K*8)]
    MOV32   x2, KV_DIM
    MOV32   x3, N_EMBD
    bl      tile_mat
    ldr     x1, [x24, #(T_V*8)]
    MOV32   x2, KV_DIM
    MOV32   x3, N_EMBD
    bl      tile_mat
    str     x0, [x25, #8]            // o [4480 x 5120]
    ldr     x1, [x24, #(T_O*8)]
    MOV32   x2, N_EMBD
    MOV32   x3, Q_DIM
    bl      tile_mat
12: mov     x23, x0
    add     x24, x24, #LSTRIDE
    add     x25, x25, #16
    add     x26, x26, #1
    cmp     x26, #N_LAYER
    b.lt    .Ltile
    ADDR    x0, _head_w              // lm_head [131072 x 4480]
    str     x23, [x0]
    mov     x0, x23
    ldr     x1, [x22, #16]
    MOV32   x2, N_VOCAB
    MOV32   x3, N_EMBD
    bl      tile_mat
    ADDR    x1, _tiled_base          // bytes streamed per token (all matrices)
    ldr     x2, [x1]
    sub     x0, x0, x2
    str     x0, [x1, #16]

    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
.Lno_memory:
    ADDR    x1, s_no_memory
    b       fail
.Lmodel_bad:
    ADDR    x1, s_bad_model
    b       fail

// tile_mat(x0 = dst, x1 = src [nout][nin] bf16, x2 = nout, x3 = nin) -> x0 = end
tile_mat:
    ADDR    x9, _q8
    ldr     x9, [x9]
    cbnz    x9, tile_q8
    b       tile_bf16

// tile_q8: as tile_bf16, then per tile of 64 rows: scale[r] = max|w[r]| / 127,
// q = round(w * 127 / max) (to nearest even, saturated), stored [nin][64] int8,
// then the 64 fp32 scales. Tile bytes = 64*nin + 256.
tile_q8:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    lsr     x21, x2, #6              // tiles
    mov     x22, x3
1:  ADDR    x0, qtmp                 // this tile as bf16 [nin][64]
    mov     x1, x20
    mov     x2, #64
    mov     x3, x22
    bl      tile_bf16
    // per-lane max |w|, 64 lanes in v0-v15
    .irp r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    movi    v\r\().16b, #0
    .endr
    ADDR    x0, qtmp
    mov     x1, x22
2:  ld1     {v16.8h, v17.8h, v18.8h, v19.8h}, [x0], #64
    ld1     {v20.8h, v21.8h, v22.8h, v23.8h}, [x0], #64
    shll    v24.4s, v16.4h, #16
    shll2   v25.4s, v16.8h, #16
    shll    v26.4s, v17.4h, #16
    shll2   v27.4s, v17.8h, #16
    shll    v28.4s, v18.4h, #16
    shll2   v29.4s, v18.8h, #16
    shll    v30.4s, v19.4h, #16
    shll2   v31.4s, v19.8h, #16
    fabs    v24.4s, v24.4s
    fabs    v25.4s, v25.4s
    fabs    v26.4s, v26.4s
    fabs    v27.4s, v27.4s
    fabs    v28.4s, v28.4s
    fabs    v29.4s, v29.4s
    fabs    v30.4s, v30.4s
    fabs    v31.4s, v31.4s
    fmax    v0.4s, v0.4s, v24.4s
    fmax    v1.4s, v1.4s, v25.4s
    fmax    v2.4s, v2.4s, v26.4s
    fmax    v3.4s, v3.4s, v27.4s
    fmax    v4.4s, v4.4s, v28.4s
    fmax    v5.4s, v5.4s, v29.4s
    fmax    v6.4s, v6.4s, v30.4s
    fmax    v7.4s, v7.4s, v31.4s
    shll    v24.4s, v20.4h, #16
    shll2   v25.4s, v20.8h, #16
    shll    v26.4s, v21.4h, #16
    shll2   v27.4s, v21.8h, #16
    shll    v28.4s, v22.4h, #16
    shll2   v29.4s, v22.8h, #16
    shll    v30.4s, v23.4h, #16
    shll2   v31.4s, v23.8h, #16
    fabs    v24.4s, v24.4s
    fabs    v25.4s, v25.4s
    fabs    v26.4s, v26.4s
    fabs    v27.4s, v27.4s
    fabs    v28.4s, v28.4s
    fabs    v29.4s, v29.4s
    fabs    v30.4s, v30.4s
    fabs    v31.4s, v31.4s
    fmax    v8.4s, v8.4s, v24.4s
    fmax    v9.4s, v9.4s, v25.4s
    fmax    v10.4s, v10.4s, v26.4s
    fmax    v11.4s, v11.4s, v27.4s
    fmax    v12.4s, v12.4s, v28.4s
    fmax    v13.4s, v13.4s, v29.4s
    fmax    v14.4s, v14.4s, v30.4s
    fmax    v15.4s, v15.4s, v31.4s
    subs    x1, x1, #1
    b.ne    2b
    // scales after the int8 block; inverse scales (127/max, 0 for a zero row) in qinv
    lsl     x23, x22, #6
    add     x23, x19, x23            // scale array of this tile
    ADDR    x24, qinv
    FCONST  s30, 0x42fe0000          // 127.0
    dup     v30.4s, v30.s[0]
    .irp r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fdiv    v16.4s, v\r\().4s, v30.4s
    str     q16, [x23, #(\r*16)]
    fdiv    v17.4s, v30.4s, v\r\().4s
    fcmeq   v18.4s, v\r\().4s, #0.0
    bic     v17.16b, v17.16b, v18.16b
    str     q17, [x24, #(\r*16)]
    .endr
    // quantize, 4 lanes at a time, in order
    ADDR    x0, qtmp
    mov     x1, x19
    lsl     x2, x22, #4              // groups of 4
    mov     x3, #0                   // byte offset into qinv (cycles every 256)
3:  ldr     d0, [x0], #8
    shll    v0.4s, v0.4h, #16
    ldr     q1, [x24, x3]
    fmul    v0.4s, v0.4s, v1.4s
    fcvtns  v0.4s, v0.4s
    sqxtn   v0.4h, v0.4s
    sqxtn   v0.8b, v0.8h
    str     s0, [x1], #4
    add     x3, x3, #16
    and     x3, x3, #255
    subs    x2, x2, #1
    b.ne    3b
    add     x19, x1, #256            // past the scales
    lsl     x0, x22, #7              // next 64 source rows
    add     x20, x20, x0
    subs    x21, x21, #1
    b.ne    1b
    mov     x0, x19
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// tile_bf16(x0 = dst, x1 = src[nout][nin] bf16, x2 = nout, x3 = nin)
// -> x0 = end of dst. dst[nout/64][nin][64]. Blocks of 8 rows x 8 inputs are
// transposed in registers (trn1/trn2 at 16, 32, 64 bits). nout a multiple of
// 64, nin a multiple of 8. Leaf.
tile_bf16:
    lsl     x4, x3, #1               // bytes in a source row
    lsl     x12, x3, #7              // bytes in a tile
    lsr     x5, x2, #6               // tiles
    lsl     x14, x4, #3              // 8 source rows
1:  mov     x6, #0                   // group of 8 rows in the tile
2:  madd    x10, x6, x14, x1         // source rows of this group
    add     x11, x0, x6, lsl #4      // their 8 lanes in the tile
    mov     x7, #0                   // input
3:  add     x8, x10, x7, lsl #1
    ldr     q0, [x8]
    add     x8, x8, x4
    ldr     q1, [x8]
    add     x8, x8, x4
    ldr     q2, [x8]
    add     x8, x8, x4
    ldr     q3, [x8]
    add     x8, x8, x4
    ldr     q4, [x8]
    add     x8, x8, x4
    ldr     q5, [x8]
    add     x8, x8, x4
    ldr     q6, [x8]
    add     x8, x8, x4
    ldr     q7, [x8]
    trn1    v16.8h, v0.8h, v1.8h
    trn2    v17.8h, v0.8h, v1.8h
    trn1    v18.8h, v2.8h, v3.8h
    trn2    v19.8h, v2.8h, v3.8h
    trn1    v20.8h, v4.8h, v5.8h
    trn2    v21.8h, v4.8h, v5.8h
    trn1    v22.8h, v6.8h, v7.8h
    trn2    v23.8h, v6.8h, v7.8h
    trn1    v24.4s, v16.4s, v18.4s
    trn1    v25.4s, v17.4s, v19.4s
    trn2    v26.4s, v16.4s, v18.4s
    trn2    v27.4s, v17.4s, v19.4s
    trn1    v28.4s, v20.4s, v22.4s
    trn1    v29.4s, v21.4s, v23.4s
    trn2    v30.4s, v20.4s, v22.4s
    trn2    v31.4s, v21.4s, v23.4s
    trn1    v0.2d, v24.2d, v28.2d
    trn1    v1.2d, v25.2d, v29.2d
    trn1    v2.2d, v26.2d, v30.2d
    trn1    v3.2d, v27.2d, v31.2d
    trn2    v4.2d, v24.2d, v28.2d
    trn2    v5.2d, v25.2d, v29.2d
    trn2    v6.2d, v26.2d, v30.2d
    trn2    v7.2d, v27.2d, v31.2d
    add     x13, x11, x7, lsl #7     // input i: 64 lanes = 128 bytes
    str     q0, [x13]
    str     q1, [x13, #128]
    str     q2, [x13, #256]
    str     q3, [x13, #384]
    str     q4, [x13, #512]
    str     q5, [x13, #640]
    str     q6, [x13, #768]
    str     q7, [x13, #896]
    add     x7, x7, #8
    cmp     x7, x3
    b.lo    3b
    add     x6, x6, #1
    cmp     x6, #8
    b.lo    2b
    add     x0, x0, x12
    add     x1, x1, x14, lsl #3      // 64 source rows on
    subs    x5, x5, #1
    b.ne    1b
    ret

// tensor_slot(x0 = name, x1 = length) -> x0 = slot in _tensors, or -1
tensor_slot:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    ADDR    x2, top_names
    bl      find_name
    tbz     x0, #63, 9f
    cmp     x20, #18                 // "backbone.layers.<block>.<name>"
    b.lo    8f
    mov     x0, x19
    mov     x1, #16
    ADDR    x2, layers_prefix
    bl      find_name
    tbnz    x0, #63, 8f
    mov     x4, #16
    mov     x5, #0
    mov     x6, #10
1:  cmp     x4, x20
    b.hs    8f
    ldrb    w3, [x19, x4]
    add     x4, x4, #1
    cmp     w3, #'.'
    b.eq    2f
    sub     w3, w3, #'0'
    cmp     w3, #9
    b.hi    8f
    madd    x5, x5, x6, x3
    b       1b
2:  cmp     x5, #N_LAYER
    b.hs    8f
    add     x0, x19, x4              // the part after "backbone.layers.<block>."
    sub     x1, x20, x4
    mov     x6, #N_PER_LAYER
    mul     x19, x5, x6
    add     x19, x19, #3             // first slot of this block
    ADDR    x2, layer_names
    bl      find_name
    tbnz    x0, #63, 9f
    add     x0, x0, x19
    b       9f
8:  mov     x0, #-1
9:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// find_name(x0 = text, x1 = length, x2 = list of NUL-terminated names,
// ended by an empty name) -> x0 = index in the list, or -1
find_name:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, #0
1:  ldrb    w3, [x21]
    cbz     w3, 4f
    mov     x3, #0                   // compare text[0..len) with the name
2:  ldrb    w4, [x21, x3]
    cmp     x3, x20
    b.eq    3f
    cbz     w4, 5f
    ldrb    w5, [x19, x3]
    cmp     w4, w5
    b.ne    5f
    add     x3, x3, #1
    b       2b
3:  cbnz    w4, 5f                   // text ended first
    mov     x0, x22
    b       6f
5:  ldrb    w3, [x21], #1            // skip to the next name
    cbnz    w3, 5b
    add     x22, x22, #1
    b       1b
4:  mov     x0, #-1
6:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// fail(x1 = message): print it to stderr and exit 1
.globl fail
fail:
    mov     x2, #0
1:  ldrb    w3, [x1, x2]
    cbz     w3, 2f
    add     x2, x2, #1
    b       1b
2:  mov     x0, #2
    SYSCALL SYS_WRITE
    mov     x0, #1
    SYSCALL SYS_EXIT

.section .rodata
.globl pattern
pattern:     .ascii "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"
top_names:
    .asciz "backbone.embeddings.weight"
    .asciz "backbone.norm_f.weight"
    .asciz "lm_head.weight"
    .byte 0
layers_prefix:
    .asciz "backbone.layers."
    .byte 0
layer_names:                         // order = T_* in macros.inc
    .asciz "norm.weight"
    .asciz "mixer.in_proj.weight"
    .asciz "mixer.conv1d.weight"
    .asciz "mixer.conv1d.bias"
    .asciz "mixer.dt_bias"
    .asciz "mixer.A_log"
    .asciz "mixer.D"
    .asciz "mixer.norm.weight"
    .asciz "mixer.out_proj.weight"
    .asciz "mixer.up_proj.weight"
    .asciz "mixer.down_proj.weight"
    .asciz "mixer.q_proj.weight"
    .asciz "mixer.k_proj.weight"
    .asciz "mixer.v_proj.weight"
    .asciz "mixer.o_proj.weight"
    .byte 0
s_bad_model: .asciz "nemotron: the shards are not the Nemotron-Nano-9B-v2-Base bf16 checkpoint\n"
s_no_memory: .asciz "nemotron: not enough memory for the tiled weights\n"

.data
path_shard:  .asciz "model-00001-of-00004.safetensors"

.globl _tensors, _tiled, _head_w, _mpar, _slots, _q8, _tiled_base, _thp_ok
.data
.p2align 3
_q8:      .quad 0
_thp_ok:  .quad -1
_tiled_base: .quad 0, 0, 0           // base, mapped length, bytes of matrices
.section .bss,"aw",@nobits
.balign 8
_tensors: .skip (3 + N_PER_LAYER*N_LAYER)*8
_tiled:   .skip N_LAYER*2*8
_head_w:  .skip 8
_slots:   .skip N_LAYER*2
.section .bss,"aw",@nobits
.balign 4096
_mpar:    .skip N_LAYER*MPAR
.section .bss,"aw",@nobits
.balign 64
qinv:     .skip 256
.section .bss,"aw",@nobits
.balign 4096
qtmp:     .skip 64*N_FF*2

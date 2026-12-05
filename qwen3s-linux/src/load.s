// Startup: read Hugging Face's original files, with no conversion step.
//
// load_model:      parse the JSON header of model.safetensors, fill _tensors
//                  with a pointer to each bf16 tensor, and copy the matrices
//                  (still bf16) into tiles of 64 outputs (_tiled, _head_w).
// build_tokenizer: parse vocab.json and merges.txt and build the tables that
//                  src/tok.s reads (byte -> id, merge hash table, id -> bytes).
.include "macros.inc"

.equ BLOB_MAX,  1 << 21               // bytes of all token strings (about 1 MB used)
.equ S_HBITS,   18                    // string -> id hash table: 262,144 slots
// per layer, in bf16 elements: qkv 4096x1024, o 1024x2048, gate|up 6144x1024, down 1024x3072
.equ LAYER_ELEMS, QKV_DIM*N_EMBD + N_EMBD*Q_DIM + 2*N_FF*N_EMBD + N_EMBD*N_FF
.equ TILED_BYTES, N_LAYER*LAYER_ELEMS*2 + N_VOCAB*N_EMBD*2

// GPT-2 / Qwen2 byte-level alphabet maps every byte to a printable code point.
// Code points below 256 are the byte itself. Code points 256 + n are the
// unprintable bytes in order: 0..32, then 127..160, then 173.
.macro CP2BYTE r
    cmp     \r, #256
    b.lo    .Lcp_done\@
    sub     \r, \r, #256
    cmp     \r, #33
    b.lo    .Lcp_done\@
    cmp     \r, #67
    b.eq    .Lcp_173\@
    add     \r, \r, #(127 - 33)
    b       .Lcp_done\@
.Lcp_173\@:
    mov     \r, #173
.Lcp_done\@:
.endm

.text
.p2align 2

// ---------------------------------------------------------------------------
// load_model(x0 = mapped model.safetensors, x1 = file size)
// File layout: u64 header length, JSON header, then raw tensor data.
.globl _load_model
_load_model:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    ldr     x2, [x0]                 // header length
    add     x3, x2, #8
    cmp     x3, x1
    b.hs    .Lmodel_bad
    add     x19, x0, #8              // cursor in the JSON header
    add     x20, x19, x2             // end of header = start of tensor data
    mov     x21, #0                  // tensors found
    ADDR    x22, _tensors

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
    mov     x25, x0                  // slot, or -1 for a tensor we do not use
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
    add     x0, x20, x26
    str     x0, [x22, x25, lsl #3]
    add     x21, x21, #1
    b       .Lnext_key

.Lheader_done:
    cmp     x21, #N_TENSORS
    b.ne    .Lmodel_bad

    // The checkpoint stores each matrix as [output][input]. Copy them once
    // (still bf16) into tiles of 64 outputs, [output/64][input][64], in
    // memory that we map for ourselves: then _matvec reads each matrix in
    // order, and one load of x serves 64 outputs. q|k|v and gate|up are
    // placed back to back, so each pair or triple is one matrix.
    mov     x0, #0
    MOV32   x1, TILED_BYTES
    mov     x2, #3                   // PROT_READ | PROT_WRITE
    mov     x3, #0x22                // MAP_ANONYMOUS | MAP_PRIVATE
    mov     x4, #-1
    mov     x5, #0
    SYSCALL SYS_MMAP
    b.cs    .Lno_memory
    mov     x23, x0                  // next free byte
    MOV32   x1, TILED_BYTES          // madvise(MADV_HUGEPAGE): 2 MB pages, far
    mov     x2, #14                  // fewer TLB misses while streaming (a hint:
    SYSCALL 233                      // failure is ignored)
    mov     x0, x23
    add     x24, x22, #16            // this layer's 11 pointers
    ADDR    x25, _tiled
    mov     x26, #N_LAYER
5:  str     x23, [x25], #8           // qkv
    ldr     x1, [x24, #8]            // q
    mov     x0, x23
    mov     x2, #Q_DIM
    mov     x3, #N_EMBD
    bl      tile_bf16
    ldr     x1, [x24, #16]           // k
    mov     x2, #KV_DIM
    mov     x3, #N_EMBD
    bl      tile_bf16
    ldr     x1, [x24, #24]           // v
    mov     x2, #KV_DIM
    mov     x3, #N_EMBD
    bl      tile_bf16
    str     x0, [x25], #8            // o
    ldr     x1, [x24, #32]
    mov     x2, #N_EMBD
    mov     x3, #Q_DIM
    bl      tile_bf16
    str     x0, [x25], #8            // gate|up
    ldr     x1, [x24, #64]
    mov     x2, #N_FF
    mov     x3, #N_EMBD
    bl      tile_bf16
    ldr     x1, [x24, #72]
    mov     x2, #N_FF
    mov     x3, #N_EMBD
    bl      tile_bf16
    str     x0, [x25], #8            // down
    ldr     x1, [x24, #80]
    mov     x2, #N_EMBD
    mov     x3, #N_FF
    bl      tile_bf16
    mov     x23, x0
    add     x24, x24, #LSTRIDE
    subs    x26, x26, #1
    b.ne    5b

    // The output head reads embed_tokens (tied weights) as a matrix: tile it
    // too. The embedding lookup keeps reading the original rows.
    ADDR    x0, _head_w
    str     x23, [x0]
    mov     x0, x23
    ldr     x1, [x22]
    MOV32   x2, N_VOCAB
    mov     x3, #N_EMBD
    bl      tile_bf16

    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
.Lno_memory:
    ADDR    x1, s_no_memory
    b       fail
.Lmodel_bad:
    ADDR    x1, s_bad_model
    b       fail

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
    cmp     x20, #15                 // "model.layers.<layer>.<name>"
    b.lo    8f
    mov     x0, x19
    mov     x1, #13
    ADDR    x2, layers_prefix
    bl      find_name
    tbnz    x0, #63, 8f
    mov     x4, #13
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
    add     x0, x19, x4              // the part after "model.layers.<layer>."
    sub     x1, x20, x4
    mov     x6, #N_PER_LAYER
    mul     x19, x5, x6
    add     x19, x19, #2             // first slot of this layer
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

// ---------------------------------------------------------------------------
// build_tokenizer(x0 = vocab.json, x1 = its size, x2 = merges.txt, x3 = its size)
.globl _build_tokenizer
_build_tokenizer:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    add     x20, x0, x1
    mov     x27, x2
    add     x28, x2, x3

    ADDR    x21, tokdata
    ADDR    x0, _g_tok
    str     x21, [x0]
    MOV32   x24, T_OFFS
    add     x24, x21, x24            // id -> start offset
    MOV32   x25, T_BLOB
    add     x25, x21, x25            // all token bytes
    ADDR    x26, strmap

    // both hash tables start empty (all ones)
    movi    v0.16b, #0xff
    add     x0, x21, #T_TABLE
    MOV32   x1, (1 << T_HBITS)*16
1:  st1     {v0.16b}, [x0], #16
    subs    x1, x1, #16
    b.ne    1b
    mov     x0, x26
    MOV32   x1, (1 << S_HBITS)*4
2:  st1     {v0.16b}, [x0], #16
    subs    x1, x1, #16
    b.ne    2b

    // vocab.json: {"token": id, ...}. Ids come in order 0, 1, 2, ...
    // Strings are raw UTF-8 (byte-level code points < 0x800: 1 or 2 bytes)
    // or \uXXXX escapes.
    mov     x22, #0                  // bytes written to the blob
    mov     x23, #0                  // next id
.Lv_key:
    cmp     x19, x20
    b.hs    .Lv_done
    ldrb    w0, [x19], #1
    cmp     w0, #'"'
    b.ne    .Lv_key
    str     w22, [x24, x23, lsl #2]
    mov     x3, x22                  // start of this token in the blob
.Lv_char:
    ldrb    w0, [x19], #1
    cmp     w0, #'"'
    b.eq    .Lv_end
    cmp     w0, #0x80
    b.lo    1f
    and     w0, w0, #0x1f            // 110xxxxx 10xxxxxx
    ldrb    w1, [x19], #1
    and     w1, w1, #0x3f
    orr     w0, w1, w0, lsl #6
    b       .Lv_cp
1:  cmp     w0, #'\\'
    b.ne    .Lv_cp
    ldrb    w0, [x19], #1            // \" and \\ stand for themselves
    cmp     w0, #'u'
    b.ne    .Lv_cp
    mov     w0, #0                   // \uXXXX
    mov     x4, #4
3:  ldrb    w1, [x19], #1
    sub     w2, w1, #'0'
    cmp     w2, #9
    b.ls    4f
    orr     w1, w1, #0x20
    sub     w2, w1, #('a' - 10)
4:  add     w0, w2, w0, lsl #4
    subs    x4, x4, #1
    b.ne    3b
.Lv_cp:
    CP2BYTE w0
    mov     x1, #BLOB_MAX
    cmp     x22, x1
    b.hs    .Ltok_bad
    strb    w0, [x25, x22]
    add     x22, x22, #1
    b       .Lv_char
.Lv_end:
    mov     x4, #0                   // the id after the colon
5:  ldrb    w0, [x19]
    sub     w0, w0, #'0'
    cmp     w0, #9
    b.ls    6f
    add     x19, x19, #1
    cmp     x19, x20
    b.lo    5b
    b       .Ltok_bad
6:  mov     x1, #10
7:  ldrb    w0, [x19]
    sub     w0, w0, #'0'
    cmp     w0, #9
    b.hi    8f
    madd    x4, x4, x1, x0
    add     x19, x19, #1
    b       7b
8:  cmp     x4, x23
    b.ne    .Ltok_bad
    add     x0, x25, x3              // add bytes -> id to the string table
    sub     x1, x22, x3
    mov     x2, #0
    mov     x3, #0
    bl      strhash
9:  ldr     w1, [x26, x0, lsl #2]
    cmn     w1, #1
    b.eq    10f
    add     w0, w0, #1
    and     w0, w0, #((1 << S_HBITS) - 1)
    b       9b
10: str     w23, [x26, x0, lsl #2]
    add     x23, x23, #1
    b       .Lv_key
.Lv_done:
    MOV32   x0, N_TOKV
    cmp     x23, x0
    b.ne    .Ltok_bad
    str     w22, [x24, x23, lsl #2]  // end of the last token

    // byte -> id, for the first step of BPE
    mov     x23, #0
11: ADDR    x0, buf_a
    strb    w23, [x0]
    mov     x1, #1
    mov     x2, #0
    mov     x3, #0
    bl      find_token
    tbnz    x0, #63, .Ltok_bad
    add     x1, x21, #T_BYTE2ID
    str     w0, [x1, x23, lsl #2]
    add     x23, x23, #1
    cmp     x23, #256
    b.lo    11b

    // merges.txt: a header line, then "a b" per line, in rank order
    mov     x19, x27
12: cmp     x19, x28                 // skip the header line
    b.hs    .Ltok_bad
    ldrb    w0, [x19], #1
    cmp     w0, #'\n'
    b.ne    12b
    mov     x23, #0                  // rank
    add     x20, x21, #T_TABLE       // merge hash table
.Lm_line:
    cmp     x19, x28
    b.hs    .Lm_done
    ldrb    w0, [x19]
    cmp     w0, #'\n'
    b.ne    13f
    add     x19, x19, #1             // empty line
    b       .Lm_line
13: mov     x0, x19
    mov     x1, x28
    ADDR    x2, buf_a
    bl      decode_token
    mov     x19, x0
    mov     x26, x1                  // length of a
    add     x19, x19, #1             // the space
    mov     x0, x19
    mov     x1, x28
    ADDR    x2, buf_b
    bl      decode_token
    mov     x19, x0
    mov     x27, x1                  // length of b
    ADDR    x0, buf_a                // id of a
    mov     x1, x26
    mov     x2, #0
    mov     x3, #0
    bl      find_token
    tbnz    x0, #63, .Ltok_bad
    mov     x22, x0
    ADDR    x0, buf_b                // id of b
    mov     x1, x27
    mov     x2, #0
    mov     x3, #0
    bl      find_token
    tbnz    x0, #63, .Ltok_bad
    orr     x22, x0, x22, lsl #32    // key = (a << 32) | b
    ADDR    x0, buf_a                // id of a+b
    mov     x1, x26
    ADDR    x2, buf_b
    mov     x3, x27
    bl      find_token
    tbnz    x0, #63, .Ltok_bad
    bl      merge_hash               // x2 = slot for key x22
14: add     x3, x20, x2, lsl #4
    ldr     x4, [x3]
    cmn     x4, #1
    b.eq    15f
    add     x2, x2, #1
    and     x2, x2, #((1 << T_HBITS) - 1)
    b       14b
15: str     x22, [x3]
    str     w23, [x3, #8]
    str     w0, [x3, #12]
    add     x23, x23, #1
    b       .Lm_line
.Lm_done:
    cbz     x23, .Ltok_bad
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
.Ltok_bad:
    ADDR    x1, s_bad_tok
    b       fail

// merge_hash(x22 = key) -> x2 = slot. Same hash as the lookup in tok.s. Leaf.
.globl _merge_hash
_merge_hash:
merge_hash:
    movz    x2, #0x7C15
    movk    x2, #0x7F4A, lsl #16
    movk    x2, #0x79B9, lsl #32
    movk    x2, #0x9E37, lsl #48
    mul     x2, x22, x2
    lsr     x2, x2, #(64 - T_HBITS)
    ret

// decode_token(x0 = UTF-8 text, x1 = end, x2 = output) -> x0 = stop position,
// x1 = bytes written. Stops at a space, a newline or the end. Leaf.
decode_token:
    mov     x3, #0
1:  cmp     x0, x1
    b.hs    3f
    ldrb    w4, [x0]
    cmp     w4, #' '
    b.eq    3f
    cmp     w4, #'\n'
    b.eq    3f
    add     x0, x0, #1
    cmp     w4, #0x80
    b.lo    2f
    and     w4, w4, #0x1f            // 2-byte sequence: 110xxxxx 10xxxxxx
    ldrb    w5, [x0], #1
    and     w5, w5, #0x3f
    orr     w4, w5, w4, lsl #6
2:  CP2BYTE w4
    strb    w4, [x2, x3]
    add     x3, x3, #1
    cmp     x3, #255
    b.lo    1b
3:  mov     x1, x3
    ret

// strhash(x0 = p, x1 = len, x2 = q, x3 = len2) -> w0 = slot for bytes p ++ q.
// FNV-1a, then a multiply to spread the bits. Leaf.
strhash:
    MOV32   w9, 0x811C9DC5
    MOV32   w10, 0x01000193
    mov     x4, #0
1:  cmp     x4, x1
    b.hs    2f
    ldrb    w5, [x0, x4]
    eor     w9, w9, w5
    mul     w9, w9, w10
    add     x4, x4, #1
    b       1b
2:  mov     x4, #0
3:  cmp     x4, x3
    b.hs    4f
    ldrb    w5, [x2, x4]
    eor     w9, w9, w5
    mul     w9, w9, w10
    add     x4, x4, #1
    b       3b
4:  MOV32   w10, 0x9E3779B1
    mul     w0, w9, w10
    lsr     w0, w0, #(32 - S_HBITS)
    ret

// find_token(x0 = p, x1 = len, x2 = q, x3 = len2) -> x0 = id of the token
// with bytes p ++ q, or -1.
find_token:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    bl      strhash
    ADDR    x6, strmap
    ADDR    x7, tokdata
    MOV32   x8, T_OFFS
    add     x8, x7, x8
    MOV32   x9, T_BLOB
    add     x9, x7, x9
1:  ldr     w10, [x6, x0, lsl #2]
    cmn     w10, #1
    b.eq    5f
    add     x11, x8, x10, lsl #2     // candidate's bytes and length
    ldp     w12, w13, [x11]
    sub     w13, w13, w12
    add     x14, x20, x22
    cmp     x13, x14
    b.ne    4f
    add     x12, x9, x12
    mov     x13, #0
2:  cmp     x13, x20                 // compare the first part
    b.hs    3f
    ldrb    w14, [x19, x13]
    ldrb    w15, [x12, x13]
    cmp     w14, w15
    b.ne    4f
    add     x13, x13, #1
    b       2b
3:  add     x12, x12, x20            // then the second part
    mov     x13, #0
31: cmp     x13, x22
    b.hs    6f
    ldrb    w14, [x21, x13]
    ldrb    w15, [x12, x13]
    cmp     w14, w15
    b.ne    4f
    add     x13, x13, #1
    b       31b
4:  add     w0, w0, #1
    and     w0, w0, #((1 << S_HBITS) - 1)
    b       1b
5:  mov     x10, #-1
6:  mov     x0, x10
    ldp     x21, x22, [sp, #32]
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
top_names:
    .asciz "model.embed_tokens.weight"
    .asciz "model.norm.weight"
    .byte 0
layers_prefix:
    .asciz "model.layers."
    .byte 0
layer_names:
    .asciz "input_layernorm.weight"
    .asciz "self_attn.q_proj.weight"
    .asciz "self_attn.k_proj.weight"
    .asciz "self_attn.v_proj.weight"
    .asciz "self_attn.o_proj.weight"
    .asciz "self_attn.q_norm.weight"
    .asciz "self_attn.k_norm.weight"
    .asciz "post_attention_layernorm.weight"
    .asciz "mlp.gate_proj.weight"
    .asciz "mlp.up_proj.weight"
    .asciz "mlp.down_proj.weight"
    .byte 0
s_bad_model: .asciz "qwen3: model.safetensors is not the Qwen3-0.6B bf16 checkpoint\n"
s_no_memory: .asciz "qwen3: not enough memory for the tiled weights\n"
s_bad_tok:   .asciz "qwen3: cannot read vocab.json or merges.txt\n"

.globl _tensors, _tiled, _head_w
.section .bss,"aw",@nobits
.balign 8
_tensors: .skip N_TENSORS*8
_tiled:   .skip N_LAYER*4*8
_head_w:  .skip 8
.section .bss,"aw",@nobits
.balign 16
tokdata: .skip T_BLOB + BLOB_MAX
.section .bss,"aw",@nobits
.balign 16
strmap: .skip (1 << S_HBITS)*4
.section .bss,"aw",@nobits
.balign 16
buf_a: .skip 256
.section .bss,"aw",@nobits
.balign 16
buf_b: .skip 256

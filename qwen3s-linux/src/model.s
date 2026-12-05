// Qwen3 forward pass for one token, with a KV cache.
//
// per layer:  h = rmsnorm(x)            q|k|v = W_qkv h
//             q, k = rmsnorm per head (q_norm, k_norm), then RoPE
//             att = GQA attention (16 query heads, 8 kv heads)
//             x += W_o att
//             h = rmsnorm(x)            g|u = W_gu h
//             x += W_down (silu(g) * u)
// then logits = embed_tokens (tied) @ rmsnorm(x).
.include "macros.inc"

.text
.p2align 2

// forward(w0 = token, w1 = position). Leaves next-token scores in _logits.
.globl _forward
_forward:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     w23, w0
    mov     w22, w1
    ADDR    x19, _tensors            // pointers into model.safetensors

    // x = embed_tokens[token], widened to fp32
    ADDR    x0, act_x
    ldr     x1, [x19]
    add     x1, x1, x23, lsl #11     // token * 1024 * 2 bytes
    mov     x2, #N_EMBD
    bl      _bf16_row
    // cos/sin for this position
    mov     w0, w22
    bl      _rope_tables

    add     x20, x19, #16            // this layer's 11 tensor pointers
    ADDR    x24, _tiled              // this layer's 4 tiled matrices
    mov     x21, #0                  // layer index
.Llayer:
    // h = input_layernorm(x)
    ADDR    x0, act_h
    ADDR    x1, act_x
    ldr     x2, [x20, #0]
    mov     x3, #N_EMBD
    bl      _rmsnorm
    // q|k|v = W_qkv h
    ADDR    x0, act_qkv
    ADDR    x1, act_h
    ldr     x2, [x24, #0]
    mov     x3, #0
    mov     x4, #QKV_DIM
    mov     x5, #N_EMBD
    bl      _pmatvec
    // q_norm on each of the 16 query heads, k_norm on each of the 8 key heads
    ADDR    x25, act_qkv
    mov     x26, #N_HEAD
1:  mov     x0, x25
    mov     x1, x25
    ldr     x2, [x20, #40]
    mov     x3, #HD
    bl      _rmsnorm
    add     x25, x25, #HEADB
    subs    x26, x26, #1
    b.ne    1b
    mov     x26, #N_KV
2:  mov     x0, x25
    mov     x1, x25
    ldr     x2, [x20, #48]
    mov     x3, #HD
    bl      _rmsnorm
    add     x25, x25, #HEADB
    subs    x26, x26, #1
    b.ne    2b
    // RoPE on q and k
    ADDR    x0, act_qkv
    mov     x1, #N_HEAD
    bl      _rope
    ADDR    x0, act_qkv
    add     x0, x0, #(Q_DIM*4)
    mov     x1, #N_KV
    bl      _rope
    // append k, v to this layer's cache at position `pos`. The cache is
    // head-major, [layer][kv head][pos][128], so each head reads one stream.
    mov     x0, #KV_LAYER >> 16
    lsl     x0, x0, #16
    mul     x25, x21, x0             // byte offset of this layer's cache
    ADDR    x0, kcache
    add     x0, x0, x25
    add     x0, x0, x22, lsl #9      // + pos * 128 floats
    ADDR    x1, vcache
    add     x1, x1, x25
    add     x1, x1, x22, lsl #9
    ADDR    x3, act_qkv
    add     x3, x3, #(Q_DIM*4)       // k part
    add     x4, x3, #(KV_DIM*4)      // v part
    mov     x5, #N_KV
    mov     x6, #(N_CTX*HEADB) >> 12
    lsl     x6, x6, #12              // from one head's slot to the next
3:  mov     x7, #0
4:  ldr     q0, [x3, x7]
    str     q0, [x0, x7]
    ldr     q1, [x4, x7]
    str     q1, [x1, x7]
    add     x7, x7, #16
    cmp     x7, #HEADB
    b.lt    4b
    add     x3, x3, #HEADB
    add     x4, x4, #HEADB
    add     x0, x0, x6
    add     x1, x1, x6
    subs    x5, x5, #1
    b.ne    3b
    // att = causal self-attention over positions 0..pos
    ADDR    x0, kcache
    add     x0, x0, x25
    ADDR    x1, vcache
    add     x1, x1, x25
    mov     x2, x22
    bl      _pattention
    // x += W_o att
    ADDR    x0, act_tmp
    ADDR    x1, act_att
    ldr     x2, [x24, #8]
    mov     x3, #0
    mov     x4, #N_EMBD
    mov     x5, #Q_DIM
    bl      _pmatvec
    ADDR    x0, act_x
    ADDR    x1, act_tmp
    bl      _vec_add
    // h = post_attention_layernorm(x)
    ADDR    x0, act_h
    ADDR    x1, act_x
    ldr     x2, [x20, #56]
    mov     x3, #N_EMBD
    bl      _rmsnorm
    // g|u = W_gu h; ff = silu(g) * u; x += W_down ff
    ADDR    x0, act_gu
    ADDR    x1, act_h
    ldr     x2, [x24, #16]
    mov     x3, #0
    mov     x4, #(2*N_FF)
    mov     x5, #N_EMBD
    bl      _pmatvec
    ADDR    x0, act_ff
    ADDR    x1, act_gu
    bl      _silu_mul
    ADDR    x0, act_tmp
    ADDR    x1, act_ff
    ldr     x2, [x24, #24]
    mov     x3, #0
    mov     x4, #N_EMBD
    mov     x5, #N_FF
    bl      _pmatvec
    ADDR    x0, act_x
    ADDR    x1, act_tmp
    bl      _vec_add

    add     x20, x20, #LSTRIDE
    add     x24, x24, #32
    add     x21, x21, #1
    cmp     x21, #N_LAYER
    b.lt    .Llayer

    // logits = norm(x) @ embed_tokens^T (tied weights), from the tiled copy
    ADDR    x0, act_h
    ADDR    x1, act_x
    ldr     x2, [x19, #8]
    mov     x3, #N_EMBD
    bl      _rmsnorm
    ADDR    x0, _logits
    ADDR    x1, act_h
    ADDR    x2, _head_w
    ldr     x2, [x2]
    mov     x3, #0
    MOV32   x4, N_VOCAB
    mov     x5, #N_EMBD
    bl      _pmatvec

    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// attention_head(x0 = layer K cache, x1 = layer V cache, x2 = T, x3 = head)
// One of the 16 query heads (128 dims) over positions 0..T-1, against kv head
// head/2. Reads q from act_qkv, writes the head's 128 outputs to act_att.
// Each head has its own score row.
.globl _attention_head
_attention_head:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    lsr     x4, x3, #1               // kv head
    add     x19, x0, x4, lsl #21     // its keys: N_CTX rows of 512 bytes
    add     x20, x1, x4, lsl #21     // its values
    mov     x21, x2                  // T
    mov     x22, x3                  // head
    ADDR    x23, act_qkv
    add     x23, x23, x22, lsl #9    // q for this head
    ADDR    x24, act_scores
    add     x24, x24, x22, lsl #14   // head * N_CTX * 4
    // scores[t] = (q . k[t]) * 128^-0.5
    FCONST  s16, 0x3db504f3          // 0.088388346
    mov     x6, #0
1:  add     x7, x19, x6, lsl #9
    mov     x8, x23
    movi    v0.16b, #0
    movi    v1.16b, #0
    movi    v2.16b, #0
    movi    v3.16b, #0
    mov     x9, #8
2:  ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x8], #64
    ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x7], #64
    fmla    v0.4s, v4.4s, v20.4s
    fmla    v1.4s, v5.4s, v21.4s
    fmla    v2.4s, v6.4s, v22.4s
    fmla    v3.4s, v7.4s, v23.4s
    subs    x9, x9, #1
    b.ne    2b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fmul    s0, s0, s16
    str     s0, [x24, x6, lsl #2]
    add     x6, x6, #1
    cmp     x6, x21
    b.lt    1b
    mov     x0, x24
    mov     x1, x21
    bl      _softmax
    // out = sum_t p[t] * v[t], in two halves of 64 dims
    ADDR    x23, act_att
    add     x23, x23, x22, lsl #9
    mov     x10, #0                  // byte offset of the half
3:  movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    movi    v20.16b, #0
    movi    v21.16b, #0
    movi    v22.16b, #0
    movi    v23.16b, #0
    movi    v24.16b, #0
    movi    v25.16b, #0
    movi    v26.16b, #0
    movi    v27.16b, #0
    movi    v28.16b, #0
    movi    v29.16b, #0
    movi    v30.16b, #0
    movi    v31.16b, #0
    add     x4, x20, x10
    mov     x6, #0
4:  ldr     s0, [x24, x6, lsl #2]
    add     x7, x4, x6, lsl #9
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x7], #64
    fmla    v16.4s, v4.4s, v0.s[0]
    fmla    v17.4s, v5.4s, v0.s[0]
    fmla    v18.4s, v6.4s, v0.s[0]
    fmla    v19.4s, v7.4s, v0.s[0]
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x7], #64
    fmla    v20.4s, v4.4s, v0.s[0]
    fmla    v21.4s, v5.4s, v0.s[0]
    fmla    v22.4s, v6.4s, v0.s[0]
    fmla    v23.4s, v7.4s, v0.s[0]
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x7], #64
    fmla    v24.4s, v4.4s, v0.s[0]
    fmla    v25.4s, v5.4s, v0.s[0]
    fmla    v26.4s, v6.4s, v0.s[0]
    fmla    v27.4s, v7.4s, v0.s[0]
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x7], #64
    fmla    v28.4s, v4.4s, v0.s[0]
    fmla    v29.4s, v5.4s, v0.s[0]
    fmla    v30.4s, v6.4s, v0.s[0]
    fmla    v31.4s, v7.4s, v0.s[0]
    add     x6, x6, #1
    cmp     x6, x21
    b.lt    4b
    add     x0, x23, x10
    st1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x0], #64
    st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x0], #64
    st1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x0], #64
    st1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x0], #64
    add     x10, x10, #256
    cmp     x10, #512
    b.lt    3b
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// The activations and the KV cache are in par.s (shared with the workers).

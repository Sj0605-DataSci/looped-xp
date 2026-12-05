// Nemotron-H forward pass for one token, with recurrent states and a KV cache.
//
// 56 blocks, each  x += mixer(rmsnorm(x)),  the mixer chosen by
// hybrid_override_pattern: M = Mamba-2, - = MLP (relu2), * = attention (GQA,
// no RoPE). Then logits = lm_head @ rmsnorm(x) (norm_f), lm_head untied.
//
// --loop (arm `early`): blocks 11..18 each run twice, damped,
//   x1 = x + 0.5*(B(x) - x);  out = x1 + 0.5*(B(x1) - x1)
// where B is the whole block (residual included). The second pass has its own
// Mamba conv/SSM state or KV cache (state slot _slots[2l+1]), which is what a
// cache-free full-sequence forward computes.
.include "macros.inc"

.text
.p2align 2

// forward(w0 = token, w1 = position). Leaves next-token scores in _logits.
.globl _forward
_forward:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     w22, w1
    mov     w3, w0
    ADDR    x19, _tensors
    // x = embeddings[token], widened to fp32
    ADDR    x0, act_x
    ldr     x1, [x19]
    MOV32   x2, N_EMBD*2
    madd    x1, x3, x2, x1
    MOV32   x2, N_EMBD
    bl      _bf16_row

    add     x20, x19, #24            // this block's 15 tensor pointers
    ADDR    x23, _tiled              // this block's 2 tiled matrices
    mov     x21, #0                  // block
.Lblock:
    ADDR    x0, _loop_on
    ldr     x0, [x0]
    cbz     x0, 1f
    cmp     x21, #LOOP_LO
    b.lt    1f
    cmp     x21, #LOOP_HI
    b.gt    1f
    mov     x24, #0                  // looped: two damped passes
2:  ADDR    x0, act_x0
    ADDR    x1, act_x
    bl      copy_x                   // x0 = x
    mov     x0, x24
    bl      block                    // x = B(x0)
    ADDR    x0, act_x                // x = x0 + 0.5*(x - x0)
    ADDR    x1, act_x0
    MOV32   x2, N_EMBD
    fmov    v2.4s, #0.5
3:  ldr     q0, [x0]
    ldr     q1, [x1], #16
    fsub    v0.4s, v0.4s, v1.4s
    fmul    v0.4s, v0.4s, v2.4s
    fadd    v0.4s, v1.4s, v0.4s
    str     q0, [x0], #16
    subs    x2, x2, #4
    b.ne    3b
    add     x24, x24, #1
    cmp     x24, #2
    b.lt    2b
    b       4f
1:  mov     x0, #0
    bl      block
4:  add     x20, x20, #LSTRIDE
    add     x23, x23, #16
    add     x21, x21, #1
    cmp     x21, #N_LAYER
    b.lt    .Lblock

    // logits = lm_head @ norm_f(x)
    ADDR    x0, act_h
    ADDR    x1, act_x
    ldr     x2, [x19, #8]
    MOV32   x3, N_EMBD
    bl      _rmsnorm
    ADDR    x0, _logits
    ADDR    x1, act_h
    ADDR    x2, _head_w
    ldr     x2, [x2]
    MOV32   x4, N_VOCAB
    MOV32   x5, N_EMBD
    bl      _pmatvec

    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// copy_x(x0 dst, x1 src): N_EMBD floats. Leaf.
copy_x:
    MOV32   x2, N_EMBD
1:  ldp     q0, q1, [x1], #32
    stp     q0, q1, [x0], #32
    subs    x2, x2, #8
    b.ne    1b
    ret

// block(x0 = pass) with x20 = tensor pointers, x21 = block, x22 = pos,
// x23 = tiled matrices: x += mixer(norm(x)). Uses x25..x28.
block:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ADDR    x1, _slots
    add     x1, x1, x21, lsl #1
    ldrb    w25, [x1, x0]            // state slot of this pass
    ADDR    x0, act_h
    ADDR    x1, act_x
    ldr     x2, [x20, #(T_NORM*8)]
    MOV32   x3, N_EMBD
    bl      _rmsnorm
    ADDR    x0, pattern
    ldrb    w26, [x0, x21]
    cmp     w26, #'M'
    b.eq    .Lmamba
    cmp     w26, #'-'
    b.eq    .Lmlp

    // attention: q|k|v = W h; append k, v to the slot's cache at pos
    ADDR    x0, act_in
    ADDR    x1, act_h
    ldr     x2, [x23]
    MOV32   x4, QKV_DIM
    MOV32   x5, N_EMBD
    bl      _pmatvec
    ADDR    x26, kcache
    add     x26, x26, x25, lsl #24   // KV_SLOT = 16 MB
    ADDR    x27, vcache
    add     x27, x27, x25, lsl #24
    add     x0, x26, x22, lsl #9     // + pos * 128 floats
    add     x1, x27, x22, lsl #9
    ADDR    x3, act_in
    add     x3, x3, #(Q_DIM*4)       // k part
    add     x4, x3, #(KV_DIM*4)      // v part
    mov     x5, #N_KV
    mov     x6, #(N_CTX*HEADB) >> 12
    lsl     x6, x6, #12              // from one head's rows to the next
1:  mov     x7, #0
2:  ldr     q0, [x3, x7]
    str     q0, [x0, x7]
    ldr     q1, [x4, x7]
    str     q1, [x1, x7]
    add     x7, x7, #16
    cmp     x7, #HEADB
    b.lt    2b
    add     x3, x3, #HEADB
    add     x4, x4, #HEADB
    add     x0, x0, x6
    add     x1, x1, x6
    subs    x5, x5, #1
    b.ne    1b
    mov     x0, x26
    mov     x1, x27
    mov     x2, x22
    bl      _pattention              // -> act_y
    ADDR    x1, act_y
    MOV32   x5, Q_DIM
    b       .Lout

.Lmamba:
    ADDR    x0, act_in
    ADDR    x1, act_h
    ldr     x2, [x23]
    MOV32   x4, M_INP
    MOV32   x5, N_EMBD
    bl      _pmatvec                 // z | xBC | dt
    mov     x0, x21
    mov     x1, x25
    bl      _pmamba                  // -> act_y
    ADDR    x1, act_y
    MOV32   x5, M_DI
    b       .Lout

.Lmlp:
    ADDR    x0, act_in
    ADDR    x1, act_h
    ldr     x2, [x23]
    MOV32   x4, N_FF
    MOV32   x5, N_EMBD
    bl      _pmatvec
    ADDR    x0, act_in
    MOV32   x1, N_FF
    bl      _relu2
    ADDR    x1, act_in
    MOV32   x5, N_FF

.Lout:                               // x += W_out (x1)
    ADDR    x0, act_tmp
    ldr     x2, [x23, #8]
    MOV32   x4, N_EMBD
    bl      _pmatvec
    ADDR    x0, act_x
    ADDR    x1, act_tmp
    bl      _vec_add
    ldp     x29, x30, [sp], #16
    ret

// mamba_group(x0 = block, x1 = state slot, x2 = group g): conv1d + SiLU of the
// group's channels (x: 1280g.., B and C: 128g..), the SSM recurrence for its
// 16 heads, then y * silu(z) and the gated RMSNorm over the group's 1280
// channels (norm_before_gate = False). Writes act_y[1280g .. 1280g+1279].
//   dt = clamp(softplus(dt + dt_bias), min = time_step_min 0.001)
//   dA = exp(dt * A);  state = state * dA + (dt * B) * x;  y = state . C + D * x
.globl _mamba_group
_mamba_group:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     d8, d9, [sp, #96]
    stp     d10, d11, [sp, #112]
    stp     d12, d13, [sp, #128]
    stp     d14, d15, [sp, #144]
    sub     sp, sp, #4096            // dB[128], then y[1280]: 5632 bytes
    sub     sp, sp, #(512 + M_GDI*4 - 4096)
    mov     x19, x2
    ADDR    x20, _mpar
    MOV32   x3, MPAR
    madd    x20, x0, x3, x20
    ADDR    x21, mstate
    MOV32   x3, MSLOT
    madd    x21, x1, x3, x21         // conv state [12288][3]
    MOV32   x3, CONVST
    add     x22, x21, x3             // SSM state [128][80][128]
    ADDR    x23, _tensors
    mov     x3, #LSTRIDE
    madd    x23, x0, x3, x23
    ldr     x23, [x23, #(24 + T_MNORM*8)]   // gated-norm weight (bf16)

    // conv1d (width 4, depthwise, bias) + SiLU over the group's channels
    mov     x3, #M_GDI
    mul     x0, x19, x3
    mov     x1, #M_GDI
    bl      conv_range               // x
    mov     x0, #M_DI
    add     x0, x0, x19, lsl #7
    mov     x1, #M_NS
    bl      conv_range               // B
    mov     x0, #(M_DI + M_NG*M_NS)
    add     x0, x0, x19, lsl #7
    mov     x1, #M_NS
    bl      conv_range               // C

    // SSM, head by head
    ADDR    x24, act_xbc
    mov     x0, #M_DI
    add     x0, x0, x19, lsl #7
    add     x25, x24, x0, lsl #2     // B of this group
    add     x26, x25, #(M_NG*M_NS*4) // C of this group
    mov     x27, #0                  // head in group
.Lhead:
    lsl     x28, x19, #4
    add     x28, x28, x27            // head h
    ADDR    x0, act_in
    add     x0, x0, #((M_DI + M_CONV)*4) & 0xfff
    add     x0, x0, #((M_DI + M_CONV)*4) & 0xfff000
    ldr     s0, [x0, x28, lsl #2]    // dt
    add     x0, x20, #MP_DTB
    ldr     s1, [x0, x28, lsl #2]
    fadd    s0, s0, s1
    bl      _softplus
    FCONST  s1, 0x3a83126f           // 0.001
    fmax    s8, s0, s1               // dt
    ldr     s1, [x20, x28, lsl #2]   // A
    fmul    s0, s8, s1
    bl      _expf
    fmov    s9, s0                   // dA
    add     x0, x20, #MP_D
    ldr     s10, [x0, x28, lsl #2]   // D
    dup     v11.4s, v9.s[0]
    // dB = dt * B
    mov     x0, sp
    mov     x1, x25
    dup     v1.4s, v8.s[0]
    mov     x2, #M_NS
1:  ldr     q0, [x1], #16
    fmul    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    x2, x2, #4
    b.ne    1b
    // over the head's 80 channels p
    mov     x3, #M_HD
    mul     x4, x28, x3              // channel h*80
    add     x5, x24, x4, lsl #2      // x (conv output)
    add     x6, x22, x4, lsl #9      // state rows of 128 floats
    add     x7, sp, #512
    mov     x0, #M_HD
    mul     x0, x27, x0
    add     x7, x7, x0, lsl #2       // y out for this head
    mov     x8, #0
2:  ldr     s12, [x5, x8, lsl #2]    // x[p]
    dup     v13.4s, v12.s[0]
    movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    mov     x10, sp                  // dB
    mov     x11, x26                 // C
    mov     x12, x6
    mov     x13, #(M_NS/16)
3:  ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x12]
    ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x10], #64
    ld1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x11], #64
    fmul    v24.4s, v24.4s, v13.4s   // dBx
    fmul    v25.4s, v25.4s, v13.4s
    fmul    v26.4s, v26.4s, v13.4s
    fmul    v27.4s, v27.4s, v13.4s
    fmul    v20.4s, v20.4s, v11.4s   // state * dA
    fmul    v21.4s, v21.4s, v11.4s
    fmul    v22.4s, v22.4s, v11.4s
    fmul    v23.4s, v23.4s, v11.4s
    fadd    v20.4s, v20.4s, v24.4s
    fadd    v21.4s, v21.4s, v25.4s
    fadd    v22.4s, v22.4s, v26.4s
    fadd    v23.4s, v23.4s, v27.4s
    st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x12], #64
    fmla    v16.4s, v20.4s, v28.4s   // y += state * C
    fmla    v17.4s, v21.4s, v29.4s
    fmla    v18.4s, v22.4s, v30.4s
    fmla    v19.4s, v23.4s, v31.4s
    subs    x13, x13, #1
    b.ne    3b
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fmul    s0, s12, s10             // + x * D
    fadd    s16, s16, s0
    str     s16, [x7, x8, lsl #2]
    add     x6, x6, #(M_NS*4)
    add     x8, x8, #1
    cmp     x8, #M_HD
    b.lt    2b
    add     x27, x27, #1
    cmp     x27, #M_HPG
    b.lt    .Lhead

    // v = y * silu(z); r = 1/sqrt(mean(v^2) + 1e-5); out = w * (v * r)
    mov     x0, #M_GDI
    mul     x24, x19, x0             // first channel
    ADDR    x25, act_in
    add     x25, x25, x24, lsl #2    // z
    add     x26, sp, #512            // y -> v
    movi    v14.16b, #0              // sum of squares (s14)
    mov     x27, #0
4:  ldr     s0, [x25, x27, lsl #2]
    bl      _silu
    ldr     s1, [x26, x27, lsl #2]
    fmul    s0, s1, s0
    str     s0, [x26, x27, lsl #2]
    fmadd   s14, s0, s0, s14
    add     x27, x27, #1
    cmp     x27, #M_GDI
    b.lt    4b
    mov     w0, #M_GDI
    ucvtf   s1, w0
    fdiv    s0, s14, s1
    FCONST  s1, 0x3727c5ac           // 1e-5
    fadd    s0, s0, s1
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    dup     v17.4s, v0.s[0]
    ADDR    x0, act_y
    add     x0, x0, x24, lsl #2
    add     x2, x23, x24, lsl #1     // weight
    mov     x1, x26
    mov     x3, #M_GDI
5:  ld1     {v2.4s, v3.4s}, [x1], #32
    ld1     {v4.8h}, [x2], #16
    shll    v5.4s, v4.4h, #16
    shll2   v6.4s, v4.8h, #16
    fmul    v2.4s, v2.4s, v17.4s
    fmul    v3.4s, v3.4s, v17.4s
    fmul    v2.4s, v5.4s, v2.4s
    fmul    v3.4s, v6.4s, v3.4s
    st1     {v2.4s, v3.4s}, [x0], #32
    subs    x3, x3, #8
    b.ne    5b

    add     sp, sp, #4096
    add     sp, sp, #(512 + M_GDI*4 - 4096)
    ldp     d14, d15, [sp, #144]
    ldp     d12, d13, [sp, #128]
    ldp     d10, d11, [sp, #112]
    ldp     d8, d9, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret

// conv_range(x0 = first channel c, x1 = count) with x20 = _mpar block,
// x21 = conv state. out[c] = silu(b + w0 s0 + w1 s1 + w2 s2 + w3 in), then the
// state shifts in `in` (the xBC part of in_proj). Writes act_xbc[c].
conv_range:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    add     x22, x0, x1              // end
    mov     x23, x20
    mov     x24, x21
1:  mov     x0, #12
    madd    x2, x19, x0, x24         // state of c: 3 floats
    add     x3, x23, #MP_CW
    add     x3, x3, x19, lsl #4      // 4 weights
    MOV32   x4, MP_CB
    add     x4, x23, x4
    ldr     s4, [x4, x19, lsl #2]    // bias
    ADDR    x5, act_in
    add     x5, x5, #(M_DI*4) & 0xfff
    add     x5, x5, #(M_DI*4) & 0xfff000
    ldr     s3, [x5, x19, lsl #2]    // in
    ldp     s0, s1, [x2]
    ldr     s2, [x2, #8]
    ldp     s5, s6, [x3]
    ldp     s7, s16, [x3, #8]
    fmul    s17, s0, s5
    fmadd   s17, s1, s6, s17
    fmadd   s17, s2, s7, s17
    fmadd   s17, s3, s16, s17
    fadd    s0, s17, s4
    stp     s1, s2, [x2]
    str     s3, [x2, #8]
    bl      _silu
    ADDR    x5, act_xbc
    str     s0, [x5, x19, lsl #2]
    add     x19, x19, #1
    cmp     x19, x22
    b.lt    1b
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// attention_head(x0 = slot K cache, x1 = slot V cache, x2 = T, x3 = head)
// One of the 40 query heads (128 dims) over positions 0..T-1, against kv head
// head/5. Reads q from act_in, writes the head's 128 outputs to act_y.
.globl _attention_head
_attention_head:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x4, #(N_HEAD / N_KV)
    udiv    x4, x3, x4               // kv head
    add     x19, x0, x4, lsl #21     // its keys: N_CTX rows of 512 bytes
    add     x20, x1, x4, lsl #21     // its values
    mov     x21, x2                  // T
    mov     x22, x3                  // head
    ADDR    x23, act_in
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
    ADDR    x23, act_y
    add     x23, x23, x22, lsl #9
    mov     x10, #0                  // byte offset of the half
3:  .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi    v\r\().16b, #0
    .endr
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

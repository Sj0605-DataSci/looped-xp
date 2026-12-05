// Math kernels: bf16 matvec, RMSNorm, softmax, SiLU, expf, sin/cos, RoPE.
// No libm. exp() is range reduction + a degree-6 polynomial; sin/cos are
// computed in double precision and rounded to fp32.
.include "macros.inc"

.text
.p2align 2

// matvec(x0 out, x1 x, x2 W, x3 unused, x4 nout, x5 nin)
// out[i] = sum_j W[i][j] * x[j]. W is bf16 in tiles of 64 outputs,
// [nout/64][nin][64] (src/load.s builds them). bf16 -> fp32 is exact: the
// 16 bits go to the top half of the word (shll #16). Products and sums are
// fp32. The 64 sums of a tile stay in v0-v15; one load of x brings 4 inputs.
// nout must be a multiple of 64, nin a multiple of 4.
.globl _matvec
_matvec:
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
1:  mov     x6, x1
    mov     x7, x5
    movi    v0.16b, #0
    movi    v1.16b, #0
    movi    v2.16b, #0
    movi    v3.16b, #0
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v6.16b, #0
    movi    v7.16b, #0
    movi    v8.16b, #0
    movi    v9.16b, #0
    movi    v10.16b, #0
    movi    v11.16b, #0
    movi    v12.16b, #0
    movi    v13.16b, #0
    movi    v14.16b, #0
    movi    v15.16b, #0
2:  ld1     {v16.4s}, [x6], #16      // x[i..i+3]
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x2], #64
    shll    v17.4s, v24.4h, #16
    shll2   v18.4s, v24.8h, #16
    shll    v19.4s, v25.4h, #16
    shll2   v20.4s, v25.8h, #16
    shll    v21.4s, v26.4h, #16
    shll2   v22.4s, v26.8h, #16
    shll    v23.4s, v27.4h, #16
    shll2   v28.4s, v27.8h, #16
    fmla    v0.4s, v17.4s, v16.s[0]
    fmla    v1.4s, v18.4s, v16.s[0]
    fmla    v2.4s, v19.4s, v16.s[0]
    fmla    v3.4s, v20.4s, v16.s[0]
    fmla    v4.4s, v21.4s, v16.s[0]
    fmla    v5.4s, v22.4s, v16.s[0]
    fmla    v6.4s, v23.4s, v16.s[0]
    fmla    v7.4s, v28.4s, v16.s[0]
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x2], #64
    shll    v17.4s, v24.4h, #16
    shll2   v18.4s, v24.8h, #16
    shll    v19.4s, v25.4h, #16
    shll2   v20.4s, v25.8h, #16
    shll    v21.4s, v26.4h, #16
    shll2   v22.4s, v26.8h, #16
    shll    v23.4s, v27.4h, #16
    shll2   v28.4s, v27.8h, #16
    fmla    v8.4s, v17.4s, v16.s[0]
    fmla    v9.4s, v18.4s, v16.s[0]
    fmla    v10.4s, v19.4s, v16.s[0]
    fmla    v11.4s, v20.4s, v16.s[0]
    fmla    v12.4s, v21.4s, v16.s[0]
    fmla    v13.4s, v22.4s, v16.s[0]
    fmla    v14.4s, v23.4s, v16.s[0]
    fmla    v15.4s, v28.4s, v16.s[0]
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x2], #64
    shll    v17.4s, v24.4h, #16
    shll2   v18.4s, v24.8h, #16
    shll    v19.4s, v25.4h, #16
    shll2   v20.4s, v25.8h, #16
    shll    v21.4s, v26.4h, #16
    shll2   v22.4s, v26.8h, #16
    shll    v23.4s, v27.4h, #16
    shll2   v28.4s, v27.8h, #16
    fmla    v0.4s, v17.4s, v16.s[1]
    fmla    v1.4s, v18.4s, v16.s[1]
    fmla    v2.4s, v19.4s, v16.s[1]
    fmla    v3.4s, v20.4s, v16.s[1]
    fmla    v4.4s, v21.4s, v16.s[1]
    fmla    v5.4s, v22.4s, v16.s[1]
    fmla    v6.4s, v23.4s, v16.s[1]
    fmla    v7.4s, v28.4s, v16.s[1]
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x2], #64
    shll    v17.4s, v24.4h, #16
    shll2   v18.4s, v24.8h, #16
    shll    v19.4s, v25.4h, #16
    shll2   v20.4s, v25.8h, #16
    shll    v21.4s, v26.4h, #16
    shll2   v22.4s, v26.8h, #16
    shll    v23.4s, v27.4h, #16
    shll2   v28.4s, v27.8h, #16
    fmla    v8.4s, v17.4s, v16.s[1]
    fmla    v9.4s, v18.4s, v16.s[1]
    fmla    v10.4s, v19.4s, v16.s[1]
    fmla    v11.4s, v20.4s, v16.s[1]
    fmla    v12.4s, v21.4s, v16.s[1]
    fmla    v13.4s, v22.4s, v16.s[1]
    fmla    v14.4s, v23.4s, v16.s[1]
    fmla    v15.4s, v28.4s, v16.s[1]
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x2], #64
    shll    v17.4s, v24.4h, #16
    shll2   v18.4s, v24.8h, #16
    shll    v19.4s, v25.4h, #16
    shll2   v20.4s, v25.8h, #16
    shll    v21.4s, v26.4h, #16
    shll2   v22.4s, v26.8h, #16
    shll    v23.4s, v27.4h, #16
    shll2   v28.4s, v27.8h, #16
    fmla    v0.4s, v17.4s, v16.s[2]
    fmla    v1.4s, v18.4s, v16.s[2]
    fmla    v2.4s, v19.4s, v16.s[2]
    fmla    v3.4s, v20.4s, v16.s[2]
    fmla    v4.4s, v21.4s, v16.s[2]
    fmla    v5.4s, v22.4s, v16.s[2]
    fmla    v6.4s, v23.4s, v16.s[2]
    fmla    v7.4s, v28.4s, v16.s[2]
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x2], #64
    shll    v17.4s, v24.4h, #16
    shll2   v18.4s, v24.8h, #16
    shll    v19.4s, v25.4h, #16
    shll2   v20.4s, v25.8h, #16
    shll    v21.4s, v26.4h, #16
    shll2   v22.4s, v26.8h, #16
    shll    v23.4s, v27.4h, #16
    shll2   v28.4s, v27.8h, #16
    fmla    v8.4s, v17.4s, v16.s[2]
    fmla    v9.4s, v18.4s, v16.s[2]
    fmla    v10.4s, v19.4s, v16.s[2]
    fmla    v11.4s, v20.4s, v16.s[2]
    fmla    v12.4s, v21.4s, v16.s[2]
    fmla    v13.4s, v22.4s, v16.s[2]
    fmla    v14.4s, v23.4s, v16.s[2]
    fmla    v15.4s, v28.4s, v16.s[2]
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x2], #64
    shll    v17.4s, v24.4h, #16
    shll2   v18.4s, v24.8h, #16
    shll    v19.4s, v25.4h, #16
    shll2   v20.4s, v25.8h, #16
    shll    v21.4s, v26.4h, #16
    shll2   v22.4s, v26.8h, #16
    shll    v23.4s, v27.4h, #16
    shll2   v28.4s, v27.8h, #16
    fmla    v0.4s, v17.4s, v16.s[3]
    fmla    v1.4s, v18.4s, v16.s[3]
    fmla    v2.4s, v19.4s, v16.s[3]
    fmla    v3.4s, v20.4s, v16.s[3]
    fmla    v4.4s, v21.4s, v16.s[3]
    fmla    v5.4s, v22.4s, v16.s[3]
    fmla    v6.4s, v23.4s, v16.s[3]
    fmla    v7.4s, v28.4s, v16.s[3]
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x2], #64
    shll    v17.4s, v24.4h, #16
    shll2   v18.4s, v24.8h, #16
    shll    v19.4s, v25.4h, #16
    shll2   v20.4s, v25.8h, #16
    shll    v21.4s, v26.4h, #16
    shll2   v22.4s, v26.8h, #16
    shll    v23.4s, v27.4h, #16
    shll2   v28.4s, v27.8h, #16
    fmla    v8.4s, v17.4s, v16.s[3]
    fmla    v9.4s, v18.4s, v16.s[3]
    fmla    v10.4s, v19.4s, v16.s[3]
    fmla    v11.4s, v20.4s, v16.s[3]
    fmla    v12.4s, v21.4s, v16.s[3]
    fmla    v13.4s, v22.4s, v16.s[3]
    fmla    v14.4s, v23.4s, v16.s[3]
    fmla    v15.4s, v28.4s, v16.s[3]
    subs    x7, x7, #4
    b.ne    2b
    st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
    st1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
    st1     {v8.4s, v9.4s, v10.4s, v11.4s}, [x0], #64
    st1     {v12.4s, v13.4s, v14.4s, v15.4s}, [x0], #64
    subs    x4, x4, #64
    b.ne    1b
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    ldp     d8, d9, [sp], #64
    ret

// bf16_row(x0 dst fp32, x1 src bf16, x2 n): widen. n a multiple of 8. Leaf.
.globl _bf16_row
_bf16_row:
1:  ld1     {v0.8h}, [x1], #16
    shll    v1.4s, v0.4h, #16
    shll2   v2.4s, v0.8h, #16
    st1     {v1.4s, v2.4s}, [x0], #32
    subs    x2, x2, #8
    b.ne    1b
    ret

// rmsnorm(x0 out, x1 x, x2 weight bf16, x3 n), eps = 1e-6. out may equal x.
// As HF Qwen3RMSNorm: out = w * (x * (1 / sqrt(mean(x^2) + eps))). n a
// multiple of 8. Leaf.
.globl _rmsnorm
_rmsnorm:
    movi    v0.16b, #0
    movi    v1.16b, #0
    mov     x4, x1
    mov     x5, x3
1:  ld1     {v2.4s, v3.4s}, [x4], #32
    fmla    v0.4s, v2.4s, v2.4s
    fmla    v1.4s, v3.4s, v3.4s
    subs    x5, x5, #8
    b.ne    1b
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ucvtf   s5, w3
    fdiv    s0, s0, s5              // mean of squares
    FCONST  s1, 0x358637bd          // 1e-6
    fadd    s0, s0, s1
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0              // rsqrt
    dup     v17.4s, v0.s[0]
    mov     x5, x3
2:  ld1     {v2.4s, v3.4s}, [x1], #32
    ld1     {v4.8h}, [x2], #16
    shll    v5.4s, v4.4h, #16
    shll2   v6.4s, v4.8h, #16
    fmul    v2.4s, v2.4s, v17.4s
    fmul    v3.4s, v3.4s, v17.4s
    fmul    v2.4s, v2.4s, v5.4s
    fmul    v3.4s, v3.4s, v6.4s
    st1     {v2.4s, v3.4s}, [x0], #32
    subs    x5, x5, #8
    b.ne    2b
    ret

// s0 = exp(s0). Leaf. Clobbers s1, s2, w9, w10.
.globl _expf
_expf:
    FCONST  s1, 0x42b00000          // 88.0
    fminnm  s0, s0, s1
    FCONST  s1, 0xc2ae0000          // -87.0
    fmaxnm  s0, s0, s1
    FCONST  s1, 0x3fb8aa3b          // log2(e)
    fmul    s1, s0, s1
    frintn  s1, s1                  // k = round(x / ln2)
    fcvtzs  w10, s1
    FCONST  s2, 0x3f317200          // ln2 high part
    fmsub   s0, s1, s2, s0          // r = x - k*ln2_hi
    FCONST  s2, 0x35bfbe8e          // ln2 low part
    fmsub   s0, s1, s2, s0          //   - k*ln2_lo, |r| <= ln2/2
    FCONST  s1, 0x3ab60b61          // 1/720
    FCONST  s2, 0x3c088889          // 1/120
    fmadd   s1, s1, s0, s2
    FCONST  s2, 0x3d2aaaab          // 1/24
    fmadd   s1, s1, s0, s2
    FCONST  s2, 0x3e2aaaab          // 1/6
    fmadd   s1, s1, s0, s2
    fmov    s2, #0.5
    fmadd   s1, s1, s0, s2
    fmov    s2, #1.0
    fmadd   s1, s1, s0, s2
    fmadd   s1, s1, s0, s2          // p(r) ~= e^r
    add     w10, w10, #127
    lsl     w10, w10, #23
    fmov    s2, w10                 // 2^k built from raw exponent bits
    fmul    s0, s1, s2
    ret

// softmax(x0 x, x1 n), in place.
.globl _softmax
_softmax:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     d8, d9, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    ldr     s8, [x0]                // max
    mov     x2, #1
1:  cmp     x2, x20
    b.ge    2f
    ldr     s0, [x19, x2, lsl #2]
    fmax    s8, s8, s0
    add     x2, x2, #1
    b       1b
2:  movi    v9.16b, #0              // sum
    mov     x2, #0
3:  ldr     s0, [x19, x2, lsl #2]
    fsub    s0, s0, s8
    bl      _expf
    str     s0, [x19, x2, lsl #2]
    fadd    s9, s9, s0
    add     x2, x2, #1
    cmp     x2, x20
    b.lt    3b
    mov     x2, #0
4:  ldr     s0, [x19, x2, lsl #2]
    fdiv    s0, s0, s9              // as torch: exp / sum
    str     s0, [x19, x2, lsl #2]
    add     x2, x2, #1
    cmp     x2, x20
    b.lt    4b
    ldp     d8, d9, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// silu_mul(x0 out, x1 gu): out[i] = silu(gu[i]) * gu[N_FF + i], i < N_FF.
// silu(g) = g / (1 + exp(-g)).
.globl _silu_mul
_silu_mul:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     d8, [sp, #-16]!
    mov     x19, x0
    mov     x20, x1
    mov     x21, #N_FF
1:  ldr     s8, [x20]
    fneg    s0, s8
    bl      _expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s0, s8, s0
    ldr     s1, [x20, #(N_FF*4)]
    fmul    s0, s0, s1
    str     s0, [x19], #4
    add     x20, x20, #4
    subs    x21, x21, #1
    b.ne    1b
    ldr     d8, [sp], #16
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// vec_add(x0 dst, x1 src), dst += src, n = N_EMBD
.globl _vec_add
_vec_add:
    mov     x2, #N_EMBD
1:  ld1     {v0.4s, v1.4s}, [x0]
    ld1     {v2.4s, v3.4s}, [x1], #32
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    st1     {v0.4s, v1.4s}, [x0], #32
    subs    x2, x2, #8
    b.ne    1b
    ret

// sincos(d0 = angle, 0 <= a < 2^13) -> d0 = sin, d1 = cos (double). Leaf.
// k = round(a / (pi/2)), r = a - k*pi/2 in three parts (Cody-Waite), then
// Taylor series on |r| <= pi/4 and the quadrant k mod 4.
// Clobbers d2-d7, x9, x10.
.globl _sincos
_sincos:
    ADDR    x9, sc_consts
    ldp     d2, d3, [x9]            // 2/pi, pi/2 hi
    fmul    d4, d0, d2
    frintn  d4, d4                  // k
    fcvtzs  x10, d4
    fmsub   d0, d4, d3, d0
    ldp     d2, d3, [x9, #16]       // pi/2 mid, lo
    fmsub   d0, d4, d2, d0
    fmsub   d0, d4, d3, d0          // r
    fmul    d5, d0, d0              // r^2
    // sin: r * (1 + r2*(s1 + r2*(s2 + ...)))
    add     x9, x9, #32
    ldr     d6, [x9, #56]           // s8 = 1/17! (sin terms s1..s8 at 0..56)
    mov     x11, #48
1:  ldr     d7, [x9, x11]
    fmadd   d6, d6, d5, d7
    subs    x11, x11, #8
    b.ge    1b
    fmov    d7, #1.0
    fmadd   d6, d6, d5, d7
    fmul    d6, d6, d0              // sin r
    add     x9, x9, #64
    ldr     d1, [x9, #56]           // cos terms c1..c8 at 0..56
    mov     x11, #48
2:  ldr     d7, [x9, x11]
    fmadd   d1, d1, d5, d7
    subs    x11, x11, #8
    b.ge    2b
    fmov    d7, #1.0
    fmadd   d1, d1, d5, d7          // cos r
    and     x10, x10, #3
    cmp     x10, #1
    b.eq    3f
    cmp     x10, #2
    b.eq    4f
    cmp     x10, #3
    b.eq    5f
    fmov    d0, d6                  // q0: sin r, cos r
    ret
3:  fmov    d0, d1                  // q1: cos r, -sin r
    fneg    d1, d6
    ret
4:  fneg    d0, d6                  // q2: -sin r, -cos r
    fneg    d1, d1
    ret
5:  fneg    d0, d1                  // q3: -cos r, sin r
    fmov    d1, d6
    ret

// rope_tables(w0 = pos): rope_cos/rope_sin[i] = cos/sin(fp32(pos * inv_freq[i])),
// i < 64, as HF computes them (fp32 angle, then cos/sin, rounded to fp32).
.globl _rope_tables
_rope_tables:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    ucvtf   s16, w0
    ADDR    x19, inv_freq
    ADDR    x20, rope_cos
    ADDR    x21, rope_sin
    mov     x22, #0
1:  ldr     s0, [x19, x22, lsl #2]
    fmul    s0, s0, s16             // fp32 angle
    fcvt    d0, s0
    bl      _sincos
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x21, x22, lsl #2]
    str     s1, [x20, x22, lsl #2]
    add     x22, x22, #1
    cmp     x22, #64
    b.lt    1b
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// rope(x0 = vectors, x1 = number of heads): rotate each 128-dim head in
// place with rope_cos/rope_sin. rotate_half pairs i with i + 64:
// a' = a*c - b*s, b' = b*c + a*s (two products, then one add, as torch). Leaf.
.globl _rope
_rope:
    ADDR    x2, rope_cos
    ADDR    x3, rope_sin
1:  mov     x4, #0
2:  add     x5, x0, x4
    ldr     q0, [x5]                // a = x[i..i+3]
    ldr     q1, [x5, #256]          // b = x[i+64..]
    ldr     q2, [x2, x4]            // c
    ldr     q3, [x3, x4]            // s
    fmul    v4.4s, v0.4s, v2.4s
    fmul    v5.4s, v1.4s, v3.4s
    fsub    v4.4s, v4.4s, v5.4s
    fmul    v6.4s, v1.4s, v2.4s
    fmul    v7.4s, v0.4s, v3.4s
    fadd    v6.4s, v6.4s, v7.4s
    str     q4, [x5]
    str     q6, [x5, #256]
    add     x4, x4, #16
    cmp     x4, #256
    b.lt    2b
    add     x0, x0, #HEADB
    subs    x1, x1, #1
    b.ne    1b
    ret

.section .rodata
.p2align 4
sc_consts:
    .double 0.63661977236758134308  // 2/pi
    .double 1.5707963267341256      // pi/2 = hi + mid + lo (hi has 33 bits)
    .double 6.077100506303966e-11
    .double 2.0222662487959506e-21
    // sin: 1 + s1 r^2 + ... + s8 r^16
    .double -1.6666666666666666e-01, 8.3333333333333332e-03, -1.9841269841269841e-04
    .double 2.7557319223985893e-06, -2.5052108385441720e-08, 1.6059043836821613e-10
    .double -7.6471637318198164e-13, 2.8114572543455206e-15
    // cos: 1 + c1 r^2 + ... + c8 r^16
    .double -5.0000000000000000e-01, 4.1666666666666664e-02, -1.3888888888888889e-03
    .double 2.4801587301587302e-05, -2.7557319223985888e-07, 2.0876756987868100e-09
    .double -1.1470745597729725e-11, 4.7794773323873853e-14
// inv_freq[i] = 1 / 1e6^(2i/128): the fp32 values torch computes for
// rope_theta = 1e6, head_dim = 128 (bit patterns, so they match exactly).
inv_freq:
    .word 0x3f800000, 0x3f4e4bad, 0x3f263de0, 0x3f05f6ef, 0x3ed7e89b, 0x3eadfcff, 0x3e8c3504, 0x3e61f835
    .word 0x3e361887, 0x3e12bd91, 0x3dec7fd6, 0x3dbe94c6, 0x3d99940d, 0x3d778513, 0x3d47763f, 0x3d20bc1d
    .word 0x3d0186e3, 0x3cd0c1a8, 0x3ca8398b, 0x3c879008, 0x3c5a7bf2, 0x3c301052, 0x3c0de12d, 0x3be4aa46
    .word 0x3bb8449c, 0x3b947dae, 0x3b6f520e, 0x3b40dac5, 0x3b1b690d, 0x3afa78f0, 0x3ac9d75c, 0x3aa2a6f7
    .word 0x3a83126f, 0x3a533f28, 0x3a2a3b44, 0x3a092e02, 0x39dd1725, 0x39b229fb, 0x398f9272, 0x39676492
    .word 0x393a7753, 0x39164324, 0x38f22ce2, 0x38c327b5, 0x389d43a4, 0x387d75d4, 0x384c3fbe, 0x382497ab
    .word 0x3804a2b2, 0x37d5c441, 0x37ac431d, 0x378ad0ed, 0x375fba4f, 0x37344a0e, 0x371148e3, 0x36ea2732
    .word 0x36bcb0c1, 0x36980e02, 0x36751070, 0x36457bab, 0x361f23e4, 0x36003dec, 0x35ceaf79, 0x35a68e4c

.section .bss,"aw",@nobits
.balign 16
rope_cos: .skip 64*4
rope_sin: .skip 64*4

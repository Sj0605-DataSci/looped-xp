// Math kernels: bf16 and int8 matvec, RMSNorm, softmax, expf, softplus, relu2.
// No libm. exp() is range reduction + a degree-6 polynomial; log (for
// softplus) is computed in double precision and rounded to fp32.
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

// rmsnorm(x0 out, x1 x, x2 weight bf16, x3 n), eps = 1e-5. out may equal x.
// As HF NemotronHRMSNorm: out = w * (x * (1 / sqrt(mean(x^2) + eps))). n a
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
    FCONST  s1, 0x3727c5ac          // 1e-5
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


// mv: _matvec or, with -q8, _matvec_q8 (same arguments)
.globl _mv
_mv:
    ADDR    x9, _q8
    ldr     x9, [x9]
    cbnz    x9, _matvec_q8
    b       _matvec

// matvec_q8(x0 out, x1 x, x2 W, x3 unused, x4 nout, x5 nin)
// W in int8 tiles: [nin][64] int8, then 64 fp32 row scales; tile = 64*nin + 256
// bytes. int8 -> fp32 is exact (sxtl, sxtl, scvtf); sums are fp32, and each
// output is multiplied by its row scale at the end.
.macro Q8GROUP q, a0, a1, a2, a3
    sxtl    v28.8h, \q\().8b
    sxtl2   v29.8h, \q\().16b
    sxtl    v17.4s, v28.4h
    sxtl2   v18.4s, v28.8h
    sxtl    v19.4s, v29.4h
    sxtl2   v20.4s, v29.8h
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    scvtf   v20.4s, v20.4s
    fmla    \a0\().4s, v17.4s, v16.s[0]
    fmla    \a1\().4s, v18.4s, v16.s[0]
    fmla    \a2\().4s, v19.4s, v16.s[0]
    fmla    \a3\().4s, v20.4s, v16.s[0]
.endm
.globl _matvec_q8
_matvec_q8:
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
1:  mov     x6, x1
    mov     x7, x5
    .irp r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    movi    v\r\().16b, #0
    .endr
2:  ldr     s16, [x6], #4
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x2], #64
    Q8GROUP v24, v0, v1, v2, v3
    Q8GROUP v25, v4, v5, v6, v7
    Q8GROUP v26, v8, v9, v10, v11
    Q8GROUP v27, v12, v13, v14, v15
    subs    x7, x7, #1
    b.ne    2b
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x2], #64
    fmul    v0.4s, v0.4s, v16.4s
    fmul    v1.4s, v1.4s, v17.4s
    fmul    v2.4s, v2.4s, v18.4s
    fmul    v3.4s, v3.4s, v19.4s
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x2], #64
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v17.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v19.4s
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x2], #64
    fmul    v8.4s, v8.4s, v16.4s
    fmul    v9.4s, v9.4s, v17.4s
    fmul    v10.4s, v10.4s, v18.4s
    fmul    v11.4s, v11.4s, v19.4s
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x2], #64
    fmul    v12.4s, v12.4s, v16.4s
    fmul    v13.4s, v13.4s, v17.4s
    fmul    v14.4s, v14.4s, v18.4s
    fmul    v15.4s, v15.4s, v19.4s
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

// relu2(x0 x, x1 n): x = relu(x)^2 in place (mlp_hidden_act "relu2"). n % 4 == 0. Leaf.
.globl _relu2
_relu2:
    movi    v1.16b, #0
1:  ldr     q0, [x0]
    fmax    v0.4s, v0.4s, v1.4s
    fmul    v0.4s, v0.4s, v0.4s
    str     q0, [x0], #16
    subs    x1, x1, #4
    b.ne    1b
    ret

// s0 = silu(s0) = x / (1 + exp(-x)). Clobbers s1, s2, w9, w10, d16.
.globl _silu
_silu:
    str     x30, [sp, #-16]!
    fmov    s16, s0
    fneg    s0, s0
    bl      _expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s0, s16, s0
    ldr     x30, [sp], #16
    ret

// s0 = softplus(s0) as torch (beta 1, threshold 20): x > 20 ? x : log1p(exp(x)).
// The log is done in double: u = 1 + e, u = 2^k m, s = (m-1)/(m+1),
// log m = 2s(1 + s^2/3 + ... + s^18/19). Clobbers d1-d7, x9-x11.
.globl _softplus
_softplus:
    FCONST  s1, 0x41a00000           // 20.0
    fcmp    s0, s1
    b.gt    9f
    str     x30, [sp, #-16]!
    bl      _expf
    ldr     x30, [sp], #16
    fcvt    d0, s0                   // e
    ADDR    x9, sp_consts
    ldr     d1, [x9]                 // 1e-6: below it log1p(e) = e - e^2/2
    fcmp    d0, d1
    b.ge    1f
    fmul    d1, d0, d0
    fmov    d2, #0.5
    fmsub   d0, d1, d2, d0
    fcvt    s0, d0
    ret
1:  fmov    d1, #1.0
    fadd    d0, d0, d1               // u
    fmov    x10, d0
    lsr     x11, x10, #52
    sub     x11, x11, #1023          // k
    and     x10, x10, #0x000fffffffffffff
    orr     x10, x10, #0x3ff0000000000000
    fmov    d2, x10                  // m in [1, 2)
    ldr     d3, [x9, #8]             // sqrt(2)
    fcmp    d2, d3
    b.le    2f
    fmov    d3, #0.5
    fmul    d2, d2, d3
    add     x11, x11, #1
2:  fsub    d3, d2, d1
    fadd    d4, d2, d1
    fdiv    d3, d3, d4               // s
    fmul    d4, d3, d3               // s^2
    ldr     d5, [x9, #16]            // 1/19
    add     x10, x9, #24
    mov     x9, #9
3:  ldr     d6, [x10], #8
    fmadd   d5, d5, d4, d6
    subs    x9, x9, #1
    b.ne    3b                       // ... + 1/3, then + 1
    fadd    d3, d3, d3
    fmul    d5, d5, d3               // log m
    scvtf   d6, x11
    ADDR    x9, sp_consts
    ldr     d7, [x9, #96]            // ln 2
    fmadd   d0, d6, d7, d5
    fcvt    s0, d0
9:  ret

.section .rodata
.p2align 3
sp_consts:
    .double 1e-6, 1.4142135623730951
    .double 0.05263157894736842      // 1/19
    .double 0.058823529411764705, 0.06666666666666667, 0.07692307692307693
    .double 0.09090909090909091, 0.1111111111111111, 0.14285714285714285
    .double 0.2, 0.3333333333333333, 1.0
    .double 0.6931471805599453       // ln 2 (offset 96)

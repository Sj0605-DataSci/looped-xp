// nemotron.s: NVIDIA-Nemotron-Nano-9B-v2-Base inference in AArch64 assembly, Linux.
// No libc: all I/O is raw Linux syscalls (svc #0), timing reads the ARM
// generic timer directly, and exp/log/sampling are written here.
//
// usage: nemotron [-n tokens] [-t temperature] [-j processes] [-p] [--loop] [-q8] [-i] "ids"
//   -n  tokens to generate (default 64)
//   -t  sampling temperature, 0 = greedy (default 0.8)
//   -j  processes working on each job (default 1, at most the cores)
//   -p  pin process k to core_order[k] (X925 cores 5-9,15-19 first)
//   --loop  arm `early`: blocks 11..18 run twice, damped (alpha 0.5)
//   -q8 int8 weights, one fp32 scale per output row (quantized at load)
//   -i  the prompt is token ids ("1,785,6722" or "1 785 6722"); this is the only
//       input mode (text <-> ids is done by the Python wrapper nemotron.py).
//       Output line 1 is the prompt ids, line 2 the generated ids.
.include "macros.inc"

.text
.p2align 2

.globl _start
_start:                              // ELF entry: argc at [sp], argv after it
    ldr     x0, [sp]
    add     x1, sp, #8
    b       _main

_main:
    mov     x19, x0                  // argc
    mov     x20, x1                  // argv
    bl      _shm_init                // activations shared with the workers
    bl      ncpu
    ADDR    x1, ncpus
    str     x0, [x1]
    mov     x0, #1
    ADDR    x1, njobs
    str     x0, [x1]
    mov     x21, #64                 // tokens to generate
    FCONST  s8, 0x3f4ccccd           // temperature 0.8
    mov     x23, #0                  // prompt
    mov     x24, #1
.Largs:
    cmp     x24, x19
    b.ge    .Largs_done
    ldr     x0, [x20, x24, lsl #3]
    ldrb    w1, [x0]
    cmp     w1, #'-'
    b.ne    .Lprompt
    ldrb    w1, [x0, #1]
    ldrb    w2, [x0, #2]
    cmp     w1, #'-'                 // --loop
    b.eq    .Lflag_loop
    cmp     w1, #'q'                 // -q8
    b.eq    .Lflag_q8
    cbnz    w2, .Lusage
    cmp     w1, #'i'
    b.eq    .Lnext
    cmp     w1, #'p'
    b.eq    .Lflag_p
    add     x24, x24, #1
    cmp     x24, x19
    b.ge    .Lusage
    ldr     x0, [x20, x24, lsl #3]
    cmp     w1, #'n'
    b.eq    .Lflag_n
    cmp     w1, #'t'
    b.eq    .Lflag_t
    cmp     w1, #'j'
    b.eq    .Lflag_j
    b       .Lusage
.Lflag_loop:
    ADDR    x1, _loop_on
    mov     x2, #1
    str     x2, [x1]
    b       .Lnext
.Lflag_q8:
    ADDR    x1, _q8
    mov     x2, #1
    str     x2, [x1]
    b       .Lnext
.Lflag_p:
    ADDR    x1, _pin_on
    mov     x2, #1
    str     x2, [x1]
    b       .Lnext
.Lflag_n:
    bl      parse_uint
    mov     x21, x0
    b       .Lnext
.Lflag_t:
    bl      parse_float
    fmov    s8, s0
    b       .Lnext
.Lflag_j:
    bl      parse_uint
    ADDR    x1, njobs
    str     x0, [x1]
    b       .Lnext
.Lprompt:
    mov     x23, x0
.Lnext:
    add     x24, x24, #1
    b       .Largs
.Largs_done:
    cbz     x23, .Lusage
    cbz     x21, .Lusage

    // the original Hugging Face shards, read as they are
    mrs     x27, cntvct_el0
    bl      _load_model
    mrs     x0, cntvct_el0
    sub     x0, x0, x27
    ADDR    x1, load_ticks
    str     x0, [x1]
    mrs     x0, cntvct_el0           // seed the RNG from the hardware timer
    orr     x0, x0, #1
    ADDR    x1, rng_state
    str     x0, [x1]

    mov     x0, x23
    bl      parse_ids
    mov     x25, x0                  // prompt token count
    cbnz    x25, 1f
    ADDR    x1, _tokens              // empty prompt: start from <s> (bos 1)
    mov     w2, #1
    str     w2, [x1]
    mov     x25, #1
1:  mov     x26, #0                  // echo the prompt ids
2:  ADDR    x1, _tokens
    ldr     w1, [x1, x26, lsl #2]
    mov     x0, #1
    bl      print_uint
    bl      print_space
    add     x26, x26, #1
    cmp     x26, x25
    b.lt    2b
    ADDR    x1, s_newline
    mov     x0, #1
    bl      print_str

    // run the prompt through the model
    ADDR    x0, njobs
    ldr     x0, [x0]
    ADDR    x1, ncpus                // never more processes than cores
    ldr     x1, [x1]
    cmp     x0, x1
    csel    x0, x0, x1, lo
    subs    x0, x0, #1               // -j counts main too
    csel    x0, xzr, x0, lt
    bl      _start_workers
    mrs     x0, cntvct_el0
    ADDR    x1, prefill_ticks
    str     x0, [x1]
    mov     x26, #0
5:  ADDR    x1, _tokens
    ldr     w0, [x1, x26, lsl #2]
    mov     w1, w26
    bl      _forward
    add     x26, x26, #1
    cmp     x26, x25
    b.lt    5b
    mrs     x0, cntvct_el0
    ADDR    x1, prefill_ticks
    ldr     x2, [x1]
    sub     x0, x0, x2
    str     x0, [x1]

    // generate
    mrs     x27, cntvct_el0
    mov     x28, #0                  // generated count
.Lgen:
    bl      sample
    mov     w24, w0
    mov     x1, x24
    mov     x0, #1
    bl      print_uint
    bl      print_space
    add     x28, x28, #1
    cmp     x28, x21
    b.ge    .Lgen_done
    cmp     x26, #N_CTX
    b.ge    .Lgen_done
    bl      _check_workers           // a dead worker stops the run
    mov     w0, w24
    mov     w1, w26
    bl      _forward
    add     x26, x26, #1
    b       .Lgen
.Lgen_done:
    mrs     x0, cntvct_el0
    sub     x27, x0, x27             // elapsed ticks
    bl      _stop_workers

    // stats on stderr:
    // [nemotron.s] P prompt + G generated tokens, X tok/s (prefill Y tok/s, load Z s, W MB/token)
    ADDR    x1, s_stats0
    bl      eprint
    mov     x1, x25
    mov     x0, #2
    bl      print_uint
    ADDR    x1, s_stats1
    bl      eprint
    mov     x1, x28
    mov     x0, #2
    bl      print_uint
    ADDR    x1, s_stats2
    bl      eprint
    mov     x0, x28
    mov     x1, x27
    bl      print_rate
    ADDR    x1, s_stats3
    bl      eprint
    mov     x0, x25
    ADDR    x1, prefill_ticks
    ldr     x1, [x1]
    bl      print_rate
    ADDR    x1, s_stats4
    bl      eprint
    mov     x0, #1
    ADDR    x1, load_ticks
    ldr     x1, [x1]
    mrs     x2, cntfrq_el0
    udiv    x1, x1, x2               // whole seconds of load
    mov     x0, #2
    bl      print_uint
    ADDR    x1, s_stats5
    bl      eprint
    ADDR    x1, _tiled_base
    ldr     x1, [x1, #16]
    lsr     x1, x1, #20
    mov     x0, #2
    bl      print_uint
    ADDR    x1, s_stats6
    bl      eprint
    ADDR    x1, _thp_ok
    ldr     x1, [x1]
    ADDR    x2, s_yes
    ADDR    x3, s_no
    cmp     x1, #0
    csel    x1, x2, x3, eq
    bl      eprint
    ADDR    x1, s_stats7
    bl      eprint
    mov     x0, #0
    SYSCALL SYS_EXIT

eprint:
    mov     x0, #2
    b       print_str

// print_rate(x0 = count, x1 = ticks): count / seconds with one decimal, to stderr
print_rate:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mrs     x2, cntfrq_el0
    mul     x0, x0, x2
    mov     x2, #10
    mul     x0, x0, x2
    cmp     x1, #0
    csinc   x1, x1, xzr, ne
    udiv    x19, x0, x1              // rate * 10
    mov     x1, #10
    udiv    x1, x19, x1
    mov     x0, #2
    bl      print_uint
    ADDR    x1, s_dot
    bl      eprint
    mov     x1, #10
    udiv    x2, x19, x1
    msub    x1, x2, x1, x19
    mov     x0, #2
    bl      print_uint
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

.Lusage:
    ADDR    x1, s_usage
    mov     x0, #2
    bl      print_str
    mov     x0, #2
    SYSCALL SYS_EXIT

// parse_ids(x0 = "id,id,..." (any non-digits separate)) -> x0 = count, in _tokens
parse_ids:
    ADDR    x1, _tokens
    mov     x2, #0                   // count
    mov     x6, #10
1:  ldrb    w3, [x0]
    cbz     w3, 4f
    sub     w4, w3, #'0'
    cmp     w4, #9
    b.ls    2f
    add     x0, x0, #1               // separator
    b       1b
2:  mov     x5, #0
3:  ldrb    w3, [x0]
    sub     w4, w3, #'0'
    cmp     w4, #9
    b.hi    5f
    madd    x5, x5, x6, x4
    add     x0, x0, #1
    b       3b
5:  MOV32   x4, N_VOCAB              // out-of-range ids are an error
    cmp     x5, x4
    b.hs    6f
    cmp     x2, #N_CTX
    b.hs    4f
    str     w5, [x1, x2, lsl #2]
    add     x2, x2, #1
    b       1b
4:  mov     x0, x2
    ret
6:  ADDR    x1, s_bad_id
    b       fail

// sample() -> w0 = next token from _logits
sample:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    ADDR    x19, _logits
    MOV32   x20, N_VOCAB
    fcmp    s8, #0.0
    b.gt    2f
    // greedy: argmax (first index of the maximum, as torch.argmax)
    ldr     s0, [x19]
    mov     x0, #0
    mov     x2, #1
1:  ldr     s1, [x19, x2, lsl #2]
    fcmp    s1, s0
    fcsel   s0, s1, s0, gt
    csel    x0, x2, x0, gt
    add     x2, x2, #1
    cmp     x2, x20
    b.lt    1b
    b       5f
    // temperature: p = softmax(logits / T), then draw from p
2:  fmov    s0, #1.0
    fdiv    s0, s0, s8
    mov     x2, #0
3:  ldr     s1, [x19, x2, lsl #2]
    fmul    s1, s1, s0
    str     s1, [x19, x2, lsl #2]
    add     x2, x2, #1
    cmp     x2, x20
    b.lt    3b
    mov     x0, x19
    mov     x1, x20
    bl      _softmax
    // xorshift64*
    ADDR    x3, rng_state
    ldr     x0, [x3]
    eor     x0, x0, x0, lsr #12
    eor     x0, x0, x0, lsl #25
    eor     x0, x0, x0, lsr #27
    str     x0, [x3]
    movz    x1, #0xDD1D
    movk    x1, #0x4F6C, lsl #16
    movk    x1, #0xF491, lsl #32
    movk    x1, #0x2545, lsl #48
    mul     x0, x0, x1
    lsr     x0, x0, #40              // 24 random bits
    ucvtf   s0, w0
    FCONST  s1, 0x33800000           // 2^-24
    fmul    s0, s0, s1               // u in [0, 1)
    movi    v1.16b, #0
    mov     x0, #0
    sub     x3, x20, #1
4:  ldr     s2, [x19, x0, lsl #2]
    fadd    s1, s1, s2
    fcmp    s1, s0
    b.gt    5f
    add     x0, x0, #1
    cmp     x0, x3
    b.lt    4b
5:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ncpu() -> x0 = number of CPUs we may run on (popcount of sched_getaffinity)
ncpu:
    sub     sp, sp, #128
    mov     x0, #0
    mov     x1, #128
    mov     x2, sp
    SYSCALL SYS_SCHED_GETAFFINITY
    mov     x3, #1
    b.cs    3f
    mov     x3, #0
    mov     x4, #0
1:  cmp     x4, x0
    b.hs    2f
    ldrb    w5, [sp, x4]
    fmov    s0, w5
    cnt     v0.8b, v0.8b
    umov    w5, v0.b[0]
    add     x3, x3, x5
    add     x4, x4, #1
    b       1b
2:  cmp     x3, #1
    csinc   x3, x3, xzr, ge
3:  mov     x0, x3
    add     sp, sp, #128
    ret

.globl _map_file
// map_file(x0 = path) -> x0 = read-only mapping, x1 = size
_map_file:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    mov     x1, x0                   // openat(AT_FDCWD, path, O_RDONLY, 0)
    mov     x0, #-100
    mov     x2, #0
    mov     x3, #0
    SYSCALL SYS_OPEN
    b.cs    1f
    mov     x21, x0                  // fd
    mov     x1, #0
    mov     x2, #2                   // SEEK_END -> file size
    SYSCALL SYS_LSEEK
    b.cs    1f
    cbz     x0, 1f                   // empty file
    mov     x20, x0                  // length
    mov     x1, x0
    mov     x0, #0
    mov     x2, #1                   // PROT_READ
    mov     x3, #2                   // MAP_PRIVATE
    mov     x4, x21
    mov     x5, #0
    SYSCALL SYS_MMAP
    b.cs    1f
    mov     x1, x20
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
1:  ADDR    x1, s_nofile
    mov     x0, #2
    bl      print_str
    mov     x1, x19
    mov     x0, #2
    bl      print_str
    ADDR    x1, s_newline
    mov     x0, #2
    bl      print_str
    mov     x0, #1
    SYSCALL SYS_EXIT

// print_str(x0 = fd, x1 = NUL-terminated string)
print_str:
    mov     x2, #0
1:  ldrb    w3, [x1, x2]
    cbz     w3, 2f
    add     x2, x2, #1
    b       1b
2:  SYSCALL SYS_WRITE
    ret

print_space:
    ADDR    x1, s_space
    mov     x0, #1
    b       print_str

// print_uint(x0 = fd, x1 = value)
print_uint:
    sub     sp, sp, #32
    add     x2, sp, #32              // write digits backwards
    mov     x4, #10
1:  udiv    x3, x1, x4
    msub    x5, x3, x4, x1
    add     w5, w5, #'0'
    strb    w5, [x2, #-1]!
    mov     x1, x3
    cbnz    x1, 1b
    mov     x1, x2
    add     x2, sp, #32
    sub     x2, x2, x1
    SYSCALL SYS_WRITE
    add     sp, sp, #32
    ret

// parse_uint(x0 = string) -> x0
parse_uint:
    mov     x1, x0
    mov     x0, #0
    mov     x3, #10
1:  ldrb    w2, [x1], #1
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    2f
    madd    x0, x0, x3, x2
    b       1b
2:  ret

// parse_float(x0 = string like "0.75") -> s0
parse_float:
    movi    v0.16b, #0
    fmov    s1, #10.0
    fmov    s2, #1.0                 // place value after the point
    mov     w4, #0                   // seen '.'
1:  ldrb    w2, [x0], #1
    cmp     w2, #'.'
    b.ne    2f
    mov     w4, #1
    b       1b
2:  sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    4f
    ucvtf   s3, w2
    cbnz    w4, 3f
    fmadd   s0, s0, s1, s3           // integer part: v = v*10 + d
    b       1b
3:  fdiv    s2, s2, s1               // fraction: v += d * 10^-k
    fmadd   s0, s3, s2, s0
    b       1b
4:  ret

.section .rodata
s_nofile:     .asciz "nemotron: cannot load "
s_bad_id:     .asciz "nemotron: token id out of range\n"
s_newline:    .asciz "\n"
s_space:      .asciz " "
s_dot:        .asciz "."
s_stats0:     .asciz "\n[nemotron.s] "
s_stats1:     .asciz " prompt + "
s_stats2:     .asciz " generated tokens, "
s_stats3:     .asciz " tok/s (prefill "
s_stats4:     .asciz " tok/s, load "
s_stats5:     .asciz " s, "
s_stats6:     .asciz " MB of matrices/token, THP hint "
s_stats7:     .asciz ")\n"
s_yes:        .asciz "ok"
s_no:         .asciz "refused"
s_usage:      .asciz "usage: nemotron [-n tokens] [-t temperature] [-j processes] [-p] [--loop] [-q8] -i \"ids\"\n"

.data
.p2align 3
.globl _loop_on
_loop_on:     .quad 0
load_ticks:   .quad 0
prefill_ticks: .quad 0
rng_state:    .quad 0
njobs:        .quad 0
ncpus:        .quad 1

.globl _tokens
.section .bss,"aw",@nobits
.balign 16
_tokens: .skip N_CTX*4

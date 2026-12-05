// Parallel jobs across processes, still with no libc.
//
// After loading, main forks worker processes with the raw clone syscall (as
// fork). The weights are read-only and stay shared copy-on-write. The
// activations, the recurrent states, the KV cache and the job block live in
// one section (.shm) that main remaps MAP_SHARED at startup.
//
// A job is one matvec, one attention block's heads, or one Mamba block's
// conv + SSM + gated norm (one group of 16 heads per claim). Every process
// (main included) claims work with compare-and-swap. A row / head / group
// comes out the same whoever claims it, so the output is bit-identical to the
// single-process run.
//
// Waiting: a worker spins on the job sequence word (with `yield`) for about a
// millisecond, then sleeps in futex(FUTEX_WAIT) on it. main wakes sleepers
// (FUTEX_WAKE) only when the sleeper count is non-zero, so the hot path is
// one store plus one load. With -p every process is pinned to its own core
// (sched_setaffinity), X925 cores first.
.include "macros.inc"

.equ SYS_GETPID,  172
.equ SYS_GETPPID, 173
.equ SYS_FORK,    220                // clone
.equ SYS_WAIT4,   260
.equ SYS_SCHED_YIELD, 124
.equ SPINS,       (1 << 16)          // worker spins before futex sleep
.equ MSPINS,      (1 << 14)          // main spins before sched_yield
.equ CHUNK,       64                 // one tile of 64 outputs (src/load.s)

// job block: one 128-byte line of fields, then counters on their own lines
.equ J_SEQ,   0      // even = stable; main makes it odd while it writes fields
.equ J_OUT,   8
.equ J_X,     16
.equ J_W,     24
.equ J_KIND,  32     // 0 matvec, 1 attention heads, 2 Mamba groups
.equ J_NOUT,  40
.equ J_NIN,   48
.equ J_QUIT,  56
.equ J_NEXT,  128    // (seq << 32) | next row to claim
.equ J_DONE,  256    // rows finished
.equ J_SLEEP, 384    // workers in futex wait

.text
.p2align 2

// shm_init(): remap the __shm section as shared memory. Call first thing.
.globl _shm_init
_shm_init:
    ADDR    x0, shm_start
    ADDR    x1, shm_end
    sub     x1, x1, x0
    mov     x2, #0x3fff
    bic     x1, x1, x2               // whole 16 KB pages, rounded down: the
                                     // section ends in 16 KB of padding
    mov     x2, #3                   // PROT_READ | PROT_WRITE
    mov     x3, #0x31                // MAP_ANONYMOUS | MAP_FIXED | MAP_SHARED
    mov     x4, #-1
    mov     x5, #0
    SYSCALL SYS_MMAP
    b.cc    1f
    ADDR    x0, shm_failed           // private memory: no workers then
    mov     x1, #1
    str     x1, [x0]
1:  ret

// pin(x0 = index): sched_setaffinity(0) to core_order[index], if -p was given
.globl _pin
_pin:
    ADDR    x1, _pin_on
    ldr     x1, [x1]
    cbz     x1, 1f
    and     x0, x0, #31
    ADDR    x1, core_order
    ldrb    w1, [x1, x0]
    mov     x2, #1
    lsl     x2, x2, x1
    sub     sp, sp, #16
    str     x2, [sp]
    mov     x0, #0
    mov     x1, #8
    mov     x2, sp
    SYSCALL SYS_SCHED_SETAFFINITY
    add     sp, sp, #16
1:  ret

// start_workers(x0 = count): fork that many workers. Returns in main only.
.globl _start_workers
_start_workers:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x0, #0
    bl      _pin                     // main: core_order[0]
    ADDR    x1, shm_failed
    ldr     x1, [x1]
    cbnz    x1, 2f
    ADDR    x1, nworkers
    str     x19, [x1]
    SYSCALL SYS_GETPID
    mov     x20, x0                  // our pid: workers exit if it goes away
1:  cbz     x19, 2f
    mov     x0, #17                  // clone(SIGCHLD, 0, 0, 0, 0) == fork()
    mov     x1, #0
    mov     x2, #0
    mov     x3, #0
    mov     x4, #0
    SYSCALL SYS_FORK
    b.cs    3f                       // fork failed: run with fewer workers
    cbz     x0, 4f                   // x0 = 0 in the child
    sub     x19, x19, #1
    b       1b
4:  mov     x0, x19                  // worker k (k = count..1): core_order[k]
    bl      _pin
    b       worker
3:  ADDR    x1, nworkers
    ldr     x0, [x1]
    sub     x0, x0, x19
    str     x0, [x1]
2:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// stop_workers(): tell the workers to exit.
.globl _stop_workers
_stop_workers:
    ADDR    x0, _job
    mov     x1, #1
    str     x1, [x0, #J_QUIT]
    ldr     x1, [x0]
    add     x1, x1, #2
    stlr    x1, [x0]                 // any change wakes them
    b       futex_wake

// futex_wake(): wake every worker sleeping on the sequence word
futex_wake:
    ADDR    x0, _job
    mov     x1, #1                   // FUTEX_WAKE (shared mapping: not private)
    mov     x2, #0x7fffffff
    mov     x3, #0
    SYSCALL SYS_FUTEX
    ret

// worker: never returns. x20 = parent pid.
worker:
    ADDR    x19, _job
    mov     x27, #0                  // last job seen
    mov     x28, #0                  // spins since the last job
.Lw_wait:
    ldar    x0, [x19]
    ldr     x1, [x19, #J_QUIT]
    cbnz    x1, .Lw_exit
    tbnz    x0, #0, .Lw_spin         // main is writing the fields
    cmp     x0, x27
    b.eq    .Lw_spin
    ldp     x21, x22, [x19, #J_OUT]
    ldp     x23, x24, [x19, #J_W]
    ldp     x25, x26, [x19, #J_NOUT]
    dmb     ishld
    ldr     x1, [x19]
    cmp     x1, x0
    b.ne    .Lw_wait                 // torn read: try again
    mov     x27, x0
    bl      work
    mov     x28, #0
    b       .Lw_wait
.Lw_spin:
    add     x28, x28, #1
    cmp     x28, #SPINS
    b.hs    1f
    yield
    b       .Lw_wait
1:  add     x9, x19, #J_SLEEP        // sleep: count ourselves, re-check, wait
    mov     x1, #1
    ldaddal x1, x1, [x9]
    ldar    x2, [x19]
    cmp     x2, x0
    b.ne    2f
    sub     sp, sp, #16
    str     xzr, [sp]
    MOV32   x1, 20000000             // 20 ms, then check that main is alive
    str     x1, [sp, #8]
    mov     x0, x19
    mov     x1, #0                   // FUTEX_WAIT
    mov     w2, w2                   // expected low 32 bits of seq
    mov     x3, sp
    mov     x4, #0
    mov     x5, #0
    SYSCALL SYS_FUTEX
    add     sp, sp, #16
2:  add     x9, x19, #J_SLEEP
    mov     x1, #-1
    ldaddal x1, x1, [x9]
    SYSCALL SYS_GETPPID              // is main still there?
    cmp     x0, x20
    b.ne    .Lw_exit
    b       .Lw_wait
.Lw_exit:
    mov     x0, #0
    SYSCALL SYS_EXIT

// work(x0 = seq) with x19 = job, x21..x26 = out, x, W, kind, nout, nin.
// Claims chunks of the job tagged seq until none are left.
//   kind 0: matvec, 64 rows per claim (x21 out, x22 x, x23 W)
//   kind 1: attention, one head per claim (x21 K, x22 V, x23 T)
//   kind 2: Mamba, one group per claim (x21 block, x22 state slot)
work:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x27, x28, [sp, #16]
    mov     w27, w0                  // tag (low 32 bits of seq)
    lsl     x28, x26, #1             // row bytes: nin * 2 (bf16)
    ADDR    x9, _q8
    ldr     x9, [x9]
    cbz     x9, .Lk_claim
    add     x28, x26, #4             // q8: nin int8 + one fp32 scale per row
.Lk_claim:
    add     x9, x19, #J_NEXT
    ldr     x10, [x9]
    lsr     x11, x10, #32
    cmp     w11, w27
    b.ne    .Lk_done                 // a newer job: this one is finished
    mov     w12, w10                 // row
    cmp     x12, x25
    b.ge    .Lk_done
    mov     x15, #CHUNK
    cmp     x24, #0
    csinc   x15, x15, xzr, eq        // heads / groups: one per claim
    add     x13, x10, x15
    mov     x14, x10
    casal   x14, x13, [x9]
    cmp     x14, x10
    b.ne    .Lk_claim
    cbnz    x24, .Lk_other
    sub     x4, x25, x12
    mov     x5, #CHUNK
    cmp     x4, x5
    csel    x4, x4, x5, lt           // rows in this chunk
    stp     x4, x12, [sp, #-16]!
    add     x0, x21, x12, lsl #2
    mov     x1, x22
    madd    x2, x12, x28, x23
    mov     x3, #0
    mov     x5, x26
    bl      _mv
    ldp     x4, x12, [sp], #16
    add     x9, x19, #J_DONE
    staddl  x4, [x9]
    b       .Lk_claim
.Lk_other:
    cmp     x24, #1
    b.ne    1f
    mov     x0, x21
    mov     x1, x22
    mov     x2, x23
    mov     x3, x12
    bl      _attention_head
    b       2f
1:  mov     x0, x21
    mov     x1, x22
    mov     x2, x12
    bl      _mamba_group
2:  mov     x4, #1
    add     x9, x19, #J_DONE
    staddl  x4, [x9]
    b       .Lk_claim
.Lk_done:
    ldp     x27, x28, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// pattention(x0 = K slot, x1 = V slot, x2 = pos): the 40 heads, one per claim.
.globl _pattention
_pattention:
    add     x2, x2, #1               // T
    mov     x3, #1                   // kind
    mov     x4, #N_HEAD
    b       pother

// pmamba(x0 = block, x1 = state slot): the 8 groups, one per claim.
.globl _pmamba
_pmamba:
    mov     x2, #0
    mov     x3, #2
    mov     x4, #M_NG
pother:
    mov     x5, #0
    ADDR    x9, nworkers
    ldr     x9, [x9]
    cbnz    x9, pjob
    stp     x29, x30, [sp, #-64]!    // no workers: run every unit here
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, #0
    mov     x23, x3
    mov     x24, x4
1:  mov     x0, x19
    mov     x1, x20
    cmp     x23, #1
    b.ne    2f
    mov     x2, x21
    mov     x3, x22
    bl      _attention_head
    b       3f
2:  mov     x2, x22
    bl      _mamba_group
3:  add     x22, x22, #1
    cmp     x22, x24
    b.lt    1b
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// pmatvec: same arguments as _matvec, split across the workers.
.globl _pmatvec
_pmatvec:
    mov     x3, #0                   // kind 0
    ADDR    x9, nworkers
    ldr     x9, [x9]
    cbnz    x9, pjob
    b       _mv
// pjob: publish the job in x0..x5, work on it here too, wait for the rest.
pjob:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    ADDR    x19, _job
    ldr     x20, [x19]
    add     x20, x20, #1
    str     x20, [x19]               // odd: fields changing
    dmb     ish
    stp     x0, x1, [x19, #J_OUT]
    stp     x2, x3, [x19, #J_W]
    stp     x4, x5, [x19, #J_NOUT]
    add     x20, x20, #1             // the new even seq
    lsl     x9, x20, #32
    str     x9, [x19, #J_NEXT]
    str     xzr, [x19, #J_DONE]
    stlr    x20, [x19]               // publish
    add     x9, x19, #J_SLEEP
    ldar    x9, [x9]                 // (stlr -> ldar stays ordered)
    mov     x21, x0
    mov     x22, x1
    mov     x23, x2
    mov     x24, x3
    mov     x25, x4
    mov     x26, x5
    cbz     x9, 5f
    bl      futex_wake               // somebody is asleep
5:  mov     x0, x20
    bl      work
    add     x24, x19, #J_DONE        // wait for the others
    mov     x26, #0                  // spins
1:  ldar    x10, [x24]
    cmp     x10, x25
    b.eq    2f
    add     x26, x26, #1
    cmp     x26, #MSPINS
    b.hs    3f
    yield
    b       1b
3:  mov     x0, #0                   // a worker is slow (descheduled?): yield
    SYSCALL SYS_SCHED_YIELD
    tst     x26, #(MSPINS - 1)
    b.ne    1b
    bl      _check_workers           // now and then: has one died?
    b       1b
2:  ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// check_workers(): if a worker has exited, stop: its rows may never arrive.
.globl _check_workers
_check_workers:
    sub     sp, sp, #16
    mov     x0, #-1                  // any child
    mov     x1, sp                   // status
    mov     x2, #1                   // WNOHANG
    mov     x3, #0
    SYSCALL SYS_WAIT4
    add     sp, sp, #16
    b.cs    1f
    cmp     x0, #0
    b.gt    2f
1:  ret
2:  bl      _stop_workers
    mov     x0, #2
    ADDR    x1, s_dead
    mov     x2, #S_DEAD_LEN
    SYSCALL SYS_WRITE
    mov     x0, #1
    SYSCALL SYS_EXIT

.section .rodata
s_dead:       .ascii "\nnemotron: a worker process died\n"
.equ S_DEAD_LEN, 33
core_order:   .byte 5,6,7,8,9,15,16,17,18,19, 0,1,2,3,4,10,11,12,13,14
              .byte 5,6,7,8,9,15,16,17,18,19, 0,1

.data
.p2align 3
.globl _pin_on
nworkers:     .quad 0
shm_failed:   .quad 0
_pin_on:      .quad 0

// Shared section. _job first (page-aligned), the padding last, so whole pages
// cover every buffer and nothing else.
.globl _job, act_x, act_x0, act_h, act_in, act_xbc, act_y, act_tmp, _logits
.globl act_scores, kcache, vcache, mstate
.section .shm,"aw",@nobits
.balign 16384
shm_start:
_job: .skip 512
.section .shm,"aw",@nobits
.balign 128
act_x: .skip N_EMBD*4
.section .shm,"aw",@nobits
.balign 128
act_x0: .skip N_EMBD*4
.section .shm,"aw",@nobits
.balign 128
act_h: .skip N_EMBD*4
.section .shm,"aw",@nobits
.balign 128
act_in: .skip M_INP*4                // in_proj / q|k|v / up outputs
.section .shm,"aw",@nobits
.balign 128
act_xbc: .skip M_CONV*4              // conv1d + SiLU output
.section .shm,"aw",@nobits
.balign 128
act_y: .skip M_DI*4                  // gated-norm output / attention output
.section .shm,"aw",@nobits
.balign 128
act_tmp: .skip N_EMBD*4
.section .shm,"aw",@nobits
.balign 128
_logits: .skip N_VOCAB*4
.section .shm,"aw",@nobits
.balign 128
act_scores: .skip N_HEAD*N_CTX*4
.section .shm,"aw",@nobits
.balign 16384
mstate: .skip N_MSLOT*MSLOT          // per slot: conv state, then SSM state
.section .shm,"aw",@nobits
.balign 16384
kcache: .skip N_ASLOT*KV_SLOT
.section .shm,"aw",@nobits
.balign 16384
vcache: .skip N_ASLOT*KV_SLOT
.section .shm,"aw",@nobits
.balign 128
shm_pad: .skip 16384
shm_end:

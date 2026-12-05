"""Port gpt2.s (Darwin/Mach-O AArch64) to Linux/ELF AArch64.

Reads ../src/gpt2.s/src/*.s, writes ./src/*.s. Every change is a literal,
asserted replacement so a mismatch fails loudly instead of silently.
"""
import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1])
DST = Path(sys.argv[2])
DST.mkdir(parents=True, exist_ok=True)


def rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, f"expected {count}x {old!r}, found {n}"
    return s.replace(old, new)


def zerofill(s):
    # .zerofill __DATA,__sect,sym,size,align  ->  ELF nobits section
    def sub(m):
        sect, sym, size, align = m.group(1), m.group(2), m.group(3), m.group(4)
        name = ".shm" if sect == "__shm" else ".bss"
        flags = '"aw",@nobits'
        return f'.section {name},{flags}\n.balign {1 << int(align)}\n{sym}: .skip {size}'
    return re.sub(r"^\.zerofill __DATA,(__\w+),(\w+),([^,]+),(\d+)\s*(//.*)?$", sub, s, flags=re.M)


def common(s):
    s = s.replace(".section __TEXT,__const", ".section .rodata")
    s = s.replace(".section __TEXT,__cstring,cstring_literals", ".section .rodata")
    return zerofill(s)


files = {p.name: p.read_text() for p in SRC.glob("*")}

# ---- macros.inc: relocations, syscall ABI, Linux syscall numbers ----------
m = files["macros.inc"]
m = rep(m, "\\sym@PAGE\n", "\\sym\n")
m = rep(m, "\\sym@PAGEOFF", ":lo12:\\sym")
m = rep(m, """    mov     x16, #\\num
    svc     #0x80""", """    mov     x8, #\\num
    svc     #0
    cmn     x0, #4095                // Linux: -errno in x0. Set carry on error,
                                     // like Darwin, so every b.cs/b.cc still works""")
m = rep(m, "Darwin (Mach-O) syntax", "Linux (ELF) syntax, ported from Darwin")
m = rep(m, ".equ SYS_EXIT,   1", ".equ SYS_EXIT,   94                 // exit_group")
m = rep(m, ".equ SYS_WRITE,  4", ".equ SYS_WRITE,  64")
m = rep(m, ".equ SYS_OPEN,   5", ".equ SYS_OPEN,   56                 // openat")
m = rep(m, ".equ SYS_MMAP,   197", ".equ SYS_MMAP,   222")
m = rep(m, ".equ SYS_LSEEK,  199", ".equ SYS_LSEEK,  62")
m = rep(m, ".equ SYS_SYSCTL, 202", ".equ SYS_SYSCTL, 0                  // unused on Linux\n.equ SYS_SCHED_GETAFFINITY, 123")
files["macros.inc"] = m

# ---- main.s: entry stub, openat, ncpu, no SME ------------------------------
s = files["main.s"]
s = rep(s, ".globl _main\n_main:", """.globl _start
_start:                              // ELF entry: argc at [sp], argv after it
    ldr     x0, [sp]
    add     x1, sp, #8
    b       _main

.globl _main
_main:""")
s = rep(s, """    mov     x19, x0
    mov     x1, #0                   // O_RDONLY
    mov     x2, #0
    SYSCALL SYS_OPEN""", """    mov     x19, x0
    mov     x1, x0                   // openat(AT_FDCWD, path, O_RDONLY, 0)
    mov     x0, #-100
    mov     x2, #0
    mov     x3, #0
    SYSCALL SYS_OPEN""")
s = rep(s, "ncpu:\n", """ncpu:                                // Linux: popcount of sched_getaffinity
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

ncpu_darwin:
""")
s = rep(s, "has_sme2:\n", "has_sme2:                            // Linux/Grace: no SME, NEON only\n    mov     x0, #0\n    ret\n\nhas_sme2_darwin:\n")
files["main.s"] = common(s)

# ---- load.s: MAP_ANON value ------------------------------------------------
s = files["load.s"]
s = rep(s, "mov     x3, #0x1002              // MAP_ANON | MAP_PRIVATE",
        "mov     x3, #0x22                // MAP_ANONYMOUS | MAP_PRIVATE", count=2)
files["load.s"] = common(s)

# ---- par.s: process syscalls, shm section bounds ----------------------------
s = files["par.s"]
for old, new in [
    (".equ SYS_GETPID,  20", ".equ SYS_GETPID,  172"),
    (".equ SYS_GETPPID, 39", ".equ SYS_GETPPID, 173"),
    (".equ SYS_FORK,    2", ".equ SYS_FORK,    220                // clone"),
    (".equ SYS_MUNMAP,  73", ".equ SYS_MUNMAP,  215"),
    (".equ SYS_WAIT4,   7", ".equ SYS_WAIT4,   260"),
    (".equ SYS_SELECT,  93", ".equ SYS_SELECT,  72                 // pselect6"),
    (".equ MACH_SWTCH_PRI, -59             // Mach trap: give up the core for a moment",
     ".equ MACH_SWTCH_PRI, 124             // sched_yield: give up the core for a moment"),
    ("ADDR    x0, section$start$__DATA$__shm", "ADDR    x0, shm_start"),
    ("ADDR    x1, section$end$__DATA$__shm", "ADDR    x1, shm_end"),
    ("mov     x3, #0x1011              // MAP_ANON | MAP_FIXED | MAP_SHARED",
     "mov     x3, #0x31                // MAP_ANONYMOUS | MAP_FIXED | MAP_SHARED"),
    ("""    SYSCALL SYS_FORK
    b.cs    3f                       // fork failed: run with fewer workers
    cbnz    x1, worker               // x1 = 1 in the child""",
     """    mov     x0, #17                  // clone(SIGCHLD, 0, 0, 0, 0) == fork()
    mov     x1, #0
    mov     x2, #0
    mov     x3, #0
    mov     x4, #0
    SYSCALL SYS_FORK
    b.cs    3f                       // fork failed: run with fewer workers
    cbz     x0, worker               // x0 = 0 in the child"""),
    ("""    mov     x0, #200
    str     x0, [sp, #8]             // tv_usec""",
     """    MOV32   x0, 200000
    str     x0, [sp, #8]             // tv_nsec (pselect6 takes a timespec)"""),
    ("""    mov     x4, sp
    SYSCALL SYS_SELECT""", """    mov     x4, sp
    mov     x5, #0                   // no sigmask
    SYSCALL SYS_SELECT"""),
]:
    s = rep(s, old, new)
s = common(s)
# bracket the shared section with labels
s = rep(s, '.section .shm,"aw",@nobits\n.balign 16384\n_job:',
        '.section .shm,"aw",@nobits\n.balign 16384\nshm_start:\n_job:')
s = s.rstrip("\n") + "\nshm_end:\n"
files["par.s"] = s

for name in ("tok.s", "model.s", "math.s"):
    files[name] = common(files[name])

# sme.s: Grace (Cortex-X925) has no SME, has_sme2 returns 0 so these are never
# called. binutils 2.42 cannot assemble the SME2 fp16 FCVTs, so trap instead.
syms = re.findall(r"^\.globl\s+(\w+)", files["sme.s"], flags=re.M)
files["sme.s"] = "// SME2 kernels: unused on Linux/Grace (no SME). Trap if ever reached.\n.text\n.p2align 2\n" + "".join(
    f".globl {x}\n{x}:\n    brk     #0x5e\n" for x in syms)

for name, text in files.items():
    code = re.sub(r"//.*", "", text)
    leftover = [w for w in ("svc     #0x80", "@PAGE", "__DATA", "__TEXT", "section$") if w in code]
    assert not leftover, (name, leftover)
    (DST / name).write_text(text.rstrip("\n") + "\n")
print("ported:", ", ".join(sorted(files)))

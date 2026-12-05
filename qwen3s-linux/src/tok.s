// Qwen2 byte-level BPE tokenizer: encode text -> token ids, print a token.
//
// Pre-tokenizer: Qwen2's regex, alternatives tried in order at each position:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
//   | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Exact for ASCII. Bytes >= 0x80 count as letters (so UTF-8 text in Latin,
// Cyrillic, CJK, ... is grouped like letters; non-ASCII digits, spaces and
// punctuation are not recognised as such). No NFC normalisation, and special
// tokens such as <|endoftext|> in the text are tokenized as plain text.
// BPE: repeatedly merge the adjacent pair with the lowest merge rank, found
// in an open-addressing hash table (src/load.s) keyed by (a << 32) | b.
.include "macros.inc"

.equ C_OTHER, 0
.equ C_LETTER, 1
.equ C_DIGIT, 2
.equ C_SPACE, 3                      // space \t \v \f
.equ C_NL, 4                         // \r \n
.equ C_END, 5                        // past the end of the text
.equ MAX_PROMPT, 65536

.text
.p2align 2

// cls_at(x0 = index) -> w0 = class of text[index], with x19 = text and
// x20 = length. Leaf. Clobbers w1.
cls_at:
    cmp     x0, x20
    b.hs    5f
    ldrb    w0, [x19, x0]
    cmp     w0, #128
    b.hs    1f
    sub     w1, w0, #'0'
    cmp     w1, #9
    b.ls    2f
    orr     w1, w0, #0x20
    sub     w1, w1, #'a'
    cmp     w1, #25
    b.ls    1f
    cmp     w0, #' '
    b.eq    3f
    cmp     w0, #'\n'
    b.eq    4f
    cmp     w0, #'\r'
    b.eq    4f
    sub     w1, w0, #9               // \t \v \f
    cmp     w1, #4
    b.ls    3f
    mov     w0, #C_OTHER
    ret
1:  mov     w0, #C_LETTER
    ret
2:  mov     w0, #C_DIGIT
    ret
3:  mov     w0, #C_SPACE
    ret
4:  mov     w0, #C_NL
    ret
5:  mov     w0, #C_END
    ret

// encode(x0 = NUL-terminated text) -> x0 = token count, ids in _tokens
.globl _encode
_encode:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    mov     x19, x0                  // text
    mov     x20, #0                  // n = strlen(text)
0:  ldrb    w1, [x19, x20]
    cbz     w1, 0f
    add     x20, x20, #1
    b       0b
0:  mov     x1, #MAX_PROMPT
    cmp     x20, x1
    csel    x20, x20, x1, lo
    ADDR    x0, _g_tok
    ldr     x23, [x0]                // tokenizer tables
    ADDR    x21, _tokens             // output ids
    ADDR    x27, work                // BPE work buffer
    add     x28, x23, #T_TABLE       // merge hash table
    mov     x22, #0                  // token count
    mov     x24, #0                  // i = chunk start

.Lchunk:
    cmp     x24, x20
    b.ge    .Ldone
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    ldrb    w0, [x19, x24]
    cmp     w0, #'\''
    b.ne    .Lletters
    add     x1, x24, #1
    cmp     x1, x20
    b.ge    .Lletters
    ldrb    w2, [x19, x1]
    orr     w2, w2, #0x20
    cmp     w2, #'s'
    b.eq    .Lc2
    cmp     w2, #'t'
    b.eq    .Lc2
    cmp     w2, #'m'
    b.eq    .Lc2
    cmp     w2, #'d'
    b.eq    .Lc2
    add     x3, x24, #2
    cmp     x3, x20
    b.ge    .Lletters
    ldrb    w3, [x19, x3]
    orr     w3, w3, #0x20
    cmp     w2, #'r'
    b.ne    1f
    cmp     w3, #'e'
    b.eq    .Lc3
1:  cmp     w2, #'v'
    b.ne    2f
    cmp     w3, #'e'
    b.eq    .Lc3
2:  cmp     w2, #'l'
    b.ne    .Lletters
    cmp     w3, #'l'
    b.eq    .Lc3
    b       .Lletters
.Lc2:
    add     x25, x24, #2
    b       .Lbpe
.Lc3:
    add     x25, x24, #3
    b       .Lbpe

.Lletters:
    // [^\r\n\p{L}\p{N}]?\p{L}+
    mov     x0, x24
    bl      cls_at
    mov     w26, w0                  // class of text[i]
    mov     x25, x24
    cmp     w26, #C_LETTER
    b.eq    .Lrun_letters
    cmp     w26, #C_OTHER
    b.eq    1f
    cmp     w26, #C_SPACE
    b.ne    .Ldigit
1:  add     x0, x24, #1
    bl      cls_at
    cmp     w0, #C_LETTER
    b.ne    .Ldigit
    add     x25, x24, #1
.Lrun_letters:
    add     x25, x25, #1
    mov     x0, x25
    bl      cls_at
    cmp     w0, #C_LETTER
    b.eq    .Lrun_letters
    b       .Lbpe

.Ldigit:
    // \p{N}: one digit
    cmp     w26, #C_DIGIT
    b.ne    .Lpunct
    add     x25, x24, #1
    b       .Lbpe

.Lpunct:
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    mov     x25, x24
    ldrb    w0, [x19, x24]
    cmp     w0, #' '
    b.ne    1f
    add     x0, x24, #1
    bl      cls_at
    cmp     w0, #C_OTHER
    b.ne    .Lspace
    add     x25, x24, #1
1:  mov     x0, x25
    bl      cls_at
    cmp     w0, #C_OTHER
    b.ne    .Lspace
2:  add     x25, x25, #1
    mov     x0, x25
    bl      cls_at
    cmp     w0, #C_OTHER
    b.eq    2b
3:  cmp     w0, #C_NL
    b.ne    .Lbpe
    add     x25, x25, #1
    mov     x0, x25
    bl      cls_at
    b       3b

.Lspace:
    // \s*[\r\n]+ : the whitespace run up to and including its last newline
    mov     x25, x24                 // e
    mov     x26, #-1                 // last newline
4:  mov     x0, x25
    bl      cls_at
    cmp     w0, #C_NL
    b.ne    5f
    mov     x26, x25
    b       6f
5:  cmp     w0, #C_SPACE
    b.ne    7f
6:  add     x25, x25, #1
    b       4b
7:  tbnz    x26, #63, 8f
    add     x25, x26, #1
    b       .Lbpe
    // \s+(?!\S) then \s+ : a run followed by text gives up its last char
8:  cmp     x25, x20
    b.ge    .Lbpe
    sub     x1, x25, x24
    cmp     x1, #2
    b.lt    9f
    sub     x25, x25, #1
    b       .Lbpe
9:  add     x25, x24, #1

.Lbpe:
    // chunk is text[x24 .. x25). Map each byte to its base token.
    add     x2, x23, #T_BYTE2ID
    mov     x3, #0                   // L = number of symbols
    mov     x4, x24
4:  ldrb    w0, [x19, x4]
    ldr     w0, [x2, x0, lsl #2]
    str     w0, [x27, x3, lsl #2]
    add     x3, x3, #1
    add     x4, x4, #1
    cmp     x4, x25
    b.lt    4b

.Lmerge:
    cmp     x3, #2
    b.lt    .Lemit
    mov     w4, #-1                  // best rank
    mov     x5, #-1                  // best index
    mov     x6, #0                   // k
    movz    x15, #0x7C15             // hash multiplier (as merge_hash in load.s)
    movk    x15, #0x7F4A, lsl #16
    movk    x15, #0x79B9, lsl #32
    movk    x15, #0x9E37, lsl #48
5:  ldr     w7, [x27, x6, lsl #2]
    add     x8, x6, #1
    ldr     w8, [x27, x8, lsl #2]
    orr     x7, x8, x7, lsl #32      // key = (a << 32) | b
    mul     x8, x7, x15
    lsr     x8, x8, #(64 - T_HBITS)
6:  add     x10, x28, x8, lsl #4
    ldr     x11, [x10]
    cmp     x11, x7
    b.eq    7f
    cmn     x11, #1                  // empty slot: pair is not a merge
    b.eq    8f
    add     x8, x8, #1
    and     x8, x8, #((1 << T_HBITS) - 1)
    b       6b
7:  ldr     w11, [x10, #8]           // rank
    cmp     w11, w4
    b.hs    8f
    mov     w4, w11
    mov     x5, x6
    ldr     w12, [x10, #12]          // merged token id
8:  add     x6, x6, #1
    sub     x7, x3, #1
    cmp     x6, x7
    b.lt    5b
    tbnz    x5, #63, .Lemit          // no merge left
    str     w12, [x27, x5, lsl #2]
    add     x6, x5, #1               // shift w[k+2..] left by one
9:  add     x7, x6, #1
    cmp     x7, x3
    b.ge    10f
    ldr     w8, [x27, x7, lsl #2]
    str     w8, [x27, x6, lsl #2]
    mov     x6, x7
    b       9b
10: sub     x3, x3, #1
    b       .Lmerge

.Lemit:
    mov     x4, #0
11: cmp     x22, #N_CTX
    b.ge    .Ldone
    ldr     w0, [x27, x4, lsl #2]
    str     w0, [x21, x22, lsl #2]
    add     x22, x22, #1
    add     x4, x4, #1
    cmp     x4, x3
    b.lt    11b
    mov     x24, x25
    b       .Lchunk

.Ldone:
    mov     x0, x22
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// print_token(w0 = id): write the token's bytes to stdout. Special ids
// (>= 151643) print as <|endoftext|> for 151643, else nothing.
.globl _print_token
_print_token:
    MOV32   w1, N_TOKV
    cmp     w0, w1
    b.hs    1f
    ADDR    x1, _g_tok
    ldr     x1, [x1]
    MOV32   x2, T_OFFS
    add     x2, x1, x2
    add     x2, x2, w0, uxtw #2
    ldp     w3, w4, [x2]             // start, end offsets
    MOV32   x5, T_BLOB
    add     x1, x1, x5
    add     x1, x1, x3
    sub     x2, x4, x3
    mov     x0, #1
    SYSCALL SYS_WRITE
    ret
1:  b.ne    2f
    ADDR    x1, s_eot
    mov     x2, #13
    mov     x0, #1
    SYSCALL SYS_WRITE
2:  ret

.section .rodata
s_eot: .ascii "<|endoftext|>"

.section .bss,"aw",@nobits
.balign 16
work: .skip MAX_PROMPT*4

// SME2 kernels: unused on Linux/Grace (no SME). Trap if ever reached.
.text
.p2align 2
.globl _matvec_sme
_matvec_sme:
    brk     #0x5e
.globl _matvec_sme_h
_matvec_sme_h:
    brk     #0x5e

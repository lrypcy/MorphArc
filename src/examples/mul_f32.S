// Binary FP32 kernel with a scalar tail. x3 counts elements.
.text
.p2align 2
.globl _morph_kernel
_morph_kernel:
    cmp x3, #4
    b.lo Ltail
Lvector:
    ld1 {v0.4s}, [x0], #16
    ld1 {v1.4s}, [x1], #16
    fmul v2.4s, v0.4s, v1.4s
    st1 {v2.4s}, [x2], #16
    sub x3, x3, #4
    cmp x3, #4
    b.hs Lvector
Ltail:
    cbz x3, Ldone
Lone:
    ldr s0, [x0], #4
    ldr s1, [x1], #4
    fmul s2, s0, s1
    str s2, [x2], #4
    subs x3, x3, #1
    b.ne Lone
Ldone:
    ret

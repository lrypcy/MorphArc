// Signed int8 dot product, four input pairs per int32 output.
// x0 = lhs, x1 = rhs, x2 = output, x3 = number of output elements.
.text
.p2align 2
.globl _morph_kernel
_morph_kernel:
    cmp x3, #4
    b.lo Ltail
Lvector:
    ld1 {v0.16b}, [x0], #16
    ld1 {v1.16b}, [x1], #16
    movi v2.4s, #0
    sdot v2.4s, v0.16b, v1.16b
    st1 {v2.4s}, [x2], #16
    sub x3, x3, #4
    cmp x3, #4
    b.hs Lvector
Ltail:
    cbz x3, Ldone
Lone:
    ldr s0, [x0], #4
    ldr s1, [x1], #4
    movi v2.4s, #0
    sdot v2.4s, v0.16b, v1.16b
    str s2, [x2], #4
    subs x3, x3, #1
    b.ne Lone
Ldone:
    ret

// SPDX-License-Identifier: GPL-3.0-or-later
/** @file
   CodeWarrior's extensions and intrinsics on GCC and Clang, for game code built as a port. sonar::legacy includes
   this header before each of a port's game units, so the game's code keeps the console compiler's spellings and the
   matching build keeps its own meaning for them.

   - __declspec(section "...") is dropped, since the host places the data; __declspec(weak) is the host's weak; any
     other __declspec is a compile error that names it. A port's overlay takes the section off each `.ctors` entry
     and adds SL_CW_CTOR, so the static initializers still run.
   - __fabs, __frsqrte and __fres give the console's bits through sonar/legacy/fp.h, and so do the fused
     multiply-adds, __fmadds, __fmsubs, __fnmadds and __fnmsubs on floats and __fmadd, __fmsub, __fnmadd and __fnmsub
     on doubles, each rounded once, as the console's instruction rounds it. Game units build with
     -ffp-contract=off, so a multiply and an add the source does not spell as one of these round twice, as the
     console's did.
   - The integer intrinsics give the console's results: __abs(INT_MIN) is INT_MIN and __cntlzw(0) is 32.
   - __lhbrx keeps what the code that uses it means, a swap of a value's bytes. Code that uses it to read data in the
     console's byte order needs a portability edit to the game's code instead.
   - __dcbt, a cache hint, does nothing; __sync is a full fence.
   - _FORTIFY_SOURCE above 1, which some toolchains define by default, becomes 1. Game code writes past an array
     into the rest of its structure, as the console did; level 2 and above check each array alone and abort there,
     while level 1 checks the whole object. This header comes before any header of the C library, so it decides.

   __MWERKS__ is not defined, so code that tests it takes its other branch. Valid C11 and C++20. */
#ifndef SONAR_LEGACY_COMPILER_H
#define SONAR_LEGACY_COMPILER_H

#if !defined(__GNUC__) && !defined(__clang__)
#error "sonar/legacy/compiler.h supports GCC and Clang only"
#endif

#if defined(_FORTIFY_SOURCE) && _FORTIFY_SOURCE > 1
#undef _FORTIFY_SOURCE
#define _FORTIFY_SOURCE 1
#elif defined(__APPLE__) && !defined(_FORTIFY_SOURCE) && defined(__OPTIMIZE__) && __OPTIMIZE__ > 0
#define _FORTIFY_SOURCE 1
#endif

#include <sonar/legacy/fp.h>

/* Pre-include the host C/C++ headers before defining CodeWarrior's __abs, __fabs, __fabsf, __memcpy, __alloca and
   __declspec macros so host declarations (such as glibc's __fabs in <bits/mathcalls.h>) keep their own names even
   when sonar/legacy/compiler.h is included without sonar/legacy/libm.h. */
#if defined(SONAR_LEGACY_LIBM_UNIT) && !defined(__cplusplus)
/* macOS <math.h> defines `struct exception`, which collides with MSL's fdlibm.h. */
#define exception sl_legacy_host_math_exception
#include <math.h>
#undef exception
#else
#include <math.h>
#endif
#include <stdlib.h>
#include <string.h>
#ifdef __cplusplus
#include <cmath>
#include <cstdlib>
#include <cstring>
#endif
#ifdef _WIN32
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#ifdef __cplusplus
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <typeinfo>
#endif
#endif

/** |x| in two's complement: INT_MIN gives INT_MIN. Any thread. */
static inline int sl_cw_abs(int x) {
    const unsigned int u = (unsigned int)x;
    return (int)(x < 0 ? 0u - u : u);
}

/** The number of leading zero bits of x, 0 to 32. Any thread. */
static inline int sl_cw_cntlzw(unsigned int x) { return x == 0 ? 32 : __builtin_clz(x); }

/** The 16 bits at (const char *)base + offset, any alignment, their bytes reversed from the host's order,
    zero-extended. Any thread. */
static inline int sl_cw_lhbrx(const void* base, int offset) {
    unsigned short value;
    memcpy(&value, (const char*)base + offset, sizeof value);
    return __builtin_bswap16(value);
}

/** CodeWarrior's `__declspec(spec)`. `__declspec(section "name")` is dropped, since the host places the data, and
    `__declspec(weak)` becomes `__attribute__((weak))`. Any other spec leaves an undefined name, SL_CW_DECLSPEC_ and
    the spec, so the build stops with an error that names it. */
#ifdef __declspec
#undef __declspec
#endif
#define __declspec(spec) SL_CW_DECLSPEC_##spec)
/** What `__declspec(section "name")` expands to: nothing, the section's name passed to SL_CW_IGNORE. */
#define SL_CW_DECLSPEC_section SL_CW_IGNORE(
/** What `__declspec(weak)` expands to: `__attribute__((weak))`. */
#define SL_CW_DECLSPEC_weak __attribute__((weak)) SL_CW_IGNORE(
#ifdef _WIN32
#define SL_CW_DECLSPEC_dllimport __attribute__((dllimport)) SL_CW_IGNORE(
#define SL_CW_DECLSPEC_dllexport __attribute__((dllexport)) SL_CW_IGNORE(
#define SL_CW_DECLSPEC_noreturn __attribute__((noreturn)) SL_CW_IGNORE(
#define SL_CW_DECLSPEC_noinline __attribute__((noinline)) SL_CW_IGNORE(
#define SL_CW_DECLSPEC_selectany __attribute__((selectany)) SL_CW_IGNORE(
#define SL_CW_DECLSPEC_noalias SL_CW_IGNORE(
#define SL_CW_DECLSPEC_restrict SL_CW_IGNORE(
#define SL_CW_DECLSPEC_allocator SL_CW_IGNORE(
#define SL_CW_DECLSPEC_novtable SL_CW_IGNORE(
#define SL_CW_DECLSPEC_deprecated SL_CW_IGNORE(
#define SL_CW_DECLSPEC_empty_bases SL_CW_IGNORE(
#define SL_CW_DECLSPEC_nothrow __attribute__((nothrow)) SL_CW_IGNORE(
#define SL_CW_DECLSPEC_thread __thread SL_CW_IGNORE(
#define SL_CW_DECLSPEC_align(n) __attribute__((aligned(n))) SL_CW_IGNORE(
#define SL_CW_DECLSPEC_allocate(s) SL_CW_IGNORE(
#define SL_CW_DECLSPEC_uuid(u) SL_CW_IGNORE(
#endif
/** Expands to nothing: takes what is left of a `__declspec` and its closing parenthesis. */
#define SL_CW_IGNORE(...)

/** Runs the function that `name`, a `void *const` the console's `.ctors` table held, points to, before `main`, as
    the console's runtime ran each entry of that table. A port's overlay writes it after each declaration CodeWarrior
    placed in `.ctors` (`sl_port.py`). It defines a constructor function, which the host runs in link order, in a
    unit before the initializers the host's compiler emits for that unit. The pointer is copied to a function pointer,
    as ISO C and C++ convert between the two only conditionally. */
#ifdef _WIN32
#define SL_CW_CTOR(name)                                                                                               \
    static void sl_cw_ctor_##name(void) {                                                                              \
        void (*sl_cw_function)(void);                                                                                  \
        __builtin_memcpy(&sl_cw_function, &(name), sizeof sl_cw_function);                                             \
        sl_cw_function();                                                                                              \
    }                                                                                                                  \
    __attribute__((used, section(".CRT$XCU"))) static void (*const sl_cw_ctor_ptr_##name)(void) = sl_cw_ctor_##name;
#else
#define SL_CW_CTOR(name)                                                                                               \
    __attribute__((constructor)) static void sl_cw_ctor_##name(void) {                                                 \
        void (*sl_cw_function)(void);                                                                                  \
        __builtin_memcpy(&sl_cw_function, &(name), sizeof sl_cw_function);                                             \
        sl_cw_function();                                                                                              \
    }
#endif

/** |x| of an int through sl_cw_abs: `__abs(INT_MIN)` is INT_MIN. */
#define __abs(x) sl_cw_abs(x)
/** |x| of a double through sl_fp_fabs: the sign bit cleared, NaNs included. */
#define __fabs(x) sl_fp_fabs(x)
/** |x| of a float: the sign bit cleared, with the compiler's builtin. */
#define __fabsf(x) __builtin_fabsf(x)
/** The console's estimate of 1 / sqrt(x), a double, through sl_fp_frsqrte. */
#define __frsqrte(x) sl_fp_frsqrte(x)
/** The console's estimate of 1 / x through sl_fp_fres, as a float. */
#define __fres(x) ((float)sl_fp_fres(x))
/** a * c + b rounded once to a float, through sl_fp_madds_f, the operands taken as floats as CodeWarrior's prototype
    takes them; the fmadds instruction. */
#define __fmadds(a, c, b) sl_fp_madds_f((float)(a), (float)(c), (float)(b))
/** a * c - b rounded once to a float, through sl_fp_msubs_f; the fmsubs instruction. */
#define __fmsubs(a, c, b) sl_fp_msubs_f((float)(a), (float)(c), (float)(b))
/** -(a * c + b) rounded once to a float, through sl_fp_nmadds_f; the fnmadds instruction. */
#define __fnmadds(a, c, b) sl_fp_nmadds_f((float)(a), (float)(c), (float)(b))
/** b - a * c rounded once to a float, through sl_fp_nmsubs_f; the fnmsubs instruction. */
#define __fnmsubs(a, c, b) sl_fp_nmsubs_f((float)(a), (float)(c), (float)(b))
/** a * c + b rounded once, a double, through sl_fp_madd; the fmadd instruction. */
#define __fmadd(a, c, b) sl_fp_madd((double)(a), (double)(c), (double)(b))
/** a * c - b rounded once, a double, through sl_fp_msub; the fmsub instruction. */
#define __fmsub(a, c, b) sl_fp_msub((double)(a), (double)(c), (double)(b))
/** -(a * c + b) rounded once, a double, through sl_fp_nmadd; the fnmadd instruction. */
#define __fnmadd(a, c, b) sl_fp_nmadd((double)(a), (double)(c), (double)(b))
/** b - a * c rounded once, a double, through sl_fp_nmsub; the fnmsub instruction. */
#define __fnmsub(a, c, b) sl_fp_nmsub((double)(a), (double)(c), (double)(b))
/** The leading zero bits of a 32-bit value through sl_cw_cntlzw: `__cntlzw(0)` is 32. */
#define __cntlzw(x) sl_cw_cntlzw(x)
/** The 16 bits at `base` + `offset`, any alignment, their bytes reversed, through sl_cw_lhbrx. */
#define __lhbrx(base, offset) sl_cw_lhbrx((base), (offset))
/** memcpy, as the compiler's builtin. */
#define __memcpy(d, s, n) __builtin_memcpy((d), (s), (n))
/** A cache hint: evaluates `base` and `offset` and does nothing else. */
#define __dcbt(base, offset) ((void)(base), (void)(offset))
/** A full, sequentially consistent memory fence. */
#define __sync() __atomic_thread_fence(__ATOMIC_SEQ_CST)
/** `n` bytes on the caller's stack, freed when the calling function returns, as the compiler's builtin. */
#ifdef __alloca
#undef __alloca
#endif
#define __alloca(n) __builtin_alloca(n)

#endif

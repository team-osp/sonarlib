// SPDX-License-Identifier: GPL-3.0-or-later
// sonar/legacy/compiler.h, forced into this file, legacy_compiler_c.c and legacy_fortify_c.c by sonar::legacy, as into
// a port's game units: CodeWarrior's extensions and intrinsics with the console's results.
#include <sonar/legacy/types.h>

#include "sl_test.hpp"

#include <bit>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

extern "C" int sl_test_legacy_compiler_c(void);
extern "C" int sl_test_cw_weak_call(void);
extern "C" int sl_test_legacy_fortify_c(void);
// The order SL_CW_CTOR's functions ran in, 1 for this file's and 2 for the C file's.
extern "C" int sl_test_cw_ctor_log[4];
extern "C" int sl_test_cw_ctor_count;
int sl_test_cw_ctor_log[4];
int sl_test_cw_ctor_count;

// Strong, so it replaces the C file's weak definition.
extern "C" int sl_test_cw_weak(void) { return 2; }

namespace {

__declspec(section ".data") int cw_data = 7;
__declspec(section ".sdata2") const float cw_sdata2 = 1.5f;

// A static initializer as CodeWarrior's units register theirs, with the SL_CW_CTOR a port's overlay adds. Its function
// runs before the C file's, as this file is linked first, and before this file's own dynamic initializers.
void cw_init_cpp() { sl_test_cw_ctor_log[sl_test_cw_ctor_count++] = 1; }

__declspec(section ".ctors") static void* const cw_ctor_cpp = (void*)cw_init_cpp;
SL_CW_CTOR(cw_ctor_cpp)

// Dynamic initialization: the host's compiler emits it, after the unit's SL_CW_CTOR function.
const int cw_count_at_dynamic_init = sl_test_cw_ctor_count + (sl_test_cw_ctor_log[0] == 1 ? 0 : 100);

uint64_t bits_of(double x) { return std::bit_cast<uint64_t>(x); }

// Members named like the types they hold, as the decompilation writes the SDK's PPCWGPipe: ill-formed with no
// diagnostic required, which GCC rejects without sonar::legacy's -Wno-changes-meaning.
union cw_wgpipe {
    u8 u8;
    u16 u16;
    u32 u32;
    u64 u64;
    s8 s8;
    s16 s16;
    s32 s32;
    s64 s64;
    f32 f32;
    f64 f64;
};

// A pool's object, as the games allocate theirs: an operator new not declared noexcept that returns null when the pool
// is full, as Phantasy Star Online's TParticle does.
struct cw_pooled {
    int value;
    cw_pooled() : value(5) {}
    static void* operator new(size_t size);
    static void operator delete(void* object) { std::free(object); }
};

bool cw_pool_full = false;

void* cw_pooled::operator new(size_t size) { return cw_pool_full ? nullptr : std::malloc(size); }

// A block's header before it, reached as the games reach their heaps' (THeap::heap_free in Phantasy Star Online): the
// index is unsigned, so on a 64-bit host it adds 2^64 - 16, which wraps to the header only where pointers wrap.
struct cw_heap_node {
    cw_heap_node* next;
    size_t remaining_size;
};

[[gnu::noinline]] size_t cw_block_size(void* block) {
    const u8* bytes = (const u8*)block;
    return ((cw_heap_node*)&bytes[-sizeof(cw_heap_node)])->remaining_size;
}

} // namespace

TEST_CASE("__cntlzw counts a 32-bit value's leading zeros, 32 for zero") {
    CHECK_EQ(__cntlzw(0u), 32);
    CHECK_EQ(__cntlzw(1u), 31);
    CHECK_EQ(__cntlzw(0x80000000u), 0);
    CHECK_EQ(__cntlzw(0x00010000u), 15);
}

TEST_CASE("__lhbrx reverses a value's bytes, at an offset and unaligned") {
    const uint16_t value = 0x1234;
    CHECK_EQ(__lhbrx(&value, 0), 0x3412);
    unsigned char bytes[5] = {};
    std::memcpy(bytes + 3, &value, sizeof value);
    CHECK_EQ(__lhbrx(bytes, 3), 0x3412);
    CHECK_EQ(__lhbrx(bytes + 1, 2), 0x3412);
}

TEST_CASE("__fabs clears the sign only, and a NaN keeps its payload") {
    CHECK_EQ(bits_of(__fabs(-0.0)), bits_of(0.0));
    CHECK_EQ(bits_of(__fabs(std::bit_cast<double>(0xfff8000000000123ull))), 0x7ff8000000000123ull);
    CHECK_EQ(bits_of(__fabs(-2.0)), bits_of(2.0));
    CHECK_EQ(std::bit_cast<uint32_t>(__fabsf(-0.0f)), 0u);
}

TEST_CASE("__frsqrte and __fres give sonar/legacy/fp.h's estimates, __fres as a float") {
    const double inputs[] = {1.0, 2.0, 0.3, 1e-30, -4.0, 0.0};
    for (const double x : inputs) {
        CHECK_EQ(bits_of(__frsqrte(x)), bits_of(sl_fp_frsqrte(x)));
        CHECK_EQ(std::bit_cast<uint32_t>(__fres(x)), std::bit_cast<uint32_t>(static_cast<float>(sl_fp_fres(x))));
    }
    static_assert(std::is_same_v<decltype(__fres(2.0)), float>);
    static_assert(std::is_same_v<decltype(__frsqrte(2.0)), double>);
}

TEST_CASE("the fused intrinsics round once, through sonar/legacy/fp.h, on floats and doubles") {
    // 1 + 2^-23 squared is 1 + 2^-22 + 2^-46: rounded once it keeps the 2^-46 against -(1 + 2^-22), and rounded
    // twice it is gone.
    const float a = 1.0f + 0x1p-23f;
    const float b = -(1.0f + 0x1p-22f);
    CHECK_EQ(__fmadds(a, a, b), 0x1p-46f);
    CHECK_EQ(__fmsubs(a, a, -b), 0x1p-46f);
    CHECK_EQ(__fnmadds(a, a, b), -0x1p-46f);
    CHECK_EQ(__fnmsubs(a, a, -b), -0x1p-46f);
    const double d = 1.0 + 0x1p-52;
    const double e = -(1.0 + 0x1p-51);
    CHECK_EQ(__fmadd(d, d, e), 0x1p-104);
    CHECK_EQ(__fmsub(d, d, -e), 0x1p-104);
    CHECK_EQ(__fnmadd(d, d, e), -0x1p-104);
    CHECK_EQ(__fnmsub(d, d, -e), -0x1p-104);
    // A double operand is taken as a float, as CodeWarrior's prototype takes it.
    CHECK_EQ(std::bit_cast<uint32_t>(__fmadds(0.1, 3.0, 0.0)), std::bit_cast<uint32_t>(sl_fp_madds(0.1f, 3.0f, 0.0f)));
    static_assert(std::is_same_v<decltype(__fmadds(1.0f, 2.0f, 3.0f)), float>);
    static_assert(std::is_same_v<decltype(__fmadd(1.0, 2.0, 3.0)), double>);
    for (uint32_t i = 0; i < 4096; ++i) {
        const float x = std::bit_cast<float>(0x3f800000u + i * 0x9e37u);
        const float y = std::bit_cast<float>(0xbf000000u + i * 0x7f4au);
        const float z = std::bit_cast<float>(0x3e000000u + i * 0x3c6du);
        CHECK_EQ(std::bit_cast<uint32_t>(__fmadds(x, y, z)), std::bit_cast<uint32_t>(sl_fp_madds(x, y, z)));
        CHECK_EQ(std::bit_cast<uint32_t>(__fnmsubs(x, y, z)), std::bit_cast<uint32_t>(sl_fp_nmsubs(x, y, z)));
    }
}

TEST_CASE("__abs is two's complement, so INT_MIN stays INT_MIN") {
    CHECK_EQ(__abs(-5), 5);
    CHECK_EQ(__abs(0), 0);
    CHECK_EQ(__abs(INT_MIN), INT_MIN);
}

TEST_CASE("__memcpy, __dcbt, __alloca and __sync do what they say") {
    char copy[4];
    __memcpy(copy, "abc", 4);
    CHECK(std::strcmp(copy, "abc") == 0);
    int touched = 0;
    __dcbt(copy, touched++);
    CHECK_EQ(touched, 1);
    auto* stack = static_cast<char*>(__alloca(16));
    std::memset(stack, 0x5a, 16);
    CHECK_EQ(stack[15], 0x5a);
    __sync();
}

TEST_CASE("__declspec(section) data keeps its value") {
    CHECK_EQ(cw_data, 7);
    CHECK_EQ(cw_sdata2, 1.5f);
}

TEST_CASE("a union's members may be named like the types they hold") {
    static_assert(sizeof(cw_wgpipe) == 8);
    cw_wgpipe pipe{};
    pipe.f32 = 1.5f;
    CHECK_EQ(pipe.f32, 1.5f);
    pipe.s16 = -2;
    CHECK_EQ(pipe.s16, -2);
    pipe.u32 = 0x12345678u;
    CHECK_EQ(pipe.u32, 0x12345678u);
}

TEST_CASE("a __declspec(weak) definition gives way to a strong one") { CHECK_EQ(sl_test_cw_weak_call(), 2); }

TEST_CASE("the intrinsics compile as C, with the same results") { CHECK_EQ(sl_test_legacy_compiler_c(), 0); }

TEST_CASE("a copy past an array into the rest of its structure goes through, as on the console, under fortify 3") {
    CHECK_EQ(sl_test_legacy_fortify_c(), 0);
}

TEST_CASE("new runs no constructor when the class's operator new returns null, as CodeWarrior's code tests") {
    cw_pooled* object = new cw_pooled;
    CHECK_EQ(object->value, 5);
    delete object;
    cw_pool_full = true;
    cw_pooled* refused = new cw_pooled;
    cw_pool_full = false;
    CHECK(refused == nullptr);
}

TEST_CASE("a header reached by a negative unsigned index is the one before the block, as pointers wrap") {
    // Unless pointers wrap, Clang's UBSan reports the sum as an overflow, and with ASan Clang 23 folds the header's
    // shadow address to a constant that faults.
    cw_heap_node* heap = (cw_heap_node*)std::malloc(2 * sizeof(cw_heap_node));
    REQUIRE(heap != nullptr);
    heap[0].remaining_size = 0x40;
    CHECK_EQ(cw_block_size(&heap[1]), size_t{0x40});
    std::free(heap);
}

TEST_CASE("SL_CW_CTOR runs each unit's initializer before main, in link order, before the unit's own") {
    CHECK_EQ(sl_test_cw_ctor_count, 2);
    CHECK_EQ(sl_test_cw_ctor_log[0], 1);
    CHECK_EQ(sl_test_cw_ctor_log[1], 2);
#ifdef _WIN32
    // On Windows, .CRT$XCU runs every unit's SL_CW_CTOR in link order before .ctors runs dynamic initializers.
    CHECK_EQ(cw_count_at_dynamic_init, 2);
#else
    CHECK_EQ(cw_count_at_dynamic_init, 1);
#endif
}

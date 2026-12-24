// SPDX-License-Identifier: GPL-3.0-or-later
// The lowering of classic materials (render/material_lowering.hpp). Each program is built as a graph in which an
// operation on the same operands is made once, integer and boolean operations on constants are folded, and float
// operations are kept as the general shaders write them, each exact; then the operations no output needs are dropped
// and the rest emitted in order. The fragment program is lowered first: the vertex program writes only the varyings and
// components it reads.
#include "render/material_lowering.hpp"

#include "render/ray_cutouts.hpp"
#include "render/shadows.hpp"

#include <sonar/base/vector.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <span>
#include <utility>

namespace sonar::render {
namespace {

namespace ir = material_ir;
using ir::Interpolation;
using ir::Op;
using ir::Scalar;
using ir::Stage;
using ir::Type;
using ir::Value;

constexpr Scalar boolean = Scalar::boolean, i32 = Scalar::i32, u32 = Scalar::u32, f32 = Scalar::f32;

constexpr Type of(Scalar s, uint32_t rows = 1) { return {s, static_cast<uint8_t>(rows), 1}; }

// The varying that gives the fragment program its draw's row of fragment blocks, flat.
constexpr uint32_t row_location = 12;

bool makes_no_value(Op op) {
    switch (op) {
    case Op::discard_if:
    case Op::color_out:
    case Op::depth_out:
    case Op::coverage_out:
    case Op::position_out:
    case Op::point_size_out:
    case Op::varying_out:
    case Op::loop_next:
    case Op::loop_end:
    case Op::if_begin:
    case Op::if_end: return true;
    default: return false;
    }
}
bool is_loop(Op op) {
    return op == Op::loop_begin || op == Op::loop_carry || op == Op::loop_next || op == Op::loop_end;
}
bool is_if(Op op) { return op == Op::if_begin || op == Op::if_end || op == Op::if_merge; }
bool is_ray_body(Op op) {
    return op == Op::ray_candidates || op == Op::ray_candidate_barycentrics || op == Op::ray_candidates_end ||
           op == Op::ray_nearest_end || op == Op::ray_nearest_hit_end;
}
bool is_sample(Op op) {
    return op == Op::sample || op == Op::sample_bias || op == Op::sample_grad || op == Op::sample_level ||
           op == Op::sample_array_level;
}
bool integral(Scalar s) { return s == boolean || s == i32 || s == u32; }

// One component of a constant integer or boolean operation, or false where it is not folded: a shift of 32 or more,
// a clamp whose bounds cross, or an operation the folding leaves alone.
bool evaluate(Op op, Scalar s, uint32_t a, uint32_t b, uint32_t c, uint32_t* r) {
    const bool sign = s == i32;
    const auto less = [sign](uint32_t x, uint32_t y) {
        return sign ? static_cast<int32_t>(x) < static_cast<int32_t>(y) : x < y;
    };
    switch (op) {
    case Op::add: *r = a + b; return true;
    case Op::sub: *r = a - b; return true;
    case Op::mul: *r = a * b; return true;
    case Op::neg: *r = 0u - a; return true;
    case Op::shl:
        if (b >= 32u) {
            return false;
        }
        *r = a << b;
        return true;
    case Op::shr:
        if (b >= 32u) {
            return false;
        }
        *r = sign ? static_cast<uint32_t>(static_cast<int32_t>(a) >> b) : a >> b;
        return true;
    case Op::bit_and: *r = a & b; return true;
    case Op::bit_or: *r = a | b; return true;
    case Op::bit_xor: *r = a ^ b; return true;
    case Op::bit_not: *r = ~a; return true;
    case Op::min: *r = less(b, a) ? b : a; return true;
    case Op::max: *r = less(a, b) ? b : a; return true;
    case Op::clamp: {
        if (less(c, b)) {
            return false;
        }
        const uint32_t low = less(a, b) ? b : a;
        *r = less(c, low) ? c : low;
        return true;
    }
    case Op::abs: *r = static_cast<int32_t>(a) < 0 ? 0u - a : a; return true;
    case Op::eq: *r = a == b ? 1u : 0u; return true;
    case Op::ne: *r = a != b ? 1u : 0u; return true;
    case Op::lt: *r = less(a, b) ? 1u : 0u; return true;
    case Op::le: *r = less(b, a) ? 0u : 1u; return true;
    case Op::gt: *r = less(b, a) ? 1u : 0u; return true;
    case Op::ge: *r = less(a, b) ? 0u : 1u; return true;
    case Op::logical_and: *r = a & b; return true;
    case Op::logical_or: *r = a | b; return true;
    case Op::logical_not: *r = a ^ 1u; return true;
    default: return false;
    }
}

// What a program declares beside its textures, which are those its samples use.
struct ProgramResources {
    uint32_t storage_buffers;
    uint32_t uniform_rows;       // 0: no uniform buffer
    uint32_t shadow_textures;    // a receiver's shadow textures' slots, a bit each, declared whether read or not
    bool ray_scene;              // a ray receiver's scene of rays, declared after the storage buffers, read or not
    uint32_t array_textures = 0; // non-compare 2D array texture slots (e.g. raw shadow depth for PCSS), a bit each
};

// The varyings a fragment program reads: each location's type, interpolation and the components read.
struct Varyings {
    std::array<Type, 16> type{};
    std::array<uint8_t, 16> mask{}; // 0: not read
    std::array<Interpolation, 16> interpolation{};
};

// A program as it is lowered. Values are hash-consed: an instruction equal to one made before is that one. Outputs
// and discards are not. Once an allocation fails, every operation returns value 0 and finish reports it.
class Graph {
  public:
    explicit Graph(Stage stage) : stage_(stage) {}

    Type type(Value v) const { return node(v).type; }
    uint32_t rows(Value v) const { return node(v).type.rows; }
    void set_early_fragment_tests() { early_ = true; }
    // A contracted graph's float arithmetic is not exact, and its constants and identities fold.
    void set_contracted(bool c) { contracted_ = c; }
    bool contracted() const { return contracted_; }

    // Constants.
    Value constant(Type t, std::span<const uint32_t> bits) {
        return make(Op::constant, t, {}, std::span<const uint32_t>(bits.data(), t.rows));
    }
    Value scalar_constant(Scalar s, uint32_t bits) { return constant(of(s), std::span<const uint32_t>(&bits, 1)); }
    Value cu(uint32_t v) { return scalar_constant(u32, v); }
    Value ci(int32_t v) { return scalar_constant(i32, static_cast<uint32_t>(v)); }
    Value cf(float v) { return scalar_constant(f32, std::bit_cast<uint32_t>(v)); }
    Value cf_bits(uint32_t v) { return scalar_constant(f32, v); }
    Value cb(bool v) { return scalar_constant(boolean, v ? 1u : 0u); }
    Value zero(Type t) {
        const std::array<uint32_t, 4> bits{};
        return constant(t, bits);
    }
    // A scalar repeated n times; a vector as it is.
    Value splat(Value scalar, uint32_t n) {
        if (n <= 1u || rows(scalar) != 1u) {
            return scalar;
        }
        const Type t = of(type(scalar).scalar, n);
        return n == 2u   ? make(Op::construct, t, {scalar, scalar})
               : n == 3u ? make(Op::construct, t, {scalar, scalar, scalar})
                         : make(Op::construct, t, {scalar, scalar, scalar, scalar});
    }

    // Arithmetic. A scalar beside a vector is splat to its rows; a float add, sub, mul and div is exact.
    Value add(Value a, Value b) { return binary(Op::add, a, b); }
    Value sub(Value a, Value b) { return binary(Op::sub, a, b); }
    Value mul(Value a, Value b) { return binary(Op::mul, a, b); }
    Value div(Value a, Value b) { return binary(Op::div, a, b); }
    Value neg(Value a) { return make(Op::neg, type(a), {a}); }
    Value shl(Value a, Value amount) { return shift(Op::shl, a, amount); }
    Value shr(Value a, Value amount) { return shift(Op::shr, a, amount); }
    Value band(Value a, Value b) { return binary(Op::bit_and, a, b); }
    Value bor(Value a, Value b) { return binary(Op::bit_or, a, b); }
    Value bnot(Value a) { return make(Op::bit_not, type(a), {a}); }
    Value min(Value a, Value b) { return binary(Op::min, a, b); }
    Value max(Value a, Value b) { return binary(Op::max, a, b); }
    Value clamp(Value x, Value lo, Value hi) {
        const uint32_t n = rows(x);
        return make(Op::clamp, type(x), {x, splat(lo, n), splat(hi, n)});
    }
    Value abs(Value a) { return make(Op::abs, type(a), {a}); }
    Value to(Value a, Scalar s) { return make(Op::convert, of(s, rows(a)), {a}); }
    Value cast(Value a, Scalar s) { return make(Op::bitcast, of(s, rows(a)), {a}); }

    // Compares and logic.
    Value compare(Op op, Value a, Value b) {
        const uint32_t n = std::max(rows(a), rows(b));
        return make(op, of(boolean, n), {splat(a, n), splat(b, n)});
    }
    Value eq(Value a, Value b) { return compare(Op::eq, a, b); }
    Value ne(Value a, Value b) { return compare(Op::ne, a, b); }
    Value lt(Value a, Value b) { return compare(Op::lt, a, b); }
    Value le(Value a, Value b) { return compare(Op::le, a, b); }
    Value gt(Value a, Value b) { return compare(Op::gt, a, b); }
    Value ge(Value a, Value b) { return compare(Op::ge, a, b); }
    Value is_nan(Value a) { return make(Op::is_nan, of(boolean, rows(a)), {a}); }
    Value land(Value a, Value b) { return make(Op::logical_and, type(a), {a, b}); }
    Value lor(Value a, Value b) { return make(Op::logical_or, type(a), {a, b}); }
    Value lnot(Value a) { return make(Op::logical_not, type(a), {a}); }
    Value sel(Value c, Value a, Value b) {
        const uint32_t n = std::max(rows(a), rows(b));
        return make(Op::select, of(type(a).scalar, n), {splat(c, n), splat(a, n), splat(b, n)});
    }

    // Composites.
    Value extract(Value v, uint32_t k) {
        return make(Op::extract, of(type(v).scalar), {v}, std::span<const uint32_t>(&k, 1));
    }
    Value construct(std::span<const Value> parts) {
        uint32_t n = 0;
        for (const Value p : parts) {
            n += rows(p);
        }
        return make(Op::construct, of(type(parts[0]).scalar, n), parts);
    }
    Value construct(std::initializer_list<Value> parts) {
        return construct(std::span<const Value>(parts.begin(), parts.size()));
    }

    // Math and derivatives.
    Value round_even(Value a) { return make(Op::round_even, type(a), {a}); }
    Value sqrt(Value a) { return make(Op::sqrt, type(a), {a}); }
    Value rsqrt(Value a) { return make(Op::inverse_sqrt, type(a), {a}); }
    Value exp2(Value a) { return make(Op::exp2, type(a), {a}); }
    Value log2(Value a) { return make(Op::log2, type(a), {a}); }
    Value sin(Value a) { return make(Op::sin, type(a), {a}); }
    Value cos(Value a) { return make(Op::cos, type(a), {a}); }
    Value ddx(Value a) { return make(Op::ddx, type(a), {a}); }
    Value ddy(Value a) { return make(Op::ddy, type(a), {a}); }
    Value sample_bias(uint32_t slot, Value at, Value bias) {
        return make(Op::sample_bias, of(f32, 4), {at, bias}, std::span<const uint32_t>(&slot, 1));
    }
    Value sample_grad(uint32_t slot, Value at, Value dx, Value dy) {
        return make(Op::sample_grad, of(f32, 4), {at, dx, dy}, std::span<const uint32_t>(&slot, 1));
    }
    Value sample_level(uint32_t slot, Value at, Value level) {
        return make(Op::sample_level, of(f32, 4), {at, level}, std::span<const uint32_t>(&slot, 1));
    }
    // The shadow texture at slot, which finish declares after the textures below it.
    Value sample_compare(uint32_t slot, Value at, Value reference) {
        return make(Op::sample_compare, of(f32), {at, reference}, std::span<const uint32_t>(&slot, 1));
    }
    // Non-compare explicit-LOD read of a 2D array texture at slot (e.g. raw shadow map depth for PCSS blocker search).
    Value sample_array_level(uint32_t slot, Value at, Value level) {
        return make(Op::sample_array_level, of(f32, 4), {at, level}, std::span<const uint32_t>(&slot, 1));
    }
    // Whether a ray through the scene of rays at slot, which finish declares, meets a draw of mask: origin and least
    // length, direction and greatest length.
    Value ray_blocked(uint32_t slot, Value origin, Value ray, Value mask) {
        return make(Op::ray_blocked, of(boolean), {origin, ray, mask}, std::span<const uint32_t>(&slot, 1));
    }
    // A ray's candidates through that scene, as ray_blocked's ray: the body that follows runs for each hit on a draw
    // that is not opaque, with its instance's custom index and its triangle, and its barycentrics; its end commits the
    // hit where commit is and gives whether a hit, opaque or committed, was met. What a body makes is not shared with
    // what comes after it.
    Value ray_candidates(uint32_t slot, Value origin, Value ray, Value mask) {
        return make(Op::ray_candidates, of(u32, 2), {origin, ray, mask}, std::span<const uint32_t>(&slot, 1));
    }
    Value ray_candidate_barycentrics(Value candidate) {
        return make(Op::ray_candidate_barycentrics, of(f32, 2), {candidate});
    }
    Value ray_candidates_end(Value candidate, Value commit) {
        return make(Op::ray_candidates_end, of(boolean), {candidate, commit});
    }
    // The end of a body that keeps the nearest hit committed, opaque or a candidate, not the first: its length along
    // the ray, -1 for none.
    Value ray_nearest_end(Value candidate, Value commit) {
        return make(Op::ray_nearest_end, of(f32), {candidate, commit});
    }
    Value ray_nearest_hit_end(Value candidate, Value commit) {
        return make(Op::ray_nearest_hit_end, of(u32, 2), {candidate, commit});
    }

    // Inputs and fetches.
    Value load(uint32_t slot, Value index, uint32_t count = 1) {
        const std::array<uint32_t, 2> literals{slot, count};
        return make(Op::storage_load, of(u32, count), {index}, literals);
    }
    Value uniform_load(uint32_t slot, Value row) {
        return make(Op::uniform_load, of(u32, 4), {row}, std::span<const uint32_t>(&slot, 1));
    }
    Value attribute(uint32_t location, Type t) {
        return make(Op::attribute, t, {}, std::span<const uint32_t>(&location, 1));
    }
    Value varying(uint32_t location, Type t, Interpolation interpolation) {
        const std::array<uint32_t, 2> literals{location, static_cast<uint32_t>(interpolation)};
        return make(Op::varying, t, {}, literals);
    }
    Value vertex_index() { return make(Op::vertex_index, of(u32), {}); }
    Value frag_coord() { return make(Op::frag_coord, of(f32, 4), {}); }
    Value front_facing() { return make(Op::front_facing, of(boolean), {}); }

    // Outputs and discards.
    void color_out(Value v, uint32_t target) {
        make(Op::color_out, ir::no_type, {v}, std::span<const uint32_t>(&target, 1));
    }
    void depth_out(Value v) { make(Op::depth_out, ir::no_type, {v}); }
    // The fragment's samples that are written, a bit each from bit 0.
    void coverage_out(Value v) { make(Op::coverage_out, ir::no_type, {v}); }
    void position_out(Value v) { make(Op::position_out, ir::no_type, {v}); }
    void point_size_out(Value v) { make(Op::point_size_out, ir::no_type, {v}); }
    void varying_out(Value v, uint32_t location, Interpolation interpolation) {
        const std::array<uint32_t, 2> literals{location, static_cast<uint32_t>(interpolation)};
        make(Op::varying_out, ir::no_type, {v}, literals);
    }
    void discard_if(Value c) { make(Op::discard_if, ir::no_type, {c}); }

    // A counted loop: its index, from 0 while below count; a carry for each value the body changes, made directly
    // after; the body; each carry's next; the end. What a loop makes is not shared with what comes after it, but for
    // its carries.
    Value loop_begin(Value count) { return make(Op::loop_begin, of(u32), {count}); }
    Value loop_carry(Value initial) { return make(Op::loop_carry, type(initial), {initial}); }
    void loop_next(Value carry, Value next) { make(Op::loop_next, ir::no_type, {carry, next}); }
    void loop_end() { make(Op::loop_end, ir::no_type, {}); }
    void if_begin(Value cond) { make(Op::if_begin, ir::no_type, {cond}); }
    void if_end() { make(Op::if_end, ir::no_type, {}); }
    Value if_merge(Value before, Value inside) { return make(Op::if_merge, type(before), {before, inside}); }

    // Drops what no output needs, emits the rest in order with its resources, and finishes the program; the
    // varyings it reads into *varyings when that is not null.
    [[nodiscard]] sl_result finish(const ProgramResources& resources, ir::Program* out, Varyings* varyings,
                                   ir::Error* error);

    // The nodes as made, each operand earlier than its reader, for a pass that copies them into another graph.
    size_t size() const { return nodes_.size(); }
    const ir::Instruction& at(uint32_t id) const { return nodes_[id]; }
    bool early_fragment_tests() const { return early_; }
    bool failed() const { return failed_; }
    // Another graph's node, its operands these.
    Value copy(const ir::Instruction& in, std::span<const Value> operands) {
        return make(in.op, in.type, operands.first(in.operand_count),
                    std::span<const uint32_t>(in.literals.data(), in.literal_count));
    }

  private:
    Value make(Op op, Type t, std::initializer_list<Value> operands, std::span<const uint32_t> literals = {}) {
        return make(op, t, std::span<const Value>(operands.begin(), operands.size()), literals);
    }
    Value make(Op op, Type t, std::span<const Value> operands, std::span<const uint32_t> literals = {});
    bool fold(const ir::Instruction& in, Value* out);
    bool fold_float(const ir::Instruction& in, const std::array<ir::Instruction, 4>& ops, Value* out);
    Value intern(const ir::Instruction& in);
    Value append(const ir::Instruction& in);
    bool grow();
    Value fail() {
        failed_ = true;
        return {0};
    }
    ir::Instruction node(Value v) const {
        if (v.id < nodes_.size()) {
            return nodes_[v.id];
        }
        ir::Instruction none{};
        none.op = Op::constant;
        none.type = of(f32);
        none.literal_count = 1;
        return none;
    }
    Value binary(Op op, Value a, Value b) {
        const uint32_t n = std::max(rows(a), rows(b));
        return make(op, of(type(a).scalar, n), {splat(a, n), splat(b, n)});
    }
    Value shift(Op op, Value a, Value amount) { return make(op, type(a), {a, splat(amount, rows(a))}); }
    Value keep(const ir::Instruction& in, uint32_t k) { return {in.operands[k]}; }

    static uint32_t hash(const ir::Instruction& in);
    static bool same(const ir::Instruction& a, const ir::Instruction& b);

    // Whether node id is in a loop or a ray body that has ended.
    bool in_ended_loop(uint32_t id) const {
        for (uint32_t l = 0; l < loops_; ++l) {
            if (id >= ended_[l][0] && id < ended_[l][1]) {
                return true;
            }
        }
        for (uint32_t l = 0; l < bodies_; ++l) {
            if (id >= ended_bodies_[l][0] && id < ended_bodies_[l][1]) {
                return true;
            }
        }
        for (uint32_t l = 0; l < ifs_; ++l) {
            if (id >= ended_ifs_[l][0] && id < ended_ifs_[l][1]) {
                return true;
            }
        }
        return false;
    }

    Vector<ir::Instruction> nodes_;
    Vector<uint32_t> slots_; // a hashed instruction's index + 1, or 0
    uint32_t hashed_ = 0;
    uint32_t loop_ = ir::no_instruction; // the open loop's loop_begin
    uint32_t loops_ = 0;                 // ended, each by its loop_begin and loop_end
    std::array<std::array<uint32_t, 2>, ir::max_loops> ended_{};
    uint32_t body_ = ir::no_instruction; // the open ray body's ray_candidates
    uint32_t bodies_ = 0;                // ended, each by its ray_candidates and its end
    std::array<std::array<uint32_t, 2>, ir::max_ray_bodies> ended_bodies_{};
    uint32_t if_depth_ = 0;
    std::array<uint32_t, ir::max_if_depth> if_stack_{};
    uint32_t ifs_ = 0;
    std::array<std::array<uint32_t, 2>, ir::max_ifs> ended_ifs_{};
    Stage stage_;
    bool early_ = false;
    bool failed_ = false;
    bool contracted_ = false;
};

uint32_t Graph::hash(const ir::Instruction& in) {
    uint64_t h = 0xcbf29ce484222325u;
    const auto mix = [&h](uint32_t w) { h = (h ^ w) * 0x100000001b3u; };
    mix(static_cast<uint32_t>(in.op) | (in.exact ? 0x100u : 0u) | (static_cast<uint32_t>(in.type.scalar) << 9) |
        (static_cast<uint32_t>(in.type.rows) << 12) | (static_cast<uint32_t>(in.type.columns) << 16) |
        (static_cast<uint32_t>(in.operand_count) << 20) | (static_cast<uint32_t>(in.literal_count) << 24));
    for (uint32_t k = 0; k < in.operand_count; ++k) {
        mix(in.operands[k]);
    }
    for (uint32_t k = 0; k < in.literal_count; ++k) {
        mix(in.literals[k]);
    }
    return static_cast<uint32_t>(h ^ (h >> 32));
}

bool Graph::same(const ir::Instruction& a, const ir::Instruction& b) {
    if (a.op != b.op || a.exact != b.exact || a.type != b.type || a.operand_count != b.operand_count ||
        a.literal_count != b.literal_count) {
        return false;
    }
    for (uint32_t k = 0; k < a.operand_count; ++k) {
        if (a.operands[k] != b.operands[k]) {
            return false;
        }
    }
    for (uint32_t k = 0; k < a.literal_count; ++k) {
        if (a.literals[k] != b.literals[k]) {
            return false;
        }
    }
    return true;
}

// A contracted graph's float constants and identities: x + 0, x - 0, x * 1, x * 0, x / 1, and operations on
// constants, which the host works out.
bool Graph::fold_float(const ir::Instruction& in, const std::array<ir::Instruction, 4>& ops, Value* out) {
    const uint32_t n = in.operand_count;
    bool constants = true;
    for (uint32_t k = 0; k < n; ++k) {
        constants = constants && ops[k].op == Op::constant;
    }
    const auto f = [&ops](uint32_t k, uint32_t c) {
        return std::bit_cast<float>(ops[k].literals[ops[k].literal_count == 1 ? 0u : c]);
    };
    if (constants) {
        std::array<uint32_t, 4> bits{};
        for (uint32_t c = 0; c < in.type.rows; ++c) {
            float r = 0.0f;
            switch (in.op) {
            case Op::add: r = f(0, c) + f(1, c); break;
            case Op::sub: r = f(0, c) - f(1, c); break;
            case Op::mul: r = f(0, c) * f(1, c); break;
            case Op::div: r = f(0, c) / f(1, c); break;
            case Op::neg: r = -f(0, c); break;
            case Op::min: r = std::min(f(0, c), f(1, c)); break;
            case Op::max: r = std::max(f(0, c), f(1, c)); break;
            case Op::clamp: r = std::min(std::max(f(0, c), f(1, c)), f(2, c)); break;
            default: return false;
            }
            bits[c] = std::bit_cast<uint32_t>(r);
        }
        *out = constant(in.type, bits);
        return true;
    }
    // A constant all of whose components are the float v.
    const auto is = [&ops, n](uint32_t k, float v) {
        if (k >= n || ops[k].op != Op::constant) {
            return false;
        }
        for (uint32_t c = 0; c < ops[k].literal_count; ++c) {
            if (std::bit_cast<float>(ops[k].literals[c]) != v) {
                return false;
            }
        }
        return true;
    };
    switch (in.op) {
    case Op::add:
        if (is(1, 0.0f)) {
            *out = keep(in, 0);
            return true;
        }
        if (is(0, 0.0f)) {
            *out = keep(in, 1);
            return true;
        }
        return false;
    case Op::sub:
        if (is(1, 0.0f)) {
            *out = keep(in, 0);
            return true;
        }
        return false;
    case Op::mul:
        if (is(1, 1.0f)) {
            *out = keep(in, 0);
            return true;
        }
        if (is(0, 1.0f)) {
            *out = keep(in, 1);
            return true;
        }
        if (is(0, 0.0f) || is(1, 0.0f)) {
            *out = zero(in.type);
            return true;
        }
        return false;
    case Op::div:
        if (is(1, 1.0f)) {
            *out = keep(in, 0);
            return true;
        }
        return false;
    default: return false;
    }
}

Value Graph::make(Op op, Type t, std::span<const Value> operands, std::span<const uint32_t> literals) {
    if (failed_) {
        return {0};
    }
    ir::Instruction in{};
    in.op = op;
    in.type = t;
    in.exact = !contracted_ && t.scalar == f32 && (op == Op::add || op == Op::sub || op == Op::mul || op == Op::div);
    in.operand_count = static_cast<uint8_t>(operands.size());
    in.literal_count = static_cast<uint8_t>(literals.size());
    for (size_t k = 0; k < operands.size() && k < 4; ++k) {
        in.operands[k] = operands[k].id;
    }
    for (size_t k = 0; k < literals.size() && k < 4; ++k) {
        in.literals[k] = literals[k];
    }
    if (is_loop(op)) {
        const Value v = append(in);
        if (op == Op::loop_begin) {
            loop_ = v.id;
        } else if (op == Op::loop_end && loop_ != ir::no_instruction) {
            if (loops_ < ir::max_loops) {
                ended_[loops_++] = {loop_, v.id};
            }
            loop_ = ir::no_instruction;
        }
        return v;
    }
    if (is_if(op)) {
        const Value v = append(in);
        if (op == Op::if_begin && if_depth_ < ir::max_if_depth) {
            if_stack_[if_depth_++] = v.id;
        } else if (op == Op::if_end && if_depth_ > 0) {
            const uint32_t start = if_stack_[--if_depth_];
            if (ifs_ < ir::max_ifs) {
                ended_ifs_[ifs_++] = {start, v.id};
            }
        }
        return v;
    }
    if (is_ray_body(op)) {
        const Value v = append(in);
        if (op == Op::ray_candidates) {
            body_ = v.id;
        } else if ((op == Op::ray_candidates_end || op == Op::ray_nearest_end || op == Op::ray_nearest_hit_end) &&
                   body_ != ir::no_instruction) {
            if (bodies_ < ir::max_ray_bodies) {
                ended_bodies_[bodies_++] = {body_, v.id};
            }
            body_ = ir::no_instruction;
        }
        return v;
    }
    Value folded{};
    if (fold(in, &folded)) {
        return folded;
    }
    if (failed_) {
        return {0};
    }
    return makes_no_value(op) ? append(in) : intern(in);
}

// Folds integer and boolean operations on constants, their identities, selects, composites and bitcasts. Float
// arithmetic, conversions and the math are never folded: the GPU computes them, so their results are its own.
bool Graph::fold(const ir::Instruction& in, Value* out) {
    const uint32_t n = in.operand_count;
    std::array<ir::Instruction, 4> ops{};
    for (uint32_t k = 0; k < n && k < 4; ++k) {
        ops[k] = node(Value{in.operands[k]});
    }
    // The bits of a constant whose components are all equal.
    const auto splat_of = [&ops, n](uint32_t k, uint32_t* bits) {
        if (k >= n || ops[k].op != Op::constant) {
            return false;
        }
        for (uint32_t c = 1; c < ops[k].literal_count; ++c) {
            if (ops[k].literals[c] != ops[k].literals[0]) {
                return false;
            }
        }
        *bits = ops[k].literals[0];
        return true;
    };
    switch (in.op) {
    case Op::discard_if: {
        uint32_t c = 0;
        if (splat_of(0, &c) && c == 0u) {
            *out = {0};
            return true;
        }
        return false;
    }
    case Op::extract: {
        uint32_t k = in.literals[0];
        const ir::Instruction& v = ops[0];
        if (v.op == Op::constant) {
            *out = scalar_constant(in.type.scalar, v.literals[k]);
            return true;
        }
        if (v.op == Op::construct) {
            for (uint32_t p = 0; p < v.operand_count; ++p) {
                const Value part{v.operands[p]};
                const uint32_t r = rows(part);
                if (k < r) {
                    *out = r == 1u ? part : extract(part, k);
                    return true;
                }
                k -= r;
            }
        }
        return false;
    }
    case Op::construct: {
        bool constants = true;
        for (uint32_t k = 0; k < n; ++k) {
            constants = constants && ops[k].op == Op::constant;
        }
        if (constants) {
            std::array<uint32_t, 4> bits{};
            uint32_t at = 0;
            for (uint32_t k = 0; k < n; ++k) {
                for (uint32_t c = 0; c < ops[k].literal_count && at < 4; ++c) {
                    bits[at++] = ops[k].literals[c];
                }
            }
            *out = constant(in.type, bits);
            return true;
        }
        // The components of one vector, in order: that vector.
        const Value source{ops[0].operands[0]};
        if (ops[0].op != Op::extract || type(source) != in.type) {
            return false;
        }
        for (uint32_t k = 0; k < n; ++k) {
            if (ops[k].op != Op::extract || ops[k].operands[0] != source.id || ops[k].literals[0] != k) {
                return false;
            }
        }
        *out = source;
        return true;
    }
    case Op::bitcast:
        if (ops[0].type == in.type) {
            *out = keep(in, 0);
            return true;
        }
        if (ops[0].op == Op::constant) {
            *out = constant(in.type, std::span<const uint32_t>(ops[0].literals.data(), ops[0].literal_count));
            return true;
        }
        if (ops[0].op == Op::bitcast) {
            *out = cast(Value{ops[0].operands[0]}, in.type.scalar);
            return true;
        }
        return false;
    case Op::select: {
        if (in.operands[1] == in.operands[2]) {
            *out = keep(in, 1);
            return true;
        }
        uint32_t c = 0, a = 0, b = 0;
        if (splat_of(0, &c)) {
            *out = keep(in, c != 0u ? 1u : 2u);
            return true;
        }
        if (in.type.scalar == boolean && splat_of(1, &a) && splat_of(2, &b)) {
            *out = a != 0u ? keep(in, 0) : lnot(keep(in, 0)); // a and b differ: they are not the same constant
            return true;
        }
        return false;
    }
    default: break;
    }
    const Scalar s = n > 0 ? ops[0].type.scalar : in.type.scalar;
    if (contracted_ && n > 0 && s == f32 && in.type.scalar == f32) {
        return fold_float(in, ops, out);
    }
    if (n == 0 || !integral(s)) {
        return false;
    }
    bool constants = true;
    for (uint32_t k = 0; k < n; ++k) {
        constants = constants && ops[k].op == Op::constant;
    }
    if (constants) {
        std::array<uint32_t, 4> bits{};
        const auto component = [&ops](uint32_t k, uint32_t c) {
            return ops[k].literals[ops[k].literal_count == 1 ? 0u : c];
        };
        for (uint32_t c = 0; c < in.type.rows; ++c) {
            if (!evaluate(in.op, s, component(0, c), n > 1 ? component(1, c) : 0u, n > 2 ? component(2, c) : 0u,
                          &bits[c])) {
                return false;
            }
        }
        *out = constant(in.type, bits);
        return true;
    }
    // Identities, with one operand a constant all of whose components are equal.
    uint32_t a = 0, b = 0;
    const bool ka = splat_of(0, &a), kb = splat_of(1, &b);
    const auto all = [this, &in](uint32_t bits) {
        const std::array<uint32_t, 4> c{bits, bits, bits, bits};
        return constant(in.type, c);
    };
    switch (in.op) {
    case Op::add:
    case Op::bit_or:
    case Op::bit_xor:
        if (kb && b == 0u) {
            *out = keep(in, 0);
            return true;
        }
        if (ka && a == 0u) {
            *out = keep(in, 1);
            return true;
        }
        if (in.op == Op::bit_or && ((ka && a == ~0u) || (kb && b == ~0u))) {
            *out = all(~0u);
            return true;
        }
        return false;
    case Op::sub:
        if (kb && b == 0u) {
            *out = keep(in, 0);
            return true;
        }
        return false;
    case Op::mul:
    case Op::bit_and: {
        const uint32_t one = in.op == Op::mul ? 1u : ~0u;
        if (kb && b == one) {
            *out = keep(in, 0);
            return true;
        }
        if (ka && a == one) {
            *out = keep(in, 1);
            return true;
        }
        if ((ka && a == 0u) || (kb && b == 0u)) {
            *out = all(0u);
            return true;
        }
        return false;
    }
    case Op::shl:
    case Op::shr:
        if (kb && b == 0u) {
            *out = keep(in, 0);
            return true;
        }
        if (ka && a == 0u) {
            *out = all(0u);
            return true;
        }
        return false;
    case Op::bit_not:
    case Op::logical_not:
        if (ops[0].op == in.op) {
            *out = Value{ops[0].operands[0]};
            return true;
        }
        return false;
    case Op::logical_and:
    case Op::logical_or: {
        // x and true, x or false: x; x and false: false; x or true: true.
        const uint32_t unit = in.op == Op::logical_and ? 1u : 0u;
        if (kb) {
            *out = b == unit ? keep(in, 0) : all(b);
            return true;
        }
        if (ka) {
            *out = a == unit ? keep(in, 1) : all(a);
            return true;
        }
        return false;
    }
    case Op::eq:
    case Op::ne:
        if (s == boolean && (ka || kb)) {
            // eq(x, true) and ne(x, false): x; eq(x, false) and ne(x, true): not x.
            const Value x = keep(in, ka ? 1u : 0u);
            const uint32_t k = ka ? a : b;
            *out = (in.op == Op::eq) == (k != 0u) ? x : lnot(x);
            return true;
        }
        return false;
    case Op::min:
    case Op::max:
        if (in.operands[0] == in.operands[1]) {
            *out = keep(in, 0);
            return true;
        }
        return false;
    default: return false;
    }
}

bool Graph::grow() {
    if (!slots_.empty() && (hashed_ + 1u) * 2u <= slots_.size()) {
        return true;
    }
    const size_t size = slots_.empty() ? 256u : slots_.size() * 2u;
    Vector<uint32_t> slots;
    if (!slots.resize(size)) {
        return false;
    }
    const size_t mask = size - 1u;
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i] == 0u) {
            continue;
        }
        size_t h = hash(nodes_[slots_[i] - 1u]) & mask;
        while (slots[h] != 0u) {
            h = (h + 1u) & mask;
        }
        slots[h] = slots_[i];
    }
    slots_.swap(slots);
    return true;
}

Value Graph::intern(const ir::Instruction& in) {
    if (!grow()) {
        return fail();
    }
    const size_t mask = slots_.size() - 1u;
    size_t h = hash(in) & mask;
    while (slots_[h] != 0u) {
        const uint32_t id = slots_[h] - 1u;
        if (same(nodes_[id], in) && !in_ended_loop(id)) {
            return {id};
        }
        h = (h + 1u) & mask;
    }
    const Value v = append(in);
    if (failed_) {
        return v;
    }
    slots_[h] = v.id + 1u;
    ++hashed_;
    return v;
}

Value Graph::append(const ir::Instruction& in) {
    const auto id = static_cast<uint32_t>(nodes_.size());
    if (!nodes_.push_back(in)) {
        return fail();
    }
    return {id};
}

sl_result Graph::finish(const ProgramResources& resources, ir::Program* out, Varyings* varyings, ir::Error* error) {
    if (failed_) {
        return SL_ERROR_OUT_OF_MEMORY;
    }
    const size_t count = nodes_.size();
    Vector<uint8_t> live;
    Vector<uint32_t> remap;
    if (!live.resize(count) || !remap.resize(count)) {
        return SL_ERROR_OUT_OF_MEMORY;
    }
    // Live: the outputs and discards, each loop that a carry read after it or an output or discard in it needs, each
    // if that a live if_merge after it needs, and what they read; each operand is earlier than its reader.
    bool loop_live = false;
    uint32_t if_depth = 0;
    std::array<bool, ir::max_if_depth> if_live{};
    for (size_t i = count; i-- > 0;) {
        const ir::Instruction& in = nodes_[i];
        if (in.op == Op::loop_end) {
            // Only what comes after the loop has marked its carries yet.
            loop_live = false;
            for (size_t j = i; j-- > 0 && nodes_[j].op != Op::loop_begin && !loop_live;) {
                loop_live = (nodes_[j].op == Op::loop_carry && live[j] != 0) ||
                            (makes_no_value(nodes_[j].op) && !is_loop(nodes_[j].op) && !is_if(nodes_[j].op));
            }
        }
        if (in.op == Op::if_end) {
            bool needed = false;
            for (size_t j = i + 1; j < count && nodes_[j].op == Op::if_merge; ++j) {
                if (live[j] != 0) {
                    needed = true;
                    break;
                }
            }
            if (if_depth < ir::max_if_depth) {
                if_live[if_depth++] = needed;
            }
            if (needed) {
                live[i] = 1;
            }
        } else if (in.op == Op::if_begin) {
            const bool needed = if_depth > 0 ? if_live[--if_depth] : false;
            if (needed) {
                live[i] = 1;
            }
        } else if (is_loop(in.op) ? loop_live : makes_no_value(in.op)) {
            live[i] = 1;
        }
        if (live[i] != 0) {
            for (uint32_t k = 0; k < in.operand_count; ++k) {
                live[in.operands[k]] = 1;
            }
        }
    }
    uint32_t textures = 0;
    uint32_t shadows = resources.shadow_textures; // the shadow textures' slots, a bit each, declared or read
    uint32_t arrays = resources.array_textures;   // the 2D array textures' slots, a bit each, declared or read
    Varyings read{};
    for (size_t i = 0; i < count; ++i) {
        const ir::Instruction& in = nodes_[i];
        if (live[i] == 0) {
            continue;
        }
        if (is_sample(in.op)) {
            textures = std::max(textures, in.literals[0] + 1u);
        }
        if (in.op == Op::sample_compare && in.literals[0] < 32) {
            shadows |= 1u << in.literals[0];
        }
        if (in.op == Op::sample_array_level && in.literals[0] < 32) {
            arrays |= 1u << in.literals[0];
        }
        for (uint32_t k = 0; k < in.operand_count; ++k) {
            const ir::Instruction& v = nodes_[in.operands[k]];
            if (v.op != Op::varying) {
                continue;
            }
            const uint32_t location = v.literals[0];
            read.type[location] = v.type;
            read.interpolation[location] = static_cast<Interpolation>(v.literals[1]);
            const uint32_t bits = in.op == Op::extract ? 1u << in.literals[0] : (1u << v.type.rows) - 1u;
            read.mask[location] = static_cast<uint8_t>(read.mask[location] | bits);
        }
    }
    ir::Builder builder(stage_);
    // Every slot to the last read or the last shadow/array texture's, read or not, in order.
    if (shadows != 0) {
        textures = std::max(textures, 32u - static_cast<uint32_t>(std::countl_zero(shadows)));
    }
    if (arrays != 0) {
        textures = std::max(textures, 32u - static_cast<uint32_t>(std::countl_zero(arrays)));
    }
    for (uint32_t t = 0; t < textures; ++t) {
        if (t < 32 && (shadows >> t & 1u) != 0) {
            builder.declare_shadow_texture();
        } else if (t < 32 && (arrays >> t & 1u) != 0) {
            builder.declare_array_texture();
        } else {
            builder.declare_texture();
        }
    }
    for (uint32_t b = 0; b < resources.storage_buffers; ++b) {
        builder.declare_storage_buffer();
    }
    if (resources.ray_scene) {
        builder.declare_ray_scene();
    }
    if (resources.uniform_rows != 0) {
        builder.declare_uniform_buffer(resources.uniform_rows);
    }
    if (early_) {
        builder.set_early_fragment_tests();
    }
    for (size_t i = 0; i < count; ++i) {
        if (live[i] == 0) {
            continue;
        }
        const ir::Instruction& in = nodes_[i];
        std::array<Value, 4> operands{};
        for (uint32_t k = 0; k < in.operand_count; ++k) {
            operands[k] = Value{remap[in.operands[k]]};
        }
        remap[i] = builder
                       .emit(in.op, in.type, std::span<const Value>(operands.data(), in.operand_count),
                             std::span<const uint32_t>(in.literals.data(), in.literal_count), in.exact)
                       .id;
    }
    const sl_result result = std::move(builder).finish(out, error);
    if (result == SL_OK && varyings != nullptr) {
        *varyings = read;
    }
    return result;
}

using F3 = std::array<Value, 3>;
using F4 = std::array<Value, 4>;

// Whether a variant adds the lights core adds: lighting_added or lighting_vertices_added.
bool adds_lights(const ShaderVariant& variant) {
    return variant.lighting == lighting_added || variant.lighting == lighting_vertices_added;
}

// Whether a variant's draws receive the added lights prelit: their material has a channel and lights none. They are
// lit by a normal made (ShaderVariant::made_normals), their mesh's own, or else their face's (face_normal).
bool prelit_receives(const Specialization& special, const ShaderVariant& variant) {
    return adds_lights(variant) && !variant.particles && special.channel_count != 0 && !lights_channels(special);
}

// Whether a variant's made normals take its paint's relief for the added lights (FragmentLowering::relief): a prelit
// receiver's, the map's, drawn opaque (ShaderVariant::relief), whose vertices blend nothing. pso-rewritten's own rule
// (SceneShading.hlsli, paintRelief): the map's geometry has no normals of its maker's and its paint stands for its
// surface, while a character's or an object's, lit by the game, carries its shape in its normals and paints eyes and
// folds, which are not height; and a blended layer's paint is a glow's or a picture's, not a surface's.
bool reliefs(const Specialization& special, const ShaderVariant& variant) {
    return variant.made_normals && variant.relief && !variant.blended && prelit_receives(special, variant);
}

// The relief's height, in its paint's texels, from its darkest paint to its brightest: pso-rewritten's
// (SurfaceDetail.hlsli, surfaceDetailTexels), so it scales with each texture's own texel as a normal map made from it
// would. And the most a normal tilts by it, as the tangent of 50 degrees, so it never faces away.
constexpr float relief_texels = 3.0f, relief_steepest = 1.2f;

// Whether a reflects variant's reflection takes its paint's relief (FragmentLowering::read_reflection): a rough one
// drawn opaque, reflects_opaque, whose made normals take the relief (ShaderVariant::relief, so that made normals off
// turn it off), of a map's prelit mesh as reliefs() has it, whose paint stands for its surface, with the added lights
// or without. A sharp one, water's or a mirror's, stays as it was.
bool reflect_reliefs(const Specialization& special, const ShaderVariant& variant) {
    return variant.relief && (variant.reflects == reflects_opaque || variant.reflects == reflects_surface) &&
           variant.reflect_rough != 0 && !variant.blended && !variant.particles && special.channel_count != 0 &&
           !lights_channels(special);
}
// pso-rewritten's share of its relief's tilt a reflection takes (SceneShading.hlsli, reflectionNormal, a quarter); the
// tilt's move of what a mirror shows, twice it, in 20ths of the target, fading past 30 units of the eye
// (SceneReflections.hlsli, reflectionLayerAt); and the relief's widening of a rough surface's roughness, Tokuyoshi and
// Kaplanyan's (2019, "Improved Geometric Specular Antialiasing"): GGX alpha squared plus twice the variance of the
// normal across the pixel, its differences' squares times the pixel filter's variance, at most the kernel's.
constexpr float reflect_relief_share = 0.25f, reflect_relief_move = 0.1f, reflect_relief_near = 30.0f;
constexpr float relief_pixel_variance = 0.25f, relief_widest = 0.18f;

// Whether a variant adding the lights has no normal at its points, made or its mesh's: the added lights light its
// face's (face_normal).
bool lit_by_face(const ShaderVariant& variant) {
    return adds_lights(variant) && !variant.made_normals && (variant.vertex_inputs & 0x400) == 0;
}

// The unit normal of the face at a fragment's eye point, from how the point changes across pixels, any surface's,
// lit or not, with normals or not; turned toward the eye, the origin.
F3 face_normal_from_derivs(Graph& g, const F3& eye, const F3& dx, const F3& dy) {
    F3 n{};
    for (uint32_t k = 0; k < 3; ++k) {
        const uint32_t a = (k + 1) % 3, b = (k + 2) % 3;
        n[k] = g.sub(g.mul(dx[a], dy[b]), g.mul(dx[b], dy[a]));
    }
    Value toward = g.mul(n[0], eye[0]), length = g.mul(n[0], n[0]);
    for (uint32_t k = 1; k < 3; ++k) {
        toward = g.add(toward, g.mul(n[k], eye[k]));
        length = g.add(length, g.mul(n[k], n[k]));
    }
    const Value scale =
        g.mul(g.rsqrt(g.max(length, g.cf(1e-30f))), g.sel(g.gt(toward, g.cf(0.0f)), g.cf(-1.0f), g.cf(1.0f)));
    F3 face{};
    for (uint32_t k = 0; k < 3; ++k) {
        face[k] = g.mul(n[k], scale);
    }
    return face;
}

F3 face_normal(Graph& g, const F3& eye) {
    F3 dx{}, dy{};
    for (uint32_t k = 0; k < 3; ++k) {
        dx[k] = g.ddx(eye[k]);
        dy[k] = g.ddy(eye[k]);
    }
    return face_normal_from_derivs(g, eye, dx, dy);
}

// Whether a lighting_vertices_added variant keeps GX's lighting of a record's channels at the vertices and adds the
// added lights to the colors it gives at each pixel: a mesh's, with a channel, unshadowed, whose channels that light
// their color take their material color from the register, which the fragment reads for the added lights' share. A
// channel that lights nothing gives its material, the vertex's color or the register's, as it is.
bool vertices_keep_lighting(const Specialization& special, const ShaderVariant& variant) {
    if (variant.lighting != lighting_vertices_added || variant.particles || variant.shadows != 0 ||
        special.channel_count == 0) {
        return false;
    }
    for (uint32_t j = 0; j < std::min(special.channel_count, 2u); ++j) {
        if ((special.channels[j] & 3) == 3) {
            return false;
        }
    }
    return true;
}

// Whether a variant lights a record's channels at each pixel: a mesh's, whose material lights one or, receiving the
// added lights by made normals or prelit, has one; but where its vertices keep the lighting.
bool lit_per_pixel(const Specialization& special, const ShaderVariant& variant) {
    if (variant.lighting == lighting_vertices || variant.particles || vertices_keep_lighting(special, variant)) {
        return false;
    }
    return lights_channels(special) || prelit_receives(special, variant) ||
           (adds_lights(variant) && variant.made_normals && special.channel_count != 0);
}

// Whether a variant's fragment reads the point and normal its vertex lights: lit at each pixel, or adding the lights
// to the colors its vertices lit.
bool reads_eye_point(const Specialization& special, const ShaderVariant& variant) {
    return lit_per_pixel(special, variant) || vertices_keep_lighting(special, variant);
}

// Whether a variant's draws receive the key light's shadow by rays (SL_SHADOWS_RAYS), and so read the scene of rays.
// Stage 3 ray-traced effects (effect_shadows == 2) read the decoupled 3D froxel visibility volume at
// shadow_texture_slot rather than tracing per-fragment rays, so only opaque ray receivers declare ray queries.
bool ray_receiver(const ShaderVariant& variant) {
    return variant.shadows == shadow_rays && !variant.caster && !variant.particles;
}

// Whether any combiner stage of special reads rasterized channel 0 color (SL_COLOR0A0 / channel 4, input 10).
bool material_reads_color0(const Specialization& special) {
    const uint32_t count = std::min(special.constants[special_stage_count], uint32_t{SL_COMBINER_MAX_STAGES});
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t cu = special.constants[special_stages + 4 * i];
        const uint32_t misc = special.constants[special_stages + 4 * i + 2];
        if (((misc >> 12) & 15) == 4) {
            for (uint32_t shift = 0; shift < 16; shift += 4) {
                if (((cu >> shift) & 15) == 10) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Whether a variant's draws take the key light's shadow on the color they show: a mesh's receiver whose material
// lights no channel, a prelit one, whose colors are its light already, and writes its combiner's value
// (SL_COMBINER_WRITE_VALUE): a constant has nothing to shade, and an inverted value would come out lighter.
bool prelit_receiver(const Specialization& special, const ShaderVariant& variant) {
    return variant.shadows != 0 && !variant.caster && !variant.particles && !lights_channels(special) &&
           ((special.constants[special_fog] >> 13) & 3) == SL_COMBINER_WRITE_VALUE;
}

// The added lights' specular light (ChannelLighting::add_lights): a roughness for a draw with no highlight of its own
// (DrawClass::shine), mid-way between pso-rewritten's painted surfaces (0.3 to 0.65) and its stone and wood (0.7 to
// 0.95); and the size of a light's source sphere across, a share of its reach.
constexpr float specular_roughness = 0.6f, specular_source = 0.03f;

// GX's lighting of a channel (mesh.hlsli), which the vertex program does at each vertex and, in a variant lit per
// pixel, the fragment's at each pixel: the same lights from the same rows of the records, the same operations in the
// same order, so that at a vertex both give the same bits.
class ChannelLighting {
  public:
    ChannelLighting(Graph& g, const Specialization& special) : g_(g), special_(special) {}

    // Reads the light block at the word light4 of the records: the channels' words and the register colors.
    void load(Value light4) {
        light4_ = light4;
        for (uint32_t k = 0; k < 4; ++k) {
            channel_words_[k] = g_.load(0, g_.add(light4_, g_.cu(k)));
            light_colors_[k] = g_.load(0, g_.add(light4_, g_.cu(4 + k)));
        }
    }
    // The light block's row r after its two rows of words: lights' rows, 5 a light (at, dir, color, cos, dist).
    F4 light(uint32_t r) {
        F4 v;
        for (uint32_t c = 0; c < 4; ++c) {
            v[c] = g_.cast(g_.load(0, g_.add(light4_, g_.cu(4 * (2 + r) + c))), f32);
        }
        return v;
    }
    // v at unit length where it has a length; whether it had.
    Value normalize_nonzero(F3& v);
    // eye_normal turned to the side of its triangle seen where the pixel shows the triangle's back: a made normal's
    // side is its triangles' winding, which a game may take either way. By the pipeline's winding, so a whole
    // triangle turns at once, as seen by any projection.
    void face_eye() {
        const Value front = g_.front_facing();
        for (Value& c : eye_normal) {
            const Value turned = g_.neg(c);
            c = g_.sel(front, c, turned);
        }
    }
    // How much of light i's color reaches the point through a channel with control c.
    Value light_scale(uint32_t i, uint32_t c);
    // Lighting channel j's color and alpha, 0 to 255, for a vertex color vtx, 0 to 255: GX's steps.
    F4 channel_color(uint32_t j, const F4& vtx);
    // The same in floats from 0 to 1, for a vertex color vtx from 0 to 1: the sum of lights over 255, clamped, times
    // the material.
    F4 channel_color_floats(uint32_t j, const F4& vtx);
    // Channel j's color and alpha with the added lights' light on top, as channel_color and channel_color_floats add
    // it, for lit, the color GX gave at the vertices (vertices_keep_lighting()), 0 to 255 or in floats 0 to 1: the
    // material a lit color part's register color, an unlit one's the color itself, which GX gave as it is.
    F4 add_to_lit(uint32_t j, const F4& lit, bool floats);
    // Channel j's alpha part alone (part 1 of channel_color / channel_color_floats), which never reads shadows,
    // relief, or added lights, so alpha-tested materials can discard transparent pixels before heavy shading.
    Value channel_alpha(uint32_t j, const F4& vtx, bool floats);
    // The added lights at eye_position by normal, eye_normal or the face's (lit_by_face), from the header of view in
    // the lights buffer at storage slot 1 (lights.hpp): the light of the point's cell's lights, linear, by their kinds
    // (PlacedLight::kind), which channel_color adds to the color parts of the lit channels and, where scale_unlit, of
    // a channel that lights nothing; and their specular light, which add_specular adds to the fragment's color. At
    // SL_SHADOWS_RAYS (rays), each light's light by whether it is seen there (light_seen).
    void add_lights(Value view, bool scale_unlit, const F3& normal, const F3& ray_normal, bool rays, bool key_specular,
                    bool backlit = false);
    // The linear specular light at the point for color channel k (fixed, moving, and shadowed key specular, with
    // cavity).
    Value specular_light(uint32_t k) {
        if (!added_on_) {
            return g_.cf(0.0f);
        }
        bool lit_color = false;
        for (uint32_t j = 0; j < std::min(special_.channel_count, 2u); ++j) {
            lit_color = lit_color || (special_.channels[j] & 1) != 0;
        }
        const Value fixed = has_specular_seen_ ? g_.mul(specular_fixed_[k], specular_seen_) : specular_fixed_[k];
        Value light = g_.add(specular_moving_[k], fixed);
        if (has_key_specular_) {
            Value key = specular_key_[k];
            if (has_key_visibility_) {
                key = g_.mul(key, key_visibility_);
            } else if (shadowed_ && lit_color) {
                key = g_.mul(key, visibility_);
            }
            if (has_specular_seen_) {
                key = g_.mul(key, specular_seen_);
            }
            light = g_.add(light, key);
        }
        if (relieved_) {
            const Value clamped = g_.clamp(cavity_, g_.cf(0.5f), g_.cf(1.0f));
            light = g_.mul(light, g_.mul(clamped, clamped));
        }
        return light;
    }
    bool has_added_lights() const { return added_on_; }
    bool has_key_specular() const { return has_key_specular_; }
    // color, the fragment's color parts, 0 to 255 or in floats 0 to 1, with the added lights' specular light on top in
    // linear light, as pso-rewritten's lights give it, the console's own lights giving none: a fixed light's by
    // baked_visibility where channel 0 lights nothing, as the lamp's light is in its colors already. The color as it
    // is, to the bit, where none reaches.
    Value add_specular(Value color, bool floats);
    // The key light's visibility at the point, 0 to 1: a light whose distance row has 1 in its fourth component is the
    // key, and its share of the color parts is scaled by it; stand_in, the scale of a light with 2 there, a far light
    // that stands in for the key on a draw none of whose lights is the key's, as a game that lights each of its
    // characters by a light of its own gives them (shadows.hpp, far_light): of its light, the share the key would give
    // where the maps shadow it, the cosine of the point's normal to the key; and the ambient light's scale there, which
    // the sky's shadow takes from (ShadowUniforms::info).
    void shadow(Value visibility, Value stand_in, Value ambient) {
        visibility_ = visibility;
        stand_in_ = stand_in;
        ambient_ = ambient;
        shadowed_ = true;
    }
    // The key light's shadow visibility on a prelit draw (FragmentLowering::read_prelit), for the key specular.
    void key_visibility(Value visibility) {
        key_visibility_ = visibility;
        has_key_visibility_ = true;
    }
    // Linear key-light shadow retention (0 to 1) applied to an unlit channel's baked base light before adding local
    // lights, so nearby lamps, glowing panels, and spells naturally fill in the key light's shadow.
    void prelit_shadow(Value keep) {
        prelit_shadow_ = keep;
        has_prelit_shadow_ = true;
    }
    Value key_row() const { return key_row_; }
    Value key_vis() const { return has_key_visibility_ ? key_visibility_ : (shadowed_ ? visibility_ : g_.cf(1.0f)); }
    bool has_shine_f0() const { return has_shine_f0_; }
    const F3& shine_f0() const { return shine_f0_; }
    // The map's paint's relief in its baked light (FragmentLowering::relieve), 0.4 to 1.6, and its micro-cavity
    // (0.72 to 1.28): relief scales baked light under the added lights, while cavity attenuates specular in crevices.
    void relieve(Value relief, Value cavity) {
        relief_ = relief;
        cavity_ = cavity;
        relieved_ = true;
    }
    // How far the added lights took channel 0's color past its clamp at 255 (1 in floats): the sum over the clamped
    // color, 1 or more, in each color part; none where they add to no channel 0.
    const F3* past_clamp() const { return has_past_ ? &past_ : nullptr; }

    // The point lit, in eye space, and its unit normal there.
    F3 eye_position{}, eye_normal{};

  private:
    // a.x * b.x + a.y * b.y + a.z * b.z, made in that order, as VertexLowering's dot: the same module from any
    // compiler, and at a vertex the one the vertex program had before the lighting moved here.
    Value dot3(const F3& a, const F3& b) {
        Value sum = g_.mul(a[0], b[0]);
        sum = g_.add(sum, g_.mul(a[1], b[1]));
        return g_.add(sum, g_.mul(a[2], b[2]));
    }
    Value safe_divide(Value n, Value d) {
        return g_.sel(g_.eq(d, g_.cf(0.0f)), g_.sel(g_.gt(n, g_.cf(0.0f)), g_.cf(1.0f), g_.cf(0.0f)), g_.div(n, d));
    }
    F4 unpack(Value c) {
        return F4{g_.to(g_.band(c, g_.cu(255)), f32), g_.to(g_.band(g_.shr(c, g_.cu(8)), g_.cu(255)), f32),
                  g_.to(g_.band(g_.shr(c, g_.cu(16)), g_.cu(255)), f32), g_.to(g_.shr(c, g_.cu(24)), f32)};
    }
    // Part p (0 color, 1 alpha) of channel j's sum of lights, 0 to 255 a light, from the register or vertex color.
    F4 sum(uint32_t j, uint32_t part, const F4& vtx);

    // Display levels and light: a color part from 0 to 1 decoded to linear light by the power 2.2, and back.
    Value decode(Value x) { return g_.exp2(g_.mul(g_.log2(g_.max(x, g_.cf(1e-6f))), g_.cf(2.2f))); }
    Value encode(Value y) { return g_.exp2(g_.mul(g_.log2(g_.max(y, g_.cf(1e-12f))), g_.cf(1.0f / 2.2f))); }
    // A channel's color part k, from 0 to 1, with the added lights' light on top, 1 and more where it adds past full.
    // A lit channel's color is its material's (from 0 to 1) times GX's sum of lights, and the added lights add the
    // material times theirs, as a light more of the game's would; a material that is the vertex's color (painted) is
    // the vertex's paint and shade, which pso-rewritten's surfaces leave out of what they reflect, and the lights add
    // in full. A channel that lights nothing (unlit) has its maker's baked light for colors, which the texture then
    // colors: the lights add to it as they are, the lights that move in full, the fixed ones by seen (baked_seen),
    // and the console's positional ones, which GX gave the lit channels alone. An unlit channel's color takes the
    // map's relief (relieve()) first.
    Value raw_added_light(Value material, uint32_t k, bool unlit, Value seen, bool painted = false) {
        const Value lit_light = g_.add(moving_[k], fixed_[k]);
        // Moving particle/spell lights illuminate dark unlit surfaces in full (only softly capped by headroom on
        // already-bright baked floors so bright rooms never blow out while dark dungeons glow vividly).
        const Value moving_scale = has_moving_headroom_ ? moving_headroom_ : g_.cf(1.0f);
        return unlit     ? g_.add(g_.add(g_.mul(moving_[k], moving_scale), console_[k]), g_.mul(fixed_[k], seen))
               : painted ? lit_light
                         : g_.mul(decode(material), lit_light);
    }
    // Hue-preserving soft exposure shoulder across the three color channels of incoming local lights so overlapping
    // lamps and close glows stay vividly saturated instead of linearly piling past 1.0 into flat clipped white.
    Value light_shoulder_scale(const F4& material01, bool unlit, Value seen, bool painted = false) {
        const Value l0 = raw_added_light(material01[0], 0, unlit, seen, painted);
        const Value l1 = raw_added_light(material01[1], 1, unlit, seen, painted);
        const Value l2 = raw_added_light(material01[2], 2, unlit, seen, painted);
        const Value peak = g_.max(l0, g_.max(l1, l2));
        return g_.div(g_.cf(1.0f), g_.add(g_.cf(1.0f), g_.mul(g_.cf(0.75f), peak)));
    }
    Value added_color(Value color, Value material, uint32_t k, bool unlit, Value seen, bool painted = false,
                      bool prelit_chan = false, Value shoulder = Value{}) {
        Value light = raw_added_light(material, k, unlit, seen, painted);
        if (shoulder.id != 0) {
            light = g_.mul(light, shoulder);
        }
        // Apply relief, prelit key shadow (before local lights), and added lights in linear light; where none changes
        // the color, keep it to the bit.
        const Value zero = g_.cf(0.0f);
        const Value one = g_.cf(1.0f);
        const Value has_light = g_.gt(light, zero);
        const bool apply_shadow = prelit_chan && has_prelit_shadow_;
        if (unlit && (relieved_ || apply_shadow)) {
            Value factor = one;
            Value active = has_light;
            if (relieved_) {
                factor = g_.mul(factor, relief_);
                active = g_.lor(active, g_.ne(relief_, one));
            }
            if (apply_shadow) {
                // Soften extra key-shadow darkening in areas already darkly shaded in the map's baked colors so dark
                // alcoves and overhangs do not crush to pure black while open lit and diagonal surfaces keep clear
                // shadow contrast.
                const Value baked_vis =
                    has_shadow_baked_vis_ ? shadow_baked_vis_ : g_.min(g_.mul(seen, g_.cf(2.0f)), one);
                const Value baked_scale = g_.add(g_.cf(0.55f), g_.mul(g_.cf(0.45f), baked_vis));
                const Value shadow_keep = g_.sub(one, g_.mul(g_.sub(one, prelit_shadow_), baked_scale));
                factor = g_.mul(factor, shadow_keep);
                active = g_.lor(active, g_.lt(prelit_shadow_, one));
            }
            const Value base = g_.mul(decode(color), factor);
            const Value lit = encode(g_.add(base, light));
            return g_.sel(active, lit, color);
        }
        return g_.sel(has_light, encode(g_.add(decode(color), light)), color);
    }
    // How far a fixed light reaches a point whose channel lights nothing, by its colors' luminance in linear light
    // (material01, 0 to 1): 0 where its maker baked pure black void, ramping rapidly out of black with a 0.45 floor
    // on shaded metal/stone/consoles up to 1.0 at 0.25+ so real colored lamps and neon strips visibly wash nearby
    // dark geometry without lighting pitch-black space void.
    Value baked_visibility(const F4& material01) {
        Value luma = g_.mul(decode(material01[0]), g_.cf(0.2126f));
        luma = g_.add(luma, g_.mul(decode(material01[1]), g_.cf(0.7152f)));
        luma = g_.add(luma, g_.mul(decode(material01[2]), g_.cf(0.0722f)));
        const Value non_void = g_.clamp(g_.div(luma, g_.cf(0.02f)), g_.cf(0.0f), g_.cf(1.0f));
        const Value ramp =
            g_.add(g_.cf(0.45f), g_.mul(g_.cf(0.55f), g_.clamp(g_.div(luma, g_.cf(0.25f)), g_.cf(0.0f), g_.cf(1.0f))));
        return g_.mul(non_void, ramp);
    }
    // How much of a fixed light's diffuse light an unlit channel takes: peaks in dark and mid-tone surfaces while
    // smoothly rolling off on already-bright baked floors/walls (headroom) so colored lights stay rich and vivid
    // without blowing bright rooms out to flat clipped white.
    Value baked_seen(uint32_t j, const F4& material01) {
        const Value visibility = baked_visibility(material01);
        Value luma = g_.mul(decode(material01[0]), g_.cf(0.2126f));
        luma = g_.add(luma, g_.mul(decode(material01[1]), g_.cf(0.7152f)));
        luma = g_.add(luma, g_.mul(decode(material01[2]), g_.cf(0.0722f)));
        if (j == 0) {
            specular_seen_ = visibility;
            has_specular_seen_ = true;
            shadow_baked_vis_ = g_.clamp(g_.div(luma, g_.cf(0.3f)), g_.cf(0.0f), g_.cf(1.0f));
            has_shadow_baked_vis_ = true;
            moving_headroom_ = g_.div(g_.cf(1.0f), g_.add(g_.cf(1.0f), g_.mul(g_.cf(0.75f), luma)));
            has_moving_headroom_ = true;
        }
        const Value headroom = g_.div(g_.cf(1.0f), g_.add(g_.cf(1.0f), g_.mul(g_.cf(1.50f), luma)));
        return g_.mul(g_.cf(0.60f), g_.mul(visibility, headroom));
    }
    bool adds_to(uint32_t c, uint32_t part) const { return added_on_ && part == 0 && ((c & 1) != 0 || scale_unlit_); }
    // At SL_SHADOWS_RAYS, before add_lights' loop: where its rays start, the eye position moved along normal as
    // ray_visibility moves it, in the world; whether the view traces rays; and from header h4 of the lights buffer
    // (lights.hpp), the word of its lights' ray stops.
    void start_rays(const F3& normal, Value h4);
    // In add_lights' loop, 1 where light, d from the point in eye space (d2 its square) and of reach reach there, is
    // seen, 0 where a ray toward it meets a draw that occludes (SL_RAY_MASK_OCCLUDES, prelit parts of the world among
    // them, whose makers shaded no added light): one ray, where lit, true where its light reaches the point at all,
    // stopping short of the light by its source sphere (specular_source) or its ray stop, the larger: its size, an
    // area light's, a glow's in the floor or the lintel it sits in, or the least, what carries a point light, a lamp's
    // glass or an actor's body; so neither hides it. None from a view that traces none, or toward a light of an owner
    // alone (a ray stop below 0): that lights its owner's draws from within, and its rays would meet its owner.
    Value light_seen(Value light, const F3& d, Value d2, Value reach, Value lit, Value soft);

    Graph& g_;
    const Specialization& special_;
    Value light4_{};
    std::array<Value, 4> channel_words_{}, light_colors_{};
    // The added lights' light at the point, linear, by their kinds: the lights that move, the fixed ones (a map's
    // lamps, whose light its maker may have baked) and the console's positional ones (lights.hpp, PlacedLight::kind).
    F3 moving_{}, fixed_{}, console_{};
    // Their specular light there: the fixed lights', the moving ones' and the scene key light's, the console's giving
    // none, as GX lights with them already; and how much of the fixed lights' channel 0 takes, where it lights nothing
    // (baked_seen).
    F3 specular_fixed_{}, specular_moving_{}, specular_key_{}, shine_f0_{};
    Value specular_seen_{}, shadow_baked_vis_{}, moving_headroom_{};
    bool has_specular_seen_ = false, has_shadow_baked_vis_ = false, has_moving_headroom_ = false;
    Value visibility_{}, stand_in_{}, ambient_{}, relief_{}, cavity_{}, key_visibility_{}, prelit_shadow_{}, key_row_{};
    bool added_on_ = false, scale_unlit_ = false, shadowed_ = false, relieved_ = false, has_key_visibility_ = false,
         has_prelit_shadow_ = false, has_key_specular_ = false, has_shine_f0_ = false;
    F3 past_{};
    bool has_past_ = false;
    // start_rays': the rays' start in the world, with 0 for their least length; the rows that take an eye-space point
    // to the world; whether the view traces; the ray stops' word; and the per-pixel IGN disc rotation (cos, sin).
    Value ray_from_{}, ray_traced_{}, ray_stops_{}, ray_cs_{}, ray_sn_{};
    std::array<Value, 3> ray_world_{};
};

// Shared localized inverse-square falloff windowed smoothly to 0 at reach (opaque ChannelLighting & Stage 3 effects).
Value eval_light_falloff(Graph& g, Value d2, Value reach2, Value kind) {
    const Value zero = g.cf(0.0f), one = g.cf(1.0f);
    const Value x2 = g.div(d2, g.max(reach2, g.cf(1e-6f)));
    const Value window = g.max(zero, g.sub(one, x2));
    const Value spread_k = g.sel(g.eq(kind, zero), g.cf(15.0f), g.cf(10.0f));
    const Value spread = g.add(one, g.mul(spread_k, x2));
    return g.div(g.mul(window, window), spread);
}

void ChannelLighting::add_lights(Value view, bool scale_unlit, const F3& normal, const F3& ray_normal, bool rays,
                                 bool key_specular, bool backlit) {
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const Value h4 = g_.mul(g_.load(1, view), g_.cu(4));
    const auto row = [this](Value at) { return g_.cast(g_.load(1, at, 4), f32); };
    const auto dot_point = [this](Value r, const F3& e) {
        Value sum = g_.mul(g_.extract(r, 0), e[0]);
        for (uint32_t k = 1; k < 3; ++k) {
            sum = g_.add(sum, g_.mul(g_.extract(r, k), e[k]));
        }
        return g_.add(sum, g_.extract(r, 3));
    };
    // The point's cell: its column and row by the projection, its slice by its depth.
    const F3& e = eye_position;
    const Value w = g_.max(dot_point(row(g_.add(h4, g_.cu(8))), e), g_.cf(1e-6f));
    const Value slices = row(g_.add(h4, g_.cu(12)));
    const Value words = g_.load(1, g_.add(h4, g_.cu((light_header_rows - 1) * 4)), 4);
    const Value dims = g_.extract(words, 3);
    const Value nx = g_.band(dims, g_.cu(255)), ny = g_.band(g_.shr(dims, g_.cu(8)), g_.cu(255));
    const Value nz = g_.shr(dims, g_.cu(16));
    const auto cell = [&](Value v, Value n) {
        const Value last = g_.sub(n, g_.cu(1));
        return g_.min(g_.to(g_.clamp(v, zero, g_.to(last, f32)), u32), last);
    };
    const Value cx = cell(g_.div(dot_point(row(h4), e), w), nx);
    const Value cy = cell(g_.div(dot_point(row(g_.add(h4, g_.cu(4))), e), w), ny);
    const Value cz = cell(g_.add(g_.mul(g_.log2(w), g_.extract(slices, 0)), g_.extract(slices, 1)), nz);
    const Value at = g_.add(g_.mul(g_.add(g_.mul(cz, ny), cy), nx), cx);
    const Value cell_word = g_.load(1, g_.add(g_.extract(words, 1), at));
    const Value first = g_.band(cell_word, g_.cu((1u << 23) - 1u)), count = g_.shr(cell_word, g_.cu(23));
    const Value light_words = g_.extract(words, 0), index_words = g_.extract(words, 2);

    // The way to the eye, at the origin, for the specular light.
    F3 to_eye{g_.neg(e[0]), g_.neg(e[1]), g_.neg(e[2])};
    normalize_nonzero(to_eye);
    // The draw's highlight (DrawClass::shine), in the high halves of the first two channels' words: its roughness and
    // its Fresnel reflectance in 255ths; where it has none, a surface of no metal at specular_roughness.
    const auto part = [&](Value word, uint32_t shift) {
        return g_.mul(g_.to(g_.band(g_.shr(word, g_.cu(shift)), g_.cu(255)), f32), g_.cf(1.0f / 255.0f));
    };
    const Value own = g_.ne(g_.band(g_.shr(channel_words_[0], g_.cu(16)), g_.cu(255)), g_.cu(0));
    const Value roughness = g_.sel(own, part(channel_words_[0], 16), g_.cf(specular_roughness));
    const Value a = g_.mul(roughness, roughness), a2 = g_.mul(a, a);
    const Value rest = g_.sub(one, a2);
    const Value nv = g_.max(dot3(normal, to_eye), g_.cf(1e-4f));
    const auto unit = [&](Value v) { return g_.clamp(v, zero, one); };
    const auto smith = [&](Value x) { return g_.sqrt(g_.add(g_.mul(g_.mul(x, x), rest), a2)); };
    const Value smith_nv = smith(nv);
    const F3 f0{g_.sel(own, part(channel_words_[0], 24), g_.cf(polished_f0)),
                g_.sel(own, part(channel_words_[1], 16), g_.cf(polished_f0)),
                g_.sel(own, part(channel_words_[1], 24), g_.cf(polished_f0))};
    shine_f0_ = f0;
    has_shine_f0_ = true;
    // Surface-type diffuse/specular energy split: rough matte surfaces (stone, brick, dirt, fabric) scatter nearly all
    // incoming light diffusely, while smooth dielectric and metallic surfaces shift energy from diffuse into specular
    // reflection so lights never double-count diffuse + specular into overexposed glare.
    const Value f0_avg = g_.mul(g_.add(f0[0], g_.add(f0[1], f0[2])), g_.cf(1.0f / 3.0f));
    const Value smoothness = g_.sub(one, roughness);
    const Value diff_energy =
        g_.sub(one, g_.mul(g_.mul(g_.clamp(f0_avg, zero, g_.cf(0.85f)), smoothness), g_.cf(0.65f)));
    if (rays) {
        start_rays(ray_normal, h4);
    }

    // Each of its lights: within its reach r, w^2 / (1 + 10 (d/r)^2) where w = 1 - (d/r)^4, physical localized inverse
    // square falloff windowed smoothly to 0 at r, times max(0, n·l), times its light, summed by its kind; at
    // SL_SHADOWS_RAYS, times soft area-light visibility (light_seen).
    // The carries' starts are made before the loop, which the loop_carries follow directly.
    const Value none = g_.zero(of(f32, 3));
    const Value i = g_.loop_begin(count);
    const Value moving_sum = g_.loop_carry(none);
    const Value fixed_sum = g_.loop_carry(none);
    const Value console_sum = g_.loop_carry(none);
    const Value specular_fixed_sum = g_.loop_carry(none);
    const Value specular_moving_sum = g_.loop_carry(none);
    const Value k = g_.add(first, i);
    const Value index_word = g_.load(1, g_.add(index_words, g_.shr(k, g_.cu(2))));
    const Value light = g_.band(g_.shr(index_word, g_.mul(g_.band(k, g_.cu(3)), g_.cu(8))), g_.cu(255));
    const Value l8 = g_.add(light_words, g_.mul(light, g_.cu(8)));
    const Value place = row(l8);
    const F3 d{g_.sub(g_.extract(place, 0), e[0]), g_.sub(g_.extract(place, 1), e[1]),
               g_.sub(g_.extract(place, 2), e[2])};
    const Value d2 = dot3(d, d);
    const Value reach = g_.extract(place, 3);
    const Value reach2 = g_.mul(reach, reach);
    const Value within = g_.lt(d2, reach2);
    g_.if_begin(within);
    const Value color = row(g_.add(l8, g_.cu(4)));
    const Value kind = g_.extract(color, 3);
    const Value falloff = eval_light_falloff(g_, d2, reach2, kind);
    const Value near = g_.gt(d2, zero);
    const Value inverse = g_.rsqrt(g_.max(d2, g_.cf(1e-12f)));
    const Value ndl = g_.mul(dot3(d, normal), inverse);
    Value lit_cos = g_.max(zero, ndl);
    if (backlit) {
        const Value back = g_.mul(g_.max(zero, g_.neg(ndl)), g_.cf(0.32f));
        lit_cos = g_.max(lit_cos, back);
    }
    const Value diffuse = g_.sel(near, lit_cos, one);
    const Value rgb = g_.construct({g_.extract(color, 0), g_.extract(color, 1), g_.extract(color, 2)});
    Value lit = falloff;
    if (rays) {
        const Value peak_c = g_.max(g_.extract(color, 0), g_.max(g_.extract(color, 1), g_.extract(color, 2)));
        const Value contrib = g_.mul(peak_c, g_.mul(falloff, diffuse));
        const Value significant = g_.gt(contrib, g_.cf(0.0015f));
        const Value soft = g_.gt(contrib, g_.cf(0.015f));
        const Value seen = light_seen(light, d, d2, reach, significant, soft);
        lit = g_.mul(falloff, seen);
    }
    const Value scale = g_.mul(g_.mul(lit, diffuse), diff_energy);
    const Value given = g_.mul(rgb, scale);
    const Value fixed = g_.sel(g_.eq(kind, one), one, zero), console = g_.sel(g_.eq(kind, g_.cf(2.0f)), one, zero);
    const Value moving = g_.sub(g_.sub(one, fixed), console);
    const Value moving_in = g_.add(moving_sum, g_.mul(given, moving));
    const Value fixed_in = g_.add(fixed_sum, g_.mul(given, fixed));
    const Value console_in = g_.add(console_sum, g_.mul(given, console));

    // Its specular light, pso-rewritten's (SceneLightLoop.hlsli, specularLight): GGX with Smith's height-correlated
    // visibility and Schlick's Fresnel, a sphere light widening the lobe by its angle (Karis 2013), times pi and n·l:
    // at the draw's roughness and Fresnel reflectance (above), the light's source sphere specular_source of its reach
    // across, as pso-rewritten's particles' (1.5 of 50) and lamps' (3 of 110) nearly are. The console's own give
    // none: GX lights with them already, by its own highlights where the game asks for them.
    const Value do_spec = g_.land(g_.land(near, g_.gt(ndl, zero)), g_.land(g_.gt(lit, zero), g_.ne(kind, g_.cf(2.0f))));
    g_.if_begin(do_spec);
    F3 l{}, h{};
    for (uint32_t c = 0; c < 3; ++c) {
        l[c] = g_.mul(d[c], inverse);
        h[c] = g_.add(to_eye[c], l[c]);
    }
    normalize_nonzero(h);
    const Value nl = g_.min(ndl, one);
    const Value nh = unit(dot3(normal, h)), vh = unit(dot3(to_eye, h));
    const Value angle = g_.mul(g_.mul(g_.cf(specular_source * 0.5f), reach), g_.min(inverse, g_.cf(1e3f)));
    const Value sphere = g_.min(g_.add(a, angle), one);
    const Value sphere2 = g_.mul(sphere, sphere);
    const Value lobe = g_.add(g_.mul(g_.mul(nh, nh), g_.sub(sphere2, one)), one);
    // pi D with Karis (2013) sphere-light energy normalization (a / sphere)^2: sphere^2 cancels, leaving a^2 / lobe^2
    // so wide close-range sphere lights soften cleanly without gaining artificial peak energy.
    const Value distribution = g_.div(g_.max(a2, g_.cf(1e-4f)), g_.mul(lobe, lobe));
    const Value visibility =
        g_.div(g_.cf(0.5f), g_.max(g_.add(g_.mul(nl, smith_nv), g_.mul(nv, smith(nl))), g_.cf(1e-5f)));
    const Value grazing = g_.sub(one, vh), grazing2 = g_.mul(grazing, grazing);
    const Value schlick = g_.mul(g_.mul(grazing2, grazing2), grazing);
    F3 fresnel{};
    for (uint32_t c = 0; c < 3; ++c) {
        fresnel[c] = g_.add(f0[c], g_.mul(g_.sub(one, f0[c]), schlick));
    }
    // Energy-conserving microfacet GGX specular (D * V * F * n·l, normalized by 1/pi with sphere-light energy
    // preservation): smooth surfaces produce crisp highlights and natural grazing Fresnel, while rough matte surfaces
    // diffuse softly without artificial rim outlines or white hot spots.
    const Value specular = g_.mul(g_.mul(g_.mul(distribution, visibility), nl), g_.cf(0.55f));
    const Value spec_f =
        g_.construct({g_.mul(fresnel[0], specular), g_.mul(fresnel[1], specular), g_.mul(fresnel[2], specular)});
    const Value shone = g_.mul(g_.mul(rgb, spec_f), lit);
    const Value spec_fixed_in = g_.add(specular_fixed_sum, g_.mul(shone, fixed));
    const Value spec_moving_in = g_.add(specular_moving_sum, g_.mul(shone, moving));
    g_.if_end();
    const Value spec_fixed_w = g_.if_merge(specular_fixed_sum, spec_fixed_in);
    const Value spec_moving_w = g_.if_merge(specular_moving_sum, spec_moving_in);
    g_.if_end();
    const Value moving_next = g_.if_merge(moving_sum, moving_in);
    const Value fixed_next = g_.if_merge(fixed_sum, fixed_in);
    const Value console_next = g_.if_merge(console_sum, console_in);
    const Value spec_fixed_next = g_.if_merge(specular_fixed_sum, spec_fixed_w);
    const Value spec_moving_next = g_.if_merge(specular_moving_sum, spec_moving_w);
    g_.loop_next(moving_sum, moving_next);
    g_.loop_next(fixed_sum, fixed_next);
    g_.loop_next(console_sum, console_next);
    g_.loop_next(specular_fixed_sum, spec_fixed_next);
    g_.loop_next(specular_moving_sum, spec_moving_next);
    g_.loop_end();
    for (uint32_t c = 0; c < 3; ++c) {
        moving_[c] = g_.extract(moving_sum, c);
        fixed_[c] = g_.extract(fixed_sum, c);
        console_[c] = g_.extract(console_sum, c);
        specular_fixed_[c] = g_.extract(specular_fixed_sum, c);
        specular_moving_[c] = g_.extract(specular_moving_sum, c);
    }
    // Key light GGX specular highlight + directional grazing Fresnel rim sheen: enabled on relieved surfaces, water,
    // and lit objects/characters so directional light reads clearly across armor, hair, metal rails, and walkways,
    // fading cleanly to 0 on matte terrain (roughness 0.55 to 0.95).
    if (key_specular) {
        const Value key_row = row(g_.add(h4, g_.cu(20)));
        key_row_ = key_row;
        const Value key_share = g_.extract(key_row, 3);
        const Value key_t = g_.clamp(g_.mul(g_.sub(roughness, g_.cf(0.20f)), g_.cf(1.0f / 0.52f)), zero, one);
        const Value key_smooth = g_.mul(g_.mul(key_t, key_t), g_.sub(g_.cf(3.0f), g_.mul(key_t, g_.cf(2.0f))));
        const Value key_gloss = g_.sub(one, key_smooth);
        const F3 kl{g_.extract(key_row, 0), g_.extract(key_row, 1), g_.extract(key_row, 2)};
        const Value knl = unit(dot3(normal, kl));
        const Value kactive = g_.land(g_.land(g_.gt(key_share, zero), g_.gt(knl, zero)), g_.gt(key_gloss, zero));
        g_.if_begin(kactive);
        const Value key_col = row(g_.add(h4, g_.cu(24)));
        F3 kh{};
        for (uint32_t c = 0; c < 3; ++c) {
            kh[c] = g_.add(to_eye[c], kl[c]);
        }
        normalize_nonzero(kh);
        const Value knh = unit(dot3(normal, kh)), kvh = unit(dot3(to_eye, kh));
        const Value ksphere = g_.min(g_.add(a, g_.cf(0.012f)), one);
        const Value ksphere2 = g_.mul(ksphere, ksphere);
        const Value klobe = g_.add(g_.mul(g_.mul(knh, knh), g_.sub(ksphere2, one)), one);
        const Value kdist = g_.div(g_.max(a2, g_.cf(1e-4f)), g_.mul(klobe, klobe));
        const Value kvis =
            g_.div(g_.cf(0.5f), g_.max(g_.add(g_.mul(knl, smith_nv), g_.mul(nv, smith(knl))), g_.cf(1e-5f)));
        const Value kgrazing = g_.sub(one, kvh), kgrazing2 = g_.mul(kgrazing, kgrazing);
        const Value kschlick = g_.mul(g_.mul(kgrazing2, kgrazing2), kgrazing);
        const Value key_strength = g_.mul(key_gloss, key_share);
        // Physical 1/pi Cook-Torrance normalization relative to diffuse albedo so directional specular never washes
        // flat metallic or semi-glossy floors white.
        const Value kweight = g_.mul(g_.mul(g_.mul(kdist, kvis), knl), g_.mul(key_strength, g_.cf(0.35f)));
        // Subtle roughness-attenuated grazing Fresnel sheen so glossy armor and metal catch clean silhouettes while
        // rough matte terrain, stone, and fabric stay completely free of plastic rim glare.
        const Value rim_g = g_.sub(one, nv);
        const Value rim_g2 = g_.mul(rim_g, rim_g);
        const Value rim_rough = g_.mul(smoothness, smoothness);
        const Value rim_w =
            g_.mul(g_.mul(g_.mul(rim_g2, rim_g2), knl), g_.mul(g_.mul(key_strength, rim_rough), g_.cf(0.05f)));
        std::array<Value, 3> kspec{};
        for (uint32_t c = 0; c < 3; ++c) {
            const Value kf = g_.add(f0[c], g_.mul(g_.sub(one, f0[c]), kschlick));
            const Value kc = g_.extract(key_col, c);
            const Value direct = g_.mul(g_.mul(kc, kf), kweight);
            const Value rim = g_.mul(kc, rim_w);
            kspec[c] = g_.add(direct, rim);
        }
        const Value key_spec_in = g_.construct({kspec[0], kspec[1], kspec[2]});
        g_.if_end();
        const Value key_spec = g_.if_merge(none, key_spec_in);
        for (uint32_t c = 0; c < 3; ++c) {
            specular_key_[c] = g_.extract(key_spec, c);
        }
        has_key_specular_ = true;
    }
    added_on_ = true;
    scale_unlit_ = scale_unlit;
}

Value ChannelLighting::add_specular(Value color, bool floats) {
    if (!added_on_) {
        return color;
    }
    const Value levels = g_.cf(255.0f);
    const Value one = g_.cf(1.0f);
    std::array<Value, 3> raw_spec{specular_light(0), specular_light(1), specular_light(2)};
    const Value spec_peak = g_.max(raw_spec[0], g_.max(raw_spec[1], raw_spec[2]));
    const Value spec_shoulder = g_.div(one, g_.add(one, g_.mul(g_.cf(0.55f), spec_peak)));
    std::array<Value, 3> parts{};
    for (uint32_t k = 0; k < 3; ++k) {
        const Value part = g_.extract(color, k);
        const Value light = g_.mul(raw_spec[k], spec_shoulder);
        const Value unit = floats ? part : g_.div(g_.to(part, f32), levels);
        const Value total = encode(g_.add(decode(unit), light));
        const Value shown =
            floats ? g_.min(total, one) : g_.to(g_.min(g_.round_even(g_.mul(total, levels)), levels), i32);
        parts[k] = g_.sel(g_.gt(light, g_.cf(0.0f)), shown, part);
    }
    return g_.construct(parts);
}

Value ChannelLighting::normalize_nonzero(F3& v) {
    const Value length_squared = dot3(v, v);
    const Value none = g_.le(length_squared, g_.cf(0.0f));
    const Value scale = g_.rsqrt(length_squared);
    for (Value& c : v) {
        c = g_.sel(none, c, g_.mul(c, scale));
    }
    return g_.lnot(none);
}

Value ChannelLighting::light_scale(uint32_t i, uint32_t c) {
    const F4 dir4 = light(i * 5 + 1), cos4 = light(i * 5 + 3), dist4 = light(i * 5 + 4), at = light(i * 5);
    const F3 dir{dir4[0], dir4[1], dir4[2]}, cos_att{cos4[0], cos4[1], cos4[2]};
    F3 dist_att{dist4[0], dist4[1], dist4[2]};
    F3 ldir{g_.sub(at[0], eye_position[0]), g_.sub(at[1], eye_position[1]), g_.sub(at[2], eye_position[2])};
    const uint32_t diffuse = (c >> 3) & 3, attenuation = (c >> 5) & 3;
    const Value zero = g_.cf(0.0f);
    Value attn = g_.cf(1.0f);
    const auto polynomial = [this](const F3& k, Value x, Value x2) {
        return g_.add(g_.add(k[0], g_.mul(k[1], x)), x2);
    };
    if (attenuation == 1) { // spot
        const Value dist2 = dot3(ldir, ldir), dist = g_.sqrt(dist2);
        const Value positive = g_.gt(dist, zero);
        for (Value& v : ldir) {
            v = g_.sel(positive, g_.div(v, dist), v);
        }
        const Value angle = g_.max(zero, dot3(dir, ldir));
        attn = safe_divide(g_.max(zero, polynomial(cos_att, angle, g_.mul(g_.mul(cos_att[2], angle), angle))),
                           polynomial(dist_att, dist, g_.mul(dist_att[2], dist2)));
    } else if (attenuation == 0) { // specular: dir is the half-angle
        normalize_nonzero(ldir);
        const Value facing = dot3(ldir, eye_normal);
        const Value angle = g_.sel(g_.ge(facing, zero), g_.max(zero, dot3(dir, eye_normal)), zero);
        if (diffuse != 0) {
            normalize_nonzero(dist_att);
        }
        attn = safe_divide(g_.max(zero, polynomial(cos_att, angle, g_.mul(g_.mul(cos_att[2], angle), angle))),
                           polynomial(dist_att, angle, g_.mul(g_.mul(dist_att[2], angle), angle)));
    } else {
        const Value ok = normalize_nonzero(ldir);
        for (uint32_t k = 0; k < 3; ++k) {
            ldir[k] = g_.sel(ok, ldir[k], eye_normal[k]);
        }
    }
    if (diffuse == 0) {
        return attn;
    }
    const Value d = dot3(ldir, eye_normal);
    return g_.mul(attn, diffuse == 1 ? d : g_.max(zero, d));
}

F4 ChannelLighting::sum(uint32_t j, uint32_t part, const F4& vtx) {
    const uint32_t c = special_.channels[j + part * 2];
    const Value w = channel_words_[j + part * 2];
    const Value white = g_.cf(255.0f);
    F4 l{white, white, white, white};
    if ((c & 1) != 0) {
        l = (c & 4) != 0 ? vtx : unpack(light_colors_[j]);
        for (uint32_t k = 0; shadowed_ && part == 0 && k < 3; ++k) {
            l[k] = g_.mul(l[k], ambient_);
        }
        for (uint32_t i = 0; i < 8; ++i) {
            if (((c >> (8 + i)) & 1) == 0) {
                continue;
            }
            const Value on = g_.ne(g_.band(w, g_.cu(1u << (8 + i))), g_.cu(0));
            const F4 color = light(i * 5 + 2);
            const Value scale = light_scale(i, c);
            // The key light's share of the color, where the maps shadow it, and a stand-in's (shadow()); its alpha
            // and the others' as they are.
            Value color_scale = scale;
            if (shadowed_ && part == 0) {
                const Value mark = light(i * 5 + 4)[3];
                const Value key = g_.gt(mark, g_.cf(0.5f));
                const Value stands = g_.gt(mark, g_.cf(1.5f));
                const Value seen = g_.sel(stands, stand_in_, visibility_);
                color_scale = g_.mul(scale, g_.sel(key, seen, g_.cf(1.0f)));
            }
            for (uint32_t k = 0; k < 4; ++k) {
                l[k] = g_.sel(on, g_.add(l[k], g_.mul(color[k], k < 3 ? color_scale : scale)), l[k]);
            }
        }
    }
    return l;
}

F4 ChannelLighting::channel_color(uint32_t j, const F4& vtx) {
    F4 result{};
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t c = special_.channels[j + part * 2];
        const F4 material = (c & 2) != 0 ? vtx : unpack(light_colors_[2 + j]);
        const F4 l = sum(j, part, vtx);
        // The sum truncated to 0 to 255, then the material scaled by it in 256ths, 255 reading as 256.
        for (uint32_t k = part == 0 ? 0u : 3u; k < (part == 0 ? 3u : 4u); ++k) {
            const Value li = g_.to(g_.clamp(l[k], g_.cf(0.0f), g_.cf(255.0f)), u32);
            const Value lit = g_.shr(g_.mul(g_.to(material[k], u32), g_.add(li, g_.shr(li, g_.cu(7)))), g_.cu(8));
            result[k] = g_.to(lit, f32);
        }
        if (!adds_to(c, part)) {
            continue;
        }
        // The added lights then add to it in linear light (added_color), rounded to at most 255, how far past it in
        // channel 0 kept for past_clamp.
        const Value to_unit = g_.cf(1.0f / 255.0f), levels = g_.cf(255.0f);
        F4 material01{};
        for (uint32_t k = 0; k < 3; ++k) {
            material01[k] = g_.mul(material[k], to_unit);
        }
        const bool unlit = (c & 1) == 0;
        const Value seen = unlit ? baked_seen(j, material01) : Value{};
        const Value shoulder = light_shoulder_scale(material01, unlit, seen, (c & 2) != 0);
        for (uint32_t k = 0; k < 3; ++k) {
            const Value total = g_.mul(
                added_color(g_.mul(result[k], to_unit), material01[k], k, unlit, seen, (c & 2) != 0, j == 0, shoulder),
                levels);
            result[k] = g_.min(g_.round_even(total), levels);
            if (j == 0) {
                past_[k] = g_.max(g_.div(total, levels), g_.cf(1.0f));
                has_past_ = true;
            }
        }
    }
    return result;
}

F4 ChannelLighting::channel_color_floats(uint32_t j, const F4& vtx) {
    const Value to_levels = g_.cf(255.0f), to_unit = g_.cf(1.0f / 255.0f);
    F4 vtx255{};
    for (uint32_t k = 0; k < 4; ++k) {
        vtx255[k] = g_.mul(vtx[k], to_levels);
    }
    F4 result{};
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t c = special_.channels[j + part * 2];
        const F4 reg = unpack(light_colors_[2 + j]);
        const F4 l = sum(j, part, vtx255);
        F4 material{};
        for (uint32_t k = part == 0 ? 0u : 3u; k < (part == 0 ? 3u : 4u); ++k) {
            material[k] = (c & 2) != 0 ? vtx[k] : g_.mul(reg[k], to_unit);
            result[k] = g_.mul(material[k], g_.clamp(g_.mul(l[k], to_unit), g_.cf(0.0f), g_.cf(1.0f)));
        }
        if (!adds_to(c, part)) {
            continue;
        }
        const bool unlit = (c & 1) == 0;
        const Value seen = unlit ? baked_seen(j, material) : Value{};
        const Value shoulder = light_shoulder_scale(material, unlit, seen, (c & 2) != 0);
        for (uint32_t k = 0; k < 3; ++k) {
            const Value total = added_color(result[k], material[k], k, unlit, seen, (c & 2) != 0, j == 0, shoulder);
            result[k] = g_.min(total, g_.cf(1.0f));
            if (j == 0) {
                past_[k] = g_.max(total, g_.cf(1.0f));
                has_past_ = true;
            }
        }
    }
    return result;
}

Value ChannelLighting::channel_alpha(uint32_t j, const F4& vtx, bool floats) {
    const uint32_t c = special_.channels[j + 2];
    if (floats) {
        const Value to_levels = g_.cf(255.0f), to_unit = g_.cf(1.0f / 255.0f);
        F4 vtx255{};
        for (uint32_t k = 0; k < 4; ++k) {
            vtx255[k] = g_.mul(vtx[k], to_levels);
        }
        const F4 reg = unpack(light_colors_[2 + j]);
        const Value l = sum(j, 1, vtx255)[3];
        const Value material = (c & 2) != 0 ? vtx[3] : g_.mul(reg[3], to_unit);
        return g_.mul(material, g_.clamp(g_.mul(l, to_unit), g_.cf(0.0f), g_.cf(1.0f)));
    }
    const Value material = (c & 2) != 0 ? vtx[3] : unpack(light_colors_[2 + j])[3];
    const Value l = sum(j, 1, vtx)[3];
    const Value li = g_.to(g_.clamp(l, g_.cf(0.0f), g_.cf(255.0f)), u32);
    const Value lit = g_.shr(g_.mul(g_.to(material, u32), g_.add(li, g_.shr(li, g_.cu(7)))), g_.cu(8));
    return g_.to(g_.to(lit, f32), i32);
}

F4 ChannelLighting::add_to_lit(uint32_t j, const F4& lit, bool floats) {
    const uint32_t c = special_.channels[j];
    if (!adds_to(c, 0)) {
        return lit;
    }
    const Value to_unit = g_.cf(1.0f / 255.0f), levels = g_.cf(255.0f), one = g_.cf(1.0f);
    const bool unlit = (c & 1) == 0;
    const F4 reg = unpack(light_colors_[2 + j]);
    F4 color01{}, material01{};
    for (uint32_t k = 0; k < 3; ++k) {
        color01[k] = floats ? lit[k] : g_.mul(lit[k], to_unit);
        material01[k] = unlit ? color01[k] : g_.mul(reg[k], to_unit);
    }
    const Value seen = unlit ? baked_seen(j, material01) : Value{};
    const Value shoulder = light_shoulder_scale(material01, unlit, seen, false);
    F4 result = lit;
    for (uint32_t k = 0; k < 3; ++k) {
        const Value total = added_color(color01[k], material01[k], k, unlit, seen, false, j == 0, shoulder);
        if (floats) {
            result[k] = g_.min(total, one);
        } else {
            result[k] = g_.min(g_.round_even(g_.mul(total, levels)), levels);
        }
        if (j == 0) {
            past_[k] = g_.max(total, one);
            has_past_ = true;
        }
    }
    return result;
}

// The rows of a receiver's cascades in fragment uniform slot 0 (shadows.hpp, ShadowUniforms).
constexpr uint32_t shadow_uniform_rows = sizeof(ShadowUniforms) / 16;
constexpr uint32_t shadow_w_row = offsetof(ShadowUniforms, w_row) / 16,
                   shadow_ends_row = offsetof(ShadowUniforms, ends) / 16;
constexpr uint32_t shadow_blends_row = offsetof(ShadowUniforms, blends) / 16;
constexpr uint32_t shadow_texels_row = offsetof(ShadowUniforms, texels) / 16;
constexpr uint32_t shadow_info_row = offsetof(ShadowUniforms, info) / 16,
                   shadow_radii_row = offsetof(ShadowUniforms, radii) / 16,
                   shadow_disc_row = offsetof(ShadowUniforms, disc) / 16;
constexpr uint32_t shadow_eye_row = offsetof(ShadowUniforms, eye) / 16,
                   shadow_key_row = offsetof(ShadowUniforms, key) / 16;
static_assert(offsetof(ShadowUniforms, maps) == 0 && shadow_disc_row + shadow_disc_taps / 2 == shadow_eye_row &&
              shadow_key_row + 1 == shadow_uniform_rows);
// The maps' slot: after the material's 8 textures; the blocker map's after it.
constexpr uint32_t shadow_texture_slot = 8;
static_assert(blocker_texture_slot == shadow_texture_slot + 1 && reflect_texture_slot == blocker_texture_slot + 1);
// A reflects variant's block, after ShadowUniforms (shadows.hpp, ReflectUniforms).
constexpr uint32_t reflect_eye_row = shadow_uniform_rows + offsetof(ReflectUniforms, eye) / 16,
                   reflect_plane_row = shadow_uniform_rows + offsetof(ReflectUniforms, plane) / 16,
                   reflect_mirror_row = shadow_uniform_rows + offsetof(ReflectUniforms, mirror) / 16,
                   reflect_trace_row = shadow_uniform_rows + offsetof(ReflectUniforms, trace) / 16,
                   reflect_uniform_rows = shadow_uniform_rows + sizeof(ReflectUniforms) / 16;
static_assert(march_result_slot == reflect_texture_slot + 1);

// The cosine and sine of the turn of a receiver's disc at a pixel: an interleaved gradient noise of the pixel's
// position, a fraction from -1/2 to 1/2 of a turn.
std::pair<Value, Value> disc_turn(Graph& g, Value frag) {
    const auto fraction = [&g](Value v) { return g.sub(v, g.round_even(v)); };
    const Value noise = fraction(g.mul(
        fraction(g.add(g.mul(g.extract(frag, 0), g.cf(0.06711056f)), g.mul(g.extract(frag, 1), g.cf(0.00583715f)))),
        g.cf(52.9829189f)));
    const Value angle = g.mul(noise, g.cf(6.28318531f));
    return {g.cos(angle), g.sin(angle)};
}

// The rows of SL_SHADOWS_RAYS' block (shadows.hpp, RayShadowUniforms), and the slot of its scene of rays.
constexpr uint32_t ray_world_row = offsetof(RayShadowUniforms, world) / 16,
                   ray_toward_row = offsetof(RayShadowUniforms, toward) / 16,
                   ray_across_row = offsetof(RayShadowUniforms, across) / 16,
                   ray_up_row = offsetof(RayShadowUniforms, up) / 16,
                   ray_lift_row = offsetof(RayShadowUniforms, lift) / 16;
constexpr uint32_t ray_scene_slot = 0;
// A ray receiver's storage buffers after the records and the added lights' place: the cut-outs' records and words
// (render/ray_cutouts.hpp), which the sink binds for each of them.
constexpr uint32_t ray_records_slot = 2, ray_words_slot = 3, ray_receiver_buffers = 4;
constexpr uint32_t cutout_head_word = offsetof(CutoutRecord, attributes) / 4,
                   cutout_matrix_word = offsetof(CutoutRecord, matrix) / 4,
                   cutout_pass_word = offsetof(CutoutRecord, pass) / 4;
static_assert(offsetof(CutoutRecord, size) / 4 == cutout_head_word + 4 && offsetof(CutoutRecord, flags) / 4 == 5 &&
              cutout_matrix_word == 6 && cutout_pass_word == 12 && hit_vertex_bytes == 24);

// The largest whole number not above x, for x within 2^23 of 0.
Value floor_of(Graph& g, Value x) {
    const Value c = g.clamp(x, g.cf(-8388608.0f), g.cf(8388608.0f));
    const Value t = g.to(g.to(c, i32), f32);
    return g.sub(t, g.sel(g.gt(t, c), g.cf(1.0f), g.cf(0.0f)));
}

// A coordinate into 0 to 1 by a wrap (sl_wrap): repeated, clamped or mirrored.
Value wrapped(Graph& g, Value x, Value wrap) {
    const Value one = g.cf(1.0f), two = g.cf(2.0f);
    const Value repeat = g.sub(x, floor_of(g, x));
    const Value twice = g.sub(x, g.mul(two, floor_of(g, g.mul(x, g.cf(0.5f)))));
    const Value mirror = g.sel(g.gt(twice, one), g.sub(two, twice), twice);
    const Value clamped = g.clamp(x, g.cf(0.0f), one);
    return g.sel(g.eq(wrap, g.cu(SL_WRAP_CLAMP)), clamped, g.sel(g.eq(wrap, g.cu(SL_WRAP_MIRROR)), mirror, repeat));
}

// GX's product of two alphas, 0 to 255 (cutout_multiply).
Value alpha_product(Graph& g, Value a, Value b) { return g.shr(g.mul(a, g.add(b, g.shr(b, g.cu(7)))), g.cu(8)); }

// Whether a ray's candidate on a cut-out passes its alpha test there, as its rasterized fragments are kept: its
// record by its instance's custom index; its triangle's vertices' first coordinates and alphas weighed by the hit's
// barycentrics; its texture's mask at those coordinates through the record's matrix and wraps, 255 for none; times
// the vertex's alpha where the record takes it, then its constant; and that alpha's bit of the pass set. Every word
// read lies in its buffer: one that a record has none of reads word 0 in its place.
Value cutout_candidate_passes(Graph& g, Value candidate) {
    const Value zero = g.cu(0);
    const Value record = g.mul(g.band(g.extract(candidate, 0), g.cu(0x3FFFFFu)), g.cu(cutout_record_words));
    const Value triangle = g.extract(candidate, 1);
    const Value head = g.load(ray_records_slot, g.add(record, g.cu(cutout_head_word)), 4);
    const Value attributes = g.extract(head, 0), indices = g.extract(head, 1), first = g.extract(head, 2),
                mask = g.extract(head, 3);
    const Value tail = g.load(ray_records_slot, g.add(record, g.cu(cutout_head_word + 4)), 4);
    const Value size = g.extract(tail, 0), flags = g.extract(tail, 1);
    const Value rows = g.cast(g.load(ray_records_slot, g.add(record, g.cu(cutout_matrix_word + 2)), 4), f32);
    const Value m00 = g.cast(g.extract(tail, 2), f32), m01 = g.cast(g.extract(tail, 3), f32);
    const Value m02 = g.extract(rows, 0), m10 = g.extract(rows, 1), m11 = g.extract(rows, 2), m12 = g.extract(rows, 3);

    // The vertices' coordinates and alpha, weighed.
    const Value weights = g.ray_candidate_barycentrics(candidate);
    const Value w1 = g.extract(weights, 0), w2 = g.extract(weights, 1);
    const Value w0 = g.sub(g.sub(g.cf(1.0f), w1), w2);
    const Value indexed = g.ne(indices, g.cu(hit_none));
    const Value base = g.add(first, g.mul(triangle, g.cu(3)));
    Value s = g.cf(0.0f), t = s, alpha = s;
    for (uint32_t k = 0; k < 3; ++k) {
        const Value element = g.add(base, g.cu(k));
        const Value index = g.load(ray_words_slot, g.sel(indexed, g.add(indices, element), zero));
        const Value vertex = g.sel(indexed, index, element);
        const Value at = g.add(attributes, g.mul(vertex, g.cu(hit_vertex_bytes / 4)));
        const Value v = g.load(ray_words_slot, g.add(at, g.cu(3)), 3);
        const Value w = k == 0 ? w0 : k == 1 ? w1 : w2;
        s = g.add(s, g.mul(w, g.cast(g.extract(v, 0), f32)));
        t = g.add(t, g.mul(w, g.cast(g.extract(v, 1), f32)));
        alpha = g.add(alpha, g.mul(w, g.to(g.shr(g.extract(v, 2), g.cu(24)), f32)));
    }

    // The texture's alpha, at its mask's nearest texel.
    const Value u = wrapped(g, g.add(g.add(g.mul(m00, s), g.mul(m01, t)), m02), g.band(flags, g.cu(3)));
    const Value v = wrapped(g, g.add(g.add(g.mul(m10, s), g.mul(m11, t)), m12), g.band(g.shr(flags, g.cu(2)), g.cu(3)));
    const Value width = g.band(size, g.cu(0xFFFF)), height = g.shr(size, g.cu(16));
    const Value textured = g.ne(mask, g.cu(hit_none));
    const Value x = g.min(g.to(g.mul(u, g.to(width, f32)), u32), g.sub(g.max(width, g.cu(1)), g.cu(1)));
    const Value y = g.min(g.to(g.mul(v, g.to(height, f32)), u32), g.sub(g.max(height, g.cu(1)), g.cu(1)));
    const Value texel = g.add(g.mul(y, width), x);
    const Value word = g.load(ray_words_slot, g.sel(textured, g.add(mask, g.shr(texel, g.cu(2))), zero));
    const Value byte = g.band(g.shr(word, g.shl(g.band(texel, g.cu(3)), g.cu(3))), g.cu(255));
    Value a = g.sel(textured, byte, g.cu(255));

    // Times the vertex's alpha, then the constant.
    const Value vertex_alpha = g.to(g.round_even(g.clamp(alpha, g.cf(0.0f), g.cf(255.0f))), u32);
    a = g.sel(g.ne(g.band(flags, g.cu(cutout_vertex_alpha)), zero), alpha_product(g, a, vertex_alpha), a);
    a = alpha_product(g, a, g.band(g.shr(flags, g.cu(8)), g.cu(255)));
    const Value pass = g.load(ray_records_slot, g.add(record, g.add(g.cu(cutout_pass_word), g.shr(a, g.cu(5)))));
    return g.ne(g.band(g.shr(pass, g.band(a, g.cu(31))), g.cu(1)), zero);
}

// Where a ray receiver's rays start (SL_SHADOWS_RAYS): its eye position moved along its unit normal by a share of its
// eye depth, at least the block's least, taken to the world; with 0, their least length.
Value ray_start(Graph& g, const F3& eye, const F3& normal) {
    const auto row = [&g](uint32_t r) { return g.cast(g.uniform_load(0, g.cu(r)), f32); };
    const Value lift = row(ray_lift_row);
    const Value depth = g.max(g.mul(g.abs(eye[2]), g.extract(lift, 0)), g.extract(lift, 1));
    F3 p{};
    for (uint32_t k = 0; k < 3; ++k) {
        p[k] = g.add(eye[k], g.mul(normal[k], depth));
    }
    std::array<Value, 4> origin{};
    for (uint32_t r = 0; r < 3; ++r) {
        const Value m = row(ray_world_row + r);
        Value sum = g.add(g.mul(g.extract(m, 0), p[0]), g.mul(g.extract(m, 1), p[1]));
        origin[r] = g.add(g.add(sum, g.mul(g.extract(m, 2), p[2])), g.extract(m, 3));
    }
    origin[3] = g.cf(0.0f);
    return g.construct(origin);
}

// A ray receiver's visibility of the key light at a pixel, 0 to 1 (SL_SHADOWS_RAYS): rays from its start (ray_start)
// toward the light turned by taps of the Poisson disc as the maps' taps are turned, against the draws that cast, each
// met only where no occluder that casts nothing comes first (ray_blocker_margin). 4 rays in a loop, and 12 more in a
// loop whose count is 0 where the 4 agree; the share none of them meets. 1 where the block traces none.
Value ray_visibility(Graph& g, const F3& eye, const F3& normal, Value frag, bool has_active = false,
                     Value active = {}) {
    const Value zero = g.cf(0.0f), one = g.cf(1.0f), none = g.cu(0);
    const auto row = [&g](uint32_t r) { return g.cast(g.uniform_load(0, g.cu(r)), f32); };
    Value has_key = g.ne(g.extract(row(shadow_info_row), 0), zero);
    if (has_active) {
        has_key = g.land(has_key, active);
    }
    const Value from = ray_start(g, eye, normal);
    const Value lift = row(ray_lift_row);
    const Value toward = row(ray_toward_row), across = row(ray_across_row), up = row(ray_up_row);
    const Value reach = g.extract(lift, 2);
    const Value casts = g.cu(SL_RAY_MASK_CASTS_SHADOWS),
                both_mask = g.cu(SL_RAY_MASK_CASTS_SHADOWS | SL_RAY_MASK_OCCLUDES), chars = g.cu(SL_RAY_MASK_CHARACTER);
    const Value cast_bit = g.cu(1u << 23);
    const Value char_bit = g.cu(1u << 22);
    const auto [cs, sn] = disc_turn(g, frag);
    // Tap direction k of the Poisson disc, with its angular spread scaled by spread_scale.
    const auto tap_dir_scaled = [&](Value k, Value spread_scale) {
        const Value r = g.cast(g.uniform_load(0, g.add(g.cu(shadow_disc_row), g.shr(k, g.cu(1)))), f32);
        const Value odd = g.ne(g.band(k, g.cu(1)), g.cu(0));
        const Value ox = g.mul(g.sel(odd, g.extract(r, 2), g.extract(r, 0)), spread_scale);
        const Value oy = g.mul(g.sel(odd, g.extract(r, 3), g.extract(r, 1)), spread_scale);
        const Value du = g.sub(g.mul(ox, cs), g.mul(oy, sn)), dv = g.add(g.mul(ox, sn), g.mul(oy, cs));
        std::array<Value, 4> d{};
        for (uint32_t c = 0; c < 3; ++c) {
            d[c] = g.add(g.add(g.extract(toward, c), g.mul(g.extract(across, c), du)), g.mul(g.extract(up, c), dv));
        }
        d[3] = reach;
        return d;
    };
    const auto tap_dir = [&](Value k) { return tap_dir_scaled(k, one); };
    // Fast TerminateOnFirstHitKHR tap against mask: returns boolean hit (1 BVH traversal, stops on first opaque hit).
    const auto trace_any = [&](Value k, Value mask) {
        const std::array<Value, 4> d = tap_dir(k);
        const Value cand = g.ray_candidates(ray_scene_slot, from, g.construct(d), mask);
        return g.ray_candidates_end(cand, cutout_candidate_passes(g, cand));
    };
    // 1. Initial 4-tap probe using fast TerminateOnFirstHitKHR against casts (0 iterations when no key light).
    // Sunlit pixels (first_hits == 0) finish here with zero closest-hit queries!
    const Value first = g.loop_begin(g.sel(has_key, g.cu(4), g.cu(0)));
    const Value first_hits = g.loop_carry(zero);
    g.loop_next(first_hits, g.add(first_hits, g.sel(trace_any(first, casts), one, zero)));
    g.loop_end();
    // 2. Smooth cone-filtered prelit-blocker and indoor-roof evaluation, executed ONLY when at least one probe tap hit
    // a caster and the scene has non-caster prelit occluders (info[3] == 0). Rotating stratified taps across the key
    // cone and a wider architectural overhang cone eliminates razor-sharp 1-pixel binary shadow cutoffs and intensity
    // splits across doorways, overhangs, roofs, and floor trims.
    const Value any_first = g.land(has_key, g.gt(first_hits, zero));
    const Value has_prelit = g.eq(g.extract(row(shadow_info_row), 3), zero);
    const Value check_blockers = g.land(any_first, has_prelit);
    const Value no = g.cb(false);
    const Value lift_dist = g.max(g.mul(g.abs(eye[2]), g.extract(lift, 0)), g.extract(lift, 1));
    const Value self_gap = g.max(g.mul(lift_dist, g.cf(3.0f)), g.cf(0.05f));
    const Value shell_rel = g.cf(static_cast<float>(ray_blocker_margin * 4.0));
    const Value shell_abs = g.mul(lift_dist, g.cf(1.5f));
    const auto occ_tap_unblocked = [&](Value k, Value& out_t, Value& out_char) {
        std::array<Value, 4> occ_from = {g.extract(from, 0), g.extract(from, 1), g.extract(from, 2), self_gap};
        const std::array<Value, 4> dir = tap_dir_scaled(k, one);
        const Value occ_cand = g.ray_candidates(ray_scene_slot, g.construct(occ_from), g.construct(dir), both_mask);
        const Value occ_pair = g.ray_nearest_hit_end(occ_cand, cutout_candidate_passes(g, occ_cand));
        const Value t = g.cast(g.extract(occ_pair, 0), f32);
        const Value cid = g.extract(occ_pair, 1);
        const Value hit = g.ge(t, zero);
        const Value direct_cast = g.land(hit, g.ne(g.band(cid, cast_bit), none));
        const Value direct_char = g.land(direct_cast, g.ne(g.band(cid, char_bit), none));
        const Value need_shell = g.land(hit, g.lnot(direct_cast));
        g.if_begin(need_shell);
        const Value margin = g.max(g.mul(t, shell_rel), shell_abs);
        std::array<Value, 4> shell_from = {g.extract(from, 0), g.extract(from, 1), g.extract(from, 2),
                                           g.max(g.extract(from, 3), g.sub(t, margin))};
        std::array<Value, 4> shell_dir = dir;
        shell_dir[3] = g.min(g.add(t, margin), reach);
        const Value sc = g.ray_candidates(ray_scene_slot, g.construct(shell_from), g.construct(shell_dir), casts);
        const Value sc_hit = g.ray_candidates_end(sc, cutout_candidate_passes(g, sc));
        g.if_end();
        const Value coplanar = g.if_merge(no, sc_hit);
        const Value ok = g.lor(g.lnot(need_shell), coplanar);
        out_t = g.sel(g.land(hit, ok), t, zero);
        out_char = g.sel(direct_char, one, zero);
        return ok;
    };
    // 2a-1. 4 rotated probe taps against casts | occludes to filter prelit walls cleanly, also harvesting direct
    // character hits from cid bit 22 to avoid redundant Stage 2c queries on indoor/overhang shadows.
    const Value bk = g.loop_begin(g.sel(check_blockers, g.cu(4), g.cu(0)));
    const Value occ_ok4 = g.loop_carry(zero);
    const Value cast_t = g.loop_carry(zero);
    const Value occ_char4 = g.loop_carry(zero);
    const Value occ_had_shell = g.loop_carry(zero);
    {
        Value tap_t{}, tap_c{};
        const Value ok = occ_tap_unblocked(bk, tap_t, tap_c);
        const Value used_shell = g.land(ok, g.land(g.gt(tap_t, zero), g.eq(tap_c, zero)));
        g.loop_next(occ_ok4, g.add(occ_ok4, g.sel(ok, one, zero)));
        g.loop_next(cast_t, g.max(cast_t, tap_t));
        g.loop_next(occ_char4, g.add(occ_char4, tap_c));
        g.loop_next(occ_had_shell, g.add(occ_had_shell, g.sel(used_shell, one, zero)));
    }
    g.loop_end();
    // 2a-2. Adaptive 4-tap refinement right on prelit-wall shadow edges (0 < occ_ok4 < 4).
    const Value refine_occ = g.land(check_blockers, g.land(g.gt(occ_ok4, g.cf(0.5f)), g.lt(occ_ok4, g.cf(3.5f))));
    const Value bk2 = g.loop_begin(g.sel(refine_occ, g.cu(4), g.cu(0)));
    const Value occ_ok_extra = g.loop_carry(zero);
    {
        Value tap_t{}, tap_c{};
        const Value ok = occ_tap_unblocked(g.add(bk2, g.cu(4)), tap_t, tap_c);
        g.loop_next(occ_ok_extra, g.add(occ_ok_extra, g.sel(ok, one, zero)));
    }
    g.loop_end();
    const Value raw_unblocked =
        g.sel(refine_occ, g.mul(g.add(occ_ok4, occ_ok_extra), g.cf(0.125f)), g.mul(occ_ok4, g.cf(0.25f)));
    const Value unblocked_share = g.sel(check_blockers, raw_unblocked, g.sel(any_first, one, zero));
    const Value hit_ok = g.land(any_first, g.gt(unblocked_share, zero));
    // 2b. Smooth cone-filtered inward sun rays to detect enclosing prelit roofs/overhangs above the caster.
    const Value step = g.add(cast_t, g.max(g.mul(cast_t, shell_rel), g.mul(g.extract(lift, 1), g.cf(0.25f))));
    const Value rem = g.max(g.sub(reach, step), zero);
    const Value trace_sun = g.land(g.land(hit_ok, has_prelit), g.gt(rem, zero));
    const Value roof_spread = g.cf(2.5f);
    const auto roof_tap_open = [&](Value k) {
        const std::array<Value, 4> rd = tap_dir_scaled(k, roof_spread);
        std::array<Value, 4> sun_origin{}, sun_dir{};
        for (uint32_t c = 0; c < 3; ++c) {
            sun_origin[c] = g.add(g.extract(from, c), g.mul(rd[c], reach));
            sun_dir[c] = g.neg(rd[c]);
        }
        sun_origin[3] = zero;
        sun_dir[3] = rem;
        const Value sun_cand =
            g.ray_candidates(ray_scene_slot, g.construct(sun_origin), g.construct(sun_dir), both_mask);
        const Value sun_pair = g.ray_nearest_hit_end(sun_cand, cutout_candidate_passes(g, sun_cand));
        const Value t = g.cast(g.extract(sun_pair, 0), f32);
        const Value cid = g.extract(sun_pair, 1);
        const Value hit = g.ge(t, zero);
        const Value direct_caster = g.land(hit, g.ne(g.band(cid, cast_bit), none));
        const Value need_shell = g.land(hit, g.lnot(direct_caster));
        g.if_begin(need_shell);
        const Value margin = g.max(g.mul(t, shell_rel), shell_abs);
        std::array<Value, 4> s_orig = sun_origin, s_dir = sun_dir;
        s_orig[3] = g.max(zero, g.sub(t, margin));
        s_dir[3] = g.min(g.add(t, margin), rem);
        const Value sc = g.ray_candidates(ray_scene_slot, g.construct(s_orig), g.construct(s_dir), casts);
        const Value sc_hit = g.ray_candidates_end(sc, cutout_candidate_passes(g, sc));
        g.if_end();
        const Value coplanar = g.if_merge(no, sc_hit);
        return g.lor(g.lnot(need_shell), coplanar);
    };
    const Value rk = g.loop_begin(g.sel(trace_sun, g.cu(2), g.cu(0)));
    const Value roof_open2 = g.loop_carry(zero);
    g.loop_next(roof_open2, g.add(roof_open2, g.sel(roof_tap_open(g.mul(rk, g.cu(2))), one, zero)));
    g.loop_end();
    const Value refine_roof = g.land(trace_sun, g.land(g.gt(roof_open2, g.cf(0.5f)), g.lt(roof_open2, g.cf(1.5f))));
    const Value rk2 = g.loop_begin(g.sel(refine_roof, g.cu(6), g.cu(0)));
    const Value roof_open_extra = g.loop_carry(zero);
    {
        const Value r_idx = g.sel(g.eq(rk2, g.cu(0)), g.cu(1), g.add(rk2, g.cu(2)));
        g.loop_next(roof_open_extra, g.add(roof_open_extra, g.sel(roof_tap_open(r_idx), one, zero)));
    }
    g.loop_end();
    const Value raw_roof_open =
        g.sel(refine_roof, g.mul(g.add(roof_open2, roof_open_extra), g.cf(0.125f)), g.mul(roof_open2, g.cf(0.5f)));
    const Value roof_open = g.sel(trace_sun, raw_roof_open, one);
    // 2c. Character shadow probe & refinement: executed ONLY when indoors or in a roof/overhang transition
    // (roof_open < 1), reusing Stage 2a's harvested char_bit hits when all 4 probe hits were direct characters
    // (avoiding 4 redundant character BVH traversals on indoor shadow pixels).
    const Value need_char = g.land(hit_ok, g.lt(roof_open, g.cf(0.999f)));
    const Value reuse_char4 = g.land(check_blockers, g.eq(occ_had_shell, zero));
    const Value trace_char4 = g.land(need_char, g.lnot(reuse_char4));
    const Value ci = g.loop_begin(g.sel(trace_char4, g.cu(4), g.cu(0)));
    const Value char_traced = g.loop_carry(zero);
    g.loop_next(char_traced, g.add(char_traced, g.sel(trace_any(ci, chars), one, zero)));
    g.loop_end();
    const Value char_first = g.sel(reuse_char4, occ_char4, char_traced);
    const Value need_char_inner = g.land(need_char, g.land(g.gt(char_first, g.cf(0.5f)), g.lt(char_first, g.cf(3.5f))));
    const Value ci2 = g.loop_begin(g.sel(need_char_inner, g.cu(shadow_disc_taps - 4), g.cu(0)));
    const Value char_inner = g.loop_carry(zero);
    g.loop_next(char_inner, g.add(char_inner, g.sel(trace_any(g.add(ci2, g.cu(4)), chars), one, zero)));
    g.loop_end();
    const Value char_share =
        g.sel(need_char,
              g.sel(need_char_inner, g.mul(g.add(char_first, char_inner), g.cf(1.0f / shadow_disc_taps)),
                    g.mul(char_first, g.cf(0.25f))),
              zero);
    // 3. Penumbra refinement for full casters when outdoors or in a roof transition (roof_open > 0).
    const Value need_casts = g.land(hit_ok, g.gt(roof_open, g.cf(0.001f)));
    const Value need_inner = g.land(need_casts, g.land(g.gt(first_hits, g.cf(0.5f)), g.lt(first_hits, g.cf(3.5f))));
    const Value i = g.loop_begin(g.sel(need_inner, g.cu(shadow_disc_taps - 4), g.cu(0)));
    const Value inner = g.loop_carry(zero);
    g.loop_next(inner, g.add(inner, g.sel(trace_any(g.add(i, g.cu(4)), casts), one, zero)));
    g.loop_end();
    const Value casts_share = g.sel(need_casts,
                                    g.sel(need_inner, g.mul(g.add(first_hits, inner), g.cf(1.0f / shadow_disc_taps)),
                                          g.mul(first_hits, g.cf(0.25f))),
                                    zero);
    // Smooth outdoor/indoor combine: world casters fade continuously with roof_open while characters smoothly ramp
    // from 0.45x ambient indoor shadow to 1.0x direct outdoor shadow across the overhang's soft penumbra.
    const Value outdoor_share = g.mul(casts_share, roof_open);
    const Value indoor_scale = g.add(g.cf(0.45f), g.mul(g.cf(0.55f), roof_open));
    const Value indoor_share = g.mul(char_share, indoor_scale);
    const Value blocked_share = g.mul(g.max(outdoor_share, indoor_share), unblocked_share);
    return g.sel(has_key, g.sub(one, blocked_share), one);
}

void ChannelLighting::start_rays(const F3& normal, Value h4) {
    ray_from_ = ray_start(g_, eye_position, normal);
    for (uint32_t r = 0; r < 3; ++r) {
        ray_world_[r] = g_.cast(g_.uniform_load(0, g_.cu(ray_world_row + r)), f32);
    }
    // Whether the view traces the added lights' rays, with a key light or none (RayShadowUniforms::info).
    const Value info = g_.cast(g_.uniform_load(0, g_.cu(shadow_info_row)), f32);
    ray_traced_ = g_.ne(g_.extract(info, 2), g_.cf(0.0f));
    // The header's row 3 (lights.hpp): its third word.
    ray_stops_ = g_.load(1, g_.add(h4, g_.cu(14)));
    // Per-pixel IGN rotation for soft area-light local shadow taps.
    const auto [cs, sn] = disc_turn(g_, g_.frag_coord());
    ray_cs_ = cs;
    ray_sn_ = sn;
}

Value ChannelLighting::light_seen(Value light, const F3& d, Value d2, Value reach, Value lit, Value soft) {
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const Value stop = g_.cast(g_.load(1, g_.add(ray_stops_, light)), f32);
    const Value alone = g_.gt(zero, stop);
    // The share of the way to it where the ray stops, from the start: at its source sphere's edge, or its ray stop
    // short of it where that is more; none within that.
    const Value length = g_.max(g_.sqrt(d2), g_.cf(1e-6f));
    const Value sphere = g_.mul(g_.cf(specular_source * 0.5f), reach);
    const Value radius = g_.max(sphere, stop);
    const Value short_of = g_.div(radius, length);
    const Value end = g_.sub(one, short_of);
    const Value ahead = g_.gt(end, zero);
    const Value open = g_.land(lit, ahead);
    const Value traced = g_.land(ray_traced_, g_.lnot(alone));
    const Value cast = g_.land(open, traced);
    g_.if_begin(cast);
    // World vector from receiver to light. Faint outer-tail lights trace one direct center ray; visibly bright lights
    // trace a per-pixel rotated 2+2 area-light disc perpendicular to it for smooth, distance-dependent soft shadows.
    F3 way{};
    for (uint32_t r = 0; r < 3; ++r) {
        const Value m = ray_world_[r];
        Value sum = g_.mul(g_.extract(m, 0), d[0]);
        sum = g_.add(sum, g_.mul(g_.extract(m, 1), d[1]));
        way[r] = g_.add(sum, g_.mul(g_.extract(m, 2), d[2]));
    }
    const Value occ_mask = g_.cu(SL_RAY_MASK_OCCLUDES);
    // Faint outer-tail lights (!soft) skip the tangent frame and area-disc probes, tracing a single center ray.
    std::array<Value, 4> tap0_way = {way[0], way[1], way[2], end};
    F3 t1{}, t2{};
    Value src_r = zero;
    g_.if_begin(soft);
    const Value wlen2 = g_.max(dot3(way, way), g_.cf(1e-12f));
    const Value wlen = g_.sqrt(wlen2);
    const Value inv_wlen = g_.rsqrt(wlen2);
    const F3 wdir{g_.mul(way[0], inv_wlen), g_.mul(way[1], inv_wlen), g_.mul(way[2], inv_wlen)};
    // Orthonormal tangent frame (t1, t2) perpendicular to wdir.
    const Value steep = g_.lt(g_.abs(wdir[1]), g_.cf(0.9f));
    const F3 ref{g_.sel(steep, zero, one), g_.sel(steep, one, zero), zero};
    F3 t1_in{g_.sub(g_.mul(ref[1], wdir[2]), g_.mul(ref[2], wdir[1])),
             g_.sub(g_.mul(ref[2], wdir[0]), g_.mul(ref[0], wdir[2])),
             g_.sub(g_.mul(ref[0], wdir[1]), g_.mul(ref[1], wdir[0]))};
    normalize_nonzero(t1_in);
    const F3 t2_in{g_.sub(g_.mul(wdir[1], t1_in[2]), g_.mul(wdir[2], t1_in[1])),
                   g_.sub(g_.mul(wdir[2], t1_in[0]), g_.mul(wdir[0], t1_in[2])),
                   g_.sub(g_.mul(wdir[0], t1_in[1]), g_.mul(wdir[1], t1_in[0]))};
    const Value src_r_in =
        g_.min(g_.max(g_.mul(radius, g_.cf(0.55f)), g_.mul(wlen, g_.cf(0.03f))), g_.mul(wlen, g_.cf(0.14f)));
    static constexpr float area_taps[4][2] = {
        {0.42f, 0.18f},
        {-0.42f, -0.18f},
        {-0.22f, 0.64f},
        {0.34f, -0.86f},
    };
    const Value ox0 = g_.cf(area_taps[0][0]), oy0 = g_.cf(area_taps[0][1]);
    const Value du0 = g_.mul(g_.sub(g_.mul(ox0, ray_cs_), g_.mul(oy0, ray_sn_)), src_r_in);
    const Value dv0 = g_.mul(g_.add(g_.mul(ox0, ray_sn_), g_.mul(oy0, ray_cs_)), src_r_in);
    std::array<Value, 3> tap0_soft{};
    for (uint32_t c = 0; c < 3; ++c) {
        tap0_soft[c] = g_.add(way[c], g_.add(g_.mul(t1_in[c], du0), g_.mul(t2_in[c], dv0)));
    }
    g_.if_end();
    for (uint32_t c = 0; c < 3; ++c) {
        t1[c] = g_.if_merge(zero, t1_in[c]);
        t2[c] = g_.if_merge(zero, t2_in[c]);
        tap0_way[c] = g_.if_merge(way[c], tap0_soft[c]);
    }
    src_r = g_.if_merge(zero, src_r_in);

    const auto trace_way = [&](const std::array<Value, 4>& w) {
        const Value cand = g_.ray_candidates(ray_scene_slot, ray_from_, g_.construct(w), occ_mask);
        const Value passes = cutout_candidate_passes(g_, cand);
        return g_.ray_candidates_end(cand, passes);
    };
    const auto trace_area_tap = [&](uint32_t tap) {
        const Value ox = g_.cf(area_taps[tap][0]), oy = g_.cf(area_taps[tap][1]);
        const Value du = g_.mul(g_.sub(g_.mul(ox, ray_cs_), g_.mul(oy, ray_sn_)), src_r);
        const Value dv = g_.mul(g_.add(g_.mul(ox, ray_sn_), g_.mul(oy, ray_cs_)), src_r);
        std::array<Value, 4> tap_way{};
        for (uint32_t c = 0; c < 3; ++c) {
            tap_way[c] = g_.add(way[c], g_.add(g_.mul(t1[c], du), g_.mul(t2[c], dv)));
        }
        tap_way[3] = end;
        return trace_way(tap_way);
    };
    const Value met0 = trace_way(tap0_way);
    const Value fast_seen = g_.sel(met0, zero, one);
    g_.if_begin(soft);
    const Value met1 = trace_area_tap(1);
    const Value penumbra = g_.ne(met0, met1);
    g_.if_begin(penumbra);
    const Value met2 = trace_area_tap(2);
    const Value met3 = trace_area_tap(3);
    const Value refined_seen =
        g_.add(g_.cf(0.25f), g_.add(g_.sel(met2, zero, g_.cf(0.25f)), g_.sel(met3, zero, g_.cf(0.25f))));
    g_.if_end();
    const Value soft_seen = g_.if_merge(fast_seen, refined_seen);
    g_.if_end();
    const Value seen_sum = g_.if_merge(fast_seen, soft_seen);
    g_.if_end();
    return g_.if_merge(one, seen_sum);
}

// A receiver's visibility of the key light at a pixel, 0 to 1, at level 1 to 3: its cascade by its eye depth w, its eye
// position moved along its unit normal by that cascade's distance (ShadowUniforms::texels), and the cascade's map read
// by taps of the Poisson disc at its filter's radius, turned by an angle made from the pixel's position. 4 taps at low;
// at medium and high, 12 more in a loop whose count is 0 where the 4 agree. Over the last tenth of each cascade but the
// last, the next is read by 4 taps, in a loop of count 1 there, and the two blended; over the last's, the shadow fades
// out. 1 where the block has no cascades. At SL_SHADOWS_RAYS, ray_visibility.
Value shadow_visibility(Graph& g, const F3& eye, const F3& normal, Value frag, uint32_t level, bool self_blocks,
                        bool has_active = false, Value active = {}) {
    if (level == shadow_rays) {
        return ray_visibility(g, eye, normal, frag, has_active, active);
    }
    const Value zero = g.cf(0.0f), one = g.cf(1.0f), quarter = g.cf(0.25f);
    const auto row = [&g](Value r) { return g.cast(g.uniform_load(0, r), f32); };
    const auto dot_point = [&g](Value r, const F3& p) {
        Value sum = g.mul(g.extract(r, 0), p[0]);
        for (uint32_t k = 1; k < 3; ++k) {
            sum = g.add(sum, g.mul(g.extract(r, k), p[k]));
        }
        return g.add(sum, g.extract(r, 3));
    };
    // Component i of a row, by selects: a uniform's row is read whole.
    const auto pick = [&g](Value v, Value i) {
        return g.sel(
            g.eq(i, g.cu(0)), g.extract(v, 0),
            g.sel(g.eq(i, g.cu(1)), g.extract(v, 1), g.sel(g.eq(i, g.cu(2)), g.extract(v, 2), g.extract(v, 3))));
    };
    const Value w = dot_point(row(g.cu(shadow_w_row)), eye);
    const Value ends = row(g.cu(shadow_ends_row)), blends = row(g.cu(shadow_blends_row));
    const Value texels = row(g.cu(shadow_texels_row)), radii = row(g.cu(shadow_radii_row));
    const Value count = g.to(g.extract(row(g.cu(shadow_info_row)), 0), u32);
    // The cascade: the ends the point is past, at most the last. Past the count, the ends are the far.
    Value past = g.cu(0);
    for (uint32_t k = 0; k + 1 < max_cascades; ++k) {
        past = g.add(past, g.sel(g.gt(w, g.extract(ends, k)), g.cu(1), g.cu(0)));
    }
    const Value last = g.sub(g.max(count, g.cu(1)), g.cu(1));
    const Value cascade = g.min(past, last);
    const auto [cs, sn] = disc_turn(g, frag);
    const Value info = row(g.cu(shadow_info_row));
    const Value drawn = g.gt(g.extract(info, 3), g.cf(0.5f));
    const auto dot3_row = [&g](Value r, const F3& v) {
        Value sum = g.mul(g.extract(r, 0), v[0]);
        for (uint32_t k = 1; k < 3; ++k) {
            sum = g.add(sum, g.mul(g.extract(r, k), v[k]));
        }
        return sum;
    };
    const auto len2_row = [&g](Value r) {
        Value sum = g.mul(g.extract(r, 0), g.extract(r, 0));
        for (uint32_t k = 1; k < 3; ++k) {
            sum = g.add(sum, g.mul(g.extract(r, k), g.extract(r, k)));
        }
        return sum;
    };
    // A cascade's map u, v and depth at the point moved along its normal by the cascade's distance, its layer, its
    // filter's radius, and its analytical receiver-plane depth gradient (dz/du, dz/dv) plus tight blocker margin so
    // each shadowed tap checks the full-resolution blocker map on the receiver's own tangent plane without half-res
    // bleed, binary curb cutouts, or grazing-angle ceiling leaks.
    struct MapPoint {
        Value u, v, depth, layer, radius, dz_du, dz_dv, max_dd, slope_trust, roof_slope_trust, margin, texel_depth,
            uv_per_eye, depth_per_eye;
    };
    const auto map_point = [&](Value c) {
        const Value texel = pick(texels, c);
        F3 p{};
        for (uint32_t k = 0; k < 3; ++k) {
            p[k] = g.add(eye[k], g.mul(normal[k], texel));
        }
        const Value base = g.mul(c, g.cu(3));
        const Value r_u = row(base), r_v = row(g.add(base, g.cu(1))), r_d = row(g.add(base, g.cu(2)));
        const Value u_len2 = g.max(len2_row(r_u), g.cf(1e-20f));
        const Value v_len2 = g.max(len2_row(r_v), g.cf(1e-20f));
        const Value d_len2 = len2_row(r_d);
        const Value uv_per_eye = g.sqrt(u_len2);
        const Value depth_per_eye = g.sqrt(g.max(d_len2, g.cf(1e-20f)));
        const Value texel_depth = g.mul(texel, depth_per_eye);
        const Value nu = dot3_row(r_u, normal);
        const Value nv = dot3_row(r_v, normal);
        const Value nd = dot3_row(r_d, normal);
        const Value nd_abs = g.abs(nd);
        const Value nd_mag = g.max(nd_abs, g.mul(g.cf(0.16f), depth_per_eye));
        const Value nd_safe = g.sel(g.lt(nd, zero), g.neg(nd_mag), nd_mag);
        const Value inv_nd = g.neg(g.div(d_len2, nd_safe));
        const Value dz_du = g.mul(inv_nd, g.div(nu, u_len2));
        const Value dz_dv = g.mul(inv_nd, g.div(nv, v_len2));
        const Value max_dd = g.mul(texel_depth, g.cf(5.0f));
        const Value radius = pick(radii, c);
        const Value base_margin = g.mul(g.cf(static_cast<float>(blocker_margin * blocker_scale)), texel_depth);
        // Prelit receivers are written into Pass 2's unbiased blocker map, so add their exact half-texel bilinear
        // footprint depth spread (capped at 1.5 texels) and smoothly fade tangent-plane extrapolation on nearly
        // vertical walls/cornices so steep open-air ramps (up to 70 deg) never self-block while vertical walls never
        // punch up through an overhang. Lit receivers (doors, characters, props) are not in the prelit blocker map and
        // only need the base seam margin with zero tangent-plane extrapolation.
        const Value cos_l = g.div(nd_abs, depth_per_eye);
        const Value roof_slope_trust = g.clamp(g.mul(g.sub(cos_l, g.cf(0.15f)), g.cf(1.0f / 0.15f)), zero, one);
        Value slope_trust = zero;
        Value margin = base_margin;
        if (self_blocks) {
            slope_trust = roof_slope_trust;
            const Value u_texel = g.mul(texel, uv_per_eye);
            const Value v_texel = g.mul(texel, g.sqrt(v_len2));
            const Value bilinear_slope =
                g.mul(g.add(g.mul(g.abs(dz_du), u_texel), g.mul(g.abs(dz_dv), v_texel)), g.cf(0.5f));
            const Value slope_pad = g.min(bilinear_slope, g.mul(texel_depth, g.cf(1.75f)));
            margin = g.add(g.add(base_margin, slope_pad), g.mul(texel_depth, g.cf(0.35f)));
        }
        return MapPoint{dot_point(r_u, p),
                        dot_point(r_v, p),
                        dot_point(r_d, p),
                        g.to(c, f32),
                        radius,
                        dz_du,
                        dz_dv,
                        max_dd,
                        slope_trust,
                        roof_slope_trust,
                        margin,
                        texel_depth,
                        uv_per_eye,
                        depth_per_eye};
    };
    // Tap k of the disc, turned, at a point of a map, with a caller-specified radius, reference depth, and optional
    // per-tap blocker test. Only taps that actually hit a caster (c_open < 1) sample the blocker map, comparing on the
    // receiver's analytical tangent plane so open-air slopes/curbs/walls keep full shadows while intervening roofs and
    // overhangs cleanly block overhead casters with zero edge halo and zero binary popping.
    Value has_cascades = g.ne(count, g.cu(0));
    if (has_active) {
        has_cascades = g.land(has_cascades, active);
    }
    struct TapCoords {
        Value u_tap, v_tap, dd, c_open;
    };
    const auto tap_shadow = [&](const MapPoint& m, Value k, Value radius, Value ref_depth) -> TapCoords {
        const Value r = row(g.add(g.cu(shadow_disc_row), g.shr(k, g.cu(1))));
        const Value odd = g.ne(g.band(k, g.cu(1)), g.cu(0));
        const Value ox = g.mul(g.sel(odd, g.extract(r, 2), g.extract(r, 0)), radius);
        const Value oy = g.mul(g.sel(odd, g.extract(r, 3), g.extract(r, 1)), radius);
        const Value du = g.sub(g.mul(ox, cs), g.mul(oy, sn)), dv = g.add(g.mul(ox, sn), g.mul(oy, cs));
        const Value u_tap = g.add(m.u, du), v_tap = g.add(m.v, dv);
        const Value dd = g.clamp(g.add(g.mul(m.dz_du, du), g.mul(m.dz_dv, dv)), g.neg(m.max_dd), m.max_dd);
        const Value c_depth = g.add(ref_depth, g.min(dd, zero));
        const Value c_open = g.sample_compare(shadow_texture_slot, g.construct({u_tap, v_tap, m.layer}), c_depth);
        return {u_tap, v_tap, dd, c_open};
    };
    const auto tap_blocker = [&](const MapPoint& m, const TapCoords& tc, Value ref_depth) {
        const Value inside = g.land(g.land(g.ge(tc.u_tap, zero), g.le(tc.u_tap, one)),
                                    g.land(g.ge(tc.v_tap, zero), g.le(tc.v_tap, one)));
        const Value b_dd = self_blocks ? g.mul(tc.dd, m.slope_trust) : g.min(g.mul(tc.dd, m.slope_trust), zero);
        const Value b_depth = g.sub(g.add(ref_depth, b_dd), m.margin);
        const Value b_open =
            g.sample_compare(blocker_texture_slot, g.construct({tc.u_tap, tc.v_tap, m.layer}), b_depth);
        const Value blocked_out = g.sel(g.land(drawn, inside), g.sub(one, b_open), zero);
        return g.min(one, g.add(tc.c_open, blocked_out));
    };
    const auto tap_at = [&](const MapPoint& m, Value k, Value radius, Value ref_depth, bool check_blocker) {
        const TapCoords tc = tap_shadow(m, k, radius, ref_depth);
        return check_blocker ? tap_blocker(m, tc, ref_depth) : tc.c_open;
    };
    const auto outer_at = [&](const MapPoint& m, Value radius, Value ref_depth, bool check_blocker) {
        Value sum = tap_at(m, g.cu(0), radius, ref_depth, check_blocker);
        for (uint32_t k = 1; k < 4; ++k) {
            sum = g.add(sum, tap_at(m, g.cu(k), radius, ref_depth, check_blocker));
        }
        return sum;
    };
    const auto outer = [&](const MapPoint& m) { return outer_at(m, m.radius, m.depth, true); };
    const MapPoint here = map_point(cascade);
    const Value outer_radius = level >= 2 ? g.mul(here.radius, g.cf(1.15f)) : here.radius;
    Value visibility;
    Value pcss_falloff = one;
    if (level >= 2) {
        // True continuous physical Percentage-Closer Soft Shadows (PCSS):
        // 1. Center-anchored golden-angle Vogel-disk blocker search reading exact raw shadow map depths
        //    (shadow_depth_slot), skipping PCF immediately on fully sunlit pixels with zero blockers.
        // 2. Continuous contact-hardening penumbra proportional to physical blocker-to-receiver eye distance
        //    (dz_eye * tan_theta), clamped from razor-sharp contact (1.15 texels) up to a wide smooth penumbra,
        //    plus physical distance umbra falloff (ambient wrap) for high/distant casters.
        // 3. Adaptive 2-stage Epanechnikov-weighted IGN-rotated Vogel-disk PCF (8-tap probe across the full penumbra
        //    disk, refining with 8..16 extra taps only on partial-visibility penumbra pixels) with a single merged
        //    blocker-gated loop body so sunlit/deep-umbra pixels exit ~3x faster with zero visual loss.
        const uint32_t map_side = shadow_map_size(level);
        const uint32_t search_taps = 8u;
        const uint32_t pcf_stage1 = 8u;
        const uint32_t pcf_stage2 = level >= 3 ? 12u : 8u;
        const Value texel_uv = g.cf(1.0f / static_cast<float>(map_side));
        const Value texel_eye = g.div(texel_uv, here.uv_per_eye);
        const Value texel_depth_raw = g.mul(texel_eye, here.depth_per_eye);
        const Value is_sky = g.gt(g.extract(info, 1), g.cf(0.001f));
        const Value tan_theta = g.sel(is_sky, g.cf(0.28f), g.cf(0.058f));
        const Value max_texels = g.cf(level >= 3 ? 26.0f : 16.0f);
        const Value raw_search = g.mul(here.radius, g.sel(is_sky, g.cf(2.2f), g.cf(5.5f)));
        const Value search_radius = g.clamp(raw_search, g.mul(texel_uv, g.cf(3.0f)), g.mul(texel_uv, max_texels));
        const Value min_penumbra = g.mul(texel_uv, g.cf(1.15f));
        const Value blocker_eps = g.mul(texel_depth_raw, g.cf(0.5f));
        const Value max_dd_pcss = g.mul(here.texel_depth, g.cf(10.0f));
        const Value cos_g = g.cf(-0.73736888f), sin_g = g.cf(0.67549029f);
        const Value inv_search = g.cf(1.0f / static_cast<float>(search_taps));
        const Value sk = g.loop_begin(g.sel(has_cascades, g.cu(search_taps), g.cu(0)));
        const Value s_rx = g.loop_carry(cs);
        const Value s_ry = g.loop_carry(sn);
        const Value blocker_sum = g.loop_carry(zero);
        const Value blocker_cnt = g.loop_carry(zero);
        {
            const Value u_frac = g.mul(g.to(sk, f32), inv_search);
            const Value r_norm = g.sqrt(g.mul(u_frac, g.sqrt(u_frac)));
            const Value r_uv = g.mul(r_norm, search_radius);
            const Value du = g.mul(s_rx, r_uv), dv = g.mul(s_ry, r_uv);
            const Value u_tap = g.add(here.u, du), v_tap = g.add(here.v, dv);
            const Value inside =
                g.land(g.land(g.ge(u_tap, zero), g.le(u_tap, one)), g.land(g.ge(v_tap, zero), g.le(v_tap, one)));
            const Value dd =
                g.clamp(g.add(g.mul(here.dz_du, du), g.mul(here.dz_dv, dv)), g.neg(max_dd_pcss), max_dd_pcss);
            const Value z_recv = g.add(here.depth, g.min(dd, zero));
            const Value z_raw =
                g.extract(g.sample_array_level(shadow_depth_slot, g.construct({u_tap, v_tap, here.layer}), zero), 0);
            const Value is_blocker =
                g.land(inside, g.land(g.lt(z_raw, g.cf(0.9999f)), g.lt(z_raw, g.sub(z_recv, blocker_eps))));
            g.loop_next(s_rx, g.sub(g.mul(s_rx, cos_g), g.mul(s_ry, sin_g)));
            g.loop_next(s_ry, g.add(g.mul(s_rx, sin_g), g.mul(s_ry, cos_g)));
            g.loop_next(blocker_sum, g.add(blocker_sum, g.sel(is_blocker, z_raw, zero)));
            g.loop_next(blocker_cnt, g.add(blocker_cnt, g.sel(is_blocker, one, zero)));
        }
        g.loop_end();

        const Value has_blockers = g.land(has_cascades, g.gt(blocker_cnt, g.cf(0.5f)));
        const Value avg_blocker = g.div(blocker_sum, g.max(blocker_cnt, one));
        const Value dz_depth = g.max(g.sub(here.depth, avg_blocker), zero);
        const Value dz_eye = g.div(dz_depth, here.depth_per_eye);
        const Value penumbra_eye = g.mul(dz_eye, tan_theta);
        const Value penumbra_uv = g.clamp(g.mul(penumbra_eye, here.uv_per_eye), min_penumbra, search_radius);

        // Scale-invariant physical umbra distance attenuation (ambient wrap): keeps contact shadows grounded and dark
        // near the surface while gently softening and lifting shadows from high/distant casters.
        const Value ref_h = g.max(g.mul(g.div(here.radius, here.uv_per_eye), g.sel(is_sky, g.cf(2.2f), g.cf(20.0f))),
                                  g.mul(texel_eye, g.cf(8.0f)));
        const Value dist_ratio = g.div(dz_eye, ref_h);
        const Value fall_start = g.sel(is_sky, g.cf(0.5f), g.cf(1.5f));
        const Value fall_rate = g.sel(is_sky, g.cf(-0.42f), g.cf(-0.16f));
        const Value fall_floor = g.sel(is_sky, g.cf(0.25f), g.cf(0.55f));
        const Value falloff =
            g.clamp(g.exp2(g.mul(fall_rate, g.max(g.sub(dist_ratio, fall_start), zero))), fall_floor, one);
        pcss_falloff = g.sel(has_blockers, falloff, one);

        // Check Pass 2's blocker map at center + 4 corners of the penumbra footprint only when casters exist and the
        // blocker map was drawn; open-air receivers skip per-tap blocker comparisons in the PCF loop completely.
        g.loop_begin(g.sel(g.land(has_blockers, drawn), g.cu(1), g.cu(0)));
        const Value any_blocker = g.loop_carry(zero);
        {
            const Value probe_r = g.mul(penumbra_uv, g.cf(0.75f));
            const auto probe_b = [&](Value du, Value dv) {
                const Value u_t = g.add(here.u, du), v_t = g.add(here.v, dv);
                const Value dd =
                    g.clamp(g.add(g.mul(here.dz_du, du), g.mul(here.dz_dv, dv)), g.neg(max_dd_pcss), max_dd_pcss);
                const Value b_dd = self_blocks ? g.mul(dd, here.slope_trust) : g.min(g.mul(dd, here.slope_trust), zero);
                const Value b_depth = g.sub(g.add(here.depth, b_dd), here.margin);
                return g.sample_compare(blocker_texture_slot, g.construct({u_t, v_t, here.layer}), b_depth);
            };
            Value b_min = probe_b(zero, zero);
            b_min = g.min(b_min, probe_b(probe_r, probe_r));
            b_min = g.min(b_min, probe_b(g.neg(probe_r), probe_r));
            b_min = g.min(b_min, probe_b(probe_r, g.neg(probe_r)));
            b_min = g.min(b_min, probe_b(g.neg(probe_r), g.neg(probe_r)));
            g.loop_next(any_blocker, g.sub(one, b_min));
        }
        g.loop_end();

        const Value need_pcss_blocker = g.land(drawn, g.gt(any_blocker, g.cf(1.0e-4f)));
        // Decorrelate PCF Vogel orientation from the blocker search angle.
        const Value pcf_cs = g.sub(g.mul(cs, g.cf(0.45359612f)), g.mul(sn, g.cf(0.89120736f)));
        const Value pcf_sn = g.add(g.mul(cs, g.cf(0.89120736f)), g.mul(sn, g.cf(0.45359612f)));
        // Single merged Vogel-disk PCF loop body: Stage 1 runs 8 taps spanning the full penumbra disk, and Stage 2
        // refines with 8..16 additional rotated taps ONLY on partial-visibility penumbra pixels (0.01 < vis1 < 0.99).
        const auto run_pcf_stage = [&](Value run_cond, uint32_t tap_count, Value start_cs, Value start_sn,
                                       Value& out_vis, Value& out_w) {
            const Value inv_n = g.cf(1.0f / static_cast<float>(tap_count));
            const Value pk = g.loop_begin(g.sel(run_cond, g.cu(tap_count), g.cu(0)));
            const Value p_rx = g.loop_carry(start_cs);
            const Value p_ry = g.loop_carry(start_sn);
            const Value vis_sum = g.loop_carry(zero);
            const Value w_sum = g.loop_carry(zero);
            {
                const Value r2 = g.mul(g.add(g.to(pk, f32), g.cf(0.5f)), inv_n);
                const Value r_uv = g.mul(g.sqrt(r2), penumbra_uv);
                const Value du = g.mul(p_rx, r_uv), dv = g.mul(p_ry, r_uv);
                const Value u_tap = g.add(here.u, du), v_tap = g.add(here.v, dv);
                const Value dd =
                    g.clamp(g.add(g.mul(here.dz_du, du), g.mul(here.dz_dv, dv)), g.neg(max_dd_pcss), max_dd_pcss);
                const Value c_depth = g.add(here.depth, g.min(dd, zero));
                const Value c_open =
                    g.sample_compare(shadow_texture_slot, g.construct({u_tap, v_tap, here.layer}), c_depth);
                const Value do_blk = g.land(need_pcss_blocker, g.lt(c_open, g.cf(0.999f)));
                g.if_begin(do_blk);
                const TapCoords tc{u_tap, v_tap, dd, c_open};
                const Value blk_v = tap_blocker(here, tc, here.depth);
                g.if_end();
                const Value tap_v = g.if_merge(c_open, blk_v);
                const Value w_tap = g.sub(one, g.mul(g.cf(0.35f), r2));
                g.loop_next(p_rx, g.sub(g.mul(p_rx, cos_g), g.mul(p_ry, sin_g)));
                g.loop_next(p_ry, g.add(g.mul(p_rx, sin_g), g.mul(p_ry, cos_g)));
                g.loop_next(vis_sum, g.add(vis_sum, g.mul(tap_v, w_tap)));
                g.loop_next(w_sum, g.add(w_sum, w_tap));
            }
            g.loop_end();
            out_vis = vis_sum;
            out_w = w_sum;
        };
        Value vis1{}, w1{};
        run_pcf_stage(has_blockers, pcf_stage1, pcf_cs, pcf_sn, vis1, w1);
        const Value est1 = g.div(vis1, g.max(w1, g.cf(1.0e-4f)));
        const Value need_refine = g.land(has_blockers, g.land(g.gt(est1, g.cf(0.01f)), g.lt(est1, g.cf(0.99f))));
        // Rotate Stage 2 by half a golden turn so its taps interleave cleanly between Stage 1's 8 taps.
        const Value pcf2_cs = g.sub(g.mul(pcf_cs, g.cf(0.36235775f)), g.mul(pcf_sn, g.cf(0.93203909f)));
        const Value pcf2_sn = g.add(g.mul(pcf_cs, g.cf(0.93203909f)), g.mul(pcf_sn, g.cf(0.36235775f)));
        Value vis2{}, w2{};
        run_pcf_stage(need_refine, pcf_stage2, pcf2_cs, pcf2_sn, vis2, w2);
        const Value total_vis = g.sel(need_refine, g.add(vis1, vis2), vis1);
        const Value total_w = g.sel(need_refine, g.add(w1, w2), w1);
        const Value raw_vis = g.div(total_vis, g.max(total_w, g.cf(1.0e-4f)));
        const Value atten_vis = g.sub(one, g.mul(g.sub(one, raw_vis), falloff));
        visibility = g.sel(has_blockers, atten_vis, one);
    } else {
        // Low shadows: 4-tap unrolled outer PCF with optional blocker-map isolation.
        TapCoords outer_tc[4];
        Value outer_c_depth[4];
        for (uint32_t k = 0; k < 4; ++k) {
            const Value r = row(g.add(g.cu(shadow_disc_row), g.shr(g.cu(k), g.cu(1))));
            const Value odd = g.ne(g.band(g.cu(k), g.cu(1)), g.cu(0));
            const Value ox = g.mul(g.sel(odd, g.extract(r, 2), g.extract(r, 0)), outer_radius);
            const Value oy = g.mul(g.sel(odd, g.extract(r, 3), g.extract(r, 1)), outer_radius);
            const Value du = g.sub(g.mul(ox, cs), g.mul(oy, sn)), dv = g.add(g.mul(ox, sn), g.mul(oy, cs));
            outer_tc[k].u_tap = g.add(here.u, du);
            outer_tc[k].v_tap = g.add(here.v, dv);
            outer_tc[k].dd =
                g.clamp(g.add(g.mul(here.dz_du, du), g.mul(here.dz_dv, dv)), g.neg(here.max_dd), here.max_dd);
            outer_c_depth[k] = g.add(here.depth, g.min(outer_tc[k].dd, zero));
        }
        g.loop_begin(g.sel(has_cascades, g.cu(1), g.cu(0)));
        const Value oc0 = g.loop_carry(one);
        const Value oc1 = g.loop_carry(one);
        const Value oc2 = g.loop_carry(one);
        const Value oc3 = g.loop_carry(one);
        {
            g.loop_next(oc0, g.sample_compare(shadow_texture_slot,
                                              g.construct({outer_tc[0].u_tap, outer_tc[0].v_tap, here.layer}),
                                              outer_c_depth[0]));
            g.loop_next(oc1, g.sample_compare(shadow_texture_slot,
                                              g.construct({outer_tc[1].u_tap, outer_tc[1].v_tap, here.layer}),
                                              outer_c_depth[1]));
            g.loop_next(oc2, g.sample_compare(shadow_texture_slot,
                                              g.construct({outer_tc[2].u_tap, outer_tc[2].v_tap, here.layer}),
                                              outer_c_depth[2]));
            g.loop_next(oc3, g.sample_compare(shadow_texture_slot,
                                              g.construct({outer_tc[3].u_tap, outer_tc[3].v_tap, here.layer}),
                                              outer_c_depth[3]));
        }
        g.loop_end();
        outer_tc[0].c_open = oc0;
        outer_tc[1].c_open = oc1;
        outer_tc[2].c_open = oc2;
        outer_tc[3].c_open = oc3;
        const Value raw4 =
            g.add(g.add(outer_tc[0].c_open, outer_tc[1].c_open), g.add(outer_tc[2].c_open, outer_tc[3].c_open));
        const Value need_outer_blocker = g.land(has_cascades, g.land(drawn, g.lt(raw4, g.cf(4.0f))));
        g.loop_begin(g.sel(need_outer_blocker, g.cu(1), g.cu(0)));
        const Value sum4 = g.loop_carry(raw4);
        {
            Value bsum = tap_blocker(here, outer_tc[0], here.depth);
            for (uint32_t k = 1; k < 4; ++k) {
                bsum = g.add(bsum, tap_blocker(here, outer_tc[k], here.depth));
            }
            g.loop_next(sum4, bsum);
        }
        g.loop_end();
        visibility = g.mul(sum4, quarter);
    }
    // Over a cascade's last tenth, toward the next cascade's, or toward 1 over the last's.
    const Value from = pick(blends, cascade), end = pick(ends, cascade);
    const Value t = g.clamp(g.div(g.sub(w, from), g.sub(end, from)), zero, one);
    const Value is_last = g.ge(cascade, last);
    const Value blending = g.land(has_cascades, g.land(g.gt(t, zero), g.lnot(is_last)));
    g.loop_begin(g.sel(blending, g.cu(1), g.cu(0)));
    const Value next = g.loop_carry(one);
    {
        const Value next_raw = g.mul(outer(map_point(g.add(cascade, g.cu(1)))), quarter);
        // Match PCSS umbra distance attenuation across cascade splits so shadows never shift darkness on motion.
        g.loop_next(next, g.sub(one, g.mul(g.sub(one, next_raw), pcss_falloff)));
    }
    g.loop_end();
    const Value toward = g.sel(is_last, one, next);
    visibility = g.add(visibility, g.mul(g.sub(toward, visibility), t));
    // Indoor/under-roof shadow attenuation: sample Pass 0's prelit roof depth with a wider rotated filter (1.8x outer
    // radius) and adaptive 12-tap refinement along overhang/roof boundaries so roof shadow edges transition smoothly
    // with zero hard cutoffs or 4-step banding.
    const Value has_roof = g.gt(g.extract(info, 2), g.cf(0.5f));
    const Value inside_here =
        g.land(g.land(g.ge(here.u, zero), g.le(here.u, one)), g.land(g.ge(here.v, zero), g.le(here.v, one)));
    const Value need_roof = g.land(has_cascades, g.land(g.land(has_roof, inside_here), g.lt(visibility, one)));
    const Value roof_margin = self_blocks ? g.add(here.margin, g.mul(here.texel_depth, g.cf(0.5f)))
                                          : g.add(here.margin, g.mul(here.texel_depth, g.cf(0.35f)));
    const Value roof_layer = g.add(here.layer, g.to(count, f32));
    const Value roof_radius = g.mul(outer_radius, g.cf(1.8f));
    const Value roof_max_dd = g.mul(here.texel_depth, g.cf(8.0f));
    const auto roof_tap = [&](Value k) {
        const Value r = row(g.add(g.cu(shadow_disc_row), g.shr(k, g.cu(1))));
        const Value odd = g.ne(g.band(k, g.cu(1)), g.cu(0));
        const Value ox = g.mul(g.sel(odd, g.extract(r, 2), g.extract(r, 0)), roof_radius);
        const Value oy = g.mul(g.sel(odd, g.extract(r, 3), g.extract(r, 1)), roof_radius);
        const Value du = g.sub(g.mul(ox, cs), g.mul(oy, sn)), dv = g.add(g.mul(ox, sn), g.mul(oy, cs));
        const Value u_tap = g.add(here.u, du), v_tap = g.add(here.v, dv);
        const Value dd = g.clamp(g.add(g.mul(here.dz_du, du), g.mul(here.dz_dv, dv)), g.neg(roof_max_dd), roof_max_dd);
        const Value r_dd =
            self_blocks ? g.mul(dd, here.roof_slope_trust) : g.min(g.mul(dd, here.roof_slope_trust), zero);
        const Value r_depth = g.sub(g.add(here.depth, r_dd), roof_margin);
        return g.sample_compare(blocker_texture_slot, g.construct({u_tap, v_tap, roof_layer}), r_depth);
    };
    const Value rk4 = g.loop_begin(g.sel(need_roof, g.cu(4), g.cu(0)));
    const Value rsum4 = g.loop_carry(zero);
    g.loop_next(rsum4, g.add(rsum4, roof_tap(rk4)));
    g.loop_end();
    const Value refine_roof = g.land(need_roof, g.land(g.gt(rsum4, g.cf(0.01f)), g.lt(rsum4, g.cf(3.99f))));
    const Value rk8 = g.loop_begin(g.sel(refine_roof, g.cu(8), g.cu(0)));
    const Value rsum8 = g.loop_carry(zero);
    g.loop_next(rsum8, g.add(rsum8, roof_tap(g.add(rk8, g.cu(4)))));
    g.loop_end();
    const Value roof_open = g.sel(
        need_roof, g.sel(refine_roof, g.mul(g.add(rsum4, rsum8), g.cf(1.0f / 12.0f)), g.mul(rsum4, quarter)), one);
    const Value roof_scale = g.add(g.cf(0.45f), g.mul(g.cf(0.55f), roof_open));
    visibility = g.sub(one, g.mul(g.sub(one, visibility), roof_scale));
    return g.sel(has_cascades, visibility, one);
}

// An alpha test as a threshold its alpha is over (smooths_cutouts()): none, where the test is off or always passes;
// its first or its second reference; the higher of the two, or the lower; or not one.
enum class TestEdge : uint8_t { none, first, second, higher, lower, other };
TestEdge test_edge(uint32_t alpha_test) {
    if ((alpha_test >> 24) == 0) {
        return TestEdge::none;
    }
    const uint32_t first = alpha_test & 7, second = (alpha_test >> 3) & 7, op = (alpha_test >> 6) & 3;
    const auto over = [](uint32_t comp) { return comp == SL_ALPHA_COMPARE_GREATER || comp == SL_ALPHA_COMPARE_GEQUAL; };
    if (op == SL_AOP_AND) {
        return over(first) && over(second)                                             ? TestEdge::higher
               : over(first) && second == SL_ALPHA_COMPARE_ALWAYS                      ? TestEdge::first
               : first == SL_ALPHA_COMPARE_ALWAYS && over(second)                      ? TestEdge::second
               : first == SL_ALPHA_COMPARE_ALWAYS && second == SL_ALPHA_COMPARE_ALWAYS ? TestEdge::none
                                                                                       : TestEdge::other;
    }
    if (op == SL_AOP_OR) {
        return first == SL_ALPHA_COMPARE_ALWAYS || second == SL_ALPHA_COMPARE_ALWAYS ? TestEdge::none
               : over(first) && over(second)                                         ? TestEdge::lower
               : over(first) && second == SL_ALPHA_COMPARE_NEVER                     ? TestEdge::first
               : first == SL_ALPHA_COMPARE_NEVER && over(second)                     ? TestEdge::second
                                                                                     : TestEdge::other;
    }
    return TestEdge::other;
}

// A slope of the alpha, in 255ths a pixel, under which a cutout's edge takes the alpha as flat.
constexpr float edge_flat = 1.0f / 1024.0f;
// The sample counts a variant's coverage may be.
constexpr bool coverage_fits(uint32_t samples) { return samples == 2 || samples == 4 || samples == 8 || samples == 16; }

// The fragment program of a combiner draw: mesh_combiner.frag.hlsl for one material, its stages unrolled with what
// the material fixes as constants and what a draw gives read from its fragment block.
class FragmentLowering {
  public:
    FragmentLowering(Graph& g, const Specialization& special, const ShaderVariant& variant)
        : g_(g), special_(special), inputs_(variant.inputs), variant_(variant),
          cutouts_(variant.coverage != 0 && smooths_cutouts(special)) {}

    // GX's 8-bit steps, computed exactly: the Exact tier.
    void run();
    // The material in floats from 0 to 1, as a GPU's own math does: no 8-bit steps.
    void run_floats();

  private:
    uint32_t constant(uint32_t k) const { return special_.constants[k]; }
    // The block's word k, as U, I and F.
    Value word(uint32_t k) { return g_.load(0, g_.add(base_, g_.cu(k))); }
    Value iword(uint32_t k) { return g_.cast(word(k), i32); }
    Value fword(uint32_t k) { return g_.cast(word(k), f32); }
    Value row_i4(uint32_t row) {
        return g_.construct({iword(row * 4), iword(row * 4 + 1), iword(row * 4 + 2), iword(row * 4 + 3)});
    }
    // Bits shift up of a word a material fixes but for the runtime bits, which the block's word gives.
    Value field(Value w, uint32_t fixed, uint32_t runtime, uint32_t shift, uint32_t mask) {
        const uint32_t bits = mask << shift;
        if ((runtime & bits) == 0) {
            return g_.cu((fixed >> shift) & mask);
        }
        return g_.shr(g_.bor(g_.band(w, g_.cu(runtime & bits)), g_.cu(fixed & bits)), g_.cu(shift));
    }
    Value unpacked(Value v) { return g_.construct({g_.band(v, g_.cu(0xFFFFu)), g_.shr(v, g_.cu(16))}); }
    Value texture_dims(uint32_t map) { return unpacked(word(104 + map)); }
    Value coord_dims(uint32_t n, uint32_t map);
    Value coords(uint32_t n);
    // The texel at a coordinate in 128ths of a texel, swizzled, 0 to 255: at the level the device takes from the
    // coordinate, with the texture's bias, or at the level of the gradients dx and dy, which the bias scales.
    Value sample_fixed(uint32_t map, Value coord);
    Value sample_fixed(uint32_t map, Value coord, Value dx, Value dy);
    Value fixed_at(uint32_t map, Value coord);
    Value fixed_texel(uint32_t map, Value sample);
    // A direct lookup's sample under smooth_text: the Catmull-Rom cubic of the 4 by 4 texels around p, the coordinate
    // in texels less half a texel, read at level 0 at the texels' centers clamped to the texture. Neither swizzled nor
    // clamped, as a sample.
    Value smooth_sample(uint32_t map, Value p);
    // A sample swizzled as its texture's format reads it, 0 to 1.
    Value texel(uint32_t map, Value sample);
    Value rgb(Value v) { return g_.construct({g_.extract(v, 0), g_.extract(v, 1), g_.extract(v, 2)}); }
    Value aaa(Value v) { return g_.splat(g_.extract(v, 3), 3); }
    Value swapped(Value v, uint32_t t);
    // A level of 0 to 255: the integer, or in floats its fraction of 255.
    Value level(int32_t v) { return floats_ ? g_.cf(static_cast<float>(v) / 255.0f) : g_.ci(v); }
    Type levels(uint32_t n) const { return of(floats_ ? f32 : i32, n); }
    // An integer level as its fraction of 255.
    Value unit(Value v) { return g_.mul(g_.to(v, f32), g_.cf(1.0f / 255.0f)); }
    Value konst_word(uint32_t n, uint32_t c) {
        const Value k = iword((8 + n) * 4 + c);
        return floats_ ? unit(k) : k;
    }
    Value konst_color(uint32_t sel);
    Value konst_alpha(uint32_t sel);
    Value color_input(uint32_t sel);
    Value alpha_input(uint32_t sel);
    Value regular(Value a, Value b, Value c, Value d, uint32_t op, uint32_t bias, uint32_t scale);
    Value compared(Value v, uint32_t mode);
    Value compares(uint32_t comp, Value alpha, Value ref);
    Value wrapped(Value v, uint32_t w);
    Value range_k(Value n) {
        return g_.div(g_.cast(g_.load(0, g_.add(g_.add(base_, g_.cu(56)), n)), f32), g_.cf(64.0f));
    }
    Value apply_fog(Value color, Value z);
    Value fog_density(Value ze, Value fog_c);
    Value float_regular(Value a, Value b, Value c, Value d, uint32_t op, uint32_t bias, uint32_t scale);
    Value float_compares(uint32_t comp, Value alpha255, Value ref);
    Value float_fog(Value color);
    // The draw's row of fragment blocks, and in a variant lit per pixel its light block's row. When defer_heavy is
    // true, read_row_early() loads only the rows and precomputes screen-space derivatives ahead of an early alpha
    // discard, leaving relief, added lights, and shadows to read_row_late() so discarded pixels skip them.
    bool can_early_alpha() const;
    void read_row() {
        read_row_early(false);
        read_row_late();
    }
    void read_row_early(bool defer_heavy);
    void read_row_late();
    Value pixel_channel_alpha(uint32_t j, uint32_t location);
    // normal, a unit normal in eye space at lighting_'s eye position, tilted by the relief of the draw's paint
    // (reliefs()), as pso-rewritten's surfaceDetailNormal: its first stage read at a matrix's coordinates from the
    // mesh's own is its paint, whose luminance stands relief_texels of its texels high; the normal tilts by the
    // height's change across the pixel (Mikkelsen 2010, "Bump Mapping Unparametrized Surfaces on the GPU"), its
    // slope read a texel along each axis at the paint's own level, at most relief_steepest; normal and eye, the
    // point's eye position, both in eye space. normal where it has none, else found is set.
    F3 relief(const F3& normal, const F3& eye, bool& found, Value* cavity = nullptr);
    // The relief's share of the map's baked light (ChannelLighting::relieve), pso-rewritten's surfaceRelief
    // (SurfaceDetail.hlsli): the baked light split into the key light's part and the sky's, each changed by the tilt
    // of the relief's normal, detailed, from its smooth one toward its light, to first order (reliefRatio), so that
    // over a texture it averages out. The sky's is from the world's up, which view's header gives (lights.hpp),
    // leaned a third toward the key light's side; the key light's from a prelit receiver's key (read_prelit), its share
    // of the baked light times how far it is seen and how far the smooth normal faces it. 1 where the header has no up.
    void relieve(const F3& smooth, const F3& detailed, Value view);
    // A prelit receiver's share of its color at a point in eye space (prelit_receiver()): 1, less the block's prelit
    // share where the key light is hidden from the point and its surface faces the light. The surface's unit normal
    // is the one its eye position's derivatives give, turned toward the viewer, since a prelit mesh need have none;
    // it faces the light by 4 times its cosine to the light's direction, held to 0 and 1, so the shadow fades out
    // over the last 14 degrees toward a surface edge-on to the light and is not on one turned away, whose shade is
    // in its colors.
    void read_prelit(const F3& eye);
    // A lit receiver's visibility of the key light, 0 to 1, where its face turns from the light: as a prelit one's
    // (read_prelit), the shadow by 4 times the cosine of its face's unit normal (face_normal) to the light's
    // direction, held to 0 and 1, so that none is on a face turned away. The maps see the faces, which the light
    // reaches as their shape stands; GX lights them by the normals the game gives, which may face the light where the
    // face does not: a box's sides by normals smoothed across its corners, a wall's by its slope's. Where both face the
    // light, the shadow is the maps'.
    Value facing_visibility(Value visibility, const F3& face);
    // The scale of a far light that stands in for the key (ChannelLighting::shadow), from the key's visibility as
    // facing_visibility gives it: 1 less the shadow times the cosine of the point's unit normal, by which GX lights it,
    // to the key's direction, held to 0 and 1.
    Value stand_in(Value seen);
    // A color of 0 to 255, or 0 to 1 in floats, times a prelit receiver's share.
    Value prelit(Value color);
    // The TEV's color scaled by how far the added lights took channel 0 past its clamp (ChannelLighting::past_clamp),
    // where a stage reads that channel's color: as a texture times it would have been unclamped, the light a bright
    // prelit surface takes shown; up to the clamp, and where none is scaled, the color as it is.
    Value past_clamp(Value color);
    // The color with the added lights' specular light on top (ChannelLighting::add_specular), where it adds them.
    Value specular(Value color);
    // Notes whether a stage reading channel `channel` (its misc word's) takes its color as one of cu's inputs.
    void note_rasterized(uint32_t channel, uint32_t cu) {
        for (uint32_t shift = 0; channel == 4 && shift < 16; shift += 4) {
            reads_color0_ = reads_color0_ || ((cu >> shift) & 15) == 10;
        }
    }
    // Lighting channel j at the pixel, from the vertex color the location holds: 0 to 255, or 0 to 1 in floats; or,
    // where the vertices keep the lighting (vertices_keep_lighting()), the added lights on the color they gave.
    Value pixel_channel(uint32_t j, uint32_t location);
    // The color written, the motion vectors and the depth outputs: z is the depth written and shown.
    void finish(Value color, Value z);
    // The fragment's pixel and depth in the main view: its own, or a mirrored variant's, made by read_row().
    Value position() { return variant_.mirrored ? position_ : g_.frag_coord(); }
    // Its eye position, where it is lit per pixel the lighting's, else its clip x, y and w at location 13 by the eye
    // rows of fragment uniform slot 0 from row `first`.
    F3 eye_from_clip(uint32_t first);
    // A reflects variant's eye position and its face's unit normal toward the eye, read before anything is discarded;
    // and where its reflection takes its paint's relief (reflect_reliefs()), the relief's tilt of its normal, the share
    // of it the reflection takes (reflect_relief_share), and the relief's widening of its roughness (relief_widest),
    // the lights' relief where they took it, else its face's.
    void read_reflection();
    F3 reflect_eye_{}, reflect_face_{}, reflect_tilt_{};
    Value reflect_widening_{};
    bool reflect_relieved_ = false;
    // A reflects variant's color with the mirror's share (ShaderVariant::reflects).
    Value reflected(Value color);
    // A reflects variant's share of the mirror, 0 to 1: how far it is on the plane of the block's plane row, times
    // the plane's weight; the march gives the rest.
    Value on_plane(Value plane);
    // A reflects variant's ripple: a stage's indirect offset, in 128ths of the texels its coordinates span, taken to
    // the target's pixels through the coordinates' differences across the pixel, so that reflected() reads the mirror
    // and the march where the surface's own texture moved to. The last stage's that its lookup offsets is kept.
    void ripple(Value offset, Value uv, Value size);
    Value ripple_{}, ripple_var_{};
    bool has_ripple_ = false;
    // A surface variant's outputs for the march (reflects_surface): whether it is on the plane, from the block's.
    void surface();
    // Soft-particle depth fade against the opaque scene depth bound at reflect_texture_slot (mutually exclusive with
    // reflects != reflects_none). sample_soft_depth() evaluates the depth delta once so improved_effect() can reuse
    // it for physical floor/wall contact grounding without a second depth read.
    void sample_soft_depth();
    Value soft_faded(Value color);
    // Stage 3 effect shader pass (SL_LIGHTING_IMPROVED_EFFECTS, effect_hdr): magnification-gated bicubic texture
    // reconstruction (4-tap B-spline for soft glows, anti-ringing 5-tap Catmull-Rom for crisp sprites), spherical-
    // billboard soft depth fade, deterministic 3-depth volumetric CSM/RT shadow visibility, unboosted 6-axis isotropic
    // probe irradiance, shared binned point lights with phase function + RT strongest-light visibility, and premul
    // linear HDR emission/scattering split (zero FBM, zero UV warping, zero procedural normals).
    Value sample_effect_bicubic(uint32_t map, Value at, Value s0, Value du, Value dv);
    Value effect_shadow_visibility(const F3& eye, const F3& view_dir, Value half_thickness, const F3& key_dir_eye);
    void sample_effect_volume(Value u, Value v, Value eye_w, Value w_step, Value row0_word, Value& v_key_out,
                              Value& v_pt_out);
    F3 sample_effect_probe_iso(Value row0_word, Value& valid_out);
    Value improved_effect(Value color);
    // Enhanced skybox shader pass (SL_DRAW_CLASS_SKY with improved_effects): magnification-gated 4-tap C2 cubic
    // B-Spline upsampling + pole-pinch filtering (preserving native sharpness on HD sky packs), spherical aerial
    // perspective & horizon haze blending from the scene's own fog/key colors, subtle directional Mie sun/moon glow,
    // and IGN triangular anti-banding dithering.
    Value sample_sky_bspline(uint32_t map, Value at, Value s0, Value du, Value dv);
    Value enhance_sky(Value color);
    // The alpha, 0 to 255, at which a test's edge is: half a step over the reference of a GREATER, half a step under
    // that of a GEQUAL, as float_compares rounds them; of two, the higher under AND and the lower under OR. w is the
    // block's word of references.
    Value test_threshold(TestEdge edge, uint32_t alpha_test, Value w);
    // The share of the pixel inside a cutout's edge, 0 to 1: half, and how far the alpha, 0 to 255, is over the
    // threshold in pixels along its slope, which its differences across the pixel give. Where the alpha is flat,
    // all or none as passes says. Made ahead of every discard, as its differences must be.
    Value edge_share(Value alpha, Value threshold, Value passes);
    // Keeps the lower of the shares taken.
    void take_share(Value share);
    // The share taken as the fragment's samples, of variant_.coverage rounded to the nearest count: its sample mask,
    // and a discard where the count is 0. The samples are the first of the count turned with the pixel, as a cutoff's
    // are (shaders/cutoff.hlsli), so an edge that crosses the pixel does not meet the same ones along its whole
    // length. Nothing where no share was taken.
    void cover_share();

    Graph& g_;
    const Specialization& special_;
    uint32_t inputs_;
    const ShaderVariant& variant_;
    Value base_{};
    std::array<Value, 4> reg_{};
    Value tex_{}, ras_{}, konst_rgb_{}, konst_a_{};
    bool floats_ = false;
    std::optional<ChannelLighting> lighting_;
    Value prelit_{};
    bool has_prelit_ = false;
    bool prelit_in_channel_ = false;
    // read_prelit's key row and how far its key light is seen, for relieve; and whether relief tilted the normal.
    Value prelit_key_{}, prelit_seen_{}, relief_cavity_{};
    bool relieved_ = false;
    // The lights' normal without and with the relief, while relieved_.
    F3 relief_smooth_{}, relief_detailed_{};
    bool reads_color0_ = false;
    // Whether the alpha test and the cutoff give shares in place of discards (ShaderVariant::coverage).
    bool cutouts_ = false;
    Value share_{};
    bool has_share_ = false;
    Value position_{};
    // State carried from read_row_early() to read_row_late() when an alpha-tested/cutoff material defers heavy shading.
    bool deferred_heavy_ = false;
    bool has_early_dp_ = false;
    bool has_early_prelit_dp_ = false;
    bool has_early_relief_ = false;
    Value view_row_{};
    Value soft_view_row_{};
    F3 early_eye_{}, early_dpdx_{}, early_dpdy_{};
    Value early_prelit_dx_{}, early_prelit_dy_{};
    uint32_t early_relief_map_ = 8, early_relief_coord_ = 0;
    Value early_relief_dims_{}, early_relief_logical_{}, early_relief_at_{}, early_relief_du_{}, early_relief_dv_{};
    Value effect_uv_{}, effect_soft_fade_{}, effect_soft_fade_emit_{}, soft_scene_w_{};
    bool has_effect_uv_ = false, has_soft_depth_ = false, has_soft_scene_w_ = false;
    Value sky_grad_luma_{};
    bool has_sky_grad_ = false;
};

Value FragmentLowering::test_threshold(TestEdge edge, uint32_t alpha_test, Value w) {
    const auto threshold = [this, alpha_test, w](uint32_t n) {
        const Value reference = g_.to(field(w, alpha_test, 0x00FFFF00u, 8 + 8 * n, 255), f32);
        const bool greater = ((alpha_test >> (3 * n)) & 7) == SL_ALPHA_COMPARE_GREATER;
        return g_.add(reference, g_.cf(greater ? 0.5f : -0.5f));
    };
    if (edge == TestEdge::first || edge == TestEdge::second) {
        return threshold(edge == TestEdge::first ? 0 : 1);
    }
    const Value first = threshold(0);
    const Value second = threshold(1);
    return edge == TestEdge::higher ? g_.max(first, second) : g_.min(first, second);
}

Value FragmentLowering::edge_share(Value alpha, Value threshold, Value passes) {
    // One builder call a statement, as in read_prelit.
    const Value dx = g_.ddx(alpha);
    const Value dy = g_.ddy(alpha);
    const Value dx2 = g_.mul(dx, dx);
    const Value dy2 = g_.mul(dy, dy);
    const Value slope = g_.sqrt(g_.add(dx2, dy2));
    const Value over = g_.sub(alpha, threshold);
    const Value zero = g_.cf(0.0f);
    const Value one = g_.cf(1.0f);
    const Value least = g_.cf(edge_flat);
    const Value inside = g_.div(over, g_.max(slope, least));
    const Value ramp = g_.clamp(g_.add(inside, g_.cf(0.5f)), zero, one);
    const Value flat = g_.lt(slope, least);
    const Value whole = g_.sel(passes, one, zero);
    return g_.sel(flat, whole, ramp);
}

void FragmentLowering::take_share(Value share) {
    share_ = has_share_ ? g_.min(share_, share) : share;
    has_share_ = true;
}

void FragmentLowering::cover_share() {
    if (!has_share_) {
        return;
    }
    // One builder call a statement, as in read_prelit.
    const uint32_t samples = variant_.coverage;
    const Value scaled = g_.mul(share_, g_.cf(static_cast<float>(samples)));
    const Value count = g_.to(g_.add(scaled, g_.cf(0.5f)), u32);
    g_.discard_if(g_.eq(count, g_.cu(0)));
    const Value past = g_.shl(g_.cu(1), count);
    const Value first = g_.sub(past, g_.cu(1));
    const Value frag = position();
    const Value x = g_.to(g_.extract(frag, 0), u32);
    const Value y = g_.to(g_.extract(frag, 1), u32);
    const Value two_y = g_.shl(y, g_.cu(1));
    const Value turn = g_.band(g_.add(x, two_y), g_.cu(samples - 1));
    const Value up = g_.shl(first, turn);
    const Value down = g_.shr(first, g_.sub(g_.cu(samples), turn));
    const Value turned = g_.bor(up, down);
    g_.coverage_out(g_.band(turned, g_.cu((1u << samples) - 1)));
}

void FragmentLowering::read_prelit(const F3& eye) {
    // One builder call a statement where two would be arguments of a third: their order is the instructions'.
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const auto dot3 = [this](const F3& a, const F3& b) {
        Value sum = g_.mul(a[0], b[0]);
        for (uint32_t k = 1; k < 3; ++k) {
            const Value term = g_.mul(a[k], b[k]);
            sum = g_.add(sum, term);
        }
        return sum;
    };
    const auto parts = [this](Value v) {
        F3 out{};
        for (uint32_t k = 0; k < 3; ++k) {
            out[k] = g_.extract(v, k);
        }
        return out;
    };
    F3 a{}, b{};
    if (has_early_prelit_dp_) {
        a = parts(early_prelit_dx_);
        b = parts(early_prelit_dy_);
    } else if (has_early_dp_) {
        a = early_dpdx_;
        b = early_dpdy_;
    } else {
        const Value at = g_.construct({eye[0], eye[1], eye[2]});
        const Value across = g_.ddx(at);
        const Value down = g_.ddy(at);
        a = parts(across);
        b = parts(down);
    }
    F3 normal{};
    for (uint32_t k = 0; k < 3; ++k) {
        const uint32_t i = (k + 1) % 3, j = (k + 2) % 3;
        const Value first = g_.mul(a[i], b[j]);
        const Value second = g_.mul(a[j], b[i]);
        normal[k] = g_.sub(first, second);
    }
    // At unit length, toward the viewer at the eye space's origin; 0 where the derivatives give none.
    const Value length_squared = dot3(normal, normal);
    const Value none = g_.le(length_squared, zero);
    const Value away = g_.gt(dot3(normal, eye), zero);
    const Value scale = g_.rsqrt(length_squared);
    const Value turned = g_.sel(away, g_.neg(scale), scale);
    for (Value& c : normal) {
        c = g_.sel(none, zero, g_.mul(c, turned));
    }
    const Value key = g_.cast(g_.uniform_load(0, g_.cu(shadow_key_row)), f32);
    const F3 toward = parts(key);
    const Value cosine = dot3(normal, toward);
    // Double-sided cutouts/foliage receive shadows smoothly on both sides (eff_cos wraps back-facing leaves) so thin
    // leaves under canopy never pop bright, while solid prelit walls stay unshadowed at/past grazing (cosine <= 0.03)
    // and smoothly ramp into full shadow across [0.03, 0.20].
    const bool is_cutout =
        (constant(special_alpha_test) >> 24) != 0 || (constant(special_flags) & 2) != 0 || variant_.coverage != 0;
    const Value eff_cos = is_cutout ? g_.max(cosine, g_.mul(g_.abs(cosine), g_.cf(0.65f))) : cosine;
    const Value fade_t = g_.clamp(g_.mul(g_.sub(eff_cos, g_.cf(0.03f)), g_.cf(1.0f / 0.17f)), zero, one);
    const Value fade = g_.mul(g_.mul(fade_t, fade_t), g_.sub(g_.cf(3.0f), g_.mul(fade_t, g_.cf(2.0f))));
    const Value ndl = g_.clamp(eff_cos, zero, one);
    const Value raw_share = g_.extract(key, 3);
    // Convert GX's sRGB key/ambient share to physical linear energy ratio with indirect sky/ground bounce fill
    // (18% of direct key energy, strictly monotonic across all light ratios), then compute Lambertian direct share on
    // the receiver so flat floors, slanted roofs, and diagonal building facades each receive clear shadow contrast
    // without crushing to pitch black.
    const Value k_lin = g_.exp2(g_.mul(g_.log2(g_.max(raw_share, g_.cf(1e-6f))), g_.cf(2.2f)));
    const Value a_raw = g_.sub(one, raw_share);
    const Value a_lin = g_.exp2(g_.mul(g_.log2(g_.max(a_raw, g_.cf(1e-6f))), g_.cf(2.2f)));
    const Value bounce = g_.mul(k_lin, g_.cf(0.24f));
    const Value lin_sum = g_.max(g_.add(k_lin, g_.add(a_lin, bounce)), g_.cf(1e-4f));
    const Value lin_share = g_.div(k_lin, lin_sum);
    const Value key_term = g_.mul(lin_share, ndl);
    const Value amb_term = g_.sub(one, lin_share);
    const Value dir_share = g_.div(key_term, g_.max(g_.add(amb_term, key_term), g_.cf(1e-4f)));
    const Value frag = position();
    // Skip shadow evaluation on surfaces that face away from the key light (fade == 0) unless relief, key specular,
    // or water caustics still read key visibility on this pixel.
    Value need_vis = g_.gt(fade, zero);
    if (lighting_ && lighting_->has_key_specular()) {
        need_vis = g_.lor(need_vis, g_.gt(dot3(relief_detailed_, toward), zero));
    }
    if (relieved_) {
        need_vis = g_.lor(need_vis, g_.gt(dot3(relief_smooth_, toward), g_.cf(0.05f)));
    }
    if (variant_.reflects != reflects_none && variant_.reflect_rough == 0) {
        need_vis = g_.cb(true);
    }
    need_vis = g_.land(g_.gt(raw_share, zero), need_vis);
    const Value visibility = shadow_visibility(g_, eye, normal, frag, variant_.shadows, true, true, need_vis);
    const Value taken = g_.mul(dir_share, fade);
    const Value shadowed = g_.sub(one, visibility);
    const Value linear_keep = g_.sub(one, g_.mul(taken, shadowed));
    const Value in_shadow = g_.lt(linear_keep, one);
    const Value srgb_keep = g_.exp2(g_.mul(g_.log2(g_.max(linear_keep, g_.cf(1e-6f))), g_.cf(1.0f / 2.2f)));
    prelit_ = g_.sel(in_shadow, srgb_keep, one);
    has_prelit_ = true;
    prelit_key_ = key;
    prelit_seen_ = visibility;
    if (lighting_) {
        lighting_->key_visibility(visibility);
        // When added lights run on unlit channel 0 and the material reads RAS0, apply the key shadow in linear light
        // inside ChannelLighting::added_color BEFORE adding local lights so nearby lamps/glows naturally fill in
        // shadows instead of being darkened by the key light's shadow.
        if (lighting_->has_added_lights() && (inputs_ & 1) != 0 && special_.channel_count != 0 &&
            (special_.channels[0] & 1) == 0 && material_reads_color0(special_)) {
            lighting_->prelit_shadow(linear_keep);
            prelit_in_channel_ = true;
        }
    }
}

Value FragmentLowering::facing_visibility(Value visibility, const F3& face) {
    // One builder call a statement, as in read_prelit.
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const Value key = g_.cast(g_.uniform_load(0, g_.cu(shadow_key_row)), f32);
    Value cosine = zero;
    for (uint32_t k = 0; k < 3; ++k) {
        const Value toward = g_.extract(key, k);
        const Value term = g_.mul(face[k], toward);
        cosine = k == 0 ? term : g_.add(cosine, term);
    }
    const Value shifted = g_.sub(cosine, g_.cf(0.05f));
    const Value ramp = g_.mul(shifted, g_.cf(6.5f));
    const Value facing = g_.clamp(ramp, zero, one);
    const Value shadowed = g_.sub(one, visibility);
    return g_.sub(one, g_.mul(facing, shadowed));
}

Value FragmentLowering::stand_in(Value seen) {
    // One builder call a statement, as in read_prelit.
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const Value key = g_.cast(g_.uniform_load(0, g_.cu(shadow_key_row)), f32);
    Value cosine = zero;
    for (uint32_t k = 0; k < 3; ++k) {
        const Value toward = g_.extract(key, k);
        const Value term = g_.mul(lighting_->eye_normal[k], toward);
        cosine = k == 0 ? term : g_.add(cosine, term);
    }
    const Value share = g_.clamp(cosine, zero, one);
    const Value shadowed = g_.sub(one, seen);
    return g_.sub(one, g_.mul(share, shadowed));
}

Value FragmentLowering::prelit(Value color) {
    if (!has_prelit_ || prelit_in_channel_) {
        return color;
    }
    if (!floats_) {
        return g_.to(g_.round_even(g_.mul(g_.to(color, f32), prelit_)), i32);
    }
    // Preserve glowing emissive panels, floor light strips, and bright chromatic light pools on prelit surfaces so
    // dynamic shadows blend naturally with self-illuminated features instead of stamping muddy dark bands over
    // them.
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const Value r = g_.extract(color, 0), gv = g_.extract(color, 1), b = g_.extract(color, 2);
    const Value peak = g_.max(r, g_.max(gv, b));
    const Value lo = g_.min(r, g_.min(gv, b));
    const Value chroma = g_.div(g_.sub(peak, lo), g_.max(peak, g_.cf(1.0e-4f)));
    const Value pt = g_.clamp(g_.mul(g_.sub(peak, g_.cf(0.76f)), g_.cf(1.0f / 0.22f)), zero, one);
    const Value ps = g_.mul(g_.mul(pt, pt), g_.sub(g_.cf(3.0f), g_.mul(pt, g_.cf(2.0f))));
    const Value ct = g_.clamp(g_.mul(g_.sub(chroma, g_.cf(0.20f)), g_.cf(1.0f / 0.35f)), zero, one);
    const Value cs = g_.mul(g_.mul(ct, ct), g_.sub(g_.cf(3.0f), g_.mul(ct, g_.cf(2.0f))));
    const Value self_lit = g_.mul(ps, g_.add(g_.cf(0.30f), g_.mul(g_.cf(0.70f), cs)));
    const Value keep = g_.add(prelit_, g_.mul(g_.sub(one, prelit_), g_.mul(self_lit, g_.cf(0.72f))));
    return g_.mul(color, keep);
}

Value FragmentLowering::specular(Value color) {
    if (variant_.reflects != reflects_none && variant_.reflect_rough == 0) {
        return color; // Applied directly on the water surface inside reflected() so opacity doesn't dim wave
                      // glints.
    }
    return lighting_ ? lighting_->add_specular(color, floats_) : color;
}

Value FragmentLowering::past_clamp(Value color) {
    const F3* past = lighting_ ? lighting_->past_clamp() : nullptr;
    if (past == nullptr || !reads_color0_) {
        return color;
    }
    // Softly compress over-bright past-clamp multipliers uniformly by their peak excess so intensely lit surfaces
    // keep vivid color saturation and texture detail instead of hard-clipping to flat white.
    const Value one = g_.cf(1.0f);
    const Value peak = g_.max((*past)[0], g_.max((*past)[1], (*past)[2]));
    const Value excess = g_.max(g_.sub(peak, one), g_.cf(0.0f));
    const Value comp_ratio = g_.div(one, g_.add(one, g_.mul(g_.cf(1.6f), excess)));
    std::array<Value, 3> comp{};
    for (uint32_t k = 0; k < 3; ++k) {
        comp[k] = g_.add(one, g_.mul(g_.sub((*past)[k], one), comp_ratio));
    }
    const Value scale = g_.construct({comp[0], comp[1], comp[2]});
    const Value top = g_.max(color, floats_ ? one : g_.ci(255));
    Value scaled;
    if (floats_) {
        scaled = g_.mul(color, scale);
    } else {
        const Value wide = g_.to(color, f32);
        scaled = g_.to(g_.round_even(g_.mul(wide, scale)), i32);
    }
    return g_.min(scaled, top);
}

F3 FragmentLowering::eye_from_clip(uint32_t first) {
    if (lighting_) {
        return lighting_->eye_position;
    }
    // Its record has no eye rows: its eye position from its clip x, y and w, which location 13 holds
    // (MeshVertex::run), by the block's eye rows.
    const Value clip = g_.varying(13, of(f32, 3), Interpolation::smooth);
    F3 eye{};
    F3 at{};
    for (uint32_t c = 0; c < 3; ++c) {
        at[c] = g_.extract(clip, c);
    }
    for (uint32_t k = 0; k < 3; ++k) {
        const Value r = g_.cast(g_.uniform_load(0, g_.cu(first + k)), f32);
        Value sum = g_.mul(g_.extract(r, 0), at[0]);
        for (uint32_t c = 1; c < 3; ++c) {
            const Value factor = g_.extract(r, c);
            sum = g_.add(sum, g_.mul(factor, at[c]));
        }
        eye[k] = g_.add(sum, g_.extract(r, 3));
    }
    return eye;
}

F3 FragmentLowering::relief(const F3& normal, const F3& e, bool& found, Value* cavity) {
    uint32_t map = 8, coord = 0;
    if (has_early_relief_) {
        map = early_relief_map_;
        coord = early_relief_coord_;
    } else {
        const uint32_t count = std::min(constant(special_stage_count), uint32_t{SL_COMBINER_MAX_STAGES});
        const uint32_t generators = std::min(special_.texgen_count, uint32_t{SL_COMBINER_MAX_TEXGENS});
        for (uint32_t i = 0; i < count && map == 8; ++i) {
            const uint32_t misc = constant(special_stages + 4 * i + 2);
            const uint32_t m = misc & 255, c = (misc >> 8) & 7;
            const uint32_t gen = c < generators ? special_.texgens[c] : 0;
            const bool direct = (gen & 3) == static_cast<uint32_t>(SL_TEXGEN_MATRIX) &&
                                ((gen >> 2) & 15) >= static_cast<uint32_t>(SL_TEXGEN_FROM_TEXCOORD0);
            if (m < 8 && c < generators && direct) {
                map = m;
                coord = c;
            }
        }
    }
    if (map == 8) {
        return normal;
    }
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    // Symmetric central-difference gradient in perceptual luminance, stepped to half the mip footprint (preventing
    // double attenuation on distant walls while avoiding HD sharpen noise) and scaled to the logical texture's
    // texel size, with linear cavity derived from the same four neighbours.
    const Value dims = has_early_relief_ ? early_relief_dims_ : g_.to(texture_dims(map), f32);
    const Value width = g_.extract(dims, 0), rows = g_.extract(dims, 1);
    const Value logical = has_early_relief_ ? early_relief_logical_ : g_.to(coord_dims(coord, map), f32);
    const Value logical_w = g_.extract(logical, 0), logical_h = g_.extract(logical, 1);
    const Value at = has_early_relief_ ? early_relief_at_ : g_.mul(coords(coord), g_.div(logical, dims));
    const Value bias = fword(8 + map);
    const Value du = has_early_relief_ ? early_relief_du_ : g_.ddx(at);
    const Value dv = has_early_relief_ ? early_relief_dv_ : g_.ddy(at);
    const Value du_x = g_.extract(du, 0), du_y = g_.extract(du, 1);
    const Value dv_x = g_.extract(dv, 0), dv_y = g_.extract(dv, 1);
    const Value foot_u = g_.mul(g_.cf(0.25f), g_.add(g_.abs(du_x), g_.abs(dv_x)));
    const Value foot_v = g_.mul(g_.cf(0.25f), g_.add(g_.abs(du_y), g_.abs(dv_y)));
    const Value eff_w = g_.min(width, g_.mul(logical_w, g_.cf(2.0f)));
    const Value eff_h = g_.min(rows, g_.mul(logical_h, g_.cf(2.0f)));
    const Value step_u = g_.clamp(g_.max(g_.div(one, eff_w), foot_u), g_.div(one, width), g_.cf(0.0625f));
    const Value step_v = g_.clamp(g_.max(g_.div(one, eff_h), foot_v), g_.div(one, rows), g_.cf(0.0625f));
    const auto luma_of = [&](Value t) {
        const Value r = g_.extract(t, 0), gr = g_.extract(t, 1), b = g_.extract(t, 2);
        const Value rg = g_.add(g_.mul(r, g_.cf(0.2126f)), g_.mul(gr, g_.cf(0.7152f)));
        return g_.add(rg, g_.mul(b, g_.cf(0.0722f)));
    };
    Value grad_u{}, grad_v{};
    if (has_early_relief_) {
        const Value bias_scale = g_.exp2(bias);
        grad_u = g_.mul(du, bias_scale);
        grad_v = g_.mul(dv, bias_scale);
    }
    const auto height = [&](Value uv) {
        const Value s = has_early_relief_ ? g_.sample_grad(map, uv, grad_u, grad_v) : g_.sample_bias(map, uv, bias);
        return luma_of(texel(map, s));
    };
    const Value h_r = height(g_.add(at, g_.construct({step_u, zero})));
    const Value h_l = height(g_.sub(at, g_.construct({step_u, zero})));
    const Value h_d = height(g_.add(at, g_.construct({zero, step_v})));
    const Value h_u = height(g_.sub(at, g_.construct({zero, step_v})));
    if (cavity) {
        const Value here = height(at);
        const Value avg4 = g_.mul(g_.cf(0.25f), g_.add(g_.add(h_r, h_l), g_.add(h_d, h_u)));
        const Value cav_num = g_.mul(g_.cf(0.55f), g_.sub(here, avg4));
        const Value cav_den = g_.max(avg4, g_.cf(0.08f));
        *cavity = g_.clamp(g_.add(one, g_.div(cav_num, cav_den)), g_.cf(0.72f), g_.cf(1.28f));
    }
    // Slope per logical texel along u and v, then height change per screen pixel.
    const Value slope_u = g_.div(g_.sub(h_r, h_l), g_.mul(g_.mul(g_.cf(2.0f), step_u), logical_w));
    const Value slope_v = g_.div(g_.sub(h_d, h_u), g_.mul(g_.mul(g_.cf(2.0f), step_v), logical_h));
    const Value ux = g_.mul(du_x, logical_w), vx = g_.mul(du_y, logical_h);
    const Value uy = g_.mul(dv_x, logical_w), vy = g_.mul(dv_y, logical_h);
    Value height_x = g_.add(g_.mul(slope_u, ux), g_.mul(slope_v, vx));
    Value height_y = g_.add(g_.mul(slope_u, uy), g_.mul(slope_v, vy));
    F3 dpdx{}, dpdy{};
    if (has_early_dp_) {
        dpdx = early_dpdx_;
        dpdy = early_dpdy_;
    } else {
        for (uint32_t k = 0; k < 3; ++k) {
            dpdx[k] = g_.ddx(e[k]);
            dpdy[k] = g_.ddy(e[k]);
        }
    }
    const auto cross = [&](const F3& a, const F3& b) {
        F3 c{};
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t p = (k + 1) % 3, q = (k + 2) % 3;
            c[k] = g_.sub(g_.mul(a[p], b[q]), g_.mul(a[q], b[p]));
        }
        return c;
    };
    const F3 r1 = cross(dpdy, normal), r2 = cross(normal, dpdx);
    Value det = g_.mul(dpdx[0], r1[0]);
    for (uint32_t k = 1; k < 3; ++k) {
        det = g_.add(det, g_.mul(dpdx[k], r1[k]));
    }
    const Value area = g_.abs(det);
    const Value texels = g_.abs(g_.sub(g_.mul(ux, vy), g_.mul(vx, uy)));
    // Per-axis texel density in world space: |u_dir| = area * (texels_u / world), |v_dir| = area * (texels_v /
    // world). Bounding texel_size by the finer axis (area / max(|u_dir|, |v_dir|)) prevents stretched rail/trim UVs
    // from blowing up bump depth along the narrow axis while keeping crisp, accurate relief on isotropic
    // stone/floors.
    Value u_len2 = zero, v_len2 = zero;
    for (uint32_t k = 0; k < 3; ++k) {
        const Value uk = g_.add(g_.mul(ux, r1[k]), g_.mul(uy, r2[k]));
        const Value vk = g_.add(g_.mul(vx, r1[k]), g_.mul(vy, r2[k]));
        u_len2 = g_.add(u_len2, g_.mul(uk, uk));
        v_len2 = g_.add(v_len2, g_.mul(vk, vk));
    }
    const Value u_len = g_.sqrt(u_len2), v_len = g_.sqrt(v_len2);
    const Value max_axis = g_.max(u_len, v_len);
    // A texel's size in eye space, bounded by the finer UV axis so stretched rails/trims stay clean without
    // banding.
    const Value iso_texel = g_.sqrt(g_.div(area, g_.max(texels, g_.cf(1e-12f))));
    const Value fine_texel = g_.div(area, g_.max(max_axis, g_.cf(1e-12f)));
    const Value texel_size = g_.min(iso_texel, fine_texel);
    const Value depth = g_.mul(g_.mul(g_.cf(relief_texels), texel_size), g_.sel(g_.lt(det, zero), g_.cf(-1.0f), one));
    F3 gradient{};
    Value steep = zero;
    for (uint32_t k = 0; k < 3; ++k) {
        gradient[k] = g_.mul(depth, g_.add(g_.mul(height_x, r1[k]), g_.mul(height_y, r2[k])));
        steep = g_.add(steep, g_.mul(gradient[k], gradient[k]));
    }
    const Value most = g_.mul(g_.cf(relief_steepest), area);
    const Value bound = g_.min(one, g_.div(most, g_.max(g_.sqrt(steep), g_.cf(1e-20f))));
    F3 bumped{};
    for (uint32_t k = 0; k < 3; ++k) {
        bumped[k] = g_.sub(g_.mul(area, normal[k]), g_.mul(gradient[k], bound));
    }
    Value length = g_.mul(bumped[0], bumped[0]);
    for (uint32_t k = 1; k < 3; ++k) {
        length = g_.add(length, g_.mul(bumped[k], bumped[k]));
    }
    const Value deg = g_.lor(g_.le(area, g_.cf(1e-12f)), g_.le(texels, g_.cf(1e-12f)));
    const Value flat = g_.lor(g_.le(length, g_.cf(1e-20f)), deg);
    const Value scale = g_.rsqrt(g_.max(length, g_.cf(1e-20f)));
    F3 tilted{};
    for (uint32_t k = 0; k < 3; ++k) {
        tilted[k] = g_.sel(flat, normal[k], g_.mul(bumped[k], scale));
    }
    found = true;
    return tilted;
}

bool FragmentLowering::can_early_alpha() const {
    const uint32_t alpha_test = constant(special_alpha_test);
    const uint32_t flags = constant(special_flags);
    const bool has_test = (alpha_test >> 24) != 0;
    const bool has_cut = (flags & 2) != 0;
    if ((!has_test && !has_cut) || variant_.caster || variant_.reflects != reflects_none || variant_.effect_fx != 0) {
        return false;
    }
    const bool prelit = prelit_receiver(special_, variant_);
    const bool eye_point = reads_eye_point(special_, variant_);
    if (!prelit && !(eye_point && (adds_lights(variant_) || variant_.shadows != 0))) {
        return false;
    }
    // Both alpha_test and cutoff with coverage where alpha_test is non-edged would emit discard_if before cutoff's
    // edge_share derivatives.
    if (has_test && has_cut && cutouts_ && test_edge(alpha_test) == TestEdge::none) {
        return false;
    }
    const uint32_t count = std::min(constant(special_stage_count), uint32_t{SL_COMBINER_MAX_STAGES});
    const uint32_t swap = constant(special_swap);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t au = constant(special_stages + 4 * i + 1);
        const uint32_t misc = constant(special_stages + 4 * i + 2);
        const uint32_t aop = (au >> 16) & 15;
        if (aop >= 8 && ((aop - 8) >> 1) < 3) {
            return false;
        }
        const uint32_t channel = (misc >> 12) & 15;
        if (channel == 4 || channel == 5) {
            const uint32_t ras_swap = (misc >> 26) & 3;
            if (((swap >> (8 * ras_swap + 6)) & 3) != 3) {
                return false;
            }
        }
    }
    return true;
}

void FragmentLowering::read_row_early(bool defer_heavy) {
    deferred_heavy_ = defer_heavy;
    if (variant_.mirrored) {
        // In the mirror, the main view's pixel: the half-size target's doubled; and its depth, the draw's own
        // clip's, which location 10 holds times its w (MeshVertex::run).
        const Value frag = g_.frag_coord();
        const Value depth = g_.varying(10, of(f32, 2), Interpolation::smooth);
        position_ = g_.construct({g_.mul(g_.extract(frag, 0), g_.cf(2.0f)), g_.mul(g_.extract(frag, 1), g_.cf(2.0f)),
                                  g_.div(g_.extract(depth, 0), g_.extract(depth, 1)), g_.extract(frag, 3)});
    }
    const bool prelit = prelit_receiver(special_, variant_);
    const bool has_effect_view = variant_.soft_particle != 0 || variant_.effect_fx != 0 || variant_.sky;
    if (!reads_eye_point(special_, variant_)) {
        if (has_effect_view) {
            const Value rows = g_.varying(row_location, of(u32, 2), Interpolation::flat);
            base_ = g_.mul(g_.extract(rows, 0), g_.cu(4));
            soft_view_row_ = g_.extract(rows, 1);
        } else {
            base_ = g_.mul(g_.varying(row_location, of(u32), Interpolation::flat), g_.cu(4));
        }
        if (prelit && defer_heavy) {
            early_eye_ = eye_from_clip(shadow_eye_row);
            const Value at = g_.construct({early_eye_[0], early_eye_[1], early_eye_[2]});
            early_prelit_dx_ = g_.ddx(at);
            early_prelit_dy_ = g_.ddy(at);
            has_early_prelit_dp_ = true;
        }
        return;
    }
    const bool added = adds_lights(variant_);
    const uint32_t row_count = (added ? 3u : 2u) + (has_effect_view ? 1u : 0u);
    const Value rows = g_.varying(row_location, of(u32, row_count), Interpolation::flat);
    base_ = g_.mul(g_.extract(rows, 0), g_.cu(4));
    if (added) {
        view_row_ = g_.extract(rows, 2);
    }
    if (has_effect_view) {
        soft_view_row_ = g_.extract(rows, row_count - 1);
    }
    lighting_.emplace(g_, special_);
    lighting_->load(g_.mul(g_.extract(rows, 1), g_.cu(4)));
    const Value p = g_.varying(13, of(f32, 3), Interpolation::smooth);
    const Value n = g_.varying(14, of(f32, 3), Interpolation::smooth);
    for (uint32_t k = 0; k < 3; ++k) {
        lighting_->eye_position[k] = g_.extract(p, k);
        lighting_->eye_normal[k] = g_.extract(n, k);
    }
    lighting_->normalize_nonzero(lighting_->eye_normal);
    if (variant_.made_normals) {
        lighting_->face_eye();
    }
    if (!defer_heavy) {
        return;
    }
    // Precompute screen-space derivatives ahead of the early alpha discard so relief, face normals, and prelit
    // shadows remain free of implicit derivatives after discard_if.
    const bool need_scalar_dp = (added && (lit_by_face(variant_) || reliefs(special_, variant_))) ||
                                (!prelit && variant_.shadows != 0 && !variant_.caster);
    if (need_scalar_dp) {
        for (uint32_t k = 0; k < 3; ++k) {
            early_dpdx_[k] = g_.ddx(lighting_->eye_position[k]);
            early_dpdy_[k] = g_.ddy(lighting_->eye_position[k]);
        }
        has_early_dp_ = true;
    } else if (prelit) {
        const Value at =
            g_.construct({lighting_->eye_position[0], lighting_->eye_position[1], lighting_->eye_position[2]});
        early_prelit_dx_ = g_.ddx(at);
        early_prelit_dy_ = g_.ddy(at);
        has_early_prelit_dp_ = true;
    }
    if (added && reliefs(special_, variant_)) {
        uint32_t map = 8, coord = 0;
        const uint32_t count = std::min(constant(special_stage_count), uint32_t{SL_COMBINER_MAX_STAGES});
        const uint32_t generators = std::min(special_.texgen_count, uint32_t{SL_COMBINER_MAX_TEXGENS});
        for (uint32_t i = 0; i < count && map == 8; ++i) {
            const uint32_t misc = constant(special_stages + 4 * i + 2);
            const uint32_t m = misc & 255, c = (misc >> 8) & 7;
            const uint32_t gen = c < generators ? special_.texgens[c] : 0;
            const bool direct = (gen & 3) == static_cast<uint32_t>(SL_TEXGEN_MATRIX) &&
                                ((gen >> 2) & 15) >= static_cast<uint32_t>(SL_TEXGEN_FROM_TEXCOORD0);
            if (m < 8 && c < generators && direct) {
                map = m;
                coord = c;
            }
        }
        if (map < 8) {
            early_relief_map_ = map;
            early_relief_coord_ = coord;
            early_relief_dims_ = g_.to(texture_dims(map), f32);
            early_relief_logical_ = g_.to(coord_dims(coord, map), f32);
            early_relief_at_ = g_.mul(coords(coord), g_.div(early_relief_logical_, early_relief_dims_));
            early_relief_du_ = g_.ddx(early_relief_at_);
            early_relief_dv_ = g_.ddy(early_relief_at_);
            has_early_relief_ = true;
        }
    }
}

void FragmentLowering::read_row_late() {
    const bool prelit = prelit_receiver(special_, variant_);
    if (!reads_eye_point(special_, variant_)) {
        if (prelit) {
            read_prelit(has_early_prelit_dp_ ? early_eye_ : eye_from_clip(shadow_eye_row));
        }
        return;
    }
    const bool added = adds_lights(variant_);
    // The normal the added lights light: its own, or its face's where it has none (lit_by_face), the map's with its
    // paint's relief (reliefs()), which its baked light then takes too (relieve); GX's lights keep its own.
    F3 smooth{}, detailed{};
    if (added) {
        smooth = lit_by_face(variant_)
                     ? (has_early_dp_ ? face_normal_from_derivs(g_, lighting_->eye_position, early_dpdx_, early_dpdy_)
                                      : face_normal(g_, lighting_->eye_position))
                     : lighting_->eye_normal;
        const bool sharp_reflect = variant_.reflects != reflects_none && variant_.reflect_rough == 0;
        if (sharp_reflect) {
            detailed = smooth;
        } else {
            detailed = reliefs(special_, variant_) ? relief(smooth, lighting_->eye_position, relieved_, &relief_cavity_)
                                                   : smooth;
        }
        relief_smooth_ = smooth;
        relief_detailed_ = detailed;
        const bool backlit = ((constant(special_alpha_test) >> 24) != 0 || (constant(special_flags) & 2) != 0) &&
                             !variant_.blended && !sharp_reflect;
        bool lit_color = false;
        for (uint32_t j = 0; j < std::min(special_.channel_count, 2u); ++j) {
            lit_color = lit_color || (special_.channels[j] & 1) != 0;
        }
        lighting_->add_lights(view_row_, variant_.made_normals || prelit_receives(special_, variant_), detailed, smooth,
                              ray_receiver(variant_), variant_.relief || sharp_reflect || lit_color, backlit);
    }
    if (prelit) {
        // Lit per pixel by the added lights alone: the key light is none of its channels'.
        read_prelit(lighting_->eye_position);
    } else if (variant_.shadows != 0 && !variant_.caster) {
        // Bias shadow-map and ray-shadow lookups along the geometric triangle face normal (falling back to the
        // viewer-facing vertex normal only on degenerate slivers) so doors, boxes, and bevelled objects with
        // smoothed or tilted vertex normals never self-shadow along edges or corners, while reusing the same face
        // normal for facing_visibility with no extra derivatives.
        const F3 face = has_early_dp_ ? face_normal_from_derivs(g_, lighting_->eye_position, early_dpdx_, early_dpdy_)
                                      : face_normal(g_, lighting_->eye_position);
        Value face_len2 = g_.mul(face[0], face[0]);
        face_len2 = g_.add(face_len2, g_.mul(face[1], face[1]));
        face_len2 = g_.add(face_len2, g_.mul(face[2], face[2]));
        const Value has_face = g_.gt(face_len2, g_.cf(1e-20f));
        Value view_dot = g_.mul(lighting_->eye_normal[0], lighting_->eye_position[0]);
        view_dot = g_.add(view_dot, g_.mul(lighting_->eye_normal[1], lighting_->eye_position[1]));
        view_dot = g_.add(view_dot, g_.mul(lighting_->eye_normal[2], lighting_->eye_position[2]));
        const Value away = g_.gt(view_dot, g_.cf(0.0f));
        F3 shadow_normal{};
        for (uint32_t k = 0; k < 3; ++k) {
            const Value flipped = g_.neg(lighting_->eye_normal[k]);
            const Value vtx_n = g_.sel(away, flipped, lighting_->eye_normal[k]);
            shadow_normal[k] = g_.sel(has_face, face[k], vtx_n);
        }
        // The sky's share of the ambient light, where its shadow falls; 0 under a key light. When sky == 0 and the
        // face turns away from the key light (cos <= 0.05), visibility does not affect either ambient or key
        // lighting.
        const Value sky = g_.extract(g_.cast(g_.uniform_load(0, g_.cu(shadow_info_row)), f32), 1);
        const Value key = g_.cast(g_.uniform_load(0, g_.cu(shadow_key_row)), f32);
        Value key_cos = g_.mul(face[0], g_.extract(key, 0));
        key_cos = g_.add(key_cos, g_.mul(face[1], g_.extract(key, 1)));
        key_cos = g_.add(key_cos, g_.mul(face[2], g_.extract(key, 2)));
        const Value need_vis = g_.lor(g_.gt(sky, g_.cf(0.0f)), g_.gt(key_cos, g_.cf(0.05f)));
        const Value visibility = shadow_visibility(g_, lighting_->eye_position, shadow_normal, position(),
                                                   variant_.shadows, false, true, need_vis);
        const Value ambient = g_.sub(g_.cf(1.0f), g_.mul(sky, g_.sub(g_.cf(1.0f), visibility)));
        const Value seen = facing_visibility(visibility, face);
        lighting_->shadow(seen, stand_in(seen), ambient);
    }
    if (relieved_) {
        relieve(smooth, detailed, view_row_);
    }
}

void FragmentLowering::relieve(const F3& smooth, const F3& detailed, Value view) {
    // One builder call a statement where two would be arguments of a third, as in read_prelit.
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const auto dot3 = [this](const F3& a, const F3& b) {
        Value sum = g_.mul(a[0], b[0]);
        for (uint32_t k = 1; k < 3; ++k) {
            const Value term = g_.mul(a[k], b[k]);
            sum = g_.add(sum, term);
        }
        return sum;
    };
    // reliefRatio: 1 plus the tilt's change in the cosine to toward over the smooth normal's cosine, at least
    // floor.
    const auto ratio = [&](const F3& toward, float floor) {
        const Value flat = dot3(smooth, toward);
        const Value tilted = dot3(detailed, toward);
        const Value change = g_.sub(tilted, flat);
        const Value least = g_.max(flat, g_.cf(floor));
        const Value share = g_.div(change, least);
        const Value scaled = g_.add(one, share);
        return g_.clamp(scaled, g_.cf(0.4f), g_.cf(1.6f));
    };
    const Value h4 = g_.mul(g_.load(1, view), g_.cu(4));
    const Value at = g_.add(h4, g_.cu(16));
    const Value row = g_.cast(g_.load(1, at, 4), f32);
    F3 up{};
    for (uint32_t k = 0; k < 3; ++k) {
        up[k] = g_.extract(row, k);
    }
    const Value key_row = has_prelit_ ? prelit_key_ : lighting_->key_row();
    const Value key_seen = has_prelit_ ? prelit_seen_ : one;
    F3 toward{};
    for (uint32_t k = 0; k < 3; ++k) {
        toward[k] = g_.extract(key_row, k);
    }
    const Value raw_share = g_.extract(key_row, 3);
    const Value has_key = g_.gt(raw_share, zero);
    const Value cosine = dot3(smooth, toward);
    const Value flat = g_.clamp(cosine, zero, one);
    const Value faces = g_.land(has_key, g_.gt(flat, g_.cf(0.05f)));
    const Value key_cav = g_.add(g_.cf(0.5f), g_.mul(g_.cf(0.5f), relief_cavity_));
    const Value key_ratio = g_.sel(faces, g_.mul(ratio(toward, 0.05f), key_cav), one);
    // The sky's: up, leaned a third toward the key light's side (or straight up where there is no key light).
    const Value rise = dot3(toward, up);
    F3 side{};
    for (uint32_t k = 0; k < 3; ++k) {
        const Value along = g_.mul(up[k], rise);
        side[k] = g_.sub(toward[k], along);
    }
    const Value side_squared = dot3(side, side);
    const Value side_least = g_.max(side_squared, g_.cf(1e-6f));
    const Value side_inverse = g_.rsqrt(side_least);
    const Value lean = g_.sel(has_key, g_.mul(side_inverse, g_.cf(0.33f)), zero);
    F3 sky{};
    for (uint32_t k = 0; k < 3; ++k) {
        const Value leaned = g_.mul(side[k], lean);
        sky[k] = g_.add(up[k], leaned);
    }
    const Value sky_squared = dot3(sky, sky);
    const Value sky_least = g_.max(sky_squared, g_.cf(1e-12f));
    const Value sky_inverse = g_.rsqrt(sky_least);
    for (Value& c : sky) {
        c = g_.mul(c, sky_inverse);
    }
    const Value sky_ratio = g_.mul(ratio(sky, 0.5f), relief_cavity_);
    // Weighed by the key light's part, its share seen and faced, and the sky's, the rest.
    const Value share = g_.mul(raw_share, key_seen);
    const Value key = g_.mul(share, flat);
    const Value ambient = g_.sub(one, share);
    const Value keyed = g_.mul(key, key_ratio);
    const Value skied = g_.mul(ambient, sky_ratio);
    const Value total = g_.add(keyed, skied);
    const Value weight = g_.add(key, ambient);
    const Value least = g_.max(weight, g_.cf(1e-3f));
    const Value mixed = g_.div(total, least);
    // None where the view's header has no up.
    const Value up_squared = dot3(up, up);
    const Value has_up = g_.gt(up_squared, g_.cf(0.5f));
    lighting_->relieve(g_.sel(has_up, mixed, one), relief_cavity_);
}

Value FragmentLowering::pixel_channel(uint32_t j, uint32_t location) {
    const Value c = g_.clamp(g_.varying(location, of(f32, 4), Interpolation::smooth), g_.cf(0.0f), g_.cf(1.0f));
    F4 vtx{};
    for (uint32_t k = 0; k < 4; ++k) {
        vtx[k] = floats_ ? g_.extract(c, k) : g_.round_even(g_.mul(g_.extract(c, k), g_.cf(255.0f)));
    }
    const F4 lit = vertices_keep_lighting(special_, variant_) ? lighting_->add_to_lit(j, vtx, floats_)
                   : floats_                                  ? lighting_->channel_color_floats(j, vtx)
                                                              : lighting_->channel_color(j, vtx);
    const Value v = g_.construct(lit);
    return floats_ ? v : g_.to(v, i32);
}

Value FragmentLowering::pixel_channel_alpha(uint32_t j, uint32_t location) {
    const Value c = g_.clamp(g_.varying(location, of(f32, 4), Interpolation::smooth), g_.cf(0.0f), g_.cf(1.0f));
    if (!lighting_) {
        const Value a = g_.extract(c, 3);
        return floats_ ? a : g_.to(g_.round_even(g_.mul(a, g_.cf(255.0f))), i32);
    }
    if (vertices_keep_lighting(special_, variant_)) {
        const Value a = g_.extract(c, 3);
        return floats_ ? a : g_.to(g_.round_even(g_.mul(a, g_.cf(255.0f))), i32);
    }
    F4 vtx{};
    for (uint32_t k = 0; k < 4; ++k) {
        vtx[k] = floats_ ? g_.extract(c, k) : g_.round_even(g_.mul(g_.extract(c, k), g_.cf(255.0f)));
    }
    return lighting_->channel_alpha(j, vtx, floats_);
}

Value FragmentLowering::coord_dims(uint32_t n, uint32_t map) {
    const Value size = unpacked(word(96 + n)), dims = texture_dims(map);
    const Value x = g_.extract(size, 0), y = g_.extract(size, 1);
    return g_.construct(
        {g_.sel(g_.ne(x, g_.cu(0)), x, g_.extract(dims, 0)), g_.sel(g_.ne(y, g_.cu(0)), y, g_.extract(dims, 1))});
}

Value FragmentLowering::coords(uint32_t n) {
    if ((inputs_ & (4u << n)) == 0) {
        return g_.zero(of(f32, 2));
    }
    const Value stq = g_.varying(n == 0 ? 1 : n + 2, of(f32, 3), Interpolation::smooth);
    Value x = g_.extract(stq, 0), y = g_.extract(stq, 1);
    if ((inputs_ & (0x400u << n)) != 0) {
        const Value z = g_.extract(stq, 2);
        const Value c = g_.ne(z, g_.cf(0.0f));
        x = g_.sel(c, g_.div(x, z), x);
        y = g_.sel(c, g_.div(y, z), y);
    }
    return g_.construct({x, y});
}

Value FragmentLowering::fixed_at(uint32_t map, Value coord) {
    return g_.div(g_.to(coord, f32), g_.mul(g_.to(texture_dims(map), f32), g_.cf(128.0f)));
}

Value FragmentLowering::sample_fixed(uint32_t map, Value coord) {
    return fixed_texel(map, g_.sample_bias(map, fixed_at(map, coord), fword(8 + map)));
}

Value FragmentLowering::sample_fixed(uint32_t map, Value coord, Value dx, Value dy) {
    const Value scale = g_.exp2(fword(8 + map));
    return fixed_texel(map, g_.sample_grad(map, fixed_at(map, coord), g_.mul(dx, scale), g_.mul(dy, scale)));
}

Value FragmentLowering::smooth_sample(uint32_t map, Value p) {
    const Value dims = g_.cast(texture_dims(map), i32);
    const Value size = g_.to(dims, f32), last = g_.sub(dims, g_.ci(1));
    // floor(p) as int(max(p, -1) + 1) - 1, as the conversion truncates. f is taken from the same max, so it stays
    // in 0 to 1: below -1 every tap is the first texel, as it is for floor.
    const Value at = g_.max(p, g_.cf(-1.0f));
    const Value i = g_.sub(g_.to(g_.add(at, g_.cf(1.0f)), i32), g_.ci(1));
    const Value f = g_.sub(at, g_.to(i, f32));
    std::array<std::array<Value, 4>, 2> weights{}, centers{};
    for (uint32_t k = 0; k < 2; ++k) {
        const Value t = g_.extract(f, k), t2 = g_.mul(t, t);
        weights[k][0] = g_.mul(t, g_.add(g_.cf(-0.5f), g_.mul(t, g_.sub(g_.cf(1.0f), g_.mul(g_.cf(0.5f), t)))));
        weights[k][1] = g_.add(g_.cf(1.0f), g_.mul(t2, g_.add(g_.cf(-2.5f), g_.mul(g_.cf(1.5f), t))));
        weights[k][2] = g_.mul(t, g_.add(g_.cf(0.5f), g_.mul(t, g_.sub(g_.cf(2.0f), g_.mul(g_.cf(1.5f), t)))));
        weights[k][3] = g_.mul(t2, g_.add(g_.cf(-0.5f), g_.mul(g_.cf(0.5f), t)));
        const Value base = g_.extract(i, k), end = g_.extract(last, k), extent = g_.extract(size, k);
        for (uint32_t n = 0; n < 4; ++n) {
            const Value index = g_.clamp(g_.add(base, g_.ci(static_cast<int32_t>(n) - 1)), g_.ci(0), end);
            centers[k][n] = g_.div(g_.add(g_.to(index, f32), g_.cf(0.5f)), extent);
        }
    }
    Value sum{};
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const Value tap = g_.sample_level(map, g_.construct({centers[0][x], centers[1][y]}), g_.cf(0.0f));
            const Value part = g_.mul(tap, g_.mul(weights[0][x], weights[1][y]));
            sum = x == 0 && y == 0 ? part : g_.add(sum, part);
        }
    }
    return sum;
}

Value FragmentLowering::texel(uint32_t map, Value s) {
    const Value swizzle = g_.band(g_.shr(word(3), g_.cu(2 * map)), g_.cu(3));
    const Value one = g_.eq(swizzle, g_.cu(1)), two = g_.eq(swizzle, g_.cu(2));
    const Value r = g_.extract(s, 0), gg = g_.extract(s, 1), b = g_.extract(s, 2), a = g_.extract(s, 3);
    const Value red = g_.lor(one, two);
    return g_.construct({r, g_.sel(red, r, gg), g_.sel(red, r, b), g_.sel(one, r, g_.sel(two, gg, a))});
}

Value FragmentLowering::fixed_texel(uint32_t map, Value s) {
    const Value scaled = g_.round_even(g_.mul(g_.clamp(texel(map, s), g_.cf(0.0f), g_.cf(1.0f)), g_.cf(255.0f)));
    return g_.to(scaled, i32);
}

Value FragmentLowering::swapped(Value v, uint32_t t) {
    const uint32_t table = constant(special_swap) >> (8 * t);
    return g_.construct({g_.extract(v, table & 3), g_.extract(v, (table >> 2) & 3), g_.extract(v, (table >> 4) & 3),
                         g_.extract(v, (table >> 6) & 3)});
}

// 255, 223, 191, 159, 128, 96, 64 and 32, for selections 0 to 7.
int32_t fraction(uint32_t sel) {
    return sel < 4 ? 255 - 32 * static_cast<int32_t>(sel) : 32 * (8 - static_cast<int32_t>(sel));
}

Value FragmentLowering::konst_color(uint32_t sel) {
    if (sel < 8) {
        return g_.splat(level(fraction(sel)), 3);
    }
    if (sel < 12) {
        return g_.zero(levels(3));
    }
    if (sel < 16) {
        return g_.construct({konst_word(sel - 12, 0), konst_word(sel - 12, 1), konst_word(sel - 12, 2)});
    }
    return g_.splat(konst_word(sel & 3, (sel - 16) >> 2), 3);
}

Value FragmentLowering::konst_alpha(uint32_t sel) {
    if (sel < 8) {
        return level(fraction(sel));
    }
    if (sel < 16) {
        return level(0);
    }
    return konst_word(sel & 3, (sel - 16) >> 2);
}

Value FragmentLowering::color_input(uint32_t sel) {
    if (sel < 8) {
        const Value r = reg_[sel >> 1];
        return (sel & 1) != 0 ? aaa(r) : rgb(r);
    }
    switch (sel) {
    case 8: return rgb(tex_);
    case 9: return aaa(tex_);
    case 10: return rgb(ras_);
    case 11: return aaa(ras_);
    case 12: return g_.splat(level(255), 3);
    case 13: return g_.splat(level(128), 3);
    case 14: return konst_rgb_;
    default: return g_.zero(levels(3));
    }
}

Value FragmentLowering::alpha_input(uint32_t sel) {
    if (sel < 4) {
        return g_.extract(reg_[sel], 3);
    }
    switch (sel) {
    case 4: return g_.extract(tex_, 3);
    case 5: return g_.extract(ras_, 3);
    case 6: return konst_a_;
    default: return level(0);
    }
}

// d + lerp(a, b, c) or d - lerp(a, b, c), with the bias and the scale; on a color's three components or an alpha.
Value FragmentLowering::regular(Value a, Value b, Value c, Value d, uint32_t op, uint32_t bias, uint32_t scale) {
    const int32_t shift = scale == 1 ? 1 : scale == 2 ? 2 : 0;
    const int32_t bias_value = bias == 1 ? 128 : bias == 2 ? -128 : 0;
    const int32_t round_bias = scale == 3 ? 0 : op == 1 ? 127 : 128;
    const Value weighted = g_.mul(g_.sub(b, a), g_.add(c, g_.shr(c, g_.ci(7))));
    const Value lerp =
        g_.shr(g_.add(g_.shl(g_.add(g_.shl(a, g_.ci(8)), weighted), g_.ci(shift)), g_.ci(round_bias)), g_.ci(8));
    Value result = g_.shl(g_.add(d, g_.ci(bias_value)), g_.ci(shift));
    result = op == 1 ? g_.sub(result, lerp) : g_.add(result, lerp);
    if (scale == 3) {
        result = g_.shr(result, g_.ci(1));
    }
    return result;
}

Value FragmentLowering::compared(Value v, uint32_t mode) {
    const Value r = g_.extract(v, 0);
    if (mode == 0) {
        return r;
    }
    const Value rg = g_.add(r, g_.shl(g_.extract(v, 1), g_.ci(8)));
    return mode == 1 ? rg : g_.add(rg, g_.shl(g_.extract(v, 2), g_.ci(16)));
}

Value FragmentLowering::compares(uint32_t comp, Value alpha, Value ref) {
    switch (comp) {
    case 1: return g_.lt(alpha, ref);
    case 2: return g_.eq(alpha, ref);
    case 3: return g_.le(alpha, ref);
    case 4: return g_.gt(alpha, ref);
    case 5: return g_.ne(alpha, ref);
    case 6: return g_.ge(alpha, ref);
    case 7: return g_.cb(true);
    default: return g_.cb(false);
    }
}

Value FragmentLowering::wrapped(Value v, uint32_t w) {
    if (w == 0) {
        return v;
    }
    if (w >= 6) {
        return g_.ci(0);
    }
    return g_.band(v, g_.ci(((256 >> (w - 1)) << 7) - 1));
}

Value FragmentLowering::apply_fog(Value color, Value z) {
    const uint32_t fog = constant(special_fog);
    const Value fog_a = fword(48), fog_c = fword(49), fog_b = word(50), fog_color = word(51);
    Value ze;
    if ((fog & 8) != 0) {
        ze = g_.div(g_.mul(fog_a, g_.to(z, f32)), g_.cf(16777216.0f));
    } else {
        const Value magnitude = g_.cast(g_.band(fog_b, g_.cu(0xFFFFFFu)), i32);
        ze = g_.div(g_.mul(fog_a, g_.cf(16777216.0f)),
                    g_.to(g_.sub(magnitude, g_.shr(z, g_.shr(fog_b, g_.cu(24)))), f32));
    }
    const Value density = fog_density(ze, fog_c);
    const Value f = g_.to(g_.round_even(g_.mul(density, g_.cf(256.0f))), i32);
    const Value fog_rgb = g_.construct({g_.cast(g_.band(fog_color, g_.cu(255)), i32),
                                        g_.cast(g_.band(g_.shr(fog_color, g_.cu(8)), g_.cu(255)), i32),
                                        g_.cast(g_.band(g_.shr(fog_color, g_.cu(16)), g_.cu(255)), i32)});
    return g_.shr(g_.add(g_.mul(color, g_.sub(g_.ci(256), f)), g_.mul(fog_rgb, f)), g_.ci(8));
}

// The fog's density, 0 to 1, from its ze and c: through the range adjustment and the fog's curve.
Value FragmentLowering::fog_density(Value ze, Value fog_c) {
    const uint32_t fog = constant(special_fog);
    if ((fog & 16) != 0) {
        const Value x = g_.mul(g_.sub(g_.extract(position(), 0), fword(52)), fword(53));
        const Value index = g_.clamp(g_.sub(g_.cf(9.0f), g_.mul(g_.abs(x), g_.cf(9.0f))), g_.cf(0.0f), g_.cf(9.0f));
        const Value lower = g_.to(index, u32);
        const Value k0 = range_k(lower), k1 = range_k(g_.min(g_.add(lower, g_.cu(1)), g_.cu(9)));
        const Value k = g_.max(g_.add(k0, g_.mul(g_.sub(k1, k0), g_.sub(index, g_.to(lower, f32)))),
                               g_.cf_bits(0x35800000u)); // 1 / 1048576
        ze = g_.mul(ze, g_.div(g_.sqrt(g_.add(g_.mul(x, x), g_.mul(k, k))), k));
    }
    Value density = g_.sel(g_.is_nan(ze), g_.cf(0.0f), g_.clamp(g_.sub(ze, fog_c), g_.cf(0.0f), g_.cf(1.0f)));
    const Value one = g_.cf(1.0f), minus8 = g_.cf(-8.0f);
    switch (fog & 7) {
    case 4: density = g_.sub(one, g_.exp2(g_.mul(minus8, density))); break;
    case 5: density = g_.sub(one, g_.exp2(g_.mul(g_.mul(minus8, density), density))); break;
    case 6: density = g_.exp2(g_.mul(minus8, g_.sub(one, density))); break;
    case 7: {
        const Value rest = g_.sub(one, density);
        density = g_.exp2(g_.mul(g_.mul(minus8, rest), rest));
        break;
    }
    default: break;
    }
    return density;
}

void FragmentLowering::run() {
    const bool early_alpha = can_early_alpha();
    read_row_early(early_alpha);
    if (!early_alpha) {
        read_row_late();
    }
    if (variant_.reflects != reflects_none) {
        read_reflection();
    }
    const Type i3 = of(i32, 3), i4 = of(i32, 4);

    // The indirect lookups: each its texture's alpha, blue and green.
    const uint32_t indirect_count = std::min(constant(special_indirect_count), uint32_t{SL_COMBINER_MAX_INDIRECTS});
    std::array<Value, 4> lookups{};
    for (uint32_t j = 0; j < 4; ++j) {
        lookups[j] = g_.zero(i3);
        if (j >= indirect_count) {
            continue;
        }
        const uint32_t ind = constant(special_indirects + j);
        const uint32_t map = ind & 7, coord = (ind >> 4) & 7;
        const std::array<uint32_t, 2> shift{(ind >> 8) & 15, (ind >> 12) & 15};
        const Value shifts = g_.constant(of(u32, 2), shift);
        const Value size = g_.to(coord_dims(coord, map), f32);
        const Value uv = coords(coord);
        const Value at = g_.shr(g_.to(g_.mul(g_.mul(uv, size), g_.cf(128.0f)), i32), shifts);
        // Nothing moves a lookup's coordinate, so it samples implicitly but in a draw whose bias passes the guard.
        Value s;
        if (variant_.gradients) {
            const Value grad = g_.div(size, g_.mul(g_.to(texture_dims(map), f32), g_.exp2(g_.to(shifts, f32))));
            s = sample_fixed(map, at, g_.mul(g_.ddx(uv), grad), g_.mul(g_.ddy(uv), grad));
        } else {
            s = sample_fixed(map, at);
        }
        lookups[j] = g_.construct({g_.extract(s, 3), g_.extract(s, 2), g_.extract(s, 1)});
    }

    // The rasterized colors, 0 to 255, for the colors the mesh has.
    const auto rasterized = [this, i4](uint32_t bit, uint32_t location) {
        if ((inputs_ & bit) == 0) {
            return g_.zero(i4);
        }
        if (lighting_) {
            return pixel_channel(bit - 1, location);
        }
        const Value c = g_.varying(location, of(f32, 4), Interpolation::smooth);
        return g_.to(g_.round_even(g_.mul(g_.clamp(c, g_.cf(0.0f), g_.cf(1.0f)), g_.cf(255.0f))), i32);
    };
    const uint32_t count = std::min(constant(special_stage_count), uint32_t{SL_COMBINER_MAX_STAGES});
    const uint32_t alpha_test = constant(special_alpha_test);
    const uint32_t fog = constant(special_fog);
    const uint32_t flags = constant(special_flags);
    const uint32_t output = (fog >> 8) & 3;
    uint32_t color_dest = 0, alpha_dest = 0;
    Value tevcoord = g_.zero(of(i32, 2));
    Value bump = g_.ci(0);
    Value last_texel = g_.zero(i4);
    Value out_value{};

    if (early_alpha) {
        const Value ras_a0 = (inputs_ & 1) != 0 ? pixel_channel_alpha(0, 0) : g_.ci(0);
        const Value ras_a1 = (inputs_ & 2) != 0 ? pixel_channel_alpha(1, 2) : g_.ci(0);
        for (uint32_t r = 0; r < 4; ++r) {
            reg_[r] = row_i4(4 + r);
        }
        std::array<Value, SL_COMBINER_MAX_STAGES> stage_tex{};
        std::array<Value, SL_COMBINER_MAX_STAGES> stage_bump{};
        std::array<std::array<Value, 4>, SL_COMBINER_MAX_STAGES> stage_reg_a{};
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t au = constant(special_stages + 4 * i + 1);
            const uint32_t misc = constant(special_stages + 4 * i + 2), ind = constant(special_stages + 4 * i + 3);
            const uint32_t map = misc & 255, coord = (misc >> 8) & 7;
            const Value size = g_.to(map < 8 ? coord_dims(coord, map) : unpacked(word(96 + coord)), f32);
            const Value uv = coords(coord);
            const Value fixpoint = g_.to(g_.mul(g_.mul(uv, size), g_.cf(128.0f)), i32);
            const uint32_t lookup = ind & 3, format = (ind >> 2) & 3, bias = (ind >> 4) & 7;
            const uint32_t bump_alpha = (ind >> 7) & 3, mtx = (ind >> 9) & 15;
            Value offset = g_.zero(of(i32, 2));
            bool moved = ((ind >> 13) & 7) != 0 || ((ind >> 16) & 7) != 0 || ((ind >> 19) & 1) != 0;
            if (!variant_.sky_hd && lookup < indirect_count) {
                const Value l = lookups[lookup];
                if (bump_alpha != 0) {
                    const int32_t up = format == 0 ? 0 : 6 - static_cast<int32_t>(format);
                    bump = g_.band(g_.shl(g_.extract(l, bump_alpha - 1), g_.ci(up)), g_.ci(248));
                }
                const uint32_t number = mtx & 3, kind = mtx >> 2;
                if (number != 0 && kind != 3) {
                    moved = true;
                    Value c = g_.shr(l, g_.ci(format == 0 ? 0 : static_cast<int32_t>(format) + 2));
                    const int32_t step = format == 0 ? -128 : 1;
                    c = g_.add(c, g_.construct({g_.ci((bias & 1) != 0 ? step : 0), g_.ci((bias & 2) != 0 ? step : 0),
                                                g_.ci((bias & 4) != 0 ? step : 0)}));
                    const Value row0 = row_i4(18 + 2 * (number - 1)), row1 = row_i4(18 + 2 * (number - 1) + 1);
                    if (kind == 0) {
                        const auto dot = [this, c](Value m) {
                            return g_.add(g_.add(g_.mul(g_.extract(m, 0), g_.extract(c, 0)),
                                                 g_.mul(g_.extract(m, 1), g_.extract(c, 1))),
                                          g_.mul(g_.extract(m, 2), g_.extract(c, 2)));
                        };
                        offset = g_.shr(g_.construct({dot(row0), dot(row1)}), g_.ci(3));
                    } else {
                        offset = g_.shr(g_.mul(fixpoint, g_.extract(c, kind == 1 ? 0 : 1)), g_.ci(8));
                    }
                    const Value w = g_.extract(row0, 3);
                    offset = g_.sel(g_.ge(w, g_.ci(0)), g_.shr(offset, w), g_.shl(offset, g_.neg(w)));
                }
            }
            const Value base = g_.construct(
                {wrapped(g_.extract(fixpoint, 0), (ind >> 13) & 7), wrapped(g_.extract(fixpoint, 1), (ind >> 16) & 7)});
            tevcoord = ((ind >> 19) & 1) != 0 ? g_.add(g_.add(tevcoord, base), offset) : g_.add(base, offset);
            tevcoord = g_.shr(g_.shl(tevcoord, g_.ci(8)), g_.ci(8));

            tex_ = g_.splat(g_.ci(255), 4);
            if (map < 8) {
                if (variant_.smooth_text) {
                    const Value p = g_.sub(g_.div(g_.to(tevcoord, f32), g_.cf(128.0f)), g_.cf(0.5f));
                    last_texel = fixed_texel(map, smooth_sample(map, p));
                } else if (variant_.gradients || moved) {
                    const Value grad = g_.div(size, g_.to(texture_dims(map), f32));
                    last_texel = sample_fixed(map, tevcoord, g_.mul(g_.ddx(uv), grad), g_.mul(g_.ddy(uv), grad));
                } else {
                    last_texel = sample_fixed(map, tevcoord);
                }
                tex_ = swapped(last_texel, (misc >> 28) & 3);
            }
            stage_tex[i] = tex_;
            stage_bump[i] = bump;
            for (uint32_t r = 0; r < 4; ++r) {
                stage_reg_a[i][r] = g_.extract(reg_[r], 3);
            }
            const uint32_t channel = (misc >> 12) & 15;
            const Value ras_a = channel == 4   ? ras_a0
                                : channel == 5 ? ras_a1
                                : channel == 7 ? bump
                                : channel == 8 ? g_.bor(bump, g_.shr(bump, g_.ci(5)))
                                               : g_.ci(0);
            ras_ = g_.splat(ras_a, 4);
            konst_a_ = konst_alpha((misc >> 21) & 31);
            const Value byte = g_.ci(255);
            const Value aa = g_.band(alpha_input(au & 15), byte), ab = g_.band(alpha_input((au >> 4) & 15), byte);
            const Value ac = g_.band(alpha_input((au >> 8) & 15), byte), ad = alpha_input((au >> 12) & 15);
            const uint32_t aop = (au >> 16) & 15;
            Value alpha;
            if (aop >= 8) {
                const bool equal = (aop & 1) != 0;
                alpha = g_.add(ad, g_.sel(equal ? g_.eq(aa, ab) : g_.gt(aa, ab), ac, g_.ci(0)));
            } else {
                alpha = regular(aa, ab, ac, ad, aop, (au >> 20) & 3, (au >> 22) & 3);
            }
            alpha = ((au >> 24) & 1) != 0 ? g_.clamp(alpha, g_.ci(0), g_.ci(255))
                                          : g_.clamp(alpha, g_.ci(-1024), g_.ci(1023));
            alpha_dest = (au >> 25) & 3;
            reg_[alpha_dest] = g_.construct({rgb(reg_[alpha_dest]), alpha});
        }
        const Value final_a = g_.band(g_.extract(reg_[alpha_dest], 3), g_.ci(255));
        if ((alpha_test >> 24) != 0) {
            const Value w = word(5);
            const uint32_t runtime = 0x00FFFF00u;
            const Value first = compares(alpha_test & 7, final_a, g_.cast(field(w, alpha_test, runtime, 8, 255), i32));
            const Value second =
                compares((alpha_test >> 3) & 7, final_a, g_.cast(field(w, alpha_test, runtime, 16, 255), i32));
            Value passes;
            switch ((alpha_test >> 6) & 3) {
            case 0: passes = g_.land(first, second); break;
            case 1: passes = g_.lor(first, second); break;
            case 2: passes = g_.ne(first, second); break;
            default: passes = g_.eq(first, second); break;
            }
            const TestEdge edge = cutouts_ ? test_edge(alpha_test) : TestEdge::none;
            if (edge != TestEdge::none) {
                const Value threshold = test_threshold(edge, alpha_test, w);
                take_share(edge_share(g_.to(final_a, f32), threshold, passes));
            } else {
                g_.discard_if(g_.lnot(passes));
            }
        }
        if ((flags & 2) != 0) {
            Value quant_a = final_a;
            if (output != 0) {
                const Value six = g_.shr(final_a, g_.ci(2));
                quant_a = g_.bor(g_.shl(six, g_.ci(2)), g_.shr(six, g_.ci(4)));
            }
            const Value cutoff_alpha = g_.div(g_.to(quant_a, f32), g_.cf(255.0f));
            const Value cut = g_.lt(cutoff_alpha, fword(4));
            if (cutouts_) {
                const Value threshold = g_.mul(fword(4), g_.cf(255.0f));
                const Value alpha = g_.to(quant_a, f32);
                take_share(edge_share(alpha, threshold, g_.lnot(cut)));
            } else {
                g_.discard_if(cut);
            }
        }
        cover_share();
        // Transparent pixels are now dead; run relief, added lights, and shadows only on surviving pixels.
        read_row_late();

        const Value color0 = rasterized(1, 0), color1 = rasterized(2, 2);
        for (uint32_t r = 0; r < 4; ++r) {
            reg_[r] = row_i4(4 + r);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t cu = constant(special_stages + 4 * i);
            const uint32_t misc = constant(special_stages + 4 * i + 2);
            for (uint32_t r = 0; r < 4; ++r) {
                reg_[r] = g_.construct({rgb(reg_[r]), stage_reg_a[i][r]});
            }
            tex_ = stage_tex[i];
            const uint32_t channel = (misc >> 12) & 15;
            ras_ = channel == 4   ? color0
                   : channel == 5 ? color1
                   : channel == 7 ? g_.splat(stage_bump[i], 4)
                   : channel == 8 ? g_.splat(g_.bor(stage_bump[i], g_.shr(stage_bump[i], g_.ci(5))), 4)
                                  : g_.zero(i4);
            ras_ = swapped(ras_, (misc >> 26) & 3);
            note_rasterized(channel, cu);
            konst_rgb_ = konst_color((misc >> 16) & 31);
            const Value byte = g_.ci(255);
            const Value ca = g_.band(color_input(cu & 15), byte), cb = g_.band(color_input((cu >> 4) & 15), byte);
            const Value cc = g_.band(color_input((cu >> 8) & 15), byte), cd = color_input((cu >> 12) & 15);
            const uint32_t cop = (cu >> 16) & 15;
            Value color;
            if (cop >= 8) {
                const uint32_t mode = (cop - 8) >> 1;
                const bool equal = (cop & 1) != 0;
                Value compare;
                if (mode == 3) {
                    compare = g_.sel(equal ? g_.eq(ca, cb) : g_.gt(ca, cb), cc, g_.zero(i3));
                } else {
                    const Value x = compared(ca, mode), y = compared(cb, mode);
                    compare = g_.sel(equal ? g_.eq(x, y) : g_.gt(x, y), cc, g_.zero(i3));
                }
                color = g_.add(cd, compare);
            } else {
                color = regular(ca, cb, cc, cd, cop, (cu >> 20) & 3, (cu >> 22) & 3);
            }
            color = ((cu >> 24) & 1) != 0 ? g_.clamp(color, g_.ci(0), g_.ci(255))
                                          : g_.clamp(color, g_.ci(-1024), g_.ci(1023));
            color_dest = (cu >> 25) & 3;
            reg_[color_dest] = g_.construct({color, g_.extract(reg_[color_dest], 3)});
        }
        out_value = g_.band(g_.construct({rgb(reg_[color_dest]), final_a}), g_.ci(255));
    } else {
        const Value color0 = rasterized(1, 0), color1 = rasterized(2, 2);

        for (uint32_t r = 0; r < 4; ++r) {
            reg_[r] = row_i4(4 + r);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t cu = constant(special_stages + 4 * i), au = constant(special_stages + 4 * i + 1);
            const uint32_t misc = constant(special_stages + 4 * i + 2), ind = constant(special_stages + 4 * i + 3);

            // The stage's coordinates, offset by its indirect lookup.
            const uint32_t map = misc & 255, coord = (misc >> 8) & 7;
            const Value size = g_.to(map < 8 ? coord_dims(coord, map) : unpacked(word(96 + coord)), f32);
            const Value uv = coords(coord);
            const Value fixpoint = g_.to(g_.mul(g_.mul(uv, size), g_.cf(128.0f)), i32);
            const uint32_t lookup = ind & 3, format = (ind >> 2) & 3, bias = (ind >> 4) & 7;
            const uint32_t bump_alpha = (ind >> 7) & 3, mtx = (ind >> 9) & 15;
            Value offset = g_.zero(of(i32, 2));
            bool moved = ((ind >> 13) & 7) != 0 || ((ind >> 16) & 7) != 0 || ((ind >> 19) & 1) != 0;
            if (!variant_.sky_hd && lookup < indirect_count) {
                const Value l = lookups[lookup];
                if (bump_alpha != 0) {
                    const int32_t up = format == 0 ? 0 : 6 - static_cast<int32_t>(format);
                    bump = g_.band(g_.shl(g_.extract(l, bump_alpha - 1), g_.ci(up)), g_.ci(248));
                }
                const uint32_t number = mtx & 3, kind = mtx >> 2;
                if (number != 0 && kind != 3) {
                    moved = true;
                    Value c = g_.shr(l, g_.ci(format == 0 ? 0 : static_cast<int32_t>(format) + 2));
                    const int32_t step = format == 0 ? -128 : 1;
                    c = g_.add(c, g_.construct({g_.ci((bias & 1) != 0 ? step : 0), g_.ci((bias & 2) != 0 ? step : 0),
                                                g_.ci((bias & 4) != 0 ? step : 0)}));
                    const Value row0 = row_i4(18 + 2 * (number - 1)), row1 = row_i4(18 + 2 * (number - 1) + 1);
                    if (kind == 0) {
                        const auto dot = [this, c](Value m) {
                            return g_.add(g_.add(g_.mul(g_.extract(m, 0), g_.extract(c, 0)),
                                                 g_.mul(g_.extract(m, 1), g_.extract(c, 1))),
                                          g_.mul(g_.extract(m, 2), g_.extract(c, 2)));
                        };
                        offset = g_.shr(g_.construct({dot(row0), dot(row1)}), g_.ci(3));
                    } else {
                        offset = g_.shr(g_.mul(fixpoint, g_.extract(c, kind == 1 ? 0 : 1)), g_.ci(8));
                    }
                    const Value w = g_.extract(row0, 3);
                    offset = g_.sel(g_.ge(w, g_.ci(0)), g_.shr(offset, w), g_.shl(offset, g_.neg(w)));
                    if (variant_.reflects == reflects_opaque || variant_.reflects == reflects_blended) {
                        ripple(offset, uv, size);
                    }
                }
            }
            const Value base = g_.construct(
                {wrapped(g_.extract(fixpoint, 0), (ind >> 13) & 7), wrapped(g_.extract(fixpoint, 1), (ind >> 16) & 7)});
            tevcoord = ((ind >> 19) & 1) != 0 ? g_.add(g_.add(tevcoord, base), offset) : g_.add(base, offset);
            tevcoord = g_.shr(g_.shl(tevcoord, g_.ci(8)), g_.ci(8));

            tex_ = g_.splat(g_.ci(255), 4);
            if (map < 8) {
                // A stage nothing moves samples implicitly, at the level its coordinate's own differences give. A
                // moved one, which an indirect matrix offsets, a wrap wraps or the previous stage's coordinate adds
                // to, samples at its coordinate's level before the move, as does every read in a draw whose bias
                // passes the guard.
                if (variant_.smooth_text) {
                    const Value p = g_.sub(g_.div(g_.to(tevcoord, f32), g_.cf(128.0f)), g_.cf(0.5f));
                    last_texel = fixed_texel(map, smooth_sample(map, p));
                } else if (variant_.gradients || moved) {
                    const Value grad = g_.div(size, g_.to(texture_dims(map), f32));
                    last_texel = sample_fixed(map, tevcoord, g_.mul(g_.ddx(uv), grad), g_.mul(g_.ddy(uv), grad));
                } else {
                    last_texel = sample_fixed(map, tevcoord);
                }
                tex_ = swapped(last_texel, (misc >> 28) & 3);
            }
            const uint32_t channel = (misc >> 12) & 15;
            ras_ = channel == 4   ? color0
                   : channel == 5 ? color1
                   : channel == 7 ? g_.splat(bump, 4)
                   : channel == 8 ? g_.splat(g_.bor(bump, g_.shr(bump, g_.ci(5))), 4)
                                  : g_.zero(i4);
            ras_ = swapped(ras_, (misc >> 26) & 3);
            note_rasterized(channel, cu);
            konst_rgb_ = konst_color((misc >> 16) & 31);
            konst_a_ = konst_alpha((misc >> 21) & 31);

            // Both units read their inputs before either writes; a, b and c take the low 8 bits.
            const Value byte = g_.ci(255);
            const Value ca = g_.band(color_input(cu & 15), byte), cb = g_.band(color_input((cu >> 4) & 15), byte);
            const Value cc = g_.band(color_input((cu >> 8) & 15), byte), cd = color_input((cu >> 12) & 15);
            const Value aa = g_.band(alpha_input(au & 15), byte), ab = g_.band(alpha_input((au >> 4) & 15), byte);
            const Value ac = g_.band(alpha_input((au >> 8) & 15), byte), ad = alpha_input((au >> 12) & 15);

            const uint32_t cop = (cu >> 16) & 15;
            Value color;
            if (cop >= 8) {
                const uint32_t mode = (cop - 8) >> 1;
                const bool equal = (cop & 1) != 0;
                Value compare;
                if (mode == 3) {
                    compare = g_.sel(equal ? g_.eq(ca, cb) : g_.gt(ca, cb), cc, g_.zero(i3));
                } else {
                    const Value x = compared(ca, mode), y = compared(cb, mode);
                    compare = g_.sel(equal ? g_.eq(x, y) : g_.gt(x, y), cc, g_.zero(i3));
                }
                color = g_.add(cd, compare);
            } else {
                color = regular(ca, cb, cc, cd, cop, (cu >> 20) & 3, (cu >> 22) & 3);
            }
            color = ((cu >> 24) & 1) != 0 ? g_.clamp(color, g_.ci(0), g_.ci(255))
                                          : g_.clamp(color, g_.ci(-1024), g_.ci(1023));
            const uint32_t aop = (au >> 16) & 15;
            Value alpha;
            if (aop >= 8) {
                const uint32_t mode = (aop - 8) >> 1;
                const bool equal = (aop & 1) != 0;
                const Value x = mode == 3 ? aa : compared(ca, mode), y = mode == 3 ? ab : compared(cb, mode);
                alpha = g_.add(ad, g_.sel(equal ? g_.eq(x, y) : g_.gt(x, y), ac, g_.ci(0)));
            } else {
                alpha = regular(aa, ab, ac, ad, aop, (au >> 20) & 3, (au >> 22) & 3);
            }
            alpha = ((au >> 24) & 1) != 0 ? g_.clamp(alpha, g_.ci(0), g_.ci(255))
                                          : g_.clamp(alpha, g_.ci(-1024), g_.ci(1023));

            color_dest = (cu >> 25) & 3;
            alpha_dest = (au >> 25) & 3;
            reg_[color_dest] = g_.construct({color, g_.extract(reg_[color_dest], 3)});
            reg_[alpha_dest] = g_.construct({rgb(reg_[alpha_dest]), alpha});
        }

        // The last stage's outputs, in their low 8 bits, through the alpha test.
        out_value = g_.band(g_.construct({rgb(reg_[color_dest]), g_.extract(reg_[alpha_dest], 3)}), g_.ci(255));
        if ((alpha_test >> 24) != 0) {
            const Value w = word(5), a = g_.extract(out_value, 3);
            const uint32_t runtime = 0x00FFFF00u;
            const Value first = compares(alpha_test & 7, a, g_.cast(field(w, alpha_test, runtime, 8, 255), i32));
            const Value second =
                compares((alpha_test >> 3) & 7, a, g_.cast(field(w, alpha_test, runtime, 16, 255), i32));
            Value passes;
            switch ((alpha_test >> 6) & 3) {
            case 0: passes = g_.land(first, second); break;
            case 1: passes = g_.lor(first, second); break;
            case 2: passes = g_.ne(first, second); break;
            default: passes = g_.eq(first, second); break;
            }
            const TestEdge edge = cutouts_ ? test_edge(alpha_test) : TestEdge::none;
            if (edge != TestEdge::none) {
                const Value threshold = test_threshold(edge, alpha_test, w);
                take_share(edge_share(g_.to(a, f32), threshold, passes));
            } else {
                g_.discard_if(g_.lnot(passes));
            }
        }
    }

    // RGBA6's dither.
    const Value fog_word = word(6);
    const uint32_t fog_runtime = (flags & 4) != 0 ? 0x03FF1000u : 0x03000000u;
    // A prelit receiver's shadow and added lights' specular light, under dither and fog.
    Value fogged = specular(prelit(past_clamp(rgb(out_value))));
    if (output == 2) {
        const Value pos = position();
        const Value parity = g_.cast(
            g_.construct({field(fog_word, fog, fog_runtime, 24, 1), field(fog_word, fog, fog_runtime, 25, 1)}), i32);
        const Value at = g_.to(g_.construct({g_.extract(pos, 0), g_.extract(pos, 1)}), i32);
        const Value d = g_.band(g_.add(at, parity), g_.ci(1));
        const Value pattern = g_.abs(g_.sub(g_.mul(g_.extract(d, 1), g_.ci(3)), g_.mul(g_.extract(d, 0), g_.ci(2))));
        fogged = g_.add(g_.sub(fogged, g_.shr(fogged, g_.ci(6))), pattern);
    }

    // The depth in 24 bits, through the depth texture.
    const Value rounded_z = g_.round_even(g_.mul(g_.extract(position(), 2), g_.cf(16777215.0f)));
    Value z = g_.clamp(g_.to(rounded_z, i32), g_.ci(0), g_.ci(16777215));
    const uint32_t depth_texture = constant(special_depth_texture);
    if ((depth_texture & 3) != 0) {
        const uint32_t format = (depth_texture >> 2) & 3;
        const Value tr = g_.extract(last_texel, 0), tg = g_.extract(last_texel, 1);
        const Value tb = g_.extract(last_texel, 2), ta = g_.extract(last_texel, 3);
        Value texel_z = ta;
        if (format == 1) {
            texel_z = g_.add(tr, g_.shl(ta, g_.ci(8)));
        } else if (format == 2) {
            texel_z = g_.add(g_.add(g_.shl(tr, g_.ci(16)), g_.shl(tg, g_.ci(8))), tb);
        }
        texel_z = g_.add(texel_z, g_.cast(g_.band(word(55), g_.cu(0xFFFFFFu)), i32));
        z = g_.band((depth_texture & 3) == 1 ? g_.add(z, texel_z) : texel_z, g_.ci(0xFFFFFF));
    }
    if ((fog & 7) != 0) {
        fogged = apply_fog(fogged, z);
    }

    // RGBA6 keeps each channel's top 6 bits.
    Value quantized = g_.construct({fogged, g_.extract(out_value, 3)});
    if (output != 0) {
        const Value six = g_.shr(quantized, g_.ci(2));
        quantized = g_.bor(g_.shl(six, g_.ci(2)), g_.shr(six, g_.ci(4)));
    }
    if (!early_alpha) {
        if ((flags & 2) != 0) {
            const Value cutoff_alpha = g_.div(g_.to(g_.extract(quantized, 3), f32), g_.cf(255.0f));
            const Value cut = g_.lt(cutoff_alpha, fword(4));
            if (cutouts_) {
                const Value threshold = g_.mul(fword(4), g_.cf(255.0f));
                const Value alpha = g_.to(g_.extract(quantized, 3), f32);
                take_share(edge_share(alpha, threshold, g_.lnot(cut)));
            } else {
                g_.discard_if(cut);
            }
        }
        cover_share();
    }

    // The write, and the constant alpha.
    Value written = quantized;
    switch ((fog >> 13) & 3) {
    case 1: written = g_.zero(i4); break;
    case 2: written = g_.splat(g_.ci(255), 4); break;
    case 3: written = g_.sub(g_.splat(g_.ci(255), 4), quantized); break;
    default: break;
    }
    const Value result = g_.div(g_.to(written, f32), g_.cf(255.0f));
    std::array<Value, 4> out{g_.extract(result, 0), g_.extract(result, 1), g_.extract(result, 2),
                             g_.extract(result, 3)};
    {
        // Off where the material fixes it off: the select folds away, and with it the rest.
        const Value on = field(fog_word, fog, fog_runtime, 12, 1);
        const Value a = g_.cast(field(fog_word, fog, fog_runtime, 16, 255), i32);
        const Value shown = output != 0 ? g_.bor(g_.shl(g_.shr(a, g_.ci(2)), g_.ci(2)), g_.shr(a, g_.ci(6))) : a;
        out[3] = g_.sel(g_.ne(on, g_.cu(0)), g_.div(g_.to(shown, f32), g_.cf(255.0f)), out[3]);
    }
    // The depth written where the material writes it, in 24 bits; the fragment's own where it does not.
    const bool writes_depth = variant_.combiner == combiner_writes_depth;
    finish(g_.construct(out), writes_depth ? g_.div(g_.to(z, f32), g_.cf(16777215.0f)) : g_.extract(position(), 2));
}

void FragmentLowering::read_reflection() {
    reflect_eye_ = eye_from_clip(reflect_eye_row);
    reflect_face_ = face_normal(g_, reflect_eye_);
    // Characters and curved objects lit by the game carry smooth vertex normals: use them for reflections so curved
    // armor and panels reflect smoothly instead of faceting per triangle, falling back to the face normal if zero.
    if ((variant_.vertex_inputs & 0x400) != 0 && lights_channels(special_)) {
        F3 smooth{};
        if (lighting_) {
            smooth = lighting_->eye_normal;
        } else {
            const Value n = g_.varying(14, of(f32, 3), Interpolation::smooth);
            for (uint32_t k = 0; k < 3; ++k) {
                smooth[k] = g_.extract(n, k);
            }
        }
        Value len2 = g_.mul(smooth[0], smooth[0]);
        Value toward = g_.mul(smooth[0], reflect_eye_[0]);
        for (uint32_t k = 1; k < 3; ++k) {
            len2 = g_.add(len2, g_.mul(smooth[k], smooth[k]));
            toward = g_.add(toward, g_.mul(smooth[k], reflect_eye_[k]));
        }
        const Value ok = g_.gt(len2, g_.cf(1e-20f));
        const Value scale = g_.mul(g_.rsqrt(g_.max(len2, g_.cf(1e-20f))),
                                   g_.sel(g_.gt(toward, g_.cf(0.0f)), g_.cf(-1.0f), g_.cf(1.0f)));
        for (uint32_t k = 0; k < 3; ++k) {
            reflect_face_[k] = g_.sel(ok, g_.mul(smooth[k], scale), reflect_face_[k]);
        }
    }
    if (variant_.reflect_rough == 0) {
        // Scrolled/animated liquid surfaces without an indirect stage derive subtle reflection ripple and specular
        // micro-normal tilt directly from their own scrolling/animated texture relief, while indirect-warped water
        // derives its tilt from ripple() and flat glass mirrors (high 16 bits of reflect_shine_word == 0) stay flat.
        // The half-res surface pass keeps reflect_face_ unperturbed so screen-space and raytraced reflection rays
        // match planar reflections with zero synthetic directional wave bands.
        if (variant_.reflects != reflects_surface && !variant_.particles && constant(special_indirect_count) == 0) {
            bool found = false;
            const F3 detailed = relief(reflect_face_, reflect_eye_, found);
            if (found) {
                const Value high = g_.shr(word(reflect_shine_word), g_.cu(16));
                const Value units = g_.to(high, f32);
                const Value water_flag = g_.mul(units, g_.cf(1.0f / 65535.0f));
                const Value share = g_.mul(water_flag, g_.cf(0.20f));
                F3 normal{};
                for (uint32_t k = 0; k < 3; ++k) {
                    const Value tilt = g_.sub(detailed[k], reflect_face_[k]);
                    const Value part = g_.mul(tilt, share);
                    normal[k] = g_.add(reflect_face_[k], part);
                }
                Value length = g_.mul(normal[0], normal[0]);
                for (uint32_t k = 1; k < 3; ++k) {
                    const Value square = g_.mul(normal[k], normal[k]);
                    length = g_.add(length, square);
                }
                const Value floor = g_.cf(1e-20f);
                const Value most = g_.max(length, floor);
                const Value scale = g_.rsqrt(most);
                F3 unit{};
                for (uint32_t k = 0; k < 3; ++k) {
                    unit[k] = g_.mul(normal[k], scale);
                    reflect_tilt_[k] = g_.sub(unit[k], reflect_face_[k]);
                }
                Value change = g_.cf(0.0f);
                for (uint32_t k = 0; k < 3; ++k) {
                    const Value dx = g_.ddx(unit[k]);
                    const Value dy = g_.ddy(unit[k]);
                    const Value x2 = g_.mul(dx, dx);
                    const Value y2 = g_.mul(dy, dy);
                    change = g_.add(change, x2);
                    change = g_.add(change, y2);
                }
                const Value variance = g_.mul(change, g_.cf(2.0f * relief_pixel_variance));
                reflect_widening_ = g_.min(variance, g_.cf(relief_widest));
                reflect_relieved_ = true;
            }
        }
        return;
    }
    if (!reflect_reliefs(special_, variant_)) {
        return;
    }
    // One builder call a statement where two would be arguments of a third, as in read_prelit.
    F3 smooth = reflect_face_, detailed = reflect_face_;
    if (relieved_) {
        smooth = relief_smooth_;
        detailed = relief_detailed_;
    } else {
        detailed = relief(reflect_face_, reflect_eye_, reflect_relieved_);
    }
    reflect_relieved_ = reflect_relieved_ || relieved_;
    if (!reflect_relieved_) {
        return;
    }
    // The reflection's normal, the face's tilted by a share of the relief's tilt, as a unit; its tilt from the
    // face.
    const Value share = g_.cf(reflect_relief_share);
    F3 normal{};
    for (uint32_t k = 0; k < 3; ++k) {
        const Value tilt = g_.sub(detailed[k], smooth[k]);
        const Value part = g_.mul(tilt, share);
        normal[k] = g_.add(reflect_face_[k], part);
    }
    Value length = g_.mul(normal[0], normal[0]);
    for (uint32_t k = 1; k < 3; ++k) {
        const Value square = g_.mul(normal[k], normal[k]);
        length = g_.add(length, square);
    }
    const Value floor = g_.cf(1e-20f);
    const Value most = g_.max(length, floor);
    const Value scale = g_.rsqrt(most);
    for (uint32_t k = 0; k < 3; ++k) {
        const Value unit = g_.mul(normal[k], scale);
        reflect_tilt_[k] = g_.sub(unit, reflect_face_[k]);
    }
    // The relief's change across the pixel, its whole normal's differences, as the variance it widens by.
    Value change = g_.cf(0.0f);
    for (uint32_t k = 0; k < 3; ++k) {
        const Value dx = g_.ddx(detailed[k]);
        const Value dy = g_.ddy(detailed[k]);
        const Value x2 = g_.mul(dx, dx);
        const Value y2 = g_.mul(dy, dy);
        change = g_.add(change, x2);
        change = g_.add(change, y2);
    }
    // Scale by 0.25 (0.5^2) in the half-res surface pass so ddx/ddy roughness widening matches full-res
    // reflected().
    const float var_scale =
        variant_.reflects == reflects_surface ? 0.5f * relief_pixel_variance : 2.0f * relief_pixel_variance;
    const Value variance = g_.mul(change, g_.cf(var_scale));
    reflect_widening_ = g_.min(variance, g_.cf(relief_widest));
}

void FragmentLowering::ripple(Value offset, Value uv, Value size) {
    const Value offset_f = g_.to(offset, f32);
    const Value scaled_size = g_.mul(size, g_.cf(128.0f));
    const Value shift = g_.div(offset_f, scaled_size);
    const Value dx = g_.ddx(uv);
    const Value dy = g_.ddy(uv);
    const Value a = g_.extract(dx, 0), b = g_.extract(dy, 0), c = g_.extract(dx, 1), d = g_.extract(dy, 1);
    const Value s = g_.extract(shift, 0), t = g_.extract(shift, 1);
    // The coordinates' differences' inverse; none where they do not change across the pixel.
    const Value ad = g_.mul(a, d);
    const Value bc = g_.mul(b, c);
    const Value det = g_.sub(ad, bc);
    const Value abs_det = g_.abs(det);
    const Value has_det = g_.gt(abs_det, g_.cf(1e-20f));
    const Value rcp_det = g_.div(g_.cf(1.0f), det);
    const Value inverse = g_.sel(has_det, rcp_det, g_.cf(0.0f));
    const Value ds = g_.mul(d, s);
    const Value bt = g_.mul(b, t);
    const Value sub_x = g_.sub(ds, bt);
    const Value rx = g_.mul(sub_x, inverse);
    const Value at = g_.mul(a, t);
    const Value cs = g_.mul(c, s);
    const Value sub_y = g_.sub(at, cs);
    const Value ry = g_.mul(sub_y, inverse);
    ripple_ = g_.construct({rx, ry});
    const Value drx_x = g_.ddx(rx);
    const Value drx_y = g_.ddy(rx);
    const Value dry_x = g_.ddx(ry);
    const Value dry_y = g_.ddy(ry);
    const Value vx2 = g_.mul(drx_x, drx_x);
    const Value vy2 = g_.mul(drx_y, drx_y);
    const Value wx2 = g_.mul(dry_x, dry_x);
    const Value wy2 = g_.mul(dry_y, dry_y);
    const Value sum_x = g_.add(vx2, vy2);
    const Value sum_y = g_.add(wx2, wy2);
    ripple_var_ = g_.add(sum_x, sum_y);
    has_ripple_ = true;
}

Value FragmentLowering::on_plane(Value plane) {
    const auto dot3 = [this](const F3& a, const F3& b) {
        return g_.add(g_.add(g_.mul(a[0], b[0]), g_.mul(a[1], b[1])), g_.mul(a[2], b[2]));
    };
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    // smoothstep(lo, hi, x): t² (3 - 2t) of t = (x - lo) / (hi - lo) clamped, 0 to 1 and both exact at its ends.
    const auto smooth = [&](Value x, float lo, float hi) {
        const Value t = g_.clamp(g_.mul(g_.sub(x, g_.cf(lo)), g_.cf(1.0f / (hi - lo))), zero, one);
        return g_.mul(g_.mul(t, t), g_.sub(g_.cf(3.0f), g_.mul(t, g_.cf(2.0f))));
    };
    const F3& eye = reflect_eye_;
    const F3 plane_normal{g_.extract(plane, 0), g_.extract(plane, 1), g_.extract(plane, 2)};
    const Value distance = g_.sqrt(dot3(eye, eye));
    // On the plane wholly within 1 % of its eye distance, facing as it does at a cosine of 0.9 or more, so a wall
    // where it meets the floor reads the screen as the rest of it does; not at all past 2 % or under 0.85, a
    // smoothstep between, so that no fragment turns from the mirror to the march at a hair's move of the camera. A
    // block with no plane has one no point is on.
    const Value off = g_.div(g_.abs(g_.add(dot3(plane_normal, eye), g_.extract(plane, 3))),
                             g_.max(g_.mul(distance, g_.cf(0.012f)), g_.cf(0.08f)));
    const Value near = g_.sub(one, smooth(off, 1.0f, 2.0f));
    const Value facing = smooth(dot3(plane_normal, reflect_face_), 0.85f, 0.9f);
    const Value weight = g_.extract(g_.cast(g_.uniform_load(0, g_.cu(reflect_trace_row)), f32), 2);
    return g_.mul(g_.mul(near, facing), weight);
}

Value FragmentLowering::reflected(Value color) {
    const auto row = [this](uint32_t r) { return g_.cast(g_.uniform_load(0, g_.cu(r)), f32); };
    const auto dot3 = [this](const F3& a, const F3& b) {
        return g_.add(g_.add(g_.mul(a[0], b[0]), g_.mul(a[1], b[1])), g_.mul(a[2], b[2]));
    };
    const F3& eye = reflect_eye_;
    const Value plane = row(reflect_plane_row), mirror = row(reflect_mirror_row);
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const F3 plane_normal{g_.extract(plane, 0), g_.extract(plane, 1), g_.extract(plane, 2)};
    const Value np = dot3(plane_normal, eye);
    const Value distance = g_.sqrt(dot3(eye, eye));
    const Value inverse_distance = g_.div(one, g_.max(distance, g_.cf(1e-6f)));
    // The mirror's share, a, and the march's, 1 - a, of what is read and of the terms it is weighed by: each the
    // one alone where a is 1 or 0, bit for bit.
    const Value on = on_plane(plane), off = g_.sub(one, on);
    const auto mix = [&](Value mirror_term, Value march_term) {
        return g_.add(g_.mul(on, mirror_term), g_.mul(off, march_term));
    };
    // Karis's analytic environment BRDF at the surface's roughness, of f0 at the angle to the normal: the plane's
    // on it, the draw's own off it, both from the draw's block (reflect_shine_word, DrawClass::f0 and
    // reflective_roughness). Its terms at roughness r are r (-1, -0.0275, -0.572, 0.022) + (1, 0.0425, 1.04,
    // -0.04); at 0, the sharp surface's (ShaderVariant::reflect_rough), as they always were. A rough one's normal
    // takes its relief's tilt (read_reflection), and its roughness the relief's widening, GGX alpha squared, r^4,
    // plus it.
    const bool rough = variant_.reflect_rough != 0;
    Value facing = mix(g_.neg(np), g_.neg(dot3(reflect_face_, eye)));
    if (reflect_relieved_) {
        const Value tilted = dot3(reflect_tilt_, eye);
        facing = g_.sub(facing, tilted);
    }
    const Value nv = g_.clamp(g_.mul(facing, inverse_distance), zero, one);
    // Fast polynomial sRGB <-> linear radiance (matching effects_bounce / effects_vibrancy, ~3x faster than pow).
    const auto to_linear = [&](Value x) {
        const Value c = g_.clamp(x, zero, one);
        return g_.mul(
            c, g_.add(g_.mul(c, g_.add(g_.mul(c, g_.cf(0.305306011f)), g_.cf(0.682171111f))), g_.cf(0.012522878f)));
    };
    const auto to_srgb = [&](Value y) {
        const Value lin = g_.max(y, zero);
        const Value s1 = g_.sqrt(lin);
        const Value s2 = g_.sqrt(s1);
        const Value poly = g_.sub(g_.add(g_.mul(s1, g_.cf(0.79914425f)), g_.mul(s2, g_.cf(0.32770534f))),
                                  g_.add(g_.mul(lin, g_.cf(0.04363116f)), g_.cf(0.08341812f)));
        return g_.clamp(g_.sel(g_.le(lin, g_.cf(0.0031308f)), g_.mul(lin, g_.cf(12.92f)), poly), zero, one);
    };
    std::array<Value, 3> base_lin_rgb{};
    for (uint32_t k = 0; k < 3; ++k) {
        base_lin_rgb[k] = to_linear(g_.extract(color, k));
    }
    const Value shine = word(reflect_shine_word);
    const Value shine_lo = g_.band(shine, g_.cu(65535));
    const Value shine_lo_f = g_.to(shine_lo, f32);
    const Value own_f0 = g_.mul(shine_lo_f, g_.cf(1.0f / 65535.0f));
    Value is_water = zero;
    Value liquid_warmth = zero;
    Value cool_w = zero;
    if (!rough) {
        const Value shine_hi = g_.shr(shine, g_.cu(16));
        const Value water_on = g_.gt(shine_hi, g_.cu(0));
        is_water = g_.sel(water_on, one, zero);
        const Value r_lin = base_lin_rgb[0], g_lin = base_lin_rgb[1], b_lin = base_lin_rgb[2];
        const Value gb_max = g_.max(g_lin, b_lin);
        const Value r_diff = g_.sub(r_lin, gb_max);
        const Value r_den = g_.max(r_lin, g_.cf(0.05f));
        const Value warm_ratio = g_.div(r_diff, r_den);
        const Value warm_off = g_.sub(warm_ratio, g_.cf(0.16f));
        const Value warm_scaled = g_.mul(warm_off, g_.cf(1.0f / 0.30f));
        const Value warm_t = g_.clamp(warm_scaled, zero, one);
        const Value warm_t2 = g_.mul(warm_t, warm_t);
        const Value warm_2t = g_.mul(warm_t, g_.cf(2.0f));
        const Value warm_3_2t = g_.sub(g_.cf(3.0f), warm_2t);
        const Value warm_s = g_.mul(warm_t2, warm_3_2t);
        liquid_warmth = g_.mul(warm_s, is_water);
        const Value cool_part = g_.sub(one, liquid_warmth);
        cool_w = g_.mul(cool_part, is_water);
    }
    const Value mirror_f0 = g_.extract(mirror, 3);
    const Value base_f0 = mix(mirror_f0, own_f0);
    const Value water_f0 = !rough ? g_.mul(cool_w, g_.cf(0.055f)) : zero;
    const Value f0 = !rough ? g_.max(base_f0, water_f0) : base_f0;
    Value scale, bias, roughness = zero;
    if (!rough) {
        const Value a004 = g_.add(g_.min(one, g_.exp2(g_.mul(nv, g_.cf(-9.28f)))), g_.cf(0.0425f));
        scale = g_.sub(g_.cf(1.04f), g_.mul(a004, g_.cf(1.04f)));
        bias = g_.sub(g_.mul(a004, g_.cf(1.04f)), g_.cf(0.04f));
    } else {
        // One builder call a statement where two would be arguments of a third, as in read_prelit.
        const Value high = g_.shr(shine, g_.cu(16));
        const Value units = g_.to(high, f32);
        roughness = g_.mul(units, g_.cf(1.0f / 65535.0f));
        if (reflect_relieved_) {
            const Value squared = g_.mul(roughness, roughness);
            const Value alpha2 = g_.mul(squared, squared);
            const Value widened = g_.add(alpha2, reflect_widening_);
            const Value alpha = g_.sqrt(widened);
            roughness = g_.min(g_.sqrt(alpha), one);
        }
        const Value x = g_.sub(one, roughness);
        const Value x2 = g_.mul(x, x);
        const Value toward = g_.mul(nv, g_.cf(-9.28f));
        const Value grazing = g_.exp2(toward);
        const Value least = g_.min(x2, grazing);
        const Value times = g_.mul(least, x);
        const Value lean = g_.mul(roughness, g_.cf(-0.0275f));
        const Value lean_bias = g_.add(lean, g_.cf(0.0425f));
        const Value a004 = g_.add(times, lean_bias);
        const Value a104 = g_.mul(a004, g_.cf(1.04f));
        const Value fall = g_.mul(roughness, g_.cf(-0.572f));
        const Value top = g_.add(fall, g_.cf(1.04f));
        scale = g_.sub(top, a104);
        const Value rise = g_.mul(roughness, g_.cf(0.022f));
        const Value low = g_.sub(rise, g_.cf(0.04f));
        bias = g_.add(a104, low);
    }
    // Each draw gives its strength of that share, the share its own data gives it, a polished level one its polish
    // of it (DrawClass::strength). Metallic surfaces with their own RGB Fresnel (DrawClass::shine) use per-channel
    // metallic f0 with Turquin (2019) analytic multi-scattering GGX energy compensation so rough metals and brushed
    // surfaces preserve physical specular bounce instead of losing energy as roughness increases.
    const Value strength = fword(reflect_strength_word);
    const bool metallic = lighting_ && lighting_->has_shine_f0();
    const Value ess = rough ? g_.clamp(g_.add(scale, bias), g_.cf(0.05f), one) : one;
    const Value ems = g_.sub(one, ess);
    F3 fresnel_rgb{};
    for (uint32_t k = 0; k < 3; ++k) {
        const Value fk = metallic ? g_.max(f0, lighting_->shine_f0()[k]) : f0;
        const Value ms_comp = rough ? g_.add(one, g_.mul(g_.mul(fk, ems), g_.cf(0.85f))) : one;
        const Value single = g_.clamp(g_.add(g_.mul(fk, scale), bias), zero, one);
        fresnel_rgb[k] = g_.mul(g_.clamp(g_.mul(single, ms_comp), zero, one), strength);
    }
    const Value fresnel = g_.max(fresnel_rgb[0], g_.max(fresnel_rgb[1], fresnel_rgb[2]));
    // The mirror at the pixel over the main target's size; a rough surface's blurred, at its roughness squared
    // times the mirror's levels (pso-rewritten's planarSample), at most the roughest step's, the last level made
    // (reflect_levels_made).
    // Moved by its ripple (ripple()) and by its relief's tilt, twice it across the screen as pso-rewritten moves
    // its mirror, along the eye's right and along its way to the point, by at most a 64th of the target each way.
    std::array<Value, 2> relief_move{};
    if (reflect_relieved_) {
        const Value near = g_.min(one, g_.div(g_.cf(reflect_relief_near), g_.max(distance, one)));
        const Value move = g_.mul(near, g_.cf(reflect_relief_move));
        relief_move[0] = g_.mul(reflect_tilt_[0], move);
        const Value along = g_.mul(dot3(reflect_tilt_, eye), inverse_distance);
        relief_move[1] = g_.neg(g_.mul(along, move));
    }
    const Value frag = g_.frag_coord();
    std::array<Value, 2> base_place{};
    std::array<Value, 2> mirror_place{};
    const float max_shift = 1.0f / 64.0f;
    for (uint32_t k = 0; k < 2; ++k) {
        const Value per_pixel = g_.extract(mirror, k);
        base_place[k] = g_.mul(g_.extract(frag, k), per_pixel);
        mirror_place[k] = base_place[k];
        if (has_ripple_ || reflect_relieved_) {
            Value moved = has_ripple_ ? g_.mul(g_.extract(ripple_, k), per_pixel) : relief_move[k];
            if (has_ripple_ && reflect_relieved_) {
                moved = g_.add(moved, relief_move[k]);
            }
            mirror_place[k] = g_.clamp(g_.add(mirror_place[k], g_.clamp(moved, g_.cf(-max_shift), g_.cf(max_shift))),
                                       zero, one);
        }
    }
    const Value base_at = g_.construct({base_place[0], base_place[1]});
    const Value mirror_at =
        has_ripple_ || reflect_relieved_ ? g_.construct({mirror_place[0], mirror_place[1]}) : base_at;
    const Value blur = rough ? g_.min(roughness, g_.cf(reflect_roughness[reflect_rough_steps - 1])) : zero;
    const Value blur2 = rough ? g_.mul(blur, blur) : zero;
    const Value mirror_level = rough ? g_.mul(blur2, g_.extract(row(reflect_trace_row), 3)) : zero;
    const Value mirrored = g_.sample_level(reflect_texture_slot, mirror_at, mirror_level);

    // Off the plane, what the reflected ray met in the scene (effects_reflect.frag / effects_reflect_rays.frag):
    // its linear radiance times its share, then the share. Sample at base_at on the half-res reflection target so
    // ripple displacement never drags empty or neighboring wall/corner pixels across water edges.
    const Value march_level = rough ? g_.mul(blur2, g_.extract(row(reflect_trace_row), 1)) : zero;
    const Value march_at = base_at;
    const Value marched = g_.sample_level(march_result_slot, march_at, march_level);
    const Value seen_share = g_.extract(marched, 3);
    // Recover rough mip edge coverage eroded by box-filtering empty (0,0,0,0) non-reflective neighbors.
    const Value edge_share =
        rough ? g_.min(g_.mul(seen_share, g_.add(one, g_.mul(blur2, g_.cf(0.85f)))), one) : seen_share;
    const Value screen_share = g_.mul(g_.extract(row(reflect_trace_row), 0), edge_share);
    const Value unshare = g_.div(one, g_.max(seen_share, g_.cf(1e-6f)));

    // What is reflected covers the mirror's share and what the march met of the rest; of it, the mirror's part.
    const Value cover = mix(one, screen_share);
    const Value mirror_part = g_.div(on, g_.max(cover, g_.cf(1e-6f)));
    const Value march_part = g_.sub(one, mirror_part);
    Value mirror_weight = g_.mul(g_.extract(mirror, 2), cover);
    if (relieved_) {
        mirror_weight = g_.mul(mirror_weight, g_.clamp(relief_cavity_, g_.cf(0.55f), one));
    }
    const Value share = g_.clamp(g_.mul(fresnel, mirror_weight), zero, one);
    F3 share_rgb{};
    for (uint32_t k = 0; k < 3; ++k) {
        share_rgb[k] = g_.clamp(g_.mul(fresnel_rgb[k], mirror_weight), zero, one);
    }
    std::array<Value, 3> m{};
    for (uint32_t k = 0; k < 3; ++k) {
        const Value mirror_lin = to_linear(g_.extract(mirrored, k));
        const Value march_lin = g_.mul(g_.extract(marched, k), unshare);
        m[k] = g_.add(g_.mul(mirror_part, mirror_lin), g_.mul(march_part, march_lin));
    }
    std::array<Value, 3> liquid_add{zero, zero, zero};
    Value water_glint_scalar = zero;
    const bool key_glint = !rough && (has_prelit_ || (lighting_ && lighting_->has_key_specular()));
    if (!rough) {
        // Subtle grazing Beer-Lambert optical absorption on cool clear water (untouched straight down, rich
        // teal/emerald depth at grazing angles) and gentle hue-preserving vibrancy, with zero synthetic directional
        // waves.
        const Value nv_clamped = g_.max(nv, g_.cf(0.30f));
        const Value inv_nv = g_.div(one, nv_clamped);
        const Value raw_path = g_.sub(inv_nv, one);
        const Value opt_path = g_.clamp(raw_path, zero, g_.cf(2.0f));
        static constexpr float absorb_sigma[3] = {0.36f, 0.10f, 0.04f};
        for (uint32_t k = 0; k < 3; ++k) {
            const Value neg_p = g_.mul(opt_path, g_.cf(-absorb_sigma[k]));
            const Value exp_p = g_.exp2(neg_p);
            const Value beer = g_.max(exp_p, g_.cf(0.68f));
            const Value beer_m1 = g_.sub(beer, one);
            const Value beer_w = g_.mul(beer_m1, cool_w);
            const Value depth_k = g_.add(one, beer_w);
            base_lin_rgb[k] = g_.mul(base_lin_rgb[k], depth_k);
        }
        const Value lr = g_.mul(base_lin_rgb[0], g_.cf(0.2126f));
        const Value lg = g_.mul(base_lin_rgb[1], g_.cf(0.7152f));
        const Value lb = g_.mul(base_lin_rgb[2], g_.cf(0.0722f));
        const Value lrg = g_.add(lr, lg);
        const Value luma = g_.add(lrg, lb);
        const Value sat_boost = g_.mul(is_water, g_.cf(0.16f));
        for (uint32_t k = 0; k < 3; ++k) {
            const Value diff_l = g_.sub(base_lin_rgb[k], luma);
            const Value add_l = g_.mul(diff_l, sat_boost);
            const Value enriched = g_.add(base_lin_rgb[k], add_l);
            base_lin_rgb[k] = g_.max(enriched, zero);
        }
        // Subtle incandescent glow along actual bright magma veins on molten liquids.
        const Value magma_luma = g_.mul(luma, liquid_warmth);
        const Value magma_amt = g_.mul(magma_luma, g_.cf(0.14f));
        static constexpr float magma_rgb[3] = {1.00f, 0.44f, 0.08f};
        for (uint32_t k = 0; k < 3; ++k) {
            liquid_add[k] = g_.mul(magma_amt, g_.cf(magma_rgb[k]));
        }

        if (key_glint) {
            // Micro-normal tilt and Toksvig variance driven strictly by the game's own indirect wave displacement
            // (ripple_) and/or its scrolling liquid texture relief (reflect_tilt_).
            F3 tilt = reflect_relieved_ ? reflect_tilt_ : F3{zero, zero, zero};
            Value water_var = reflect_relieved_ ? reflect_widening_ : zero;
            if (has_ripple_) {
                const Value du_s = g_.sub(mirror_place[0], base_place[0]);
                const Value dv_s = g_.sub(mirror_place[1], base_place[1]);
                const Value imp_x = g_.mul(du_s, g_.cf(-3.5f));
                const Value imp_y = g_.mul(dv_s, g_.cf(3.5f));
                const F3 imp{imp_x, imp_y, zero};
                const Value proj = dot3(imp, reflect_face_);
                for (uint32_t k = 0; k < 3; ++k) {
                    const Value along = g_.mul(reflect_face_[k], proj);
                    const Value perp = g_.sub(imp[k], along);
                    const Value gated = g_.mul(perp, is_water);
                    tilt[k] = g_.add(tilt[k], gated);
                }
                const Value mx = g_.extract(mirror, 0);
                const Value my = g_.extract(mirror, 1);
                const Value mx2 = g_.mul(mx, mx);
                const Value my2 = g_.mul(my, my);
                const Value px_area = g_.add(mx2, my2);
                const Value r_var = g_.mul(ripple_var_, px_area);
                const Value scaled_var = g_.mul(r_var, g_.cf(6.0f));
                const Value sum_var = g_.add(water_var, scaled_var);
                water_var = g_.min(sum_var, g_.cf(0.18f));
            }
            F3 n_raw{};
            for (uint32_t k = 0; k < 3; ++k) {
                const Value scaled_t = g_.mul(tilt[k], g_.cf(1.8f));
                n_raw[k] = g_.add(reflect_face_[k], scaled_t);
            }
            const Value nr_len2 = dot3(n_raw, n_raw);
            const Value nr_max = g_.max(nr_len2, g_.cf(1e-20f));
            const Value nr_inv = g_.rsqrt(nr_max);
            const F3 n_wave{g_.mul(n_raw[0], nr_inv), g_.mul(n_raw[1], nr_inv), g_.mul(n_raw[2], nr_inv)};
            const Value vx = g_.neg(g_.mul(eye[0], inverse_distance));
            const Value vy = g_.neg(g_.mul(eye[1], inverse_distance));
            const Value vz = g_.neg(g_.mul(eye[2], inverse_distance));
            const F3 v_eye{vx, vy, vz};
            const Value kr = has_prelit_ ? prelit_key_ : lighting_->key_row();
            const F3 l_dir{g_.extract(kr, 0), g_.extract(kr, 1), g_.extract(kr, 2)};
            const Value l_len2 = dot3(l_dir, l_dir);
            const Value l_share = g_.extract(kr, 3);
            const Value has_dir = g_.gt(l_len2, g_.cf(0.25f));
            const Value has_share = g_.gt(l_share, zero);
            const Value has_k = g_.land(has_dir, has_share);
            const Value raw_vis = has_prelit_ ? prelit_seen_ : lighting_->key_vis();
            const Value key_vis = g_.sel(has_k, raw_vis, zero);
            const F3 h_sum{g_.add(l_dir[0], v_eye[0]), g_.add(l_dir[1], v_eye[1]), g_.add(l_dir[2], v_eye[2])};
            const Value h_len2 = dot3(h_sum, h_sum);
            const Value h_max = g_.max(h_len2, g_.cf(1e-20f));
            const Value h_inv = g_.rsqrt(h_max);
            const F3 h_dir{g_.mul(h_sum[0], h_inv), g_.mul(h_sum[1], h_inv), g_.mul(h_sum[2], h_inv)};
            const Value raw_ndh = dot3(n_wave, h_dir);
            const Value ndh = g_.clamp(raw_ndh, zero, one);
            const Value raw_ndl = dot3(n_wave, l_dir);
            const Value ndl = g_.clamp(raw_ndl, zero, one);
            const Value raw_vdh = dot3(v_eye, h_dir);
            const Value vdh = g_.clamp(raw_vdh, zero, one);
            const Value ndh2 = g_.mul(ndh, ndh);
            const Value var1 = g_.mul(water_var, g_.cf(2.5f));
            const Value sum1 = g_.add(g_.cf(0.0004f), var1);
            const Value a1_2 = g_.min(sum1, g_.cf(0.12f));
            const Value a1_m1 = g_.sub(a1_2, one);
            const Value d1_t = g_.mul(ndh2, a1_m1);
            const Value d1_den = g_.add(d1_t, one);
            const Value d1_den2 = g_.mul(d1_den, d1_den);
            const Value d1_safe = g_.max(d1_den2, g_.cf(1e-7f));
            const Value d1_num = g_.mul(a1_2, g_.cf(0.00065f));
            const Value d1_div = g_.div(d1_num, d1_safe);
            const Value d1 = g_.min(d1_div, g_.cf(0.50f));
            const Value var2 = g_.mul(water_var, g_.cf(3.2f));
            const Value sum2 = g_.add(g_.cf(0.012f), var2);
            const Value a2_2 = g_.min(sum2, g_.cf(0.28f));
            const Value a2_m1 = g_.sub(a2_2, one);
            const Value d2_t = g_.mul(ndh2, a2_m1);
            const Value d2_den = g_.add(d2_t, one);
            const Value d2_den2 = g_.mul(d2_den, d2_den);
            const Value d2_safe = g_.max(d2_den2, g_.cf(1e-6f));
            const Value d2_num = g_.mul(a2_2, g_.cf(0.0020f));
            const Value d2_div = g_.div(d2_num, d2_safe);
            const Value d2 = g_.min(d2_div, g_.cf(0.06f));
            const Value omv = g_.sub(one, vdh);
            const Value omv2 = g_.mul(omv, omv);
            const Value omv4 = g_.mul(omv2, omv2);
            const Value omv5 = g_.mul(omv4, omv);
            const Value f_s = g_.mul(g_.cf(0.98f), omv5);
            const Value f_h = g_.add(g_.cf(0.02f), f_s);
            const Value f_mix = g_.add(g_.cf(0.25f), g_.mul(g_.cf(0.75f), f_h));
            const Value ndl_scaled = g_.mul(ndl, g_.cf(1.0f / 0.18f));
            const Value ndl_t = g_.clamp(ndl_scaled, zero, one);
            const Value ndl_t2 = g_.mul(ndl_t, ndl_t);
            const Value ndl_2t = g_.mul(ndl_t, g_.cf(2.0f));
            const Value ndl_3_2t = g_.sub(g_.cf(3.0f), ndl_2t);
            const Value ndl_s = g_.mul(ndl_t2, ndl_3_2t);
            const Value d_tot = g_.add(d1, d2);
            const Value vis_gate = g_.mul(key_vis, is_water);
            const Value ndl_vis = g_.mul(ndl_s, vis_gate);
            const Value f_vis = g_.mul(f_mix, ndl_vis);
            water_glint_scalar = g_.mul(d_tot, f_vis);
        }
    }
    const bool added_glint = variant_.reflects != reflects_none && !rough && lighting_ && lighting_->has_added_lights();
    const bool surface_glint = added_glint || key_glint;
    F3 glint{zero, zero, zero};
    Value glint_max = zero;
    if (surface_glint) {
        static constexpr float sun_tint[3] = {1.00f, 0.97f, 0.91f};
        static constexpr float lava_tint[3] = {1.00f, 0.62f, 0.24f};
        for (uint32_t k = 0; k < 3; ++k) {
            Value g_k = added_glint ? lighting_->specular_light(k) : zero;
            if (key_glint) {
                const Value warm_tint = g_.mul(g_.cf(lava_tint[k] - sun_tint[k]), liquid_warmth);
                const Value tint_k = g_.add(g_.cf(sun_tint[k]), warm_tint);
                const Value key_g = g_.mul(water_glint_scalar, tint_k);
                g_k = g_.add(g_k, key_g);
            }
            glint[k] = g_k;
            glint_max = k == 0 ? g_k : g_.max(glint_max, g_k);
        }
        // Apply the same hue-preserving highlight shoulder as add_specular so flat glass panels and water catch
        // crisp specular glints without blowing out into flat white sheets.
        const Value half_max = g_.mul(g_.cf(0.50f), glint_max);
        const Value den = g_.add(one, half_max);
        const Value glint_shoulder = g_.div(one, den);
        for (uint32_t k = 0; k < 3; ++k) {
            glint[k] = g_.mul(glint[k], glint_shoulder);
        }
    }
    const Value keep = g_.sub(one, share);
    std::array<Value, 4> out{};
    if (variant_.reflects == reflects_blended) {
        // What the layer lets through dimmed by the share the reflection takes: alpha 1 - (1 - a)(1 - F), and its
        // color what the blend over it gives back c a (1 - F) + m F + glint, in linear radiance. Bound the glint's
        // 1/alpha boost on very transparent glass so grazing highlights stay physical instead of exploding to flat
        // white.
        const Value a = g_.extract(color, 3);
        const Value oma = g_.sub(one, a);
        const Value trans = g_.mul(oma, keep);
        const Value alpha = g_.sub(one, trans);
        const Value safe_a = g_.max(alpha, g_.cf(1e-6f));
        const Value inverse = g_.div(one, safe_a);
        const Value safe_ga = g_.max(alpha, g_.cf(0.35f));
        const Value glint_inv = g_.div(one, safe_ga);
        for (uint32_t k = 0; k < 3; ++k) {
            const Value kept_share = g_.mul(a, keep);
            const Value base_part = g_.mul(base_lin_rgb[k], kept_share);
            const Value refl_part = g_.mul(m[k], share_rgb[k]);
            const Value sum_part = g_.add(base_part, refl_part);
            Value blended = g_.mul(sum_part, inverse);
            if (!rough) {
                const Value liq_part = g_.mul(liquid_add[k], glint_inv);
                blended = g_.add(blended, liq_part);
            }
            if (surface_glint) {
                const Value glint_part = g_.mul(glint[k], glint_inv);
                blended = g_.add(blended, glint_part);
            }
            out[k] = to_srgb(blended);
        }
        out[3] = alpha;
    } else {
        for (uint32_t k = 0; k < 3; ++k) {
            const Value c_lin = !rough ? g_.add(base_lin_rgb[k], liquid_add[k]) : base_lin_rgb[k];
            const Value keep_k = g_.sub(one, share_rgb[k]);
            const Value base_part = g_.mul(c_lin, keep_k);
            const Value refl_part = g_.mul(m[k], share_rgb[k]);
            Value blended = g_.add(base_part, refl_part);
            if (surface_glint) {
                blended = g_.add(blended, glint[k]);
            }
            out[k] = to_srgb(blended);
        }
        out[3] = g_.extract(color, 3);
    }
    // Where nothing is reflected (and no liquid optical effect or surface glint is active), keep the color bit for
    // bit.
    Value reflects = g_.gt(share, zero);
    if (!rough) {
        const Value view_on = g_.gt(g_.extract(mirror, 2), zero);
        const Value water_on = g_.gt(is_water, zero);
        const Value water_active = g_.land(water_on, view_on);
        reflects = g_.lor(reflects, water_active);
    }
    if (surface_glint) {
        const Value glint_active = g_.gt(glint_max, zero);
        reflects = g_.lor(reflects, glint_active);
    }
    for (uint32_t k = 0; k < 4; ++k) {
        out[k] = g_.sel(reflects, out[k], g_.extract(color, k));
    }
    return g_.construct(out);
}

void FragmentLowering::surface() {
    const F3& eye = reflect_eye_;
    const Value plane = g_.cast(g_.uniform_load(0, g_.cu(reflect_plane_row)), f32);
    // Wholly on the plane as reflected() takes it, where the mirror alone is read and nothing is marched.
    const Value on = g_.ge(on_plane(plane), g_.cf(1.0f));
    g_.color_out(g_.construct({eye[0], eye[1], eye[2], g_.sel(on, g_.cf(0.0f), g_.cf(1.0f))}), 0);
    // Its roughness, the draw's from its block (reflect_shine_word), 0 for a sharp one, widened by its relief's
    // pixel variance as reflected() widens it; and its reflection normal, tilted by its relief where it has one.
    Value roughness = g_.cf(0.0f);
    if (variant_.reflect_rough != 0) {
        const Value high = g_.shr(word(reflect_shine_word), g_.cu(16));
        roughness = g_.mul(g_.to(high, f32), g_.cf(1.0f / 65535.0f));
        if (reflect_relieved_) {
            const Value squared = g_.mul(roughness, roughness);
            const Value alpha2 = g_.mul(squared, squared);
            const Value widened = g_.add(alpha2, reflect_widening_);
            const Value alpha = g_.sqrt(widened);
            roughness = g_.min(g_.sqrt(alpha), g_.cf(1.0f));
        }
    }
    F3 normal = reflect_face_;
    if (reflect_relieved_) {
        for (uint32_t k = 0; k < 3; ++k) {
            normal[k] = g_.add(reflect_face_[k], reflect_tilt_[k]);
        }
    }
    g_.color_out(g_.construct({normal[0], normal[1], normal[2], roughness}), 1);
}

Value FragmentLowering::sample_effect_bicubic(uint32_t map, Value at, Value s0, Value du, Value dv) {
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const auto smooth01 = [this, zero, one](Value lo, Value hi, Value x) {
        const Value t = g_.clamp(g_.div(g_.sub(x, lo), g_.max(g_.sub(hi, lo), g_.cf(1e-5f))), zero, one);
        return g_.mul(g_.mul(t, t), g_.sub(g_.cf(3.0f), g_.mul(t, g_.cf(2.0f))));
    };
    // Magnification-gated bicubic texture reconstruction chosen per texture from load-time edge statistics
    // (word 67 bit 24: 0 = 4-tap bilinear cubic B-spline for soft glows, 1 = 5-tap Jimenez bilinear Catmull-Rom
    // clamped to the central 2x2 neighborhood for crisp sprites). Zero UV warping or procedural noise.
    const Value pack = word(effect_pack_word);
    const Value tex_crisp = g_.ne(g_.band(g_.shr(pack, g_.cu(24)), g_.cu(1)), g_.cu(0));
    const Value is_add = g_.ne(g_.band(g_.shr(pack, g_.cu(28)), g_.cu(1)), g_.cu(0));
    // Physical-to-logical texture scale (u5.3 in bits 8..15 and 16..23; 0 defaults to 1.0x) so magnification gating
    // and bicubic texel strides track the actual bound texture's resolution across stock and any replacement pack.
    const Value raw_sx = g_.band(g_.shr(pack, g_.cu(8)), g_.cu(255));
    const Value raw_sy = g_.band(g_.shr(pack, g_.cu(16)), g_.cu(255));
    const Value scale_x = g_.sel(g_.ne(raw_sx, g_.cu(0)), g_.mul(g_.to(raw_sx, f32), g_.cf(0.125f)), one);
    const Value scale_y = g_.sel(g_.ne(raw_sy, g_.cu(0)), g_.mul(g_.to(raw_sy, f32), g_.cf(0.125f)), one);

    const Value size = g_.to(texture_dims(map), f32);
    const Value sx = g_.mul(g_.extract(size, 0), scale_x), sy = g_.mul(g_.extract(size, 1), scale_y);
    const Value inv_x = g_.div(one, g_.max(sx, one)), inv_y = g_.div(one, g_.max(sy, one));
    const Value u = g_.extract(at, 0), v = g_.extract(at, 1);
    const Value du_tx = g_.mul(g_.add(g_.abs(g_.extract(du, 0)), g_.abs(g_.extract(dv, 0))), sx);
    const Value dv_tx = g_.mul(g_.add(g_.abs(g_.extract(du, 1)), g_.abs(g_.extract(dv, 1))), sy);
    const Value texel_step = g_.max(du_tx, dv_tx);
    const Value mag_w = smooth01(g_.cf(0.90f), g_.cf(0.35f), texel_step);

    const Value s0_peak = g_.max(g_.extract(s0, 0), g_.max(g_.extract(s0, 1), g_.extract(s0, 2)));
    const Value gutter_sig = g_.sel(is_add, s0_peak, g_.extract(s0, 3));
    const Value gutter_w = smooth01(g_.cf(2.0f / 255.0f), g_.cf(16.0f / 255.0f), gutter_sig);
    const Value filter_mix = g_.mul(mag_w, gutter_w);
    const Value active = g_.gt(filter_mix, g_.cf(1e-4f));

    const auto split_texel = [this, one](Value coord, Value extent, Value& pf, Value& f) {
        const Value p = g_.sub(g_.mul(coord, extent), g_.cf(0.5f));
        const Value pt = g_.to(g_.to(p, i32), f32);
        pf = g_.sel(g_.lt(p, pt), g_.sub(pt, one), pt);
        f = g_.sub(p, pf);
    };

    const Value do_bspline = g_.land(active, g_.lnot(tex_crisp));
    g_.if_begin(do_bspline);
    Value s_bspline{};
    {
        const auto bspline_axis = [&](Value coord, Value extent, Value inv_ext, Value& t0, Value& t1, Value& g0,
                                      Value& g1) {
            Value pf{}, f{};
            split_texel(coord, extent, pf, f);
            const Value f2 = g_.mul(f, f);
            const Value f3 = g_.mul(f2, f);
            const Value omf = g_.sub(one, f);
            const Value w0 = g_.mul(g_.mul(omf, g_.mul(omf, omf)), g_.cf(1.0f / 6.0f));
            const Value w1 = g_.mul(g_.add(g_.sub(g_.mul(f3, g_.cf(3.0f)), g_.mul(f2, g_.cf(6.0f))), g_.cf(4.0f)),
                                    g_.cf(1.0f / 6.0f));
            const Value w2 = g_.mul(
                g_.add(g_.add(g_.sub(g_.mul(f2, g_.cf(3.0f)), g_.mul(f3, g_.cf(3.0f))), g_.mul(f, g_.cf(3.0f))), one),
                g_.cf(1.0f / 6.0f));
            const Value w3 = g_.mul(f3, g_.cf(1.0f / 6.0f));
            g0 = g_.add(w0, w1);
            g1 = g_.add(w2, w3);
            t0 = g_.mul(g_.sub(g_.add(pf, g_.cf(0.5f)), g_.div(w0, g0)), inv_ext);
            t1 = g_.mul(g_.add(g_.add(pf, g_.cf(1.5f)), g_.div(w3, g1)), inv_ext);
        };
        Value tx0{}, tx1{}, gx0{}, gx1{}, ty0{}, ty1{}, gy0{}, gy1{};
        bspline_axis(u, sx, inv_x, tx0, tx1, gx0, gx1);
        bspline_axis(v, sy, inv_y, ty0, ty1, gy0, gy1);
        const Value tap00 = g_.sample_grad(map, g_.construct({tx0, ty0}), du, dv);
        const Value tap10 = g_.sample_grad(map, g_.construct({tx1, ty0}), du, dv);
        const Value tap01 = g_.sample_grad(map, g_.construct({tx0, ty1}), du, dv);
        const Value tap11 = g_.sample_grad(map, g_.construct({tx1, ty1}), du, dv);
        s_bspline = g_.add(g_.add(g_.mul(tap00, g_.mul(gx0, gy0)), g_.mul(tap10, g_.mul(gx1, gy0))),
                           g_.add(g_.mul(tap01, g_.mul(gx0, gy1)), g_.mul(tap11, g_.mul(gx1, gy1))));
    }
    g_.if_end();
    Value s_filt = g_.if_merge(s0, s_bspline);

    const Value do_catrom = g_.land(active, tex_crisp);
    g_.if_begin(do_catrom);
    Value s_catrom{};
    {
        const auto catrom_axis = [&](Value coord, Value extent, Value inv_ext, Value& pf_out, Value& tc0, Value& tc12,
                                     Value& tc3, Value& w0, Value& w12, Value& w3) {
            Value pf{}, f{};
            split_texel(coord, extent, pf, f);
            pf_out = pf;
            const Value f2 = g_.mul(f, f);
            w0 = g_.mul(f, g_.add(g_.cf(-0.5f), g_.mul(f, g_.sub(one, g_.mul(f, g_.cf(0.5f))))));
            const Value w1 = g_.add(one, g_.mul(f2, g_.add(g_.cf(-2.5f), g_.mul(f, g_.cf(1.5f)))));
            const Value w2 = g_.mul(f, g_.add(g_.cf(0.5f), g_.mul(f, g_.sub(g_.cf(2.0f), g_.mul(f, g_.cf(1.5f))))));
            w3 = g_.mul(f2, g_.add(g_.cf(-0.5f), g_.mul(f, g_.cf(0.5f))));
            w12 = g_.add(w1, w2);
            const Value off12 = g_.div(w2, g_.max(w12, g_.cf(1e-5f)));
            tc0 = g_.mul(g_.sub(pf, g_.cf(0.5f)), inv_ext);
            tc12 = g_.mul(g_.add(g_.add(pf, g_.cf(0.5f)), off12), inv_ext);
            tc3 = g_.mul(g_.add(pf, g_.cf(2.5f)), inv_ext);
        };
        Value pfx{}, tcx0{}, tcx12{}, tcx3{}, wx0{}, wx12{}, wx3{};
        Value pfy{}, tcy0{}, tcy12{}, tcy3{}, wy0{}, wy12{}, wy3{};
        catrom_axis(u, sx, inv_x, pfx, tcx0, tcx12, tcx3, wx0, wx12, wx3);
        catrom_axis(v, sy, inv_y, pfy, tcy0, tcy12, tcy3, wy0, wy12, wy3);
        const Value c_top = g_.sample_grad(map, g_.construct({tcx12, tcy0}), du, dv);
        const Value c_left = g_.sample_grad(map, g_.construct({tcx0, tcy12}), du, dv);
        const Value c_mid = g_.sample_grad(map, g_.construct({tcx12, tcy12}), du, dv);
        const Value c_right = g_.sample_grad(map, g_.construct({tcx3, tcy12}), du, dv);
        const Value c_bot = g_.sample_grad(map, g_.construct({tcx12, tcy3}), du, dv);
        const Value wt = g_.mul(wx12, wy0);
        const Value wl = g_.mul(wx0, wy12);
        const Value wm = g_.mul(wx12, wy12);
        const Value wr = g_.mul(wx3, wy12);
        const Value wb = g_.mul(wx12, wy3);
        const Value w_sum = g_.add(g_.add(wt, wl), g_.add(wm, g_.add(wr, wb)));
        const Value raw = g_.div(g_.add(g_.add(g_.mul(c_top, wt), g_.mul(c_left, wl)),
                                        g_.add(g_.mul(c_mid, wm), g_.add(g_.mul(c_right, wr), g_.mul(c_bot, wb)))),
                                 g_.max(w_sum, g_.cf(1e-4f)));
        // Anti-ringing clamp to the exact central 2x2 neighborhood texels.
        const Value cx0 = g_.mul(g_.add(pfx, g_.cf(0.5f)), inv_x);
        const Value cx1 = g_.mul(g_.add(pfx, g_.cf(1.5f)), inv_x);
        const Value cy0 = g_.mul(g_.add(pfy, g_.cf(0.5f)), inv_y);
        const Value cy1 = g_.mul(g_.add(pfy, g_.cf(1.5f)), inv_y);
        const Value n00 = g_.sample_grad(map, g_.construct({cx0, cy0}), du, dv);
        const Value n10 = g_.sample_grad(map, g_.construct({cx1, cy0}), du, dv);
        const Value n01 = g_.sample_grad(map, g_.construct({cx0, cy1}), du, dv);
        const Value n11 = g_.sample_grad(map, g_.construct({cx1, cy1}), du, dv);
        const Value nb_min = g_.min(g_.min(n00, n10), g_.min(n01, n11));
        const Value nb_max = g_.max(g_.max(n00, n10), g_.max(n01, n11));
        s_catrom = g_.clamp(raw, nb_min, nb_max);
    }
    g_.if_end();
    s_filt = g_.if_merge(s_filt, s_catrom);
    return g_.add(s0, g_.mul(g_.sub(s_filt, s0), filter_mix));
}

Value FragmentLowering::effect_shadow_visibility(const F3& eye, const F3& view_dir, Value half_thickness,
                                                 const F3& key_dir_eye) {
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const auto row = [this](uint32_t r) { return g_.cast(g_.uniform_load(0, g_.cu(r)), f32); };
    const auto row_dyn = [this](Value r) { return g_.cast(g_.uniform_load(0, r), f32); };
    const Value dist = g_.sqrt(
        g_.max(g_.add(g_.add(g_.mul(eye[0], eye[0]), g_.mul(eye[1], eye[1])), g_.mul(eye[2], eye[2])), g_.cf(1e-8f)));
    const Value d_step = g_.min(g_.mul(half_thickness, g_.cf(0.66f)), g_.mul(dist, g_.cf(0.45f)));
    const Value depth_offs[3] = {g_.neg(d_step), zero, d_step};
    constexpr float depth_weights[3] = {0.25f, 0.50f, 0.25f};

    // Deterministic 3-depth x 5-tap hardware-PCF CSM visibility against shadow maps (slot 8) + full-frustum prelit
    // blocker map (slot 9), with smooth cascade-split blending and zero IGN jitter. Returns 0 when !has_key.
    const auto dot_point = [this](Value m, const F3& p) {
        Value sum = g_.mul(g_.extract(m, 0), p[0]);
        for (uint32_t c = 1; c < 3; ++c) {
            sum = g_.add(sum, g_.mul(g_.extract(m, c), p[c]));
        }
        return g_.add(sum, g_.extract(m, 3));
    };
    const auto pick = [this](Value v, Value i) {
        return g_.sel(g_.eq(i, g_.cu(0)), g_.extract(v, 0),
                      g_.sel(g_.eq(i, g_.cu(1)), g_.extract(v, 1),
                             g_.sel(g_.eq(i, g_.cu(2)), g_.extract(v, 2), g_.extract(v, 3))));
    };
    const Value info = row(shadow_info_row);
    const Value count = g_.to(g_.extract(info, 0), u32);
    const Value has_key = g_.ne(count, g_.cu(0));
    const Value has_roof = g_.gt(g_.extract(info, 2), g_.cf(0.5f));
    const Value ends = row(shadow_ends_row);
    const Value blends = row(shadow_blends_row);
    const Value texels = row(shadow_texels_row), radii = row(shadow_radii_row);
    const Value last = g_.sub(g_.max(count, g_.cu(1)), g_.cu(1));

    g_.if_begin(has_key);
    Value csm_total = zero;
    {
        static constexpr float pcf_ox[5] = {0.0f, 1.0f, -1.0f, 0.0f, 0.0f};
        static constexpr float pcf_oy[5] = {0.0f, 0.0f, 0.0f, 1.0f, -1.0f};
        static constexpr float pcf_w[5] = {0.30f, 0.175f, 0.175f, 0.175f, 0.175f};
        const auto eval_cascade = [&](const F3& pe, Value casc) {
            const Value texel = pick(texels, casc);
            const Value bias_step = g_.mul(texel, g_.cf(1.5f));
            const F3 p{g_.add(pe[0], g_.mul(key_dir_eye[0], bias_step)),
                       g_.add(pe[1], g_.mul(key_dir_eye[1], bias_step)),
                       g_.add(pe[2], g_.mul(key_dir_eye[2], bias_step))};
            const Value base = g_.mul(casc, g_.cu(3));
            const Value mu = dot_point(row_dyn(base), p);
            const Value mv = dot_point(row_dyn(g_.add(base, g_.cu(1))), p);
            const Value md = dot_point(row_dyn(g_.add(base, g_.cu(2))), p);
            const Value rad = g_.mul(pick(radii, casc), g_.cf(2.0f));
            const Value layer = g_.to(casc, f32);
            const Value roof_layer = g_.to(g_.add(casc, count), f32);
            Value sum = zero;
            for (uint32_t t = 0; t < 5; ++t) {
                const Value ut = t == 0 ? mu : g_.add(mu, g_.mul(g_.cf(pcf_ox[t]), rad));
                const Value vt = t == 0 ? mv : g_.add(mv, g_.mul(g_.cf(pcf_oy[t]), rad));
                const Value c_open = g_.sample_compare(shadow_texture_slot, g_.construct({ut, vt, layer}), md);
                const Value inside =
                    g_.land(g_.land(g_.ge(ut, zero), g_.le(ut, one)), g_.land(g_.ge(vt, zero), g_.le(vt, one)));
                const Value r_open = g_.sample_compare(blocker_texture_slot, g_.construct({ut, vt, roof_layer}), md);
                const Value tap_v = g_.sel(g_.land(has_roof, inside), g_.min(c_open, r_open), c_open);
                sum = g_.add(sum, g_.mul(tap_v, g_.cf(pcf_w[t])));
            }
            return sum;
        };
        for (uint32_t s = 0; s < 3; ++s) {
            const F3 pe{g_.add(eye[0], g_.mul(view_dir[0], depth_offs[s])),
                        g_.add(eye[1], g_.mul(view_dir[1], depth_offs[s])),
                        g_.add(eye[2], g_.mul(view_dir[2], depth_offs[s]))};
            const Value w = dot_point(row(shadow_w_row), pe);
            Value past = g_.cu(0);
            for (uint32_t k = 0; k + 1 < max_cascades; ++k) {
                past = g_.add(past, g_.sel(g_.gt(w, g_.extract(ends, k)), g_.cu(1), g_.cu(0)));
            }
            const Value casc = g_.min(past, last);
            Value vis_s = eval_cascade(pe, casc);
            const Value from = pick(blends, casc), end = pick(ends, casc);
            const Value bt = g_.clamp(g_.div(g_.sub(w, from), g_.max(g_.sub(end, from), g_.cf(1e-5f))), zero, one);
            const Value is_last = g_.ge(casc, last);
            const Value do_blend = g_.land(g_.gt(bt, zero), g_.lnot(is_last));
            g_.if_begin(do_blend);
            const Value next_v = eval_cascade(pe, g_.add(casc, g_.cu(1)));
            g_.if_end();
            const Value toward_v = g_.sel(is_last, one, g_.if_merge(one, next_v));
            vis_s = g_.add(vis_s, g_.mul(g_.sub(toward_v, vis_s), bt));
            csm_total = g_.add(csm_total, g_.mul(vis_s, g_.cf(depth_weights[s])));
        }
    }
    g_.if_end();
    return g_.clamp(g_.if_merge(zero, csm_total), zero, one);
}

void FragmentLowering::sample_effect_volume(Value u, Value v, Value eye_w, Value w_step, Value row0_word,
                                            Value& v_key_out, Value& v_pt_out) {
    // Trilinearly samples the decoupled 160x90x32 (4x8 tiled rg16_float) RT visibility volume at shadow_texture_slot
    // averaged over 3 volumetric depths (eye_w - w_step, eye_w, eye_w + w_step) with weights (0.25, 0.50, 0.25).
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const Value z_scale = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(39))), f32);
    const Value z_bias = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(43))), f32);
    const Value has_vol = g_.gt(z_scale, g_.cf(1e-5f));
    const Value cu = g_.clamp(u, g_.cf(0.5f / 160.0f), g_.cf(1.0f - 0.5f / 160.0f));
    const Value cv = g_.clamp(v, g_.cf(0.5f / 90.0f), g_.cf(1.0f - 0.5f / 90.0f));

    const auto tile_uv = [&](Value z_idx) {
        const Value ty = floor_of(g_, g_.mul(z_idx, g_.cf(0.25f)));
        const Value tx = g_.sub(z_idx, g_.mul(ty, g_.cf(4.0f)));
        return g_.construct({g_.mul(g_.add(tx, cu), g_.cf(0.25f)), g_.mul(g_.add(ty, cv), g_.cf(0.125f))});
    };
    const auto sample_depth = [&](Value w_tap, bool want_pt, Value& vk, Value& vp) {
        const Value zf =
            g_.clamp(g_.add(g_.mul(g_.log2(g_.max(w_tap, g_.cf(1e-4f))), z_scale), z_bias), zero, g_.cf(31.0f));
        const Value z0 = floor_of(g_, zf);
        const Value z1 = g_.min(g_.add(z0, one), g_.cf(31.0f));
        const Value fz = g_.sub(zf, z0);
        const Value s0 = g_.sample_level(shadow_texture_slot, tile_uv(z0), zero);
        const Value s1 = g_.sample_level(shadow_texture_slot, tile_uv(z1), zero);
        const Value k0 = g_.extract(s0, 0), k1 = g_.extract(s1, 0);
        vk = g_.add(k0, g_.mul(g_.sub(k1, k0), fz));
        if (want_pt) {
            const Value p0 = g_.extract(s0, 1), p1 = g_.extract(s1, 1);
            vp = g_.add(p0, g_.mul(g_.sub(p1, p0), fz));
        }
    };

    Value w_back = g_.add(eye_w, w_step);
    if (has_soft_scene_w_) {
        // Clamp back volumetric depth tap against opaque scene geometry behind the particle so near-floor/near-wall
        // effects never sample underground or inside-wall culled froxels.
        w_back = g_.min(w_back, g_.max(soft_scene_w_, eye_w));
    }
    const Value w_taps[3] = {g_.max(g_.sub(eye_w, w_step), g_.cf(1e-3f)), eye_w, w_back};
    constexpr float weights[3] = {0.25f, 0.50f, 0.25f};
    Value vk_acc = zero, vp_center = one;
    for (uint32_t s = 0; s < 3; ++s) {
        Value vk{}, vp{};
        sample_depth(w_taps[s], s == 1, vk, vp);
        vk_acc = g_.add(vk_acc, g_.mul(vk, g_.cf(weights[s])));
        if (s == 1) {
            // Point-light occlusion V_pt uses the exact center trilinear froxel sample so thin interior pillars and
            // walls keep crisp light-blocking edges without wide depth-tap bleed.
            vp_center = vp;
        }
    }
    v_key_out = g_.sel(has_vol, g_.clamp(vk_acc, zero, one), one);
    v_pt_out = g_.sel(has_vol, g_.clamp(vp_center, zero, one), one);
}

F3 FragmentLowering::sample_effect_probe_iso(Value row0_word, Value& valid_out) {
    const Value zero = g_.cf(0.0f);
    const Value eff_i = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(36)), 4), f32);
    const Value side = g_.extract(eff_i, 0);
    valid_out = g_.gt(side, g_.cf(0.5f));
    const Value zero3 = g_.zero(of(f32, 3));
    g_.if_begin(valid_out);
    Value avg3{};
    {
        // Horizon- and ground-weighted 6-axis unboosted spherical probe average (weights sum to 1.0, un-normalized)
        // matching low-altitude shadowed world ambient without sky-zenith cyan bias (+X, -X, +Y, -Y, +Z, -Z).
        static constexpr float centers[6][2] = {
            {1.0f / 6.0f, 0.25f}, {3.0f / 6.0f, 0.25f}, {5.0f / 6.0f, 0.25f},
            {1.0f / 6.0f, 0.75f}, {3.0f / 6.0f, 0.75f}, {5.0f / 6.0f, 0.75f},
        };
        static constexpr float weights[6] = {0.19f, 0.19f, 0.09f, 0.15f, 0.19f, 0.19f};
        Value sum = zero3;
        for (uint32_t f = 0; f < 6; ++f) {
            const Value s =
                g_.sample_level(march_result_slot, g_.construct({g_.cf(centers[f][0]), g_.cf(centers[f][1])}), zero);
            const Value sw = g_.cf(weights[f]);
            sum = g_.add(sum, g_.construct({g_.mul(g_.extract(s, 0), sw), g_.mul(g_.extract(s, 1), sw),
                                            g_.mul(g_.extract(s, 2), sw)}));
        }
        avg3 = sum;
    }
    g_.if_end();
    const Value res = g_.if_merge(zero3, avg3);
    return {g_.extract(res, 0), g_.extract(res, 1), g_.extract(res, 2)};
}

void FragmentLowering::sample_soft_depth() {
    if (has_soft_depth_) {
        return;
    }
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const Value base = g_.mul(g_.add(soft_view_row_, g_.cu(1)), g_.cu(4));
    const Value soft_a = g_.cast(g_.load(0, base, 4), f32);
    const Value soft_b = g_.cast(g_.load(0, g_.add(base, g_.cu(4)), 4), f32);
    const Value range = g_.extract(soft_a, 2);
    const Value active = g_.gt(range, zero);
    const Value frag = g_.frag_coord();
    const Value u = g_.clamp(g_.mul(g_.extract(frag, 0), g_.extract(soft_a, 0)), zero, one);
    const Value v = g_.clamp(g_.mul(g_.extract(frag, 1), g_.extract(soft_a, 1)), zero, one);
    const Value sampled = g_.sample_level(reflect_texture_slot, g_.construct({u, v}), zero);
    const Value scene_z = g_.extract(sampled, 0);
    const Value ndc = g_.mul(g_.sub(scene_z, g_.extract(soft_b, 3)), g_.extract(soft_a, 3));
    const Value near_plane = g_.lt(ndc, one);
    const Value denom = g_.sub(g_.mul(ndc, g_.extract(soft_b, 1)), g_.extract(soft_b, 2));
    const Value safe_denom = g_.sel(g_.gt(g_.abs(denom), g_.cf(1e-6f)), denom, g_.cf(1e-6f));
    const Value scene_w = g_.div(g_.extract(soft_b, 0), safe_denom);
    const Value valid_w = g_.land(near_plane, g_.land(g_.gt(scene_w, zero), g_.lt(scene_w, g_.cf(3.0e38f))));
    Value frag_w;
    if (variant_.effect_fx != 0) {
        const Value f_ndc = g_.mul(g_.sub(g_.extract(frag, 2), g_.extract(soft_b, 3)), g_.extract(soft_a, 3));
        const Value f_denom = g_.sub(g_.mul(f_ndc, g_.extract(soft_b, 1)), g_.extract(soft_b, 2));
        const Value safe_fd = g_.sel(g_.gt(g_.abs(f_denom), g_.cf(1e-6f)), f_denom, g_.cf(1e-6f));
        const Value z_w = g_.div(g_.extract(soft_b, 0), safe_fd);
        const Value fw = g_.div(one, g_.max(g_.extract(frag, 3), g_.cf(1e-6f)));
        frag_w = g_.sel(g_.land(g_.lt(f_ndc, one), g_.gt(z_w, zero)), z_w, fw);
    } else {
        frag_w = g_.div(one, g_.max(g_.extract(frag, 3), g_.cf(1e-6f)));
    }
    const Value diff = g_.sub(scene_w, frag_w);
    Value fade_thick = g_.max(range, g_.cf(1e-6f));
    Value fade_thick_emit = g_.max(g_.mul(fade_thick, g_.cf(0.40f)), g_.cf(1e-4f));
    if (variant_.effect_hdr) {
        const Value r_block = fword(effect_thickness_word);
        const Value radius = g_.sel(g_.gt(r_block, g_.cf(1e-4f)), r_block, fade_thick);
        const Value emit_r = g_.min(radius, fade_thick_emit);
        if (has_effect_uv_) {
            const auto frac_v = [this](Value x) { return g_.sub(x, floor_of(g_, x)); };
            const Value fu = g_.sub(g_.mul(frac_v(g_.extract(effect_uv_, 0)), g_.cf(2.0f)), one);
            const Value fv = g_.sub(g_.mul(frac_v(g_.extract(effect_uv_, 1)), g_.cf(2.0f)), one);
            const Value r2 = g_.clamp(g_.add(g_.mul(fu, fu), g_.mul(fv, fv)), zero, one);
            const Value sph = g_.sqrt(g_.max(g_.sub(one, r2), g_.cf(0.25f)));
            fade_thick = g_.max(g_.mul(radius, sph), g_.cf(1e-4f));
            fade_thick_emit = g_.max(g_.mul(emit_r, sph), g_.cf(1e-4f));
        } else {
            fade_thick = g_.max(radius, g_.cf(1e-4f));
            fade_thick_emit = g_.max(emit_r, g_.cf(1e-4f));
        }
    }
    const Value t = g_.clamp(g_.div(diff, fade_thick), zero, one);
    const Value smooth = g_.mul(g_.mul(t, t), g_.sub(g_.cf(3.0f), g_.mul(t, g_.cf(2.0f))));
    const Value te = g_.clamp(g_.div(diff, fade_thick_emit), zero, one);
    const Value smooth_e = g_.mul(g_.mul(te, te), g_.sub(g_.cf(3.0f), g_.mul(te, g_.cf(2.0f))));
    const Value ok = g_.land(active, valid_w);
    effect_soft_fade_ = g_.sel(ok, smooth, one);
    effect_soft_fade_emit_ = g_.sel(ok, smooth_e, one);
    if (variant_.effect_hdr && variant_.effect_shadows == 2) {
        soft_scene_w_ = g_.sel(ok, scene_w, g_.cf(1.0e30f));
        has_soft_scene_w_ = true;
    }
    has_soft_depth_ = true;
}

Value FragmentLowering::sample_sky_bspline(uint32_t map, Value at, Value s0, Value du, Value dv) {
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const auto smooth01 = [this, zero, one](Value lo, Value hi, Value x) {
        const Value t = g_.clamp(g_.div(g_.sub(x, lo), g_.max(g_.sub(hi, lo), g_.cf(1e-5f))), zero, one);
        return g_.mul(g_.mul(t, t), g_.sub(g_.cf(3.0f), g_.mul(t, g_.cf(2.0f))));
    };
    // Magnification-gated 4-tap strictly positive C2 cubic B-Spline upsampling for stock low-res sky textures
    // (preserving 100% native sharpness for HD texture packs where texel_step >= 0.75), plus gentle anisotropic
    // gradient damping near dome poles to smooth UV pole-pinch singularities without breaking UV scrolling.
    const Value size = g_.to(texture_dims(map), f32);
    const Value sx = g_.extract(size, 0), sy = g_.extract(size, 1);
    const Value inv_x = g_.div(one, g_.max(sx, one)), inv_y = g_.div(one, g_.max(sy, one));
    const Value u = g_.extract(at, 0), v = g_.extract(at, 1);
    const Value du_tx = g_.mul(g_.add(g_.abs(g_.extract(du, 0)), g_.abs(g_.extract(dv, 0))), sx);
    const Value dv_tx = g_.mul(g_.add(g_.abs(g_.extract(du, 1)), g_.abs(g_.extract(dv, 1))), sy);
    const Value max_tx = g_.max(du_tx, dv_tx);
    const Value min_tx = g_.min(du_tx, dv_tx);
    const Value mag_w = smooth01(g_.cf(0.75f), g_.cf(0.25f), max_tx);
    const Value aniso = g_.div(max_tx, g_.max(min_tx, g_.cf(1e-4f)));
    const Value pole_w =
        g_.mul(smooth01(g_.cf(3.5f), g_.cf(10.0f), aniso), smooth01(g_.cf(0.35f), g_.cf(1.2f), max_tx));
    const Value grad_scale = g_.add(one, g_.mul(pole_w, g_.cf(0.65f)));
    const Value du_p = g_.mul(du, grad_scale), dv_p = g_.mul(dv, grad_scale);

    const auto bspline_axis = [this, one](Value coord, Value extent, Value inv_ext, Value& t0, Value& t1, Value& g0,
                                          Value& g1) {
        const Value p = g_.sub(g_.mul(coord, extent), g_.cf(0.5f));
        const Value pt = g_.to(g_.to(p, i32), f32);
        const Value pf = g_.sel(g_.lt(p, pt), g_.sub(pt, one), pt);
        const Value f = g_.sub(p, pf);
        const Value f2 = g_.mul(f, f);
        const Value f3 = g_.mul(f2, f);
        const Value omf = g_.sub(one, f);
        const Value w0 = g_.mul(g_.mul(omf, g_.mul(omf, omf)), g_.cf(1.0f / 6.0f));
        const Value w1 =
            g_.mul(g_.add(g_.sub(g_.mul(f3, g_.cf(3.0f)), g_.mul(f2, g_.cf(6.0f))), g_.cf(4.0f)), g_.cf(1.0f / 6.0f));
        const Value w2 = g_.mul(
            g_.add(g_.add(g_.sub(g_.mul(f2, g_.cf(3.0f)), g_.mul(f3, g_.cf(3.0f))), g_.mul(f, g_.cf(3.0f))), one),
            g_.cf(1.0f / 6.0f));
        const Value w3 = g_.mul(f3, g_.cf(1.0f / 6.0f));
        g0 = g_.add(w0, w1);
        g1 = g_.add(w2, w3);
        t0 = g_.mul(g_.sub(g_.add(pf, g_.cf(0.5f)), g_.div(w0, g0)), inv_ext);
        t1 = g_.mul(g_.add(g_.add(pf, g_.cf(1.5f)), g_.div(w3, g1)), inv_ext);
    };
    Value tx0{}, tx1{}, gx0{}, gx1{}, ty0{}, ty1{}, gy0{}, gy1{};
    bspline_axis(u, sx, inv_x, tx0, tx1, gx0, gx1);
    bspline_axis(v, sy, inv_y, ty0, ty1, gy0, gy1);
    const Value tap00 = g_.sample_grad(map, g_.construct({tx0, ty0}), du_p, dv_p);
    const Value tap10 = g_.sample_grad(map, g_.construct({tx1, ty0}), du_p, dv_p);
    const Value tap01 = g_.sample_grad(map, g_.construct({tx0, ty1}), du_p, dv_p);
    const Value tap11 = g_.sample_grad(map, g_.construct({tx1, ty1}), du_p, dv_p);
    const Value s_bspline = g_.add(g_.add(g_.mul(tap00, g_.mul(gx0, gy0)), g_.mul(tap10, g_.mul(gx1, gy0))),
                                   g_.add(g_.mul(tap01, g_.mul(gx0, gy1)), g_.mul(tap11, g_.mul(gx1, gy1))));
    const Value mix_w = g_.max(mag_w, g_.mul(pole_w, g_.cf(0.65f)));
    Value s_out = g_.add(s0, g_.mul(g_.sub(s_bspline, s0), mix_w));
    // Stock-only luminance-guided cloud micro-detail: gated strictly by magnification AND !variant_.sky_hd (0% on HD
    // texture packs, 0% on flat clear sky, 0% on dark starfields) so stretched low-res cloud textures gain crisp,
    // billowing cloud-edge definition while preserving exact original layout and hue.
    if (!variant_.sky_hd) {
        const Value sr = g_.extract(s_out, 0), sg = g_.extract(s_out, 1), sb = g_.extract(s_out, 2);
        const Value sa = g_.extract(s_out, 3);
        const Value luma =
            g_.add(g_.add(g_.mul(sr, g_.cf(0.2126f)), g_.mul(sg, g_.cf(0.7152f))), g_.mul(sb, g_.cf(0.0722f)));
        const Value peak = g_.max(sr, g_.max(sg, sb));
        const Value lo = g_.min(sr, g_.min(sg, sb));
        const Value sat = g_.div(g_.sub(peak, lo), g_.max(peak, g_.cf(1e-4f)));
        // Cloud pixels sit above deep space/black and are brighter/less saturated than pure sky blue, with local
        // luminance transition gradients along cloud boundaries.
        const Value cloud_luma =
            g_.mul(smooth01(g_.cf(0.14f), g_.cf(0.32f), luma), smooth01(g_.cf(0.99f), g_.cf(0.84f), luma));
        const Value grad = g_.add(g_.abs(g_.ddx(luma)), g_.abs(g_.ddy(luma)));
        sky_grad_luma_ = grad;
        has_sky_grad_ = true;
        const Value edge_w = smooth01(g_.cf(0.0015f), g_.cf(0.018f), grad);
        const Value low_sat = smooth01(g_.cf(0.78f), g_.cf(0.22f), sat);
        const Value detail_gate = g_.mul(mag_w, g_.mul(cloud_luma, g_.max(edge_w, g_.mul(low_sat, g_.cf(0.55f)))));
        const Value eff_c = g_.cast(g_.load(0, g_.mul(g_.add(soft_view_row_, g_.cu(3)), g_.cu(4)), 4), f32);
        const Value anim_t = g_.mul(g_.extract(eff_c, 0), g_.cf(0.08f));
        // 3-octave rotated, irrational-ratio domain-warped FBM for organic cumulus wisps with zero periodic striping.
        const Value a1x = g_.add(g_.add(g_.mul(u, g_.cf(11.3f)), g_.mul(v, g_.cf(4.7f))), anim_t);
        const Value a1y = g_.sub(g_.sub(g_.mul(v, g_.cf(12.1f)), g_.mul(u, g_.cf(5.3f))), g_.mul(anim_t, g_.cf(0.6f)));
        const Value n1 = g_.mul(g_.sin(g_.add(a1x, g_.mul(g_.cos(a1y), g_.cf(1.15f)))),
                                g_.cos(g_.sub(a1y, g_.mul(g_.sin(a1x), g_.cf(1.05f)))));
        const Value a2x = g_.add(g_.sub(g_.mul(u, g_.cf(23.7f)), g_.mul(v, g_.cf(16.9f))), g_.mul(n1, g_.cf(1.4f)));
        const Value a2y = g_.add(g_.add(g_.mul(u, g_.cf(17.3f)), g_.mul(v, g_.cf(24.1f))), g_.mul(n1, g_.cf(1.3f)));
        const Value n2 = g_.mul(g_.sin(g_.add(a2x, g_.mul(g_.cos(a2y), g_.cf(0.95f)))),
                                g_.cos(g_.sub(a2y, g_.mul(g_.sin(a2x), g_.cf(0.95f)))));
        const Value a3x = g_.add(g_.add(g_.mul(u, g_.cf(41.9f)), g_.mul(v, g_.cf(27.3f))), g_.mul(n2, g_.cf(1.2f)));
        const Value a3y = g_.sub(g_.sub(g_.mul(v, g_.cf(43.1f)), g_.mul(u, g_.cf(28.7f))), g_.mul(n2, g_.cf(1.1f)));
        const Value n3 = g_.mul(g_.sin(a3x), g_.cos(a3y));
        const Value billow =
            g_.add(g_.add(g_.mul(n1, g_.cf(0.50f)), g_.mul(n2, g_.cf(0.32f))), g_.mul(n3, g_.cf(0.18f)));
        // Gentle sub-texel organic edge curl strictly along cloud transitions to turn smooth 128x128 blobs into wisps.
        const Value warp_amp = g_.mul(g_.mul(g_.max(inv_x, inv_y), g_.cf(0.38f)), g_.mul(mag_w, edge_w));
        const Value wu = g_.add(u, g_.mul(g_.add(g_.mul(n1, g_.cf(0.65f)), g_.mul(n2, g_.cf(0.35f))), warp_amp));
        const Value wv = g_.add(v, g_.mul(g_.sub(g_.mul(n2, g_.cf(0.65f)), g_.mul(n3, g_.cf(0.35f))), warp_amp));
        const Value s_warp = g_.sample_grad(map, g_.construct({wu, wv}), du_p, dv_p);
        const Value wr = g_.add(sr, g_.mul(g_.sub(g_.extract(s_warp, 0), sr), g_.mul(edge_w, g_.cf(0.42f))));
        const Value wg = g_.add(sg, g_.mul(g_.sub(g_.extract(s_warp, 1), sg), g_.mul(edge_w, g_.cf(0.42f))));
        const Value wb = g_.add(sb, g_.mul(g_.sub(g_.extract(s_warp, 2), sb), g_.mul(edge_w, g_.cf(0.42f))));
        const Value contrast = g_.add(one, g_.mul(billow, g_.mul(detail_gate, g_.cf(0.11f))));
        s_out = g_.construct({g_.clamp(g_.mul(wr, contrast), zero, one), g_.clamp(g_.mul(wg, contrast), zero, one),
                              g_.clamp(g_.mul(wb, contrast), zero, one), sa});
    } else if (!cutouts_ && (((constant(special_alpha_test) >> 24) != 0) || ((constant(special_flags) & 2) != 0))) {
        const Value luma =
            g_.add(g_.add(g_.mul(g_.extract(s_out, 0), g_.cf(0.2126f)), g_.mul(g_.extract(s_out, 1), g_.cf(0.7152f))),
                   g_.mul(g_.extract(s_out, 2), g_.cf(0.0722f)));
        sky_grad_luma_ = g_.add(g_.abs(g_.ddx(luma)), g_.abs(g_.ddy(luma)));
        has_sky_grad_ = true;
    }
    return s_out;
}

Value FragmentLowering::enhance_sky(Value color) {
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const auto lerp_v = [this](Value a, Value b, Value t) { return g_.add(a, g_.mul(g_.sub(b, a), t)); };
    const auto smooth01 = [this, zero, one](Value lo, Value hi, Value x) {
        const Value t = g_.clamp(g_.div(g_.sub(x, lo), g_.max(g_.sub(hi, lo), g_.cf(1e-5f))), zero, one);
        return g_.mul(g_.mul(t, t), g_.sub(g_.cf(3.0f), g_.mul(t, g_.cf(2.0f))));
    };
    const Value row0_word = g_.mul(soft_view_row_, g_.cu(4));
    const Value soft_b = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(8)), 4), f32);
    const Value eff_d = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(16)), 4), f32);
    const Value eff_e = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(20)), 4), f32);
    const Value eff_f = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(24)), 4), f32);
    const Value eff_g = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(28)), 4), f32);
    const Value eff_h = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(32)), 4), f32);
    const Value eff_i = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(36)), 4), f32);
    const Value eff_j = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(40)), 4), f32);

    // Reconstruct per-pixel C-infinity spherical world ray direction from frag_coord (eliminates low-poly 12-16
    // sided dome faceting in atmospheric haze, zenith depth, and directional Mie scattering).
    const Value frag = g_.frag_coord();
    const Value fx = g_.extract(frag, 0), fy = g_.extract(frag, 1);
    const Value ex = g_.add(g_.mul(fx, g_.extract(eff_e, 0)), g_.extract(eff_e, 1));
    const Value ey = g_.add(g_.mul(fy, g_.extract(eff_e, 2)), g_.extract(eff_e, 3));
    const Value p32 = g_.extract(soft_b, 1);
    const Value ez = g_.div(one, g_.sel(g_.gt(g_.abs(p32), g_.cf(1e-6f)), p32, g_.cf(-1.0f)));
    const Value wx = g_.add(g_.add(g_.mul(g_.extract(eff_f, 0), ex), g_.mul(g_.extract(eff_f, 1), ey)),
                            g_.mul(g_.extract(eff_f, 2), ez));
    const Value wy = g_.add(g_.add(g_.mul(g_.extract(eff_g, 0), ex), g_.mul(g_.extract(eff_g, 1), ey)),
                            g_.mul(g_.extract(eff_g, 2), ez));
    const Value wz = g_.add(g_.add(g_.mul(g_.extract(eff_h, 0), ex), g_.mul(g_.extract(eff_h, 1), ey)),
                            g_.mul(g_.extract(eff_h, 2), ez));
    const Value inv_w = g_.rsqrt(g_.max(g_.add(g_.add(g_.mul(wx, wx), g_.mul(wy, wy)), g_.mul(wz, wz)), g_.cf(1e-8f)));
    const Value wdx = g_.mul(wx, inv_w), wdy = g_.mul(wy, inv_w), wdz = g_.mul(wz, inv_w);

    Value r = g_.extract(color, 0), gv = g_.extract(color, 1), b = g_.extract(color, 2);
    const Value a = g_.extract(color, 3);
    const Value sky_luma =
        g_.add(g_.add(g_.mul(r, g_.cf(0.2126f)), g_.mul(gv, g_.cf(0.7152f))), g_.mul(b, g_.cf(0.0722f)));
    // Alpha-tested skybox materials emit discard_if before finish(); reuse the pre-discard luminance gradient to keep
    // the IR strictly free of derivative_after_discard while leaving non-discarding skyboxes bit-identical.
    const bool sky_discards =
        !cutouts_ && (((constant(special_alpha_test) >> 24) != 0) || ((constant(special_flags) & 2) != 0));
    const Value grad_luma = sky_discards ? (has_sky_grad_ ? sky_grad_luma_ : zero)
                                         : g_.add(g_.abs(g_.ddx(sky_luma)), g_.abs(g_.ddy(sky_luma)));

    // 1) Visible, art-faithful spherical aerial perspective & Rayleigh zenith depth derived strictly from the scene's
    // own fog & sky colors. Strictly gated by active scene fog and luminance so dark unfogged space domes stay black.
    const Value has_fog = g_.gt(g_.extract(eff_i, 2), g_.cf(0.5f));
    const Value fr = g_.extract(eff_j, 0), fg = g_.extract(eff_j, 1), fb = g_.extract(eff_j, 2);
    const Value fog_luma =
        g_.add(g_.add(g_.mul(fr, g_.cf(0.2126f)), g_.mul(fg, g_.cf(0.7152f))), g_.mul(fb, g_.cf(0.0722f)));
    const Value lit_gate = smooth01(g_.cf(0.04f), g_.cf(0.22f), g_.max(sky_luma, fog_luma));
    const Value atmo_on = g_.sel(has_fog, lit_gate, zero);

    // Subtle Rayleigh spherical zenith richness: deepens upper-dome clarity and dissolves 12-sided vertex banding.
    const Value zenith_t = smooth01(g_.cf(0.18f), g_.cf(0.85f), wdy);
    const Value z_sat = g_.add(one, g_.mul(g_.mul(zenith_t, atmo_on), g_.cf(0.18f)));
    const Value z_gain = g_.sub(one, g_.mul(g_.mul(zenith_t, atmo_on), g_.cf(0.10f)));
    r = g_.clamp(g_.mul(g_.max(lerp_v(sky_luma, r, z_sat), zero), z_gain), zero, one);
    gv = g_.clamp(g_.mul(g_.max(lerp_v(sky_luma, gv, z_sat), zero), z_gain), zero, one);
    b = g_.clamp(g_.mul(g_.max(lerp_v(sky_luma, b, z_sat), zero), z_gain), zero, one);

    // Broad horizon atmospheric mist (peaks along the horizon behind treelines/cliffs and feathers smoothly skyward).
    const Value h_pos = g_.max(g_.add(wdy, g_.cf(0.05f)), zero);
    const Value h_exp = g_.exp2(g_.mul(h_pos, g_.cf(-3.8f * 1.442695f)));
    const Value h_band = g_.mul(h_exp, smooth01(g_.cf(-0.35f), g_.cf(-0.02f), wdy));
    const Value haze_w = g_.mul(g_.mul(h_band, atmo_on), g_.cf(0.56f));
    const Value hr = g_.clamp(g_.add(lerp_v(fr, r, g_.cf(0.25f)), g_.cf(0.04f)), zero, one);
    const Value hg = g_.clamp(g_.add(lerp_v(fg, gv, g_.cf(0.25f)), g_.cf(0.04f)), zero, one);
    const Value hb = g_.clamp(g_.add(lerp_v(fb, b, g_.cf(0.25f)), g_.cf(0.05f)), zero, one);
    r = lerp_v(r, hr, haze_w);
    gv = lerp_v(gv, hg, haze_w);
    b = lerp_v(b, hb, haze_w);

    // 2) Dual-lobe directional Mie sun/moon atmospheric halo + cloud silver-lining when a key light is above horizon.
    const Value has_dir_key = g_.gt(g_.extract(eff_i, 1), g_.cf(0.5f));
    const Value kx = g_.extract(eff_f, 3), ky = g_.extract(eff_g, 3), kz = g_.extract(eff_h, 3);
    const Value sun_above = g_.land(has_dir_key, g_.gt(ky, g_.cf(0.06f)));
    const Value cos_sun = g_.add(g_.add(g_.mul(wdx, kx), g_.mul(wdy, ky)), g_.mul(wdz, kz));
    const auto hg_sky = [this](Value ca, float gv_f) {
        const float g2 = gv_f * gv_f;
        const Value den = g_.max(g_.sub(g_.cf(1.0f + g2), g_.mul(g_.cf(2.0f * gv_f), ca)), g_.cf(0.025f));
        return g_.div(g_.cf((1.0f - g2) / 12.5663706f), g_.mul(den, g_.sqrt(den)));
    };
    const Value mie_wide = g_.clamp(g_.mul(hg_sky(cos_sun, 0.74f), g_.cf(0.42f)), zero, g_.cf(0.55f));
    const Value mie_core = g_.clamp(g_.mul(hg_sky(cos_sun, 0.93f), g_.cf(0.06f)), zero, g_.cf(0.45f));
    const Value sky_up = smooth01(g_.cf(-0.08f), g_.cf(0.16f), wdy);
    const Value cloud_rim =
        g_.mul(smooth01(g_.cf(0.002f), g_.cf(0.022f), grad_luma), smooth01(g_.cf(0.28f), g_.cf(0.75f), sky_luma));
    const Value sun_align = smooth01(g_.cf(-0.10f), g_.cf(0.85f), cos_sun);
    const Value silver = g_.mul(g_.mul(cloud_rim, sun_align), g_.cf(0.22f));
    const Value mie_total = g_.add(g_.mul(g_.add(mie_wide, mie_core), g_.cf(0.36f)), silver);
    const Value mie_w = g_.sel(sun_above, g_.mul(g_.mul(mie_total, sky_up), atmo_on), zero);
    const Value kr = g_.sqrt(g_.max(g_.extract(eff_d, 1), zero));
    const Value kg = g_.sqrt(g_.max(g_.extract(eff_d, 2), zero));
    const Value kb = g_.sqrt(g_.max(g_.extract(eff_d, 3), zero));
    r = g_.clamp(g_.add(r, g_.mul(kr, mie_w)), zero, one);
    gv = g_.clamp(g_.add(gv, g_.mul(kg, mie_w)), zero, one);
    b = g_.clamp(g_.add(b, g_.mul(kb, mie_w)), zero, one);

    // 3) Interleaved Gradient Noise (IGN) zero-mean anti-banding dithering (~0.6 LSB).
    const auto frac_v = [this](Value x) { return g_.sub(x, floor_of(g_, x)); };
    const Value ign = frac_v(
        g_.mul(frac_v(g_.add(g_.mul(fx, g_.cf(0.06711056f)), g_.mul(fy, g_.cf(0.00583715f)))), g_.cf(52.9829189f)));
    const Value dither = g_.mul(g_.sub(ign, g_.cf(0.5f)), g_.cf(1.4f / 255.0f));
    r = g_.clamp(g_.add(r, dither), zero, one);
    gv = g_.clamp(g_.add(gv, dither), zero, one);
    b = g_.clamp(g_.add(b, dither), zero, one);
    return g_.construct({r, gv, b, a});
}

Value FragmentLowering::improved_effect(Value color) {
    // Subtractive/darkening blends and G1 neutral mode (!effect_hdr) pass through completely untouched.
    if (variant_.effect_subtractive || !variant_.effect_hdr) {
        return color;
    }
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    const auto lerp_v = [this](Value a, Value b, Value t) { return g_.add(a, g_.mul(g_.sub(b, a), t)); };
    const auto smooth01 = [this, zero, one](Value lo, Value hi, Value x) {
        const Value t = g_.clamp(g_.div(g_.sub(x, lo), g_.max(g_.sub(hi, lo), g_.cf(1e-5f))), zero, one);
        return g_.mul(g_.mul(t, t), g_.sub(g_.cf(3.0f), g_.mul(t, g_.cf(2.0f))));
    };
    const auto dot3_v = [this](const F3& a, const F3& b) {
        return g_.add(g_.add(g_.mul(a[0], b[0]), g_.mul(a[1], b[1])), g_.mul(a[2], b[2]));
    };
    const auto luma3 = [this](Value cr, Value cg, Value cb) {
        return g_.add(g_.add(g_.mul(cr, g_.cf(0.2126f)), g_.mul(cg, g_.cf(0.7152f))), g_.mul(cb, g_.cf(0.0722f)));
    };
    const auto decode_srgb = [this, zero, one](Value x) {
        const Value c = g_.clamp(x, zero, one);
        return g_.mul(
            c, g_.add(g_.mul(c, g_.add(g_.mul(c, g_.cf(0.305306011f)), g_.cf(0.682171111f))), g_.cf(0.012522878f)));
    };
    // Phase function P(cos theta) = 0.75 + 0.25 * 4*pi * HG(cos theta, g = 0.40); spherical mean = 1.0.
    const auto phase_fn = [this](Value cos_th) {
        constexpr float g_val = 0.40f;
        constexpr float g2 = g_val * g_val;
        const Value denom = g_.max(g_.sub(g_.cf(1.0f + g2), g_.mul(g_.cf(2.0f * g_val), cos_th)), g_.cf(0.08f));
        const Value hg4pi = g_.div(g_.cf(1.0f - g2), g_.mul(denom, g_.sqrt(denom)));
        return g_.add(g_.cf(0.75f), g_.mul(g_.cf(0.25f), hg4pi));
    };

    const Value row0_word = g_.mul(soft_view_row_, g_.cu(4));
    const Value soft_a = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(4)), 4), f32);
    const Value soft_b = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(8)), 4), f32);
    const Value eff_c = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(12)), 4), f32);
    const Value eff_d = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(16)), 4), f32);
    const Value eff_e = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(20)), 4), f32);
    const Value eff_k = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(44)), 4), f32);
    const Value debug_view = g_.load(0, g_.add(row0_word, g_.cu(47)));
    const Value eff_l = g_.cast(g_.load(0, g_.add(row0_word, g_.cu(48)), 4), f32);

    const Value scatter_bias = g_.extract(eff_k, 0);
    const Value emission_exposure = g_.extract(eff_k, 1);
    const Value ambient_floor = g_.extract(eff_k, 2);
    const F3 fallback_amb{g_.extract(eff_l, 0), g_.extract(eff_l, 1), g_.extract(eff_l, 2)};
    const Value key_scale = g_.extract(eff_l, 3);
    const F3 key_dir{g_.extract(eff_c, 2), g_.extract(eff_c, 3), g_.extract(eff_d, 0)};
    const F3 key_col{g_.extract(eff_d, 1), g_.extract(eff_d, 2), g_.extract(eff_d, 3)};

    // Per-draw packed effect metadata in fragment block words 66 & 67.
    const Value r_block = fword(effect_thickness_word);
    const Value wm = g_.extract(eff_c, 1);
    const Value default_r = g_.sel(g_.gt(wm, g_.cf(1e-4f)), g_.mul(wm, g_.cf(0.45f)), g_.cf(0.45f));
    const Value half_thickness = g_.sel(g_.gt(r_block, g_.cf(1e-4f)), r_block, default_r);
    const Value pack = word(effect_pack_word);
    const Value tex_mean_sat = g_.mul(g_.to(g_.band(pack, g_.cu(255)), f32), g_.cf(1.0f / 255.0f));
    const Value tex_has_stats = g_.ne(g_.band(g_.shr(pack, g_.cu(25)), g_.cu(1)), g_.cu(0));
    const Value hint = g_.band(g_.shr(pack, g_.cu(26)), g_.cu(3));
    const Value is_add = g_.ne(g_.band(g_.shr(pack, g_.cu(28)), g_.cu(1)), g_.cu(0));
    const Value src_one = g_.ne(g_.band(g_.shr(pack, g_.cu(29)), g_.cu(1)), g_.cu(0));
    const Value emissive_draw = g_.ne(g_.band(g_.shr(pack, g_.cu(30)), g_.cu(1)), g_.cu(0));

    // Post-TEV sRGB input, linear added energy C, G5 exact zero-box gate g_0, and emission/scattering split w_e.
    const Value r_s = g_.clamp(g_.extract(color, 0), zero, one);
    const Value g_s = g_.clamp(g_.extract(color, 1), zero, one);
    const Value b_s = g_.clamp(g_.extract(color, 2), zero, one);
    const Value a_t = g_.clamp(g_.extract(color, 3), zero, one);

    const Value c_scale = g_.sel(src_one, one, a_t);
    const Value eff_sr = g_.mul(r_s, c_scale);
    const Value eff_sg = g_.mul(g_s, c_scale);
    const Value eff_sb = g_.mul(b_s, c_scale);
    const Value y_s = luma3(eff_sr, eff_sg, eff_sb);
    const Value g_0 = smooth01(g_.cf(2.0f / 255.0f), g_.cf(5.0f / 255.0f), y_s);

    const Value c_lin_r = decode_srgb(r_s);
    const Value c_lin_g = decode_srgb(g_s);
    const Value c_lin_b = decode_srgb(b_s);
    const F3 c_lin{g_.mul(c_lin_r, c_scale), g_.mul(c_lin_g, c_scale), g_.mul(c_lin_b, c_scale)};

    const Value p_raw = g_.max(r_s, g_.max(g_s, b_s));
    const Value min_raw = g_.min(r_s, g_.min(g_s, b_s));
    const Value sat_s = g_.div(g_.sub(p_raw, min_raw), g_.max(p_raw, g_.cf(1e-4f)));
    const Value p_eff = g_.max(eff_sr, g_.max(eff_sg, eff_sb));
    const Value min_eff = g_.min(eff_sr, g_.min(eff_sg, eff_sb));
    const Value eff_chroma = g_.sub(p_eff, min_eff);
    const Value stat_chroma = g_.sel(tex_has_stats, g_.mul(tex_mean_sat, p_eff), eff_chroma);
    const Value chr_signal = g_.max(eff_chroma, g_.mul(stat_chroma, g_.cf(0.75f)));
    const Value s_hot = smooth01(g_.cf(0.88f), g_.cf(0.99f), p_eff);
    const Value s_chr =
        g_.mul(smooth01(g_.cf(0.06f), g_.cf(0.22f), chr_signal), smooth01(g_.cf(0.80f), g_.cf(0.94f), sat_s));
    const Value w_e0_add = g_.max(s_hot, s_chr);
    const Value w_e0_glow =
        g_.max(smooth01(g_.cf(0.25f), g_.cf(0.55f), sat_s), smooth01(g_.cf(0.75f), g_.cf(0.95f), p_raw));
    const Value w_e_auto = g_.sel(emissive_draw, g_.max(w_e0_add, w_e0_glow), g_.sel(is_add, w_e0_add, zero));
    const Value w_e_base =
        g_.sel(g_.eq(hint, g_.cu(1)), one,
               g_.sel(g_.eq(hint, g_.cu(2)), zero, g_.sel(g_.eq(hint, g_.cu(3)), w_e0_add, w_e_auto)));
    const Value w_e = g_.clamp(g_.sub(w_e_base, g_.mul(g_.cf(0.45f), scatter_bias)), zero, one);

    const Value soft_fade = (variant_.soft_particle != 0 && has_soft_depth_) ? effect_soft_fade_ : one;
    const Value soft_fade_emit = (variant_.soft_particle != 0 && has_soft_depth_) ? effect_soft_fade_emit_ : one;
    const Value c_peak = g_.max(c_lin[0], g_.max(c_lin[1], c_lin[2]));
    const Value cov_add = g_.mul(g_.clamp(g_.mul(c_peak, g_.cf(1.5f)), zero, one), g_0);
    const Value cov_alpha = g_.mul(a_t, g_0);
    const Value cov = g_.sel(is_add, cov_add, cov_alpha);
    const Value one_minus_we = g_.sub(one, w_e);
    const Value a_s = g_.mul(g_.mul(one_minus_we, cov), soft_fade);
    const Value scatter_w = g_.mul(g_.mul(one_minus_we, soft_fade), g_0);
    const F3 as_a{g_.mul(c_lin[0], scatter_w), g_.mul(c_lin[1], scatter_w), g_.mul(c_lin[2], scatter_w)};

    // Reconstruct eye-space position and unit camera->fragment direction for shadows, phase function, and point lights.
    const Value frag = g_.frag_coord();
    const Value fz = g_.extract(frag, 2);
    const Value ndc_z = g_.mul(g_.sub(fz, g_.extract(soft_b, 3)), g_.extract(soft_a, 3));
    const Value denom_z = g_.sub(g_.mul(ndc_z, g_.extract(soft_b, 1)), g_.extract(soft_b, 2));
    const Value safe_denom = g_.sel(g_.gt(g_.abs(denom_z), g_.cf(1e-6f)), denom_z, g_.cf(1e-6f));
    const Value w_from_z = g_.div(g_.extract(soft_b, 0), safe_denom);
    const Value valid_w = g_.land(g_.gt(w_from_z, zero), g_.lt(w_from_z, g_.cf(1.0e6f)));
    const Value fw = g_.div(one, g_.max(g_.extract(frag, 3), g_.cf(1e-6f)));
    const Value eye_w = g_.sel(valid_w, w_from_z, fw);
    const Value fx = g_.extract(frag, 0), fy = g_.extract(frag, 1);
    const Value ex = g_.mul(g_.add(g_.mul(fx, g_.extract(eff_e, 0)), g_.extract(eff_e, 1)), eye_w);
    const Value ey = g_.mul(g_.add(g_.mul(fy, g_.extract(eff_e, 2)), g_.extract(eff_e, 3)), eye_w);
    const Value p32 = g_.extract(soft_b, 1);
    const Value safe_p32 = g_.sel(g_.gt(g_.abs(p32), g_.cf(1e-6f)), p32, g_.cf(-1.0f));
    const Value ez = g_.div(eye_w, safe_p32);
    const F3 eye_pos{ex, ey, ez};
    const Value eye_len2 = g_.max(dot3_v(eye_pos, eye_pos), g_.cf(1e-8f));
    const Value inv_eye = g_.rsqrt(eye_len2);
    const F3 view_dir{g_.mul(ex, inv_eye), g_.mul(ey, inv_eye), g_.mul(ez, inv_eye)};

    // 1) Ambient irradiance from unboosted 6-axis isotropic probe (never normalized, never multiplied by V_key).
    Value probe_ok{};
    const F3 probe_raw = sample_effect_probe_iso(row0_word, probe_ok);
    const F3 i_probe{g_.sel(probe_ok, probe_raw[0], fallback_amb[0]), g_.sel(probe_ok, probe_raw[1], fallback_amb[1]),
                     g_.sel(probe_ok, probe_raw[2], fallback_amb[2])};
    const F3 i_ambient{g_.max(i_probe[0], ambient_floor), g_.max(i_probe[1], ambient_floor),
                       g_.max(i_probe[2], ambient_floor)};
    const Value floor_engaged =
        g_.land(g_.gt(ambient_floor, g_.cf(1e-5f)), g_.lt(luma3(i_probe[0], i_probe[1], i_probe[2]), ambient_floor));

    // 2) Direct key shadow visibility (guarded by need_scatter so pure emissive & black gutter pixels skip lookups).
    const Value need_scatter = g_.lor(g_.gt(scatter_w, g_.cf(1e-4f)), g_.ge(debug_view, g_.cu(7)));
    const Value zero3 = g_.zero(of(f32, 3));
    const Value u_scr = g_.clamp(g_.mul(fx, g_.extract(soft_a, 0)), zero, one);
    const Value v_scr = g_.clamp(g_.mul(fy, g_.extract(soft_a, 1)), zero, one);
    g_.if_begin(need_scatter);
    Value v_key_in = zero;
    Value vol_v_pt_in = one;
    {
        if (variant_.effect_shadows == 2) {
            const Value d_step = g_.min(g_.mul(half_thickness, g_.cf(0.66f)), g_.mul(g_.sqrt(eye_len2), g_.cf(0.45f)));
            const Value w_step = g_.min(g_.mul(d_step, g_.mul(eye_w, inv_eye)), g_.mul(eye_w, g_.cf(0.45f)));
            Value vol_v_key{};
            sample_effect_volume(u_scr, v_scr, eye_w, w_step, row0_word, vol_v_key, vol_v_pt_in);
            v_key_in = g_.sel(g_.gt(key_scale, g_.cf(1e-4f)), vol_v_key, zero);
        } else if (variant_.effect_shadows == 1) {
            v_key_in = effect_shadow_visibility(eye_pos, view_dir, half_thickness, key_dir);
        } else {
            v_key_in = g_.sel(g_.gt(key_scale, g_.cf(1e-4f)), one, zero);
        }
    }
    g_.if_end();
    const Value v_key = g_.if_merge(zero, v_key_in);
    const Value vol_v_pt = g_.if_merge(one, vol_v_pt_in);
    const F3 e_key{g_.mul(key_col[0], key_scale), g_.mul(key_col[1], key_scale), g_.mul(key_col[2], key_scale)};
    const Value key_phase = phase_fn(dot3_v(view_dir, key_dir));
    const Value key_mul = g_.mul(v_key, key_phase);
    const F3 i_key{g_.mul(e_key[0], key_mul), g_.mul(e_key[1], key_mul), g_.mul(e_key[2], key_mul)};

    // 3) Binned dynamic point lights (top-level loop with 0 trip count when !need_scatter) + decoupled volume V_pt.
    Value v_pt = one;
    Value pts_rgb = zero3;
    if (variant_.effect_lights) {
        const auto lrow = [this](Value word_idx) { return g_.cast(g_.load(1, word_idx, 4), f32); };
        const auto dot_pt = [this](Value m, const F3& p) {
            return g_.add(g_.add(g_.mul(g_.extract(m, 0), p[0]), g_.mul(g_.extract(m, 1), p[1])),
                          g_.add(g_.mul(g_.extract(m, 2), p[2]), g_.extract(m, 3)));
        };
        const Value view_slot = g_.load(0, g_.add(row0_word, g_.cu(3)));
        const Value header = g_.load(1, view_slot);
        const Value h4 = g_.mul(header, g_.cu(4));
        const Value slices = lrow(g_.add(h4, g_.cu(12)));
        const Value ray_stops = g_.load(1, g_.add(h4, g_.cu(14)));
        const Value words = g_.load(1, g_.add(h4, g_.cu((light_header_rows - 1) * 4)), 4);
        const Value dims = g_.extract(words, 3);
        const Value nx = g_.band(dims, g_.cu(255)), ny = g_.band(g_.shr(dims, g_.cu(8)), g_.cu(255));
        const Value nz = g_.band(g_.shr(dims, g_.cu(16)), g_.cu(255));
        const Value gw = g_.max(dot_pt(lrow(g_.add(h4, g_.cu(8))), eye_pos), g_.cf(1e-6f));
        const auto cell = [this, zero](Value val, Value n) {
            const Value last = g_.sub(n, g_.cu(1));
            return g_.min(g_.to(g_.clamp(val, zero, g_.to(last, f32)), u32), last);
        };
        const Value cx = cell(g_.div(dot_pt(lrow(h4), eye_pos), gw), nx);
        const Value cy = cell(g_.div(dot_pt(lrow(g_.add(h4, g_.cu(4))), eye_pos), gw), ny);
        const Value cz = cell(g_.add(g_.mul(g_.log2(gw), g_.extract(slices, 0)), g_.extract(slices, 1)), nz);
        const Value at_cell = g_.add(g_.mul(g_.add(g_.mul(cz, ny), cy), nx), cx);
        const Value cell_word = g_.load(1, g_.add(g_.extract(words, 1), at_cell));
        const Value first = g_.band(cell_word, g_.cu((1u << 23) - 1u));
        const Value raw_count = g_.shr(cell_word, g_.cu(23));
        const Value count = g_.sel(need_scatter, raw_count, g_.cu(0));
        const Value light_words = g_.extract(words, 0), index_words = g_.extract(words, 2);

        const Value li = g_.loop_begin(count);
        const Value acc = g_.loop_carry(zero3);
        const Value best_contrib = variant_.effect_shadows == 2 ? g_.loop_carry(zero3) : zero3;
        const Value best_score = variant_.effect_shadows == 2 ? g_.loop_carry(zero) : zero;

        const Value k = g_.add(first, li);
        const Value idx_word = g_.load(1, g_.add(index_words, g_.shr(k, g_.cu(2))));
        const Value lidx = g_.band(g_.shr(idx_word, g_.mul(g_.band(k, g_.cu(3)), g_.cu(8))), g_.cu(255));
        const Value l8 = g_.add(light_words, g_.mul(lidx, g_.cu(8)));
        const Value place = lrow(l8);
        const F3 d{g_.sub(g_.extract(place, 0), ex), g_.sub(g_.extract(place, 1), ey),
                   g_.sub(g_.extract(place, 2), ez)};
        const Value d2 = dot3_v(d, d);
        const Value reach = g_.extract(place, 3);
        const Value reach2 = g_.mul(reach, reach);
        const Value within = g_.lt(d2, reach2);
        g_.if_begin(within);
        const Value lcol = lrow(g_.add(l8, g_.cu(4)));
        const Value kind = g_.extract(lcol, 3);
        const Value falloff = eval_light_falloff(g_, d2, reach2, kind);
        const Value inv_d = g_.rsqrt(g_.max(d2, g_.cf(1e-12f)));
        const F3 ldir{g_.mul(d[0], inv_d), g_.mul(d[1], inv_d), g_.mul(d[2], inv_d)};
        const Value ph = g_.sel(g_.gt(d2, g_.cf(1e-10f)), phase_fn(dot3_v(view_dir, ldir)), one);
        const Value lrgb = g_.construct({g_.extract(lcol, 0), g_.extract(lcol, 1), g_.extract(lcol, 2)});
        const Value contrib = g_.mul(lrgb, g_.mul(falloff, ph));
        const Value acc_in = g_.add(acc, contrib);
        Value bc_in{}, bs_in{};
        if (variant_.effect_shadows == 2) {
            const Value stop = g_.cast(g_.load(1, g_.add(ray_stops, lidx)), f32);
            const Value score = luma3(g_.extract(contrib, 0), g_.extract(contrib, 1), g_.extract(contrib, 2));
            const Value better = g_.land(g_.ge(stop, zero), g_.gt(score, best_score));
            bc_in = g_.sel(better, contrib, best_contrib);
            bs_in = g_.sel(better, score, best_score);
        }
        g_.if_end();
        const Value acc_next = g_.if_merge(acc, acc_in);
        if (variant_.effect_shadows == 2) {
            const Value bc_next = g_.if_merge(best_contrib, bc_in);
            const Value bs_next = g_.if_merge(best_score, bs_in);
            g_.loop_next(acc, acc_next);
            g_.loop_next(best_contrib, bc_next);
            g_.loop_next(best_score, bs_next);
        } else {
            g_.loop_next(acc, acc_next);
        }
        g_.loop_end();

        pts_rgb = acc;
        if (variant_.effect_shadows == 2) {
            v_pt = g_.sel(g_.gt(best_score, g_.cf(1e-4f)), vol_v_pt, one);
            pts_rgb = g_.sub(acc, g_.mul(best_contrib, g_.sub(one, v_pt)));
        }
    }
    const F3 i_points{g_.extract(pts_rgb, 0), g_.extract(pts_rgb, 1), g_.extract(pts_rgb, 2)};

    // 4) Combine scattering irradiance L_scene (fixed reference L_ref = 0.56) and shadow-invariant emission E.
    const Value inv_l_ref = g_.cf(1.0f / 0.56f);
    const F3 l_scene{g_.mul(g_.add(g_.add(i_ambient[0], i_key[0]), i_points[0]), inv_l_ref),
                     g_.mul(g_.add(g_.add(i_ambient[1], i_key[1]), i_points[1]), inv_l_ref),
                     g_.mul(g_.add(g_.add(i_ambient[2], i_key[2]), i_points[2]), inv_l_ref)};
    const F3 scatter_out{g_.mul(as_a[0], l_scene[0]), g_.mul(as_a[1], l_scene[1]), g_.mul(as_a[2], l_scene[2])};

    const Value y_env = luma3(i_ambient[0], i_ambient[1], i_ambient[2]);
    const Value ev_scene = g_.clamp(g_.div(g_.cf(0.32f), g_.max(y_env, g_.cf(0.08f))), g_.cf(0.85f), g_.cf(1.35f));
    const Value f_exp = g_.exp2(g_.mul(g_.log2(ev_scene), g_.sub(one, emission_exposure)));
    const Value emit_scale = g_.mul(g_.mul(g_.mul(w_e, g_.cf(1.25f)), f_exp), g_.mul(soft_fade_emit, g_0));
    const F3 emit_out{g_.mul(c_lin[0], emit_scale), g_.mul(c_lin[1], emit_scale), g_.mul(c_lin[2], emit_scale)};

    const Value normal_out = g_.construct({g_.add(emit_out[0], scatter_out[0]), g_.add(emit_out[1], scatter_out[1]),
                                           g_.add(emit_out[2], scatter_out[2]), a_s});

    // 5) Stage 3 diagnostic views (3: E alone, 4: scattering alone, 5..10: false-color maps over black).
    const Value is_dbg = g_.ge(debug_view, g_.cu(3));
    g_.if_begin(is_dbg);
    Value dbg_out{};
    {
        const auto false_color = [&](Value val) -> F3 {
            const Value t = g_.clamp(val, zero, one);
            const Value lo = g_.le(t, g_.cf(0.5f));
            const Value s0 = g_.mul(t, g_.cf(2.0f));
            const Value s1 = g_.sub(s0, one);
            const Value cr = g_.sel(lo, lerp_v(g_.cf(0.08f), g_.cf(0.10f), s0), lerp_v(g_.cf(0.10f), g_.cf(1.00f), s1));
            const Value cg = g_.sel(lo, lerp_v(g_.cf(0.12f), g_.cf(0.80f), s0), lerp_v(g_.cf(0.80f), g_.cf(0.90f), s1));
            const Value cb = g_.sel(lo, lerp_v(g_.cf(0.55f), g_.cf(0.55f), s0), lerp_v(g_.cf(0.55f), g_.cf(0.15f), s1));
            return {cr, cg, cb};
        };
        const Value cov_vis = g_.clamp(g_.max(g_.mul(cov, lerp_v(soft_fade, soft_fade_emit, w_e)), a_s), zero, one);
        const Value amb_vis = g_.clamp(g_.mul(luma3(i_ambient[0], i_ambient[1], i_ambient[2]), g_.cf(1.5f)), zero, one);
        const Value scalar_v = g_.sel(
            g_.eq(debug_view, g_.cu(5)), w_e,
            g_.sel(g_.eq(debug_view, g_.cu(6)), a_s,
                   g_.sel(g_.eq(debug_view, g_.cu(7)), v_key, g_.sel(g_.eq(debug_view, g_.cu(8)), v_pt, amb_vis))));
        const F3 fc = false_color(scalar_v);
        const Value is_floor = g_.eq(debug_view, g_.cu(10));
        const Value fcr = g_.sel(is_floor, g_.sel(floor_engaged, one, g_.cf(0.15f)), fc[0]);
        const Value fcg = g_.sel(is_floor, g_.sel(floor_engaged, zero, g_.cf(0.15f)), fc[1]);
        const Value fcb = g_.sel(is_floor, g_.sel(floor_engaged, g_.cf(0.80f), g_.cf(0.15f)), fc[2]);
        const Value fc_out = g_.construct({g_.mul(fcr, cov_vis), g_.mul(fcg, cov_vis), g_.mul(fcb, cov_vis), cov_vis});
        const Value e_only = g_.construct({emit_out[0], emit_out[1], emit_out[2], zero});
        const Value s_only = g_.construct({scatter_out[0], scatter_out[1], scatter_out[2], a_s});
        dbg_out = g_.sel(g_.eq(debug_view, g_.cu(3)), e_only, g_.sel(g_.eq(debug_view, g_.cu(4)), s_only, fc_out));
    }
    g_.if_end();
    return g_.if_merge(normal_out, dbg_out);
}

Value FragmentLowering::soft_faded(Value color) {
    sample_soft_depth();
    const Value fade = effect_soft_fade_;
    const Value c0 = g_.extract(color, 0);
    const Value c1 = g_.extract(color, 1);
    const Value c2 = g_.extract(color, 2);
    const Value c3 = g_.extract(color, 3);
    if (variant_.soft_particle == 2) {
        return g_.construct({g_.mul(c0, fade), g_.mul(c1, fade), g_.mul(c2, fade), g_.mul(c3, fade)});
    }
    return g_.construct({c0, c1, c2, g_.mul(c3, fade)});
}

void FragmentLowering::finish(Value color, Value z) {
    // A surface variant writes the march's eye position and face alone: its discards stay, and what they read.
    if (variant_.reflects == reflects_surface) {
        (void)color;
        surface();
        if (variant_.combiner == combiner_early_depth) {
            g_.set_early_fragment_tests();
        }
        return;
    }
    // A caster writes the maps' depth alone: its discards stay, and what they read. A blocker's fragment is kept
    // only beyond the nearest caster: its cascade's layer of the maps at its position, compared with its depth,
    // shows a caster in front of it on any of the four texels it reads, whose corner its center is. Every caster's
    // depth is written after its discards, also under GX's early depth: the color keeps the depth of what its alpha
    // test discards, but the light passes a cut-out's holes in the maps as it does under rays (ray_cutouts.hpp).
    if (variant_.caster) {
        if (variant_.blocker) {
            const Value frag = g_.frag_coord();
            const Value row = g_.cast(g_.uniform_load(0, g_.cu(0)), f32);
            const Value mode = g_.extract(row, 3);
            const Value at = g_.construct({g_.mul(g_.extract(frag, 0), g_.extract(row, 1)),
                                           g_.mul(g_.extract(frag, 1), g_.extract(row, 2)), g_.extract(row, 0)});
            const Value frag_z = g_.extract(frag, 2);
            const Value zero = g_.cf(0.0f);
            // mode < 0: prelit pre-pass (keep all fragments); mode == 0: blocker pass (discard where z <= caster);
            // mode > 0: sunlit world caster (discard where prelit blocker < z - mode; floor ref at 1e-5 so if both
            // an enclosing roof and a high overhead caster clamp to z = 0, the overhead caster is still blocked).
            const Value sunlit_ref = g_.max(g_.sub(frag_z, mode), g_.cf(1.0e-5f));
            const Value ref = g_.sel(g_.gt(mode, zero), sunlit_ref, frag_z);
            const Value cmp = g_.sample_compare(shadow_texture_slot, at, ref);
            const Value drop_blocker = g_.gt(cmp, g_.cf(0.999f));
            const Value drop_sunlit = g_.lt(cmp, g_.cf(0.75f));
            const Value drop =
                g_.sel(g_.lt(mode, zero), g_.cb(false), g_.sel(g_.gt(mode, zero), drop_sunlit, drop_blocker));
            g_.discard_if(drop);
        }
        return;
    }
    if (variant_.reflects != reflects_none) {
        color = reflected(color);
    }
    if (variant_.soft_particle != 0 && (variant_.effect_hdr || variant_.effect_fx == 0)) {
        sample_soft_depth();
    }
    if (variant_.effect_fx != 0) {
        color = improved_effect(color);
    }
    if (variant_.soft_particle != 0 && variant_.effect_fx == 0) {
        color = soft_faded(color);
    }
    if (variant_.sky) {
        color = enhance_sky(color);
    }
    g_.color_out(color, 0);
    if (variant_.motion) {
        const Value current = g_.varying(10, of(f32, 4), Interpolation::smooth);
        const Value previous = g_.varying(11, of(f32, 4), Interpolation::smooth);
        const auto moved = [this, current, previous](uint32_t k) {
            return g_.sub(g_.div(g_.extract(previous, k), g_.extract(previous, 3)),
                          g_.div(g_.extract(current, k), g_.extract(current, 3)));
        };
        g_.color_out(g_.construct({moved(0), moved(1)}), 1);
    }
    if (variant_.combiner == combiner_writes_depth) {
        g_.depth_out(z);
    }
    if (variant_.depth_color) {
        g_.color_out(z, variant_.motion ? 2 : 1);
    }
    // The cover's mark: 1 - z, then the share of what is behind that the blend hides, none for a cutout.
    if (variant_.cover != cover_none) {
        const Value zero = g_.cf(0.0f);
        const Value one = g_.cf(1.0f);
        Value depth_mark = g_.sub(one, z);
        Value hidden = variant_.cover == cover_cutout ? zero : one;
        if (variant_.cover == cover_alpha || variant_.cover == cover_inv_alpha) {
            hidden = g_.extract(color, 3);
        } else if (variant_.cover == cover_color || variant_.cover == cover_inv_color) {
            hidden = g_.mul(g_.add(g_.add(g_.extract(color, 0), g_.extract(color, 1)), g_.extract(color, 2)),
                            g_.cf(1.0f / 3.0f));
        }
        if (variant_.cover == cover_inv_alpha || variant_.cover == cover_inv_color) {
            hidden = g_.sub(one, hidden);
        }
        g_.color_out(g_.construct({depth_mark, hidden, zero, zero}),
                     1 + (variant_.motion ? 1 : 0) + (variant_.depth_color ? 1 : 0));
    }
    if (variant_.combiner == combiner_early_depth) {
        g_.set_early_fragment_tests();
    }
}

// d + lerp(a, b, c) or d - lerp(a, b, c), with the bias and the scale, in fractions of 255.
Value FragmentLowering::float_regular(Value a, Value b, Value c, Value d, uint32_t op, uint32_t bias, uint32_t scale) {
    const Value lerp = g_.add(a, g_.mul(g_.sub(b, a), c));
    Value result = d;
    if (bias == 1 || bias == 2) {
        result = g_.add(result, g_.cf(bias == 1 ? 128.0f / 255.0f : -128.0f / 255.0f));
    }
    result = op == 1 ? g_.sub(result, lerp) : g_.add(result, lerp);
    if (scale != 0) {
        result = g_.mul(result, g_.cf(scale == 1 ? 2.0f : scale == 2 ? 4.0f : 0.5f));
    }
    return result;
}

// The compare of the 8-bit alpha that a, 0 to 255 and not rounded, rounds to, against ref: by the half steps
// either side of ref.
Value FragmentLowering::float_compares(uint32_t comp, Value a, Value ref) {
    const Value below = g_.lt(a, g_.sub(ref, g_.cf(0.5f))), within = g_.lt(a, g_.add(ref, g_.cf(0.5f)));
    switch (comp) {
    case 1: return below;
    case 2: return g_.land(g_.lnot(below), within);
    case 3: return within;
    case 4: return g_.lnot(within);
    case 5: return g_.lor(below, g_.lnot(within));
    case 6: return g_.lnot(below);
    case 7: return g_.cb(true);
    default: return g_.cb(false);
    }
}

// The fog over a color in 0 to 1, from the fragment's depth in 0 to 1.
Value FragmentLowering::float_fog(Value color) {
    const uint32_t fog = constant(special_fog);
    const Value fog_a = fword(48), fog_c = fword(49), fog_b = word(50), fog_color = word(51);
    const Value z = g_.extract(position(), 2);
    Value ze;
    if ((fog & 8) != 0) {
        ze = g_.mul(g_.mul(fog_a, g_.cf(16777215.0f / 16777216.0f)), z);
    } else {
        const Value magnitude = g_.to(g_.band(fog_b, g_.cu(0xFFFFFFu)), f32);
        const Value step = g_.mul(g_.cf(16777215.0f), g_.exp2(g_.neg(g_.to(g_.shr(fog_b, g_.cu(24)), f32))));
        ze = g_.div(g_.mul(fog_a, g_.cf(16777216.0f)), g_.sub(magnitude, g_.mul(z, step)));
    }
    const Value density = fog_density(ze, fog_c);
    const Value fog_rgb =
        unit(g_.construct({g_.band(fog_color, g_.cu(255)), g_.band(g_.shr(fog_color, g_.cu(8)), g_.cu(255)),
                           g_.band(g_.shr(fog_color, g_.cu(16)), g_.cu(255))}));
    return g_.add(color, g_.mul(g_.sub(fog_rgb, color), density));
}

void FragmentLowering::run_floats() {
    floats_ = true;
    const bool early_alpha = can_early_alpha();
    read_row_early(early_alpha);
    if (!early_alpha) {
        read_row_late();
    }
    if (variant_.reflects != reflects_none) {
        read_reflection();
    }
    const Type f4 = of(f32, 4);
    const auto saturate = [this](Value v) { return g_.clamp(v, g_.cf(0.0f), g_.cf(1.0f)); };

    // The rasterized colors, 0 to 1, for the colors the mesh has.
    const auto rasterized = [this, f4, saturate](uint32_t bit, uint32_t location) {
        if ((inputs_ & bit) == 0) {
            return g_.zero(f4);
        }
        if (lighting_) {
            return pixel_channel(bit - 1, location);
        }
        return saturate(g_.varying(location, f4, Interpolation::smooth));
    };
    const uint32_t count = std::min(constant(special_stage_count), uint32_t{SL_COMBINER_MAX_STAGES});
    const uint32_t alpha_test = constant(special_alpha_test);
    const uint32_t fog = constant(special_fog);
    const uint32_t flags = constant(special_flags);
    uint32_t color_dest = 0, alpha_dest = 0;
    Value out_value{};

    if (early_alpha) {
        const Value ras_a0 = (inputs_ & 1) != 0 ? pixel_channel_alpha(0, 0) : g_.cf(0.0f);
        const Value ras_a1 = (inputs_ & 2) != 0 ? pixel_channel_alpha(1, 2) : g_.cf(0.0f);
        for (uint32_t r = 0; r < 4; ++r) {
            reg_[r] = unit(row_i4(4 + r));
        }
        std::array<Value, SL_COMBINER_MAX_STAGES> stage_tex{};
        std::array<std::array<Value, 4>, SL_COMBINER_MAX_STAGES> stage_reg_a{};
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t au = constant(special_stages + 4 * i + 1);
            const uint32_t misc = constant(special_stages + 4 * i + 2);
            const uint32_t map = misc & 255, coord = (misc >> 8) & 7;
            tex_ = g_.splat(g_.cf(1.0f), 4);
            if (map < 8) {
                const Value scale = g_.div(g_.to(coord_dims(coord, map), f32), g_.to(texture_dims(map), f32));
                const Value at = g_.mul(coords(coord), scale);
                const Value bias = fword(8 + map);
                Value s;
                if (variant_.smooth_text) {
                    const Value p = g_.sub(g_.mul(at, g_.to(texture_dims(map), f32)), g_.cf(0.5f));
                    s = g_.clamp(smooth_sample(map, p), g_.cf(0.0f), g_.cf(1.0f));
                } else if (variant_.gradients) {
                    const Value b = g_.exp2(bias);
                    const Value du = g_.ddx(at), dv = g_.ddy(at);
                    s = g_.sample_grad(map, at, g_.mul(du, b), g_.mul(dv, b));
                    if (i == 0 && variant_.effect_fx != 0 && !variant_.effect_subtractive) {
                        effect_uv_ = at;
                        has_effect_uv_ = true;
                        if (variant_.effect_hdr) {
                            s = sample_effect_bicubic(map, at, s, g_.mul(du, b), g_.mul(dv, b));
                        }
                    } else if (variant_.sky) {
                        s = sample_sky_bspline(map, at, s, g_.mul(du, b), g_.mul(dv, b));
                    }
                } else {
                    s = g_.sample_bias(map, at, bias);
                    if (i == 0 && variant_.effect_fx != 0 && !variant_.effect_subtractive) {
                        effect_uv_ = at;
                        has_effect_uv_ = true;
                        if (variant_.effect_hdr) {
                            const Value du = g_.ddx(at), dv = g_.ddy(at);
                            const Value b = g_.exp2(bias);
                            s = sample_effect_bicubic(map, at, s, g_.mul(du, b), g_.mul(dv, b));
                        }
                    } else if (variant_.sky) {
                        const Value du = g_.ddx(at), dv = g_.ddy(at);
                        const Value b = g_.exp2(bias);
                        s = sample_sky_bspline(map, at, s, g_.mul(du, b), g_.mul(dv, b));
                    }
                }
                tex_ = swapped(texel(map, s), (misc >> 28) & 3);
            }
            stage_tex[i] = tex_;
            stage_tex[i] = tex_;
            for (uint32_t r = 0; r < 4; ++r) {
                stage_reg_a[i][r] = g_.extract(reg_[r], 3);
            }
            const uint32_t channel = (misc >> 12) & 15;
            const Value ras_a = channel == 4 ? ras_a0 : channel == 5 ? ras_a1 : g_.cf(0.0f);
            ras_ = g_.splat(ras_a, 4);
            konst_a_ = konst_alpha((misc >> 21) & 31);
            const auto in_alpha = [this, saturate](uint32_t sel) {
                const Value v = alpha_input(sel);
                return sel < 4 ? saturate(v) : v;
            };
            const Value aa = in_alpha(au & 15), ab = in_alpha((au >> 4) & 15), ac = in_alpha((au >> 8) & 15);
            const Value ad = alpha_input((au >> 12) & 15);
            const Value low = g_.cf(-1024.0f / 255.0f), high = g_.cf(1023.0f / 255.0f);
            Value alpha = float_regular(aa, ab, ac, ad, (au >> 16) & 15, (au >> 20) & 3, (au >> 22) & 3);
            alpha = ((au >> 24) & 1) != 0 ? saturate(alpha) : g_.clamp(alpha, low, high);
            alpha_dest = (au >> 25) & 3;
            reg_[alpha_dest] = g_.construct({rgb(reg_[alpha_dest]), alpha});
        }
        const Value final_a = saturate(g_.extract(reg_[alpha_dest], 3));
        if ((alpha_test >> 24) != 0) {
            const Value w = word(5), a = g_.mul(final_a, g_.cf(255.0f));
            const uint32_t runtime = 0x00FFFF00u;
            const Value first = float_compares(alpha_test & 7, a, g_.to(field(w, alpha_test, runtime, 8, 255), f32));
            const Value second =
                float_compares((alpha_test >> 3) & 7, a, g_.to(field(w, alpha_test, runtime, 16, 255), f32));
            Value passes;
            switch ((alpha_test >> 6) & 3) {
            case 0: passes = g_.land(first, second); break;
            case 1: passes = g_.lor(first, second); break;
            case 2: passes = g_.ne(first, second); break;
            default: passes = g_.eq(first, second); break;
            }
            const TestEdge edge = cutouts_ ? test_edge(alpha_test) : TestEdge::none;
            if (edge != TestEdge::none) {
                const Value threshold = test_threshold(edge, alpha_test, w);
                take_share(edge_share(a, threshold, passes));
            } else {
                g_.discard_if(g_.lnot(passes));
            }
        }
        if ((flags & 2) != 0) {
            const Value cut = g_.lt(final_a, fword(4));
            if (cutouts_) {
                const Value threshold = g_.mul(fword(4), g_.cf(255.0f));
                const Value alpha = g_.mul(final_a, g_.cf(255.0f));
                take_share(edge_share(alpha, threshold, g_.lnot(cut)));
            } else {
                g_.discard_if(cut);
            }
        }
        cover_share();
        // Transparent pixels are now dead; run relief, added lights, and shadows only on surviving pixels.
        read_row_late();

        const Value color0 = rasterized(1, 0), color1 = rasterized(2, 2);
        for (uint32_t r = 0; r < 4; ++r) {
            reg_[r] = unit(row_i4(4 + r));
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t cu = constant(special_stages + 4 * i);
            const uint32_t misc = constant(special_stages + 4 * i + 2);
            for (uint32_t r = 0; r < 4; ++r) {
                reg_[r] = g_.construct({rgb(reg_[r]), stage_reg_a[i][r]});
            }
            tex_ = stage_tex[i];
            const uint32_t channel = (misc >> 12) & 15;
            ras_ = channel == 4 ? color0 : channel == 5 ? color1 : g_.zero(f4);
            ras_ = swapped(ras_, (misc >> 26) & 3);
            note_rasterized(channel, cu);
            konst_rgb_ = konst_color((misc >> 16) & 31);
            const auto in_color = [this, saturate](uint32_t sel) {
                const Value v = color_input(sel);
                return sel < 8 ? saturate(v) : v;
            };
            const Value ca = in_color(cu & 15), cb = in_color((cu >> 4) & 15), cc = in_color((cu >> 8) & 15);
            const Value cd = color_input((cu >> 12) & 15);
            const Value low = g_.cf(-1024.0f / 255.0f), high = g_.cf(1023.0f / 255.0f);
            Value color = float_regular(ca, cb, cc, cd, (cu >> 16) & 15, (cu >> 20) & 3, (cu >> 22) & 3);
            color = ((cu >> 24) & 1) != 0 ? saturate(color) : g_.clamp(color, low, high);
            color_dest = (cu >> 25) & 3;
            reg_[color_dest] = g_.construct({color, g_.extract(reg_[color_dest], 3)});
        }
        out_value = saturate(g_.construct({rgb(reg_[color_dest]), final_a}));
    } else {
        const Value color0 = rasterized(1, 0), color1 = rasterized(2, 2);

        for (uint32_t r = 0; r < 4; ++r) {
            reg_[r] = unit(row_i4(4 + r));
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t cu = constant(special_stages + 4 * i), au = constant(special_stages + 4 * i + 1);
            const uint32_t misc = constant(special_stages + 4 * i + 2);

            // The stage's texel, at its coordinate scaled to the texture.
            const uint32_t map = misc & 255, coord = (misc >> 8) & 7;
            tex_ = g_.splat(g_.cf(1.0f), 4);
            if (map < 8) {
                const Value scale = g_.div(g_.to(coord_dims(coord, map), f32), g_.to(texture_dims(map), f32));
                const Value at = g_.mul(coords(coord), scale);
                const Value bias = fword(8 + map);
                Value s;
                if (variant_.smooth_text) {
                    const Value p = g_.sub(g_.mul(at, g_.to(texture_dims(map), f32)), g_.cf(0.5f));
                    s = g_.clamp(smooth_sample(map, p), g_.cf(0.0f), g_.cf(1.0f));
                } else if (variant_.gradients) {
                    const Value b = g_.exp2(bias);
                    const Value du = g_.ddx(at), dv = g_.ddy(at);
                    s = g_.sample_grad(map, at, g_.mul(du, b), g_.mul(dv, b));
                    if (i == 0 && variant_.effect_fx != 0 && !variant_.effect_subtractive) {
                        effect_uv_ = at;
                        has_effect_uv_ = true;
                        if (variant_.effect_hdr) {
                            s = sample_effect_bicubic(map, at, s, g_.mul(du, b), g_.mul(dv, b));
                        }
                    } else if (variant_.sky) {
                        s = sample_sky_bspline(map, at, s, g_.mul(du, b), g_.mul(dv, b));
                    }
                } else {
                    s = g_.sample_bias(map, at, bias);
                    if (i == 0 && variant_.effect_fx != 0 && !variant_.effect_subtractive) {
                        effect_uv_ = at;
                        has_effect_uv_ = true;
                        if (variant_.effect_hdr) {
                            const Value du = g_.ddx(at), dv = g_.ddy(at);
                            const Value b = g_.exp2(bias);
                            s = sample_effect_bicubic(map, at, s, g_.mul(du, b), g_.mul(dv, b));
                        }
                    } else if (variant_.sky) {
                        const Value du = g_.ddx(at), dv = g_.ddy(at);
                        const Value b = g_.exp2(bias);
                        s = sample_sky_bspline(map, at, s, g_.mul(du, b), g_.mul(dv, b));
                    }
                }
                tex_ = swapped(texel(map, s), (misc >> 28) & 3);
            }
            const uint32_t channel = (misc >> 12) & 15;
            ras_ = channel == 4 ? color0 : channel == 5 ? color1 : g_.zero(f4);
            ras_ = swapped(ras_, (misc >> 26) & 3);
            note_rasterized(channel, cu);
            konst_rgb_ = konst_color((misc >> 16) & 31);
            konst_a_ = konst_alpha((misc >> 21) & 31);

            // Both units read their inputs before either writes; a, b and c in 0 to 1, as their low 8 bits keep
            // them.
            const auto in_color = [this, saturate](uint32_t sel) {
                const Value v = color_input(sel);
                return sel < 8 ? saturate(v) : v;
            };
            const auto in_alpha = [this, saturate](uint32_t sel) {
                const Value v = alpha_input(sel);
                return sel < 4 ? saturate(v) : v;
            };
            const Value ca = in_color(cu & 15), cb = in_color((cu >> 4) & 15), cc = in_color((cu >> 8) & 15);
            const Value cd = color_input((cu >> 12) & 15);
            const Value aa = in_alpha(au & 15), ab = in_alpha((au >> 4) & 15), ac = in_alpha((au >> 8) & 15);
            const Value ad = alpha_input((au >> 12) & 15);

            const Value low = g_.cf(-1024.0f / 255.0f), high = g_.cf(1023.0f / 255.0f);
            Value color = float_regular(ca, cb, cc, cd, (cu >> 16) & 15, (cu >> 20) & 3, (cu >> 22) & 3);
            color = ((cu >> 24) & 1) != 0 ? saturate(color) : g_.clamp(color, low, high);
            Value alpha = float_regular(aa, ab, ac, ad, (au >> 16) & 15, (au >> 20) & 3, (au >> 22) & 3);
            alpha = ((au >> 24) & 1) != 0 ? saturate(alpha) : g_.clamp(alpha, low, high);

            color_dest = (cu >> 25) & 3;
            alpha_dest = (au >> 25) & 3;
            reg_[color_dest] = g_.construct({color, g_.extract(reg_[color_dest], 3)});
            reg_[alpha_dest] = g_.construct({rgb(reg_[alpha_dest]), alpha});
        }

        // The last stage's outputs, 0 to 1, through the alpha test.
        out_value = saturate(g_.construct({rgb(reg_[color_dest]), g_.extract(reg_[alpha_dest], 3)}));
        if ((alpha_test >> 24) != 0) {
            const Value w = word(5), a = g_.mul(g_.extract(out_value, 3), g_.cf(255.0f));
            const uint32_t runtime = 0x00FFFF00u;
            const Value first = float_compares(alpha_test & 7, a, g_.to(field(w, alpha_test, runtime, 8, 255), f32));
            const Value second =
                float_compares((alpha_test >> 3) & 7, a, g_.to(field(w, alpha_test, runtime, 16, 255), f32));
            Value passes;
            switch ((alpha_test >> 6) & 3) {
            case 0: passes = g_.land(first, second); break;
            case 1: passes = g_.lor(first, second); break;
            case 2: passes = g_.ne(first, second); break;
            default: passes = g_.eq(first, second); break;
            }
            const TestEdge edge = cutouts_ ? test_edge(alpha_test) : TestEdge::none;
            if (edge != TestEdge::none) {
                const Value threshold = test_threshold(edge, alpha_test, w);
                take_share(edge_share(a, threshold, passes));
            } else {
                g_.discard_if(g_.lnot(passes));
            }
        }
    }

    // The fog; no RGBA6 steps or dither.
    const Value fog_word = word(6);
    const uint32_t fog_runtime = (flags & 4) != 0 ? 0x03FF1000u : 0x03000000u;
    const uint32_t output = (fog >> 8) & 3;
    // A prelit receiver's shadow and added lights' specular light, under the fog.
    Value fogged = specular(prelit(past_clamp(rgb(out_value))));
    if ((fog & 7) != 0) {
        fogged = float_fog(fogged);
    }
    const Value result = g_.construct({fogged, g_.extract(out_value, 3)});
    if (!early_alpha) {
        if ((flags & 2) != 0) {
            const Value cut = g_.lt(g_.extract(result, 3), fword(4));
            if (cutouts_) {
                const Value threshold = g_.mul(fword(4), g_.cf(255.0f));
                const Value alpha = g_.mul(g_.extract(result, 3), g_.cf(255.0f));
                take_share(edge_share(alpha, threshold, g_.lnot(cut)));
            } else {
                g_.discard_if(cut);
            }
        }
        cover_share();
    }

    // The write, and the constant alpha.
    Value written = result;
    switch ((fog >> 13) & 3) {
    case 1: written = g_.zero(f4); break;
    case 2: written = g_.splat(g_.cf(1.0f), 4); break;
    case 3: written = g_.sub(g_.splat(g_.cf(1.0f), 4), result); break;
    default: break;
    }
    std::array<Value, 4> out{g_.extract(written, 0), g_.extract(written, 1), g_.extract(written, 2),
                             g_.extract(written, 3)};
    {
        const Value on = field(fog_word, fog, fog_runtime, 12, 1);
        const Value a = g_.cast(field(fog_word, fog, fog_runtime, 16, 255), i32);
        const Value shown = output != 0 ? g_.bor(g_.shl(g_.shr(a, g_.ci(2)), g_.ci(2)), g_.shr(a, g_.ci(6))) : a;
        out[3] = g_.sel(g_.ne(on, g_.cu(0)), unit(shown), out[3]);
    }
    finish(g_.construct(out), g_.extract(position(), 2));
}

// What the vertex programs share: the records' rows, exact dots, and the varyings the fragment reads.
class VertexLowering {
  public:
    VertexLowering(Graph& g, const Varyings& wanted) : g_(g), wanted_(wanted) {}

    // The draw's row of fragment blocks, once run has made it.
    Value fragment_row() const { return fragment_row_; }

  protected:
    // Storage buffer slot's word index, as F.
    Value fload(uint32_t slot, Value index) { return g_.cast(g_.load(slot, index), f32); }
    // Row r after the word base4 of the records, as F, from the word index base4 + 4r.
    F4 row(Value base4, uint32_t r, uint32_t slot = 0) {
        F4 v;
        for (uint32_t c = 0; c < 4; ++c) {
            v[c] = fload(slot, g_.add(base4, g_.cu(4 * r + c)));
        }
        return v;
    }
    // a.x * b.x + a.y * b.y + a.z * b.z (+ a.w * b.w), in that order.
    Value dot(std::span<const Value> a, std::span<const Value> b, uint32_t n) {
        Value sum = g_.mul(a[0], b[0]);
        for (uint32_t k = 1; k < n; ++k) {
            sum = g_.add(sum, g_.mul(a[k], b[k]));
        }
        return sum;
    }
    Value dot3(std::span<const Value> a, std::span<const Value> b) { return dot(a, b, 3); }
    Value dot4(std::span<const Value> a, std::span<const Value> b) { return dot(a, b, 4); }
    F4 point(const F3& p) { return {p[0], p[1], p[2], g_.cf(1.0f)}; }
    // Rows r to r + 3 after base4 times v.
    F4 times4(Value base4, uint32_t r, const F4& v) {
        F4 result;
        for (uint32_t k = 0; k < 4; ++k) {
            result[k] = dot4(row(base4, r + k), v);
        }
        return result;
    }
    // A clip x of an edges variant (ShaderVariant::edges), whose w is w: within one logical pixel of the frame's
    // left or right edge, or past it, moved as far as that edge moves to the display's; any other as it is. The
    // view's edge row, after its row at the word view4, holds the frame's left and right edges and a logical pixel,
    // in the clip x of the view's viewport, the display's columns (gpu_sink.cpp, write_view). Each call that makes
    // a value is its own statement, so the module's order is the same whatever order the compiler evaluates
    // arguments in.
    Value edge_x(Value x, Value w, Value view4) {
        const Value edges4 = g_.add(view4, g_.cu(4));
        const Value left = fload(0, edges4);
        const Value right_word = g_.add(edges4, g_.cu(1));
        const Value right = fload(0, right_word);
        const Value pixel_word = g_.add(edges4, g_.cu(2));
        const Value pixel = fload(0, pixel_word);
        const Value reach = g_.mul(pixel, w);
        const Value left_w = g_.mul(left, w);
        const Value from_left = g_.sub(x, left_w);
        const Value right_w = g_.mul(right, w);
        const Value from_right = g_.sub(x, right_w);
        const Value zero = g_.cf(0.0f);
        const Value past_left = g_.min(from_left, zero);
        const Value at_left = g_.sub(past_left, w);
        const Value past_right = g_.max(from_right, zero);
        const Value at_right = g_.add(past_right, w);
        const Value near_left = g_.le(from_left, reach);
        const Value short_reach = g_.neg(reach);
        const Value near_right = g_.ge(from_right, short_reach);
        const Value moved_right = g_.sel(near_right, at_right, x);
        return g_.sel(near_left, at_left, moved_right);
    }
    // previous blended toward current at alpha a, either exactly where a is 0 or 1.
    Value blend(Value previous, Value current, Value a) {
        return g_.sel(g_.lt(a, g_.cf(0.5f)), g_.add(previous, g_.mul(a, g_.sub(current, previous))),
                      g_.add(current, g_.mul(g_.sub(g_.cf(1.0f), a), g_.sub(previous, current))));
    }
    F4 components(Value v, uint32_t n) {
        F4 result{};
        for (uint32_t k = 0; k < n; ++k) {
            result[k] = g_.extract(v, k);
        }
        return result;
    }
    // Writes location's varying where the fragment reads it, its unread components 0.
    void out(uint32_t location, std::span<const Value> comps) {
        const uint8_t mask = wanted_.mask[location];
        if (mask == 0) {
            return;
        }
        const Type t = wanted_.type[location];
        std::array<Value, 4> v{};
        for (uint32_t k = 0; k < t.rows; ++k) {
            v[k] = (mask & (1u << k)) != 0 && k < comps.size() ? comps[k]
                   : t.scalar == f32                           ? g_.cf(0.0f)
                                                               : g_.scalar_constant(t.scalar, 0);
        }
        const Value value = t.rows == 1 ? v[0] : g_.construct(std::span<const Value>(v.data(), t.rows));
        g_.varying_out(value, location, wanted_.interpolation[location]);
    }

    Graph& g_;
    const Varyings& wanted_;
    Value fragment_row_{};
};

// The vertex program of a combiner mesh draw: mesh.hlsli with MESH_COMBINER, for one material's generators and
// channels and one pipeline's variant.
class MeshVertex : public VertexLowering {
  public:
    MeshVertex(Graph& g, const Varyings& wanted, const Specialization& special, const ShaderVariant& variant)
        : VertexLowering(g, wanted), special_(special), variant_(variant), lighting_(g, special) {}

    void run();

  private:
    F3 generate(uint32_t n, const std::array<F3, 8>& earlier);

    const Specialization& special_;
    const ShaderVariant& variant_;
    ChannelLighting lighting_;
    Value gen4_{};
    F3 position_{}, normal_{}, binormal_{}, tangent_{};
    F3 eye_tangent_{}, eye_binormal_{};
    std::array<F4, 2> colors_{};
    std::array<std::array<Value, 2>, 8> uvs_{};
};

// Generator n's s, t and q.
F3 MeshVertex::generate(uint32_t n, const std::array<F3, 8>& earlier) {
    const uint32_t gen = special_.texgens[n];
    const uint32_t type = gen & 3, source = (gen >> 2) & 15;
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    if (type == 1) {
        const F3 e = source < n ? earlier[source] : F3{zero, zero, one};
        if (variant_.sky_hd) {
            return e;
        }
        // The unit direction to the light, along the unnormalized tangent and binormal.
        const F4 at = lighting_.light(((gen >> 9) & 7) * 5);
        const F3& eye = lighting_.eye_position;
        F3 ldir{g_.sub(at[0], eye[0]), g_.sub(at[1], eye[1]), g_.sub(at[2], eye[2])};
        const Value ok = lighting_.normalize_nonzero(ldir);
        const Value none = g_.lor(g_.eq(at[3], zero), g_.lnot(ok));
        for (Value& v : ldir) {
            v = g_.sel(none, zero, v);
        }
        return {g_.add(e[0], dot3(ldir, eye_tangent_)), g_.add(e[1], dot3(ldir, eye_binormal_)), g_.add(e[2], zero)};
    }
    if (type != 0) {
        return {colors_[type & 1][0], colors_[type & 1][1], one};
    }
    F4 coord{zero, zero, one, one};
    const auto three = [&coord](const F3& v) {
        coord[0] = v[0];
        coord[1] = v[1];
        coord[2] = v[2];
    };
    if (source == 0) {
        three(position_);
    } else if (source == 1) {
        three(normal_);
    } else if (source == 2) {
        coord = colors_[0];
    } else if (source == 3) {
        three(binormal_);
    } else if (source == 4) {
        three(tangent_);
    } else if (source < 13) {
        coord[0] = uvs_[source - 5][0];
        coord[1] = uvs_[source - 5][1];
    }
    if ((gen & 0x80) == 0) {
        coord[2] = one;
    }
    const uint32_t r = 3 + n * 6;
    F3 stq{dot4(row(gen4_, r), coord), dot4(row(gen4_, r + 1), coord),
           (gen & 0x40) != 0 ? dot4(row(gen4_, r + 2), coord) : one};
    if ((gen & 0x100) != 0) {
        const Value length_squared = dot3(stq, stq);
        const Value positive = g_.gt(length_squared, zero);
        const Value scale = g_.rsqrt(length_squared);
        for (Value& v : stq) {
            v = g_.sel(positive, g_.mul(v, scale), v);
        }
    }
    const F4 post{stq[0], stq[1], stq[2], one};
    return {dot4(row(gen4_, r + 3), post), dot4(row(gen4_, r + 4), post), dot4(row(gen4_, r + 5), post)};
}

void MeshVertex::run() {
    const bool skinned = variant_.skinned, weighted = skinned && variant_.weighted, terms = skinned && variant_.terms;
    const bool blended = !skinned && variant_.blended;
    const Value table = g_.attribute(skinned ? 11 : 15, of(u32, 2));
    const Value record = g_.extract(table, 0);
    const Value rec4 = g_.mul(record, g_.cu(4));
    std::array<Value, 4> head{};
    for (uint32_t k = 0; k < 4; ++k) {
        head[k] = g_.load(0, g_.add(rec4, g_.cu(k)));
    }
    const Value input = g_.attribute(0, of(f32, 3));
    const F3 input_position{g_.extract(input, 0), g_.extract(input, 1), g_.extract(input, 2)};
    Value h{}, transforms4{};
    const auto transform_row = [this, &transforms4](uint32_t r) { return row(transforms4, r, 1); };
    // With weights, each joint's weight, whether it is not 0, its transform's handle and its first word.
    std::array<Value, 4> weights{}, weighs{}, handles{}, joint4{};
    // The sum, joint x to w, of what each joint of nonzero weight makes of v times its weight: by rows r to r + 2
    // of its transform at slot 1, or of the last present's at slot 3 (words), from 0 in order.
    const auto blended_rows = [&](const std::array<Value, 4>& bases, uint32_t r, uint32_t slot, const F4& v,
                                  uint32_t n) {
        F3 sum{g_.cf(0.0f), g_.cf(0.0f), g_.cf(0.0f)};
        for (uint32_t i = 0; i < 4; ++i) {
            for (uint32_t k = 0; k < 3; ++k) {
                const Value taken = dot(row(bases[i], r + k, slot), v, n);
                sum[k] = g_.sel(weighs[i], g_.add(sum[k], g_.mul(taken, weights[i])), sum[k]);
            }
        }
        return sum;
    };
    // With terms, the sums of the normal, binormal and tangent the variant reads, and of where the last present
    // showed the vertex.
    F3 term_normal{}, term_binormal{}, term_tangent{}, term_shown{};
    if (terms) {
        // The vertex's entry, at the word ahead of the draw's handles plus its index: the rows from it to its first
        // term's and its term count; each term two rows, its joint, weight and position's x and y, then its
        // position's z and its normal (gpu_sink.cpp, mesh_terms). Each sum is carried through a loop over the terms
        // in order, from 0, a term of weight 0 left out: it reads the draw's first handle, which it always has.
        // Each call that makes a value is its own statement, so the module's order is the same whatever order the
        // compiler evaluates arguments in.
        const uint32_t slot = variant_.motion ? 4 : 3;
        const uint32_t inputs = variant_.vertex_inputs;
        const bool has_normal = (inputs & 0x400) != 0 && !variant_.made_normals;
        const bool has_binormal = (inputs & 0x800) != 0, has_tangent = (inputs & 0x1000) != 0;
        const auto own = [this](bool has, uint32_t location) {
            F3 in{};
            if (has) {
                const Value v = g_.attribute(location, of(f32, 3));
                for (uint32_t k = 0; k < 3; ++k) {
                    in[k] = g_.extract(v, k);
                }
            }
            return in;
        };
        const F3 own_binormal = own(has_binormal, 13);
        const F3 own_tangent = own(has_tangent, 14);
        const Value entry = g_.load(2, g_.sub(head[2], g_.cu(1)));
        const Value at = g_.add(entry, g_.vertex_index());
        const Value at4 = g_.mul(at, g_.cu(4));
        const Value counts = g_.load(slot, at4, 2);
        const Value offset = g_.extract(counts, 0);
        const Value first = g_.add(at, offset);
        const Value count = g_.extract(counts, 1);
        const Value none = g_.zero(of(f32, 3));
        const Value i = g_.loop_begin(count);
        const Value position_sum = g_.loop_carry(none);
        const Value normal_sum = has_normal ? g_.loop_carry(none) : Value{};
        const Value binormal_sum = has_binormal ? g_.loop_carry(none) : Value{};
        const Value tangent_sum = has_tangent ? g_.loop_carry(none) : Value{};
        const Value shown_sum = variant_.motion ? g_.loop_carry(none) : Value{};
        const Value pair = g_.mul(i, g_.cu(2));
        const Value term = g_.add(first, pair);
        const Value term4 = g_.mul(term, g_.cu(4));
        const Value a = g_.load(slot, term4, 4);
        const Value second4 = g_.add(term4, g_.cu(4));
        const Value b = g_.load(slot, second4, 4);
        const Value weight = g_.cast(g_.extract(a, 1), f32);
        const Value adds = g_.ne(weight, g_.cf(0.0f));
        const Value named = g_.extract(a, 0);
        const Value joint = g_.sel(adds, named, g_.cu(0));
        const Value handle = g_.load(2, g_.add(head[2], joint));
        const Value handle0 = g_.sub(handle, g_.cu(1));
        const Value transform4 = g_.mul(handle0, g_.cu(24));
        const auto float_of = [this](Value v, uint32_t k) { return g_.cast(g_.extract(v, k), f32); };
        const Value px = float_of(a, 2);
        const Value py = float_of(a, 3);
        const Value pz = float_of(b, 0);
        const F4 place = point(F3{px, py, pz});
        // The carry plus what rows r to r + 2 after base4 at slot make of v times the weight, where it is not 0.
        const auto add_term = [&](Value carry, Value base4, uint32_t r, uint32_t at_slot, const F4& v, uint32_t n) {
            F3 next{};
            for (uint32_t k = 0; k < 3; ++k) {
                const Value was = g_.extract(carry, k);
                const Value taken = dot(row(base4, r + k, at_slot), v, n);
                const Value weighted_term = g_.mul(taken, weight);
                const Value added = g_.add(was, weighted_term);
                next[k] = g_.sel(adds, added, was);
            }
            const Value made = g_.construct({next[0], next[1], next[2]});
            g_.loop_next(carry, made);
        };
        add_term(position_sum, transform4, 0, 1, place, 4);
        if (has_normal) {
            const Value nx = float_of(b, 1);
            const Value ny = float_of(b, 2);
            const Value nz = float_of(b, 3);
            add_term(normal_sum, transform4, 3, 1, F4{nx, ny, nz, g_.cf(0.0f)}, 3);
        }
        if (has_binormal) {
            add_term(binormal_sum, transform4, 3, 1, F4{own_binormal[0], own_binormal[1], own_binormal[2], {}}, 3);
        }
        if (has_tangent) {
            add_term(tangent_sum, transform4, 3, 1, F4{own_tangent[0], own_tangent[1], own_tangent[2], {}}, 3);
        }
        if (variant_.motion) {
            // Where the last present showed the vertex: by its terms' joints' transforms as they were then.
            const Value shown4 = g_.mul(handle0, g_.cu(12));
            add_term(shown_sum, shown4, 0, 3, place, 4);
        }
        g_.loop_end();
        const auto summed = [this](Value carry) {
            F3 sum{};
            for (uint32_t k = 0; k < 3; ++k) {
                sum[k] = g_.extract(carry, k);
            }
            return sum;
        };
        position_ = summed(position_sum);
        if (has_normal) {
            term_normal = summed(normal_sum);
        }
        if (has_binormal) {
            term_binormal = summed(binormal_sum);
        }
        if (has_tangent) {
            term_tangent = summed(tangent_sum);
        }
        if (variant_.motion) {
            term_shown = summed(shown_sum);
        }
    } else if (weighted) {
        // The vertex's weights, at the word ahead of the draw's handles plus its index, and the handles of the
        // transforms its joints name: a joint of weight 0 reads the draw's first, which it always has.
        const Value joints = g_.attribute(15, of(u32, 4));
        // Each call that makes a value is its own statement, so the module's order is the same whatever order the
        // compiler evaluates arguments in.
        const Value entry = g_.load(2, g_.sub(head[2], g_.cu(1)));
        const Value at = g_.add(entry, g_.vertex_index());
        const Value w4 = g_.load(variant_.motion ? 4 : 3, g_.mul(at, g_.cu(4)), 4);
        const Value joint_zero = g_.cu(0), handle_one = g_.cu(1), transform_words = g_.cu(24);
        for (uint32_t i = 0; i < 4; ++i) {
            weights[i] = g_.cast(g_.extract(w4, i), f32);
            weighs[i] = g_.ne(weights[i], g_.cf(0.0f));
            const Value named = g_.extract(joints, i);
            const Value joint = g_.sel(weighs[i], named, joint_zero);
            handles[i] = g_.load(2, g_.add(head[2], joint));
            joint4[i] = g_.mul(g_.sub(handles[i], handle_one), transform_words);
        }
        position_ = blended_rows(joint4, 0, 1, point(input_position), 4);
    } else if (skinned) {
        // The handle of the transform the vertex's joint names, which takes it to world space.
        const Value joints = g_.attribute(15, of(u32, 4));
        h = g_.load(2, g_.add(head[2], g_.extract(joints, 0)));
        transforms4 = g_.mul(g_.sub(h, g_.cu(1)), g_.cu(24));
        for (uint32_t k = 0; k < 3; ++k) {
            position_[k] = dot4(transform_row(k), point(input_position));
        }
    } else if (blended) {
        const Value previous = g_.attribute(11, of(f32, 3));
        const Value a = fload(0, g_.cu(0));
        for (uint32_t k = 0; k < 3; ++k) {
            position_[k] = blend(g_.extract(previous, k), input_position[k], a);
        }
    } else {
        position_ = input_position;
    }
    F4 clip = times4(rec4, 1, point(position_));
    // The record's clip x, y and w, before an edges variant moves its x.
    const F3 clip_xyw{clip[0], clip[1], clip[3]};
    if (variant_.edges && !variant_.caster && !variant_.mirrored) {
        const Value view4 = g_.mul(head[3], g_.cu(4));
        clip[0] = edge_x(clip[0], clip[3], view4);
    }
    if (variant_.mirrored) {
        // The mirror's clip: the four rows of vertex uniform slot 0 times the draw's clip. Its depth in the main
        // view, the depth range's near and span of row 4, times w, for the fragment's position().
        F4 mirrored{};
        for (uint32_t k = 0; k < 4; ++k) {
            mirrored[k] = dot4(components(g_.cast(g_.uniform_load(0, g_.cu(k)), f32), 4), clip);
        }
        g_.position_out(g_.construct(mirrored));
        const Value range = g_.cast(g_.uniform_load(0, g_.cu(4)), f32);
        const std::array<Value, 2> depth{
            g_.add(g_.mul(g_.extract(range, 0), clip[3]), g_.mul(g_.extract(range, 1), clip[2])), clip[3]};
        out(10, depth);
    } else if (variant_.caster) {
        // The light's clip in a cascade: its four rows in vertex uniform slot 0 times the draw's clip.
        F4 light{};
        for (uint32_t k = 0; k < 4; ++k) {
            light[k] = dot4(components(g_.cast(g_.uniform_load(0, g_.cu(k)), f32), 4), clip);
        }
        g_.position_out(g_.construct(light));
    } else {
        g_.position_out(g_.construct(clip));
    }

    gen4_ = g_.mul(head[0], g_.cu(4));
    const uint32_t vertex_inputs = variant_.vertex_inputs;
    const uint32_t texgen_count = std::min(special_.texgen_count, uint32_t{SL_COMBINER_MAX_TEXGENS});
    const uint32_t channel_count = std::min(special_.channel_count, 2u);
    bool has_lights = channel_count != 0;
    for (uint32_t n = 0; n < texgen_count; ++n) {
        has_lights = has_lights || (special_.texgens[n] & 3) == 1;
    }
    if (has_lights) {
        lighting_.load(g_.mul(head[1], g_.cu(4)));
    }
    // Lit at each pixel: the vertex passes its colors before lighting, and the point and normal to light; where the
    // vertices keep the lighting, the colors they lit and the point and normal the added lights light.
    const bool per_pixel = lit_per_pixel(special_, variant_);
    const bool kept = vertices_keep_lighting(special_, variant_);
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f);
    F4 input_color = components(g_.attribute(1, of(f32, 4)), 4);
    F4 input_color1 = components(g_.attribute(3, of(f32, 4)), 4);
    if (blended && variant_.blended_color) {
        // A marked 2D frame mesh's color 0 blended as its position is, the previous frame's in color 1's place.
        const Value a = fload(0, g_.cu(0));
        for (uint32_t k = 0; k < 4; ++k) {
            input_color[k] = blend(input_color1[k], input_color[k], a);
        }
        input_color1 = F4{zero, zero, zero, zero};
    }
    const bool blended_uv = blended && variant_.blended_color && variant_.blended_uv;
    for (uint32_t n = 0; n < 8; ++n) {
        if (blended_uv && n == 1) {
            // Coordinates 1's place holds the previous frame's 0: they read the position, as a set the mesh lacks.
            uvs_[n] = {input_position[0], input_position[1]};
            continue;
        }
        const Value uv = g_.attribute(n == 0 ? 2 : n + 3, of(f32, 2));
        uvs_[n] = {g_.extract(uv, 0), g_.extract(uv, 1)};
    }
    if (blended_uv) {
        // A marked 2D frame mesh's coordinates 0 blended as its position is, the previous frame's in coordinates
        // 1's place.
        const Value previous = g_.attribute(4, of(f32, 2));
        const Value a = fload(0, g_.cu(0));
        for (uint32_t k = 0; k < 2; ++k) {
            uvs_[0][k] = blend(g_.extract(previous, k), uvs_[0][k], a);
        }
    }
    // Colors as the combiner reads them, 0 to 1.
    const auto saturated = [this, zero, one](const F4& c, bool has) {
        F4 result{};
        for (uint32_t k = 0; k < 4; ++k) {
            result[k] = has ? g_.clamp(c[k], zero, one) : zero;
        }
        return result;
    };
    const bool has0 = (vertex_inputs & 0x100) != 0, has1 = (vertex_inputs & 0x200) != 0;
    colors_[0] = saturated(input_color, has0);
    colors_[1] = saturated(input_color1, has1);
    // The normal, binormal and tangent; with joints, to world space by the joint's normal matrix. Made normals
    // (ShaderVariant::made_normals) are at the normal's location, for the lighting alone: the generators read none.
    const auto vector = [&](bool has, uint32_t location) {
        if (!has) {
            return F3{zero, zero, zero};
        }
        if (terms) {
            return location == 12 ? term_normal : location == 13 ? term_binormal : term_tangent;
        }
        const Value v = g_.attribute(location, of(f32, 3));
        const F3 in{g_.extract(v, 0), g_.extract(v, 1), g_.extract(v, 2)};
        if (!skinned) {
            return in;
        }
        if (weighted) {
            return blended_rows(joint4, 3, 1, F4{in[0], in[1], in[2], zero}, 3);
        }
        F3 world{};
        for (uint32_t k = 0; k < 3; ++k) {
            world[k] = dot3(transform_row(3 + k), in);
        }
        return world;
    };
    normal_ = vector((vertex_inputs & 0x400) != 0 && !variant_.made_normals, 12);
    const F3 lit_normal = variant_.made_normals ? vector(true, 12) : normal_;
    binormal_ = vector((vertex_inputs & 0x800) != 0, 13);
    tangent_ = vector((vertex_inputs & 0x1000) != 0, 14);
    F3& eye_position = lighting_.eye_position;
    F3& eye_normal = lighting_.eye_normal;
    eye_position = eye_normal = eye_tangent_ = eye_binormal_ = F3{zero, zero, zero};
    F3 eye_normal_unnormalized{zero, zero, zero};
    if (has_lights) {
        const uint32_t e = variant_.motion ? 9 : 5;
        for (uint32_t k = 0; k < 3; ++k) {
            eye_position[k] = dot4(row(rec4, e + k), point(position_));
            const F4 r = row(rec4, e + 3 + k);
            eye_normal[k] = dot3(r, lit_normal);
            eye_tangent_[k] = dot3(r, tangent_);
            eye_binormal_[k] = dot3(r, binormal_);
        }
        eye_normal_unnormalized = eye_normal;
        if (kept && variant_.made_normals) {
            // GX lights the vertices by the mesh's own normals, as the console does, none where it has none; the
            // added lights the pixels by the made ones.
            for (uint32_t k = 0; k < 3; ++k) {
                eye_normal[k] = dot3(row(rec4, e + 3 + k), normal_);
            }
        }
        lighting_.normalize_nonzero(eye_normal);
    }
    const F4 unlit0 = colors_[0], unlit1 = colors_[1];
    F4 color = input_color, color1 = input_color1;
    if (channel_count != 0) {
        // The vertex colors 0 to 255: color 0's, or color 1's when the mesh has it alone, and color 1's when it has
        // both; white for a channel without one.
        const Value white = g_.cf(255.0f);
        const auto rounded = [this](const F4& c) {
            F4 result{};
            for (uint32_t k = 0; k < 4; ++k) {
                result[k] = g_.round_even(g_.mul(c[k], g_.cf(255.0f)));
            }
            return result;
        };
        const F4 whites{white, white, white, white};
        const F4 vtx0 = has0 ? rounded(colors_[0]) : has1 ? rounded(colors_[1]) : whites;
        const F4 vtx1 = has0 && has1 ? rounded(colors_[1]) : whites;
        const auto scaled = [this](const F4& c) {
            F4 result{};
            for (uint32_t k = 0; k < 4; ++k) {
                result[k] = g_.div(c[k], g_.cf(255.0f));
            }
            return result;
        };
        colors_[0] = scaled(lighting_.channel_color(0, vtx0));
        colors_[1] = channel_count > 1 ? scaled(lighting_.channel_color(1, vtx1)) : F4{zero, zero, zero, zero};
        color = colors_[0];
        color1 = colors_[1];
        if (per_pixel) {
            // The colors the fragment's channels light, 0 to 1, as vtx0 and vtx1 are before their rounding.
            const F4 ones{one, one, one, one};
            color = has0 ? unlit0 : has1 ? unlit1 : ones;
            color1 = has0 && has1 ? unlit1 : ones;
        }
    }
    std::array<F3, 8> stq{};
    if (texgen_count == 0) {
        for (uint32_t n = 0; n < 8; ++n) {
            stq[n] = {uvs_[n][0], uvs_[n][1], one};
        }
    } else {
        // A source the mesh lacks reads 0.
        for (uint32_t n = 0; n < 8; ++n) {
            if ((vertex_inputs & (1u << n)) == 0) {
                uvs_[n] = {zero, zero};
            }
        }
        for (uint32_t n = 0; n < 8; ++n) {
            stq[n] = n < texgen_count ? generate(n, stq) : F3{zero, zero, one};
        }
    }
    out(0, color);
    out(1, stq[0]);
    out(2, color1);
    for (uint32_t n = 1; n < 8; ++n) {
        out(n + 2, stq[n]);
    }
    if (variant_.motion) {
        const Value view4 = g_.mul(head[3], g_.cu(4));
        const F4 pixels{fload(0, view4), fload(0, g_.add(view4, g_.cu(1))), one, one};
        F4 current{}, previous{};
        F3 shown = input_position;
        if (terms) {
            shown = term_shown;
        } else if (weighted) {
            // Where the last present showed the vertex: by its joints' transforms as they were then, blended.
            std::array<Value, 4> shown4{};
            const Value handle_one = g_.cu(1), shown_words = g_.cu(12);
            for (uint32_t i = 0; i < 4; ++i) {
                shown4[i] = g_.mul(g_.sub(handles[i], handle_one), shown_words);
            }
            shown = blended_rows(shown4, 0, 3, point(input_position), 4);
        } else if (skinned) {
            // Where the last present showed the vertex: by its joint's transform as it was then.
            const Value shown4 = g_.mul(g_.sub(h, g_.cu(1)), g_.cu(12));
            for (uint32_t k = 0; k < 3; ++k) {
                shown[k] = dot4(row(shown4, k, 3), point(input_position));
            }
        } else if (blended) {
            const Value previous_position = g_.attribute(11, of(f32, 3));
            const Value a = fload(0, g_.cu(1));
            for (uint32_t k = 0; k < 3; ++k) {
                shown[k] = blend(g_.extract(previous_position, k), input_position[k], a);
            }
        }
        F4 moved = times4(rec4, 5, point(shown));
        if (variant_.edges && !variant_.caster) {
            moved[0] = edge_x(moved[0], moved[3], view4);
        }
        for (uint32_t k = 0; k < 4; ++k) {
            current[k] = g_.mul(clip[k], pixels[k]);
            previous[k] = g_.mul(moved[k], pixels[k]);
        }
        out(10, current);
        out(11, previous);
    }
    const bool has_effect_view = variant_.soft_particle != 0 || variant_.effect_fx != 0 || variant_.sky;
    if (per_pixel || kept) {
        out(13, eye_position);
        out(14, eye_normal_unnormalized);
        // The row of fragment blocks, the light block's for the fragment's channels, with added lights the view's
        // slot in their buffer at its draw's owner tag (word 2 of the view row), and with soft_particle or effect_fx
        // the view_row index itself (head[3]) so soft_faded() and improved_effect() read the view's rows directly.
        const Value slot = g_.load(0, g_.add(g_.mul(head[3], g_.cu(4)), g_.cu(2)));
        const bool added = adds_lights(variant_);
        std::array<Value, 4> rows{g_.extract(table, 1), head[1], added ? slot : head[3], head[3]};
        const uint32_t row_count = (added ? 3u : 2u) + (has_effect_view ? 1u : 0u);
        fragment_row_ = g_.construct(std::span<const Value>(rows.data(), row_count));
        out(row_location, std::span<const Value>(rows.data(), row_count));
    } else {
        // A prelit receiver's fragment program makes its eye position from these (ShadowUniforms::eye).
        if (prelit_receiver(special_, variant_) || variant_.reflects != reflects_none) {
            out(13, clip_xyw);
            out(14, eye_normal_unnormalized);
        }
        if (has_effect_view) {
            const std::array<Value, 2> rows{g_.extract(table, 1), head[3]};
            fragment_row_ = g_.construct(std::span<const Value>(rows.data(), 2));
            out(row_location, std::span<const Value>(rows.data(), 2));
        } else {
            fragment_row_ = g_.extract(table, 1);
            out(row_location, std::span<const Value>(&fragment_row_, 1));
        }
    }
    if (variant_.points) {
        g_.point_size_out(one);
    }
}

// The vertex program of a combiner particle draw: particles.hlsli with MESH_COMBINER.
class ParticleVertex : public VertexLowering {
  public:
    ParticleVertex(Graph& g, const Varyings& wanted, const ShaderVariant& variant)
        : VertexLowering(g, wanted), variant_(variant) {}

    void run();

  private:
    Value blend_angle(Value previous, Value current, Value a) {
        const Value turn = g_.cf(6.28318530717958647692f);
        const Value d = g_.sub(current, previous);
        const Value shortest = g_.sub(d, g_.mul(turn, g_.round_even(g_.div(d, turn))));
        return g_.sel(g_.lt(a, g_.cf(0.5f)), g_.add(previous, g_.mul(a, shortest)),
                      g_.sub(current, g_.mul(g_.sub(g_.cf(1.0f), a), shortest)));
    }
    F4 corner_clip(uint32_t clip_row, const F4& x_axis, const F4& y_axis, const F3& position, Value rotation,
                   std::array<Value, 2> size) {
        const Value sx = g_.mul(corner_[0], size[0]), sy = g_.mul(corner_[1], size[1]);
        const Value c = g_.cos(rotation), s = g_.sin(rotation);
        const Value tx = g_.sub(g_.mul(sx, c), g_.mul(sy, s)), ty = g_.add(g_.mul(sx, s), g_.mul(sy, c));
        const F4 placed = times4(rec4_, clip_row, point(position));
        F4 result{};
        for (uint32_t k = 0; k < 4; ++k) {
            result[k] = g_.add(g_.add(placed[k], g_.mul(tx, x_axis[k])), g_.mul(ty, y_axis[k]));
        }
        return result;
    }

    const ShaderVariant& variant_;
    Value rec4_{};
    std::array<Value, 2> corner_{};
};

void ParticleVertex::run() {
    // Two counterclockwise triangles: corners 0, 1, 2, then 2, 1, 3; x is 0.5 at vertices 1, 4 and 5, y at 2, 3
    // and 5.
    const Value vertex = g_.vertex_index();
    const auto half = [this, vertex](uint32_t bits) {
        const Value set = g_.ne(g_.band(g_.shr(g_.cu(bits), vertex), g_.cu(1)), g_.cu(0));
        return g_.sel(set, g_.cf(0.5f), g_.cf(-0.5f));
    };
    corner_ = {half(0x32), half(0x2C)};
    const Value rows = g_.uniform_load(0, g_.cu(0));
    rec4_ = g_.mul(g_.extract(rows, 0), g_.cu(4));
    const uint32_t axes = variant_.motion ? 9 : 5;
    const Value a = fload(0, g_.cu(0));
    const auto input3 = [this](uint32_t location) { return components(g_.attribute(location, of(f32, 3)), 3); };
    const auto input2 = [this](uint32_t location) { return components(g_.attribute(location, of(f32, 2)), 2); };
    const F4 pos = input3(0), previous_pos = input3(4), size = input2(2), previous_size = input2(6);
    const Value rotation = g_.attribute(1, of(f32)), previous_rotation = g_.attribute(5, of(f32));
    const auto blended = [this, &pos, &previous_pos, &size, &previous_size, rotation,
                          previous_rotation](Value alpha, F3* p, Value* r, std::array<Value, 2>* s) {
        for (uint32_t k = 0; k < 3; ++k) {
            (*p)[k] = blend(previous_pos[k], pos[k], alpha);
        }
        *r = blend_angle(previous_rotation, rotation, alpha);
        for (uint32_t k = 0; k < 2; ++k) {
            (*s)[k] = blend(previous_size[k], size[k], alpha);
        }
    };
    F3 position{};
    Value turned{};
    std::array<Value, 2> sized{};
    blended(a, &position, &turned, &sized);
    F4 clip = corner_clip(1, row(rec4_, axes), row(rec4_, axes + 1), position, turned, sized);
    if (variant_.edges) {
        const Value view_word = g_.add(rec4_, g_.cu(3));
        const Value view4 = g_.mul(g_.load(0, view_word), g_.cu(4));
        clip[0] = edge_x(clip[0], clip[3], view4);
    }
    g_.position_out(g_.construct(clip));
    const F4 color = components(g_.attribute(3, of(f32, 4)), 4);
    const F4 previous_color = components(g_.attribute(7, of(f32, 4)), 4);
    F4 blended_color{};
    for (uint32_t k = 0; k < 4; ++k) {
        blended_color[k] = blend(previous_color[k], color[k], a);
    }
    const Value zero = g_.cf(0.0f), one = g_.cf(1.0f), half_one = g_.cf(0.5f);
    out(0, blended_color);
    const F3 uv{g_.add(corner_[0], half_one), g_.sub(half_one, corner_[1]), one};
    out(1, uv);
    out(2, F4{zero, zero, zero, zero});
    for (uint32_t n = 1; n < 8; ++n) {
        out(n + 2, F3{zero, zero, one});
    }
    if (variant_.motion) {
        F3 shown{};
        Value shown_rotation{};
        std::array<Value, 2> shown_size{};
        blended(fload(0, g_.cu(1)), &shown, &shown_rotation, &shown_size);
        const Value view4 = g_.mul(g_.load(0, g_.add(rec4_, g_.cu(3))), g_.cu(4));
        const F4 pixels{fload(0, view4), fload(0, g_.add(view4, g_.cu(1))), one, one};
        F4 moved = corner_clip(5, row(rec4_, axes + 2), row(rec4_, axes + 3), shown, shown_rotation, shown_size);
        if (variant_.edges) {
            moved[0] = edge_x(moved[0], moved[3], view4);
        }
        F4 current{}, previous{};
        for (uint32_t k = 0; k < 4; ++k) {
            current[k] = g_.mul(clip[k], pixels[k]);
            previous[k] = g_.mul(moved[k], pixels[k]);
        }
        out(10, current);
        out(11, previous);
    }
    fragment_row_ = g_.extract(rows, 1);
    out(row_location, std::span<const Value>(&fragment_row_, 1));
}

// The fragment's values that are the same over a draw, which the vertex program computes once a vertex and passes
// flat: each value's node in the fragment's graph and the varying component that carries it.
struct Hoisted {
    struct Slot {
        uint32_t node;
        uint8_t location, component;
    };
    Vector<Slot> slots;
    std::array<Scalar, 16> scalar{}; // f32 or u32, what the location carries
    std::array<uint8_t, 16> count{}; // its components, 0 where nothing is hoisted
};

// The locations a fragment program may read, 0 to 14: within the 64 components every device takes, beside the
// fragment's position.
constexpr uint32_t hoist_locations = 15;

bool is_row(const ir::Instruction& in) {
    return in.op == Op::varying && in.literals[0] == row_location &&
           in.literals[1] == static_cast<uint32_t>(Interpolation::flat);
}

// Whether an operation whose operands are the same over a draw gives the same bits in the vertex program as in the
// fragment's: integer and boolean ones, and float ones that are exact or correctly rounded. Divisions and the math
// are not, which a device may compute to its own precision in each.
bool same_in_both(Op op) {
    switch (op) {
    case Op::constant:
    case Op::storage_load:
    case Op::add:
    case Op::sub:
    case Op::mul:
    case Op::neg:
    case Op::shl:
    case Op::shr:
    case Op::bit_and:
    case Op::bit_or:
    case Op::bit_xor:
    case Op::bit_not:
    case Op::min:
    case Op::max:
    case Op::clamp:
    case Op::abs:
    case Op::convert:
    case Op::bitcast:
    case Op::eq:
    case Op::ne:
    case Op::lt:
    case Op::le:
    case Op::gt:
    case Op::ge:
    case Op::is_nan:
    case Op::logical_and:
    case Op::logical_or:
    case Op::logical_not:
    case Op::select:
    case Op::construct:
    case Op::extract:
    case Op::shuffle:
    case Op::round_even: return true;
    default: return false;
    }
}

// Operations that only rearrange their operands' bits: hoisting their operands costs nothing more.
bool rearranges(Op op) { return op == Op::construct || op == Op::extract || op == Op::shuffle || op == Op::bitcast; }

// Plans the hoist: marks the fragment's values that are the same over a draw (the row, the block's words it reads
// and what is computed from them alone), finds those its other values read, and gives each a component of a flat
// varying in a location the fragment does not read, the costliest first, while locations last.
bool plan_hoist(const Graph& fs, Hoisted* plan) {
    const size_t count = fs.size();
    Vector<uint8_t> live, invariant, wanted;
    Vector<uint32_t> cost;
    if (!live.resize(count) || !invariant.resize(count) || !wanted.resize(count) || !cost.resize(count)) {
        return false;
    }
    bool loop_live = false;
    uint32_t if_depth_live = 0;
    std::array<bool, ir::max_if_depth> if_live{};
    for (size_t i = count; i-- > 0;) {
        const ir::Instruction& in = fs.at(static_cast<uint32_t>(i));
        if (in.op == Op::loop_end) {
            loop_live = false;
            for (size_t j = i; j-- > 0 && fs.at(static_cast<uint32_t>(j)).op != Op::loop_begin && !loop_live;) {
                const Op jop = fs.at(static_cast<uint32_t>(j)).op;
                loop_live =
                    (jop == Op::loop_carry && live[j] != 0) || (makes_no_value(jop) && !is_loop(jop) && !is_if(jop));
            }
        }
        if (in.op == Op::if_end) {
            bool needed = false;
            for (size_t j = i + 1; j < count && fs.at(static_cast<uint32_t>(j)).op == Op::if_merge; ++j) {
                if (live[j] != 0) {
                    needed = true;
                    break;
                }
            }
            if (if_depth_live < ir::max_if_depth) {
                if_live[if_depth_live++] = needed;
            }
            if (needed) {
                live[i] = 1;
            }
        } else if (in.op == Op::if_begin) {
            const bool needed = if_depth_live > 0 ? if_live[--if_depth_live] : false;
            if (needed) {
                live[i] = 1;
            }
        } else if (is_loop(in.op) ? loop_live : makes_no_value(in.op)) {
            live[i] = 1;
        }
        if (live[i] != 0) {
            for (uint32_t k = 0; k < in.operand_count; ++k) {
                live[in.operands[k]] = 1;
            }
        }
    }
    uint32_t reserved = 1u << row_location;
    bool in_loop = false, in_body = false; // what a loop's, if's, or ray body's makes stays in it
    uint32_t if_depth = 0;
    for (size_t i = 0; i < count; ++i) {
        const ir::Instruction& in = fs.at(static_cast<uint32_t>(i));
        in_loop = (in_loop || in.op == Op::loop_begin) && in.op != Op::loop_end;
        in_body = (in_body || in.op == Op::ray_candidates) && in.op != Op::ray_candidates_end &&
                  in.op != Op::ray_nearest_end && in.op != Op::ray_nearest_hit_end;
        if (in.op == Op::if_begin) {
            ++if_depth;
        } else if (in.op == Op::if_end && if_depth > 0) {
            --if_depth;
        }
        if (live[i] == 0 || in_loop || in_body || if_depth > 0) {
            continue;
        }
        // A contracted graph's floats need not give the same bits in both: its divisions and math hoist too.
        const bool relaxed = fs.contracted() && (in.op == Op::div || in.op == Op::exp2);
        bool same = is_row(in) || ((same_in_both(in.op) || relaxed) && !makes_no_value(in.op) &&
                                   (in.op != Op::storage_load || in.literals[0] == 0));
        uint32_t c = in.op == Op::storage_load ? 6u : in.op == Op::constant || rearranges(in.op) ? 0u : 1u;
        for (uint32_t k = 0; k < in.operand_count && same; ++k) {
            same = invariant[in.operands[k]] != 0;
            c = std::min(c + cost[in.operands[k]], 1u << 20);
        }
        invariant[i] = same ? 1 : 0;
        cost[i] = c;
        if (in.op == Op::varying && !same) {
            reserved |= 1u << in.literals[0];
        }
    }
    // What the rest reads, through what only rearranges it, but not constants or the row itself.
    for (size_t i = count; i-- > 0;) {
        if (live[i] == 0) {
            continue;
        }
        const ir::Instruction& in = fs.at(static_cast<uint32_t>(i));
        const bool passes = invariant[i] != 0 && wanted[i] != 0 && rearranges(in.op);
        if (invariant[i] != 0 && !passes) {
            continue;
        }
        if (passes) {
            wanted[i] = 0;
        }
        for (uint32_t k = 0; k < in.operand_count; ++k) {
            const uint32_t o = in.operands[k];
            const ir::Instruction& operand = fs.at(o);
            if (invariant[o] != 0 && operand.op != Op::constant && !is_row(operand)) {
                wanted[o] = 1;
            }
        }
    }
    Vector<uint32_t> order;
    for (size_t i = 0; i < count; ++i) {
        if (wanted[i] != 0 && !order.push_back(static_cast<uint32_t>(i))) {
            return false;
        }
    }
    std::stable_sort(order.begin(), order.end(), [&cost](uint32_t a, uint32_t b) { return cost[a] > cost[b]; });
    for (const uint32_t i : order) {
        const Type t = fs.at(i).type;
        const Scalar s = t.scalar == f32 ? f32 : u32;
        uint32_t location = hoist_locations;
        for (uint32_t l = 0; l < hoist_locations && location == hoist_locations; ++l) {
            if (plan->count[l] != 0 && plan->scalar[l] == s && plan->count[l] + t.rows <= 4u) {
                location = l;
            }
        }
        for (uint32_t l = 0; l < hoist_locations && location == hoist_locations; ++l) {
            if (plan->count[l] == 0 && (reserved & (1u << l)) == 0) {
                location = l;
                plan->scalar[l] = s;
            }
        }
        if (location == hoist_locations) {
            continue;
        }
        if (!plan->slots.push_back({i, static_cast<uint8_t>(location), plan->count[location]})) {
            return false;
        }
        plan->count[location] = static_cast<uint8_t>(plan->count[location] + t.rows);
    }
    return true;
}

// The fragment's graph again, each hoisted value read from its varying.
bool rebuild_fragment(const Graph& fs, const Hoisted& plan, Graph& out) {
    const size_t count = fs.size();
    Vector<Value> value;
    Vector<int32_t> slot_of;
    if (!value.resize(count) || !slot_of.resize(count)) {
        return false;
    }
    std::fill(slot_of.begin(), slot_of.end(), -1);
    for (size_t k = 0; k < plan.slots.size(); ++k) {
        slot_of[plan.slots[k].node] = static_cast<int32_t>(k);
    }
    std::array<Value, 16> location{};
    for (uint32_t l = 0; l < 16; ++l) {
        if (plan.count[l] != 0) {
            location[l] = out.varying(l, of(plan.scalar[l], plan.count[l]), Interpolation::flat);
        }
    }
    for (size_t i = 0; i < count; ++i) {
        const ir::Instruction& in = fs.at(static_cast<uint32_t>(i));
        if (slot_of[i] < 0) {
            std::array<Value, 4> operands{};
            for (uint32_t k = 0; k < in.operand_count; ++k) {
                operands[k] = value[in.operands[k]];
            }
            value[i] = out.copy(in, operands);
            continue;
        }
        const Hoisted::Slot& slot = plan.slots[static_cast<size_t>(slot_of[i])];
        const Value v = location[slot.location];
        std::array<Value, 4> parts{};
        for (uint32_t c = 0; c < in.type.rows; ++c) {
            Value part = plan.count[slot.location] == 1 ? v : out.extract(v, slot.component + c);
            if (in.type.scalar == i32) {
                part = out.cast(part, i32);
            } else if (in.type.scalar == boolean) {
                part = out.ne(part, out.cu(0));
            }
            parts[c] = part;
        }
        value[i] = in.type.rows == 1 ? parts[0] : out.construct(std::span<const Value>(parts.data(), in.type.rows));
    }
    if (fs.early_fragment_tests()) {
        out.set_early_fragment_tests();
    }
    return true;
}

// The hoisted values in the vertex program, from the draw's row, each location's written flat.
bool write_hoisted(const Graph& fs, const Hoisted& plan, Value row, Graph& vs) {
    const size_t count = fs.size();
    Vector<uint8_t> needed;
    Vector<Value> value;
    if (!needed.resize(count) || !value.resize(count)) {
        return false;
    }
    for (const Hoisted::Slot& slot : plan.slots) {
        needed[slot.node] = 1;
    }
    for (size_t i = count; i-- > 0;) {
        if (needed[i] != 0) {
            const ir::Instruction& in = fs.at(static_cast<uint32_t>(i));
            for (uint32_t k = 0; k < in.operand_count; ++k) {
                needed[in.operands[k]] = 1;
            }
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (needed[i] == 0) {
            continue;
        }
        const ir::Instruction& in = fs.at(static_cast<uint32_t>(i));
        if (is_row(in)) {
            value[i] = row;
            continue;
        }
        std::array<Value, 4> operands{};
        for (uint32_t k = 0; k < in.operand_count; ++k) {
            operands[k] = value[in.operands[k]];
        }
        value[i] = vs.copy(in, operands);
    }
    std::array<std::array<Value, 4>, 16> parts{};
    for (const Hoisted::Slot& slot : plan.slots) {
        const ir::Instruction& in = fs.at(slot.node);
        for (uint32_t c = 0; c < in.type.rows; ++c) {
            Value part = in.type.rows == 1 ? value[slot.node] : vs.extract(value[slot.node], c);
            if (in.type.scalar == i32) {
                part = vs.cast(part, u32);
            } else if (in.type.scalar == boolean) {
                part = vs.sel(part, vs.cu(1), vs.cu(0));
            }
            parts[slot.location][slot.component + c] = part;
        }
    }
    for (uint32_t l = 0; l < 16; ++l) {
        if (plan.count[l] != 0) {
            const Value v =
                plan.count[l] == 1 ? parts[l][0] : vs.construct(std::span<const Value>(parts[l].data(), plan.count[l]));
            vs.varying_out(v, l, Interpolation::flat);
        }
    }
    return true;
}

} // namespace

bool lights_channels(const Specialization& special) {
    const uint32_t count = std::min(special.channel_count, 2u);
    for (uint32_t j = 0; j < count; ++j) {
        if ((special.channels[j] & 1) != 0 || (special.channels[j + 2] & 1) != 0) {
            return true;
        }
    }
    return false;
}

bool floats_fit(const Specialization& special) {
    const uint32_t* const k = special.constants;
    if (k[special_indirect_count] != 0 || (k[special_depth_texture] & 3) != 0) {
        return false;
    }
    const uint32_t count = std::min(k[special_stage_count], uint32_t{SL_COMBINER_MAX_STAGES});
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t cu = k[special_stages + 4 * i], au = k[special_stages + 4 * i + 1];
        const uint32_t ind = k[special_stages + 4 * i + 3];
        if (((cu >> 16) & 15) >= 8 || ((au >> 16) & 15) >= 8 || ((ind >> 13) & 0x7Fu) != 0) {
            return false;
        }
    }
    return true;
}

bool smooths_cutouts(const Specialization& special) {
    const TestEdge edge = test_edge(special.constants[special_alpha_test]);
    return edge != TestEdge::other && (edge != TestEdge::none || (special.constants[special_flags] & 2) != 0);
}

sl_result lower_programs(const Specialization& special, const ShaderVariant& variant, LoweredPrograms* out,
                         material_ir::Error* error) {
    if (out == nullptr || (variant.caster && (variant.particles || variant.combiner == combiner_writes_depth))) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    // The blocker map's: a caster's, read with the maps.
    if (variant.blocker && !variant.caster) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (variant.coverage != 0 &&
        (!coverage_fits(variant.coverage) || variant.caster || variant.combiner == combiner_early_depth)) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    // The mirror's and the surface's: a mesh's, not a caster's; the mirror's with no output but the color.
    if ((variant.mirrored || variant.reflects != reflects_none) && (variant.caster || variant.particles)) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (variant.mirrored && (variant.reflects != reflects_none || variant.motion || variant.depth_color ||
                             variant.cover != cover_none || variant.coverage != 0 || variant.edges)) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (variant.reflects > reflects_surface || variant.reflect_rough >= reflect_rough_steps ||
        (variant.reflect_rough != 0 && variant.reflects == reflects_none)) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (variant.reflects == reflects_surface &&
        (variant.motion || variant.depth_color || variant.cover != cover_none || variant.coverage != 0)) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    // The relief's: made normals', or the surface pass writing relief-tilted normals for reflections.
    if (variant.relief && !variant.made_normals && variant.reflects != reflects_surface) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (variant.effect_fx > 3 || (variant.effect_lights && (variant.effect_fx == 0 || variant.effect_subtractive)) ||
        (variant.effect_subtractive && variant.effect_fx == 0) || variant.effect_shadows > 2 ||
        (variant.effect_shadows != 0 && (variant.effect_fx == 0 || variant.effect_subtractive)) ||
        variant.effect_premul > 2 ||
        (variant.effect_premul != 0 && (variant.effect_fx == 0 || variant.effect_subtractive)) ||
        (variant.effect_hdr && (variant.effect_fx == 0 || variant.effect_subtractive || variant.motion ||
                                variant.depth_color || variant.cover != cover_none || variant.coverage != 0)) ||
        (variant.effect_fx != 0 && (variant.caster || variant.mirrored || variant.reflects != reflects_none ||
                                    variant.particles || variant.combiner == combiner_writes_depth)) ||
        (variant.sky_hd && !variant.sky) ||
        (variant.sky &&
         (variant.caster || variant.mirrored || variant.reflects != reflects_none || variant.shadows != 0 ||
          variant.effect_fx != 0 || variant.soft_particle != 0 || variant.particles || variant.made_normals ||
          variant.relief || variant.lighting != lighting_vertices || variant.combiner == combiner_writes_depth))) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    Graph fragment(Stage::fragment);
    {
        FragmentLowering lowering(fragment, special, variant);
        if (variant.floats && floats_fit(special)) {
            fragment.set_contracted(true);
            lowering.run_floats();
        } else {
            lowering.run();
        }
    }
    Hoisted hoisted;
    if (!plan_hoist(fragment, &hoisted)) {
        return SL_ERROR_OUT_OF_MEMORY;
    }
    Graph rebuilt(Stage::fragment);
    rebuilt.set_contracted(fragment.contracted());
    Graph* const fs = hoisted.slots.empty() ? &fragment : &rebuilt;
    if (!hoisted.slots.empty() && !rebuild_fragment(fragment, hoisted, rebuilt)) {
        return SL_ERROR_OUT_OF_MEMORY;
    }
    LoweredPrograms lowered;
    Varyings varyings{};
    // A receiver's block and maps, which the sink binds for every mesh that has a level of shadows: one lit per pixel
    // and a prelit one read them, as do CSM shadow-receiving improved effects (effect_shadows == 1).
    // RT improved effects (effect_shadows == 2) sample the decoupled 3D froxel volume bound as a plain 2D texture.
    const bool receiver = (variant.shadows != 0 || (variant.effect_shadows == 1 && variant.effect_hdr)) &&
                          !variant.caster && !variant.particles;
    // A reflects variant's block follows the receiver's, whether or not it receives: the sink pushes both.
    const uint32_t fragment_rows = variant.reflects != reflects_none ? reflect_uniform_rows
                                   : receiver                        ? shadow_uniform_rows
                                   : variant.blocker                 ? sizeof(BlockerRow) / 16
                                                                     : 0;
    // At SL_SHADOWS_RAYS (or ray-traced effect shadows) no maps, but the scene of rays.
    const bool rays = ray_receiver(variant);
    // The records, and the added lights' buffer for a variant that adds them (lights.hpp); a ray receiver's declares
    // that place whether or not it reads it, then the cut-outs' records and words.
    const bool eye_point = reads_eye_point(special, variant);
    const uint32_t fragment_buffers =
        rays                                                                                     ? ray_receiver_buffers
        : ((adds_lights(variant) && eye_point) || (variant.effect_lights && variant.effect_hdr)) ? 2
                                                                                                 : 1;
    // The maps and the blocker map; a blocker reads the maps alone. Medium/high surface shadow receivers also read raw
    // non-compare shadow depth at shadow_depth_slot for continuous PCSS blocker search.
    const uint32_t shadow_textures = receiver && !rays ? (1u << shadow_texture_slot | 1u << blocker_texture_slot)
                                     : variant.blocker ? 1u << shadow_texture_slot
                                                       : 0u;
    const uint32_t array_textures =
        variant.shadows >= 2 && !variant.caster && !variant.particles && !rays ? (1u << shadow_depth_slot) : 0u;
    sl_result result = fs->finish({fragment_buffers, fragment_rows, shadow_textures, rays, array_textures},
                                  &lowered.fragment, &varyings, error);
    if (result != SL_OK) {
        return result;
    }
    // The vertex program's own varyings, and then the hoisted ones.
    for (uint32_t l = 0; l < 16; ++l) {
        if (hoisted.count[l] != 0) {
            varyings.mask[l] = 0;
        }
    }
    Graph vertex(Stage::vertex);
    ProgramResources vertex_resources{1, 0, 0, false};
    Value row{};
    if (variant.particles) {
        ParticleVertex lowering(vertex, varyings, variant);
        lowering.run();
        row = lowering.fragment_row();
        vertex_resources.uniform_rows = 1;
    } else {
        MeshVertex lowering(vertex, varyings, special, variant);
        lowering.run();
        row = lowering.fragment_row();
        if (variant.skinned) {
            vertex_resources.storage_buffers = (variant.motion ? 4 : 3) + (variant.weighted || variant.terms ? 1 : 0);
        }
        if (variant.caster) {
            vertex_resources.uniform_rows = 4;
        } else if (variant.mirrored) {
            vertex_resources.uniform_rows = mirror_vertex_rows;
        }
    }
    if (!hoisted.slots.empty() && !write_hoisted(fragment, hoisted, row, vertex)) {
        return SL_ERROR_OUT_OF_MEMORY;
    }
    result = vertex.finish(vertex_resources, &lowered.vertex, nullptr, error);
    if (result != SL_OK) {
        return result;
    }
    *out = std::move(lowered);
    return SL_OK;
}

sl_result lower_material(const Specialization& special, const ShaderVariant& variant, LoweredShaders* out,
                         material_ir::Error* error) {
    if (out == nullptr) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    LoweredPrograms programs;
    sl_result result = lower_programs(special, variant, &programs, error);
    if (result != SL_OK) {
        return result;
    }
    LoweredShaders lowered;
    result = ir::write_spirv(programs.vertex, &lowered.vertex);
    if (result == SL_OK) {
        result = ir::write_spirv(programs.fragment, &lowered.fragment);
    }
    if (result != SL_OK) {
        return result;
    }
    *out = std::move(lowered);
    return SL_OK;
}

void format_native(const Specialization& special, const ShaderVariant& variant, char (&out)[native_text_size]) {
    uint32_t words[record_words];
    std::memcpy(words, &special, sizeof words);
    size_t at = 0;
    for (const uint32_t word : words) {
        at += static_cast<size_t>(std::snprintf(out + at, native_text_size - at, "%08x", word));
    }
    at += static_cast<size_t>(
        std::snprintf(out + at, native_text_size - at, " %x %x %x %x %x %x %x %x %x %x %x",
                      unsigned{variant.vertex_inputs}, variant.inputs, unsigned{variant.combiner},
                      unsigned{variant.motion}, unsigned{variant.depth_color}, unsigned{variant.particles},
                      variant.skinned ? (variant.terms      ? 3u
                                         : variant.weighted ? 2u
                                                            : 1u)
                                      : 0u,
                      variant.blended ? (variant.blended_uv      ? 3u
                                         : variant.blended_color ? 2u
                                                                 : 1u)
                                      : 0u,
                      unsigned{variant.points}, unsigned{variant.gradients}, unsigned{variant.floats}));
    // The fields after the eleven, as many as the last one not 0 needs: the cover; the lighting and the made normals,
    // 2 with their relief; the caster, 2 for a blocker, and the shadows; smooth_text; edges; the coverage; the mirror
    // and reflects; reflect_rough.
    const unsigned caster = variant.blocker ? 2u : unsigned{variant.caster};
    const unsigned made_normals_written = variant.made_normals ? (variant.relief ? 2u : 1u) : 0u;
    const unsigned extra[11] = {variant.cover,    variant.lighting,    made_normals_written, caster,
                                variant.shadows,  variant.smooth_text, variant.edges,        variant.coverage,
                                variant.mirrored, variant.reflects,    variant.reflect_rough};
    const uint32_t extras = variant.reflect_rough != 0                                      ? 11
                            : variant.mirrored || variant.reflects != 0                     ? 10
                            : variant.coverage != 0                                         ? 8
                            : variant.edges                                                 ? 7
                            : variant.smooth_text                                           ? 6
                            : variant.caster || variant.shadows != 0                        ? 5
                            : variant.lighting != lighting_vertices || variant.made_normals ? 3
                            : variant.cover != cover_none                                   ? 1
                                                                                            : 0;
    for (uint32_t k = 0; k < extras; ++k) {
        at += static_cast<size_t>(std::snprintf(out + at, native_text_size - at, " %x", extra[k]));
    }
}

bool parse_native(const char* text, Specialization* special, ShaderVariant* variant) {
    if (text == nullptr || special == nullptr || variant == nullptr) {
        return false;
    }
    while (*text == ' ') {
        ++text;
    }
    uint32_t words[record_words];
    for (uint32_t& word : words) {
        word = 0;
        for (uint32_t d = 0; d < 8; ++d, ++text) {
            const char c = *text;
            const uint32_t digit = c >= '0' && c <= '9'   ? static_cast<uint32_t>(c - '0')
                                   : c >= 'a' && c <= 'f' ? static_cast<uint32_t>(c - 'a' + 10)
                                                          : 16u;
            if (digit == 16u) {
                return false;
            }
            word = word << 4 | digit;
        }
    }
    uint32_t fields[11];
    for (uint32_t& field : fields) {
        if (*text != ' ') {
            return false;
        }
        char* end = nullptr;
        const unsigned long value = std::strtoul(text + 1, &end, 16);
        if (end == text + 1 || value > 0xFFFFFFFFul) {
            return false;
        }
        field = static_cast<uint32_t>(value);
        text = end;
    }
    // The cover, when there is one, as a twelfth field; then the lighting and the made normals, 2 with their relief,
    // when either is not 0; then the caster, 2 for a blocker, and the shadows, when either is not 0; then smooth_text,
    // when it is 1, after all five; then edges, when it is 1, after all six; then the coverage, when it is not 0, after
    // all seven; then the mirror and reflects, when either is not 0, after all eight; then reflect_rough, when it is
    // not 0, after all ten.
    uint32_t extra[11] = {cover_none, lighting_vertices, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t extras = 0;
    while (extras < 11 && *text == ' ' && text[1] >= '0' && text[1] <= '9') {
        char* end = nullptr;
        const unsigned long value = std::strtoul(text + 1, &end, 16);
        if (end == text + 1 || value > 0xFFul) {
            return false;
        }
        extra[extras++] = static_cast<uint32_t>(value);
        text = end;
    }
    const uint32_t cover = extra[0];
    if (extras == 2 || extras == 4 || cover > cover_cutout || extra[1] > lighting_vertices_added || extra[2] > 2 ||
        extra[3] > 2 || extra[4] > shadow_rays || (extras == 1 && cover == cover_none) ||
        (extras == 3 && extra[1] == lighting_vertices && extra[2] == 0) ||
        (extras == 5 && extra[3] == 0 && extra[4] == 0) || (extras == 6 && extra[5] != 1) ||
        (extras == 7 && (extra[5] > 1 || extra[6] != 1)) ||
        (extras == 8 && (extra[5] > 1 || extra[6] > 1 || !coverage_fits(extra[7]))) || extras == 9 ||
        (extras >= 10 && (extra[5] > 1 || extra[6] > 1 || (extra[7] != 0 && !coverage_fits(extra[7])) || extra[8] > 1 ||
                          extra[9] > reflects_surface || (extra[8] == 0 && extra[9] == 0))) ||
        (extras == 11 && (extra[10] == 0 || extra[10] >= reflect_rough_steps || extra[9] == reflects_none))) {
        return false;
    }
    while (*text == ' ' || *text == '\n' || *text == '\r') {
        ++text;
    }
    if (*text != 0 || fields[0] > 0xFFFFu || fields[2] > 0xFFu || (fields[6] == 3 && extra[2] != 0) ||
        (fields[7] >= 2 && (fields[5] != 0 || fields[6] != 0 || fields[8] != 0))) {
        return false;
    }
    for (uint32_t f = 3; f < 11; ++f) {
        if (fields[f] > (f == 6 || f == 7 ? 3u : 1u)) { // skinned and blended 0 to 3
            return false;
        }
    }
    std::memcpy(special, words, sizeof words);
    variant->vertex_inputs = static_cast<uint16_t>(fields[0]);
    variant->inputs = fields[1];
    variant->combiner = static_cast<uint8_t>(fields[2]);
    variant->motion = fields[3] != 0;
    variant->depth_color = fields[4] != 0;
    variant->particles = fields[5] != 0;
    variant->skinned = fields[6] != 0;
    variant->weighted = fields[6] == 2;
    variant->terms = fields[6] == 3;
    variant->blended = fields[7] != 0;
    variant->blended_color = fields[7] >= 2;
    variant->blended_uv = fields[7] == 3;
    variant->points = fields[8] != 0;
    variant->gradients = fields[9] != 0;
    variant->floats = fields[10] != 0;
    variant->cover = static_cast<uint8_t>(cover);
    variant->lighting = static_cast<uint8_t>(extra[1]);
    variant->made_normals = extra[2] != 0;
    variant->relief = extra[2] == 2;
    variant->caster = extra[3] != 0;
    variant->blocker = extra[3] == 2;
    variant->shadows = static_cast<uint8_t>(extra[4]);
    variant->smooth_text = extra[5] != 0;
    variant->edges = extra[6] != 0;
    variant->coverage = static_cast<uint8_t>(extra[7]);
    variant->mirrored = extra[8] != 0;
    variant->reflects = static_cast<uint8_t>(extra[9]);
    variant->reflect_rough = static_cast<uint8_t>(extra[10]);
    variant->soft_particle = 0;
    variant->effect_fx = 0;
    variant->effect_lights = false;
    variant->effect_subtractive = false;
    variant->effect_shadows = 0;
    variant->effect_premul = 0;
    variant->effect_hdr = false;
    variant->sky = false;
    variant->sky_hd = false;
    return true;
}

} // namespace sonar::render

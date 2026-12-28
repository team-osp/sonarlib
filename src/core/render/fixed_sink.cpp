// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/fixed_sink.hpp"

#include "render/null_sink.hpp"
#include "render/texture_convert.hpp"
#include "runtime/pacer.hpp"
#include "runtime/window.hpp"
#if defined(SONAR_WITH_UI)
#include "render/fixed_ui_renderer.hpp"
#include "ui/ui.hpp"
#endif

#include <sonar/base/handle_pool.hpp>
#include <sonar/base/memory.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/log.h>
#include <sonar/runtime.h>
#include <sonar/time.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>

namespace sonar::render {
namespace {

constexpr const char* log_module = "fixed";

// Draw pass buckets matching PowerVR2 TA hardware lists and maximizing early-Z on legacy GPUs.
constexpr uint8_t bucket_opaque = 0;
constexpr uint8_t bucket_punch_through = 1;
constexpr uint8_t bucket_translucent = 2;

gpu::Primitive to_gpu_primitive(sl_primitive p) {
    switch (p) {
    case SL_PRIMITIVE_TRIANGLES: return gpu::Primitive::triangle_list;
    case SL_PRIMITIVE_TRIANGLE_STRIP: return gpu::Primitive::triangle_strip;
    case SL_PRIMITIVE_LINES: return gpu::Primitive::line_list;
    case SL_PRIMITIVE_POINTS: return gpu::Primitive::point_list;
    default: return gpu::Primitive::triangle_list;
    }
}

gpu::CullMode to_gpu_cull(sl_cull c) {
    switch (c) {
    case SL_CULL_BACK: return gpu::CullMode::back;
    case SL_CULL_FRONT: return gpu::CullMode::front;
    case SL_CULL_NONE: return gpu::CullMode::none;
    }
    return gpu::CullMode::back;
}

gpu::CompareOp to_gpu_depth_compare(sl_depth_compare c) {
    switch (c) {
    case SL_DEPTH_LEQUAL: return gpu::CompareOp::less_equal;
    case SL_DEPTH_LESS: return gpu::CompareOp::less;
    case SL_DEPTH_EQUAL: return gpu::CompareOp::equal;
    case SL_DEPTH_GEQUAL: return gpu::CompareOp::greater_equal;
    case SL_DEPTH_GREATER: return gpu::CompareOp::greater;
    case SL_DEPTH_NEQUAL: return gpu::CompareOp::not_equal;
    case SL_DEPTH_NEVER: return gpu::CompareOp::never;
    }
    return gpu::CompareOp::less_equal;
}

gpu::CompareOp to_gpu_alpha_compare(uint8_t c) {
    switch (c) {
    case SL_ALPHA_COMPARE_NEVER: return gpu::CompareOp::never;
    case SL_ALPHA_COMPARE_LESS: return gpu::CompareOp::less;
    case SL_ALPHA_COMPARE_EQUAL: return gpu::CompareOp::equal;
    case SL_ALPHA_COMPARE_LEQUAL: return gpu::CompareOp::less_equal;
    case SL_ALPHA_COMPARE_GREATER: return gpu::CompareOp::greater;
    case SL_ALPHA_COMPARE_NEQUAL: return gpu::CompareOp::not_equal;
    case SL_ALPHA_COMPARE_GEQUAL: return gpu::CompareOp::greater_equal;
    case SL_ALPHA_COMPARE_ALWAYS: return gpu::CompareOp::always;
    default: return gpu::CompareOp::always;
    }
}

gpu::BlendFactor to_gpu_blend_factor(uint8_t f) {
    switch (f) {
    case SL_BLEND_FACTOR_ZERO: return gpu::BlendFactor::zero;
    case SL_BLEND_FACTOR_ONE: return gpu::BlendFactor::one;
    case SL_BLEND_FACTOR_SRC_COLOR: return gpu::BlendFactor::src_color;
    case SL_BLEND_FACTOR_INV_SRC_COLOR: return gpu::BlendFactor::one_minus_src_color;
    case SL_BLEND_FACTOR_DST_COLOR: return gpu::BlendFactor::dst_color;
    case SL_BLEND_FACTOR_INV_DST_COLOR: return gpu::BlendFactor::one_minus_dst_color;
    case SL_BLEND_FACTOR_SRC_ALPHA: return gpu::BlendFactor::src_alpha;
    case SL_BLEND_FACTOR_INV_SRC_ALPHA: return gpu::BlendFactor::one_minus_src_alpha;
    case SL_BLEND_FACTOR_DST_ALPHA: return gpu::BlendFactor::dst_alpha;
    case SL_BLEND_FACTOR_INV_DST_ALPHA: return gpu::BlendFactor::one_minus_dst_alpha;
    default: return gpu::BlendFactor::one;
    }
}

gpu::AddressMode to_gpu_wrap(sl_wrap w) {
    switch (w) {
    case SL_WRAP_REPEAT: return gpu::AddressMode::repeat;
    case SL_WRAP_CLAMP: return gpu::AddressMode::clamp_to_edge;
    case SL_WRAP_MIRROR: return gpu::AddressMode::mirrored_repeat;
    }
    return gpu::AddressMode::repeat;
}

gpu::Filter to_gpu_filter(sl_filter f) { return f == SL_FILTER_NEAREST ? gpu::Filter::nearest : gpu::Filter::linear; }

uint32_t pack_rgba_u8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8) | (static_cast<uint32_t>(b) << 16) |
           (static_cast<uint32_t>(a) << 24);
}

uint32_t pack_rgba_f(float r, float g, float b, float a) {
    const auto c = [](float v) -> uint8_t {
        return static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
    };
    return pack_rgba_u8(c(r), c(g), c(b), c(a));
}

uint32_t modulate_rgba8(uint32_t a, uint32_t b) {
    if (b == 0xFFFFFFFFu)
        return a;
    if (a == 0xFFFFFFFFu)
        return b;
    const uint32_t r = ((a & 0xFFu) * (b & 0xFFu) + 127u) / 255u;
    const uint32_t g = (((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu) + 127u) / 255u;
    const uint32_t bl = (((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu) + 127u) / 255u;
    const uint32_t al = (((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu) + 127u) / 255u;
    return r | (g << 8) | (bl << 16) | (al << 24);
}

// Decodes a vertex attribute into up to 4 floats.
void read_attr(const uint8_t* ptr, sl_vertex_format fmt, float out[4]) {
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    switch (fmt) {
    case SL_VERTEX_FLOAT1: std::memcpy(out, ptr, 4); break;
    case SL_VERTEX_FLOAT2: std::memcpy(out, ptr, 8); break;
    case SL_VERTEX_FLOAT3: std::memcpy(out, ptr, 12); break;
    case SL_VERTEX_FLOAT4: std::memcpy(out, ptr, 16); break;
    case SL_VERTEX_UNORM8X4:
        for (int i = 0; i < 4; ++i)
            out[i] = static_cast<float>(ptr[i]) / 255.0f;
        break;
    case SL_VERTEX_UINT8X4:
        for (int i = 0; i < 4; ++i)
            out[i] = static_cast<float>(ptr[i]);
        break;
    case SL_VERTEX_SNORM16X2: {
        int16_t v[2];
        std::memcpy(v, ptr, 4);
        out[0] = std::max(-1.0f, static_cast<float>(v[0]) / 32767.0f);
        out[1] = std::max(-1.0f, static_cast<float>(v[1]) / 32767.0f);
        break;
    }
    case SL_VERTEX_SNORM16X4: {
        int16_t v[4];
        std::memcpy(v, ptr, 8);
        for (int i = 0; i < 4; ++i)
            out[i] = std::max(-1.0f, static_cast<float>(v[i]) / 32767.0f);
        break;
    }
    }
}

uint32_t read_color_attr(const uint8_t* ptr, sl_vertex_format fmt) {
    if (fmt == SL_VERTEX_UNORM8X4) {
        uint32_t c;
        std::memcpy(&c, ptr, 4);
        return c;
    }
    float f[4];
    read_attr(ptr, fmt, f);
    return pack_rgba_f(f[0], f[1], f[2], f[3]);
}

// Converts sonarlib's row-major sl_mat34 (3 rows x 4 cols) to OpenGL column-major 4x4.
void mat34_to_gl(const sl_mat34& m, float out[16]) {
    out[0] = m.m[0][0];
    out[1] = m.m[1][0];
    out[2] = m.m[2][0];
    out[3] = 0.0f;
    out[4] = m.m[0][1];
    out[5] = m.m[1][1];
    out[6] = m.m[2][1];
    out[7] = 0.0f;
    out[8] = m.m[0][2];
    out[9] = m.m[1][2];
    out[10] = m.m[2][2];
    out[11] = 0.0f;
    out[12] = m.m[0][3];
    out[13] = m.m[1][3];
    out[14] = m.m[2][3];
    out[15] = 1.0f;
}

// Multiplies two row-major sl_mat34 transforms (view * model) and writes OpenGL column-major 4x4 directly.
void mul_view_model_to_gl(const sl_mat34& view, const sl_mat34& model, float out[16]) {
    for (int col = 0; col < 3; ++col) {
        const float m0 = model.m[0][col];
        const float m1 = model.m[1][col];
        const float m2 = model.m[2][col];
        out[col * 4 + 0] = view.m[0][0] * m0 + view.m[0][1] * m1 + view.m[0][2] * m2;
        out[col * 4 + 1] = view.m[1][0] * m0 + view.m[1][1] * m1 + view.m[1][2] * m2;
        out[col * 4 + 2] = view.m[2][0] * m0 + view.m[2][1] * m1 + view.m[2][2] * m2;
        out[col * 4 + 3] = 0.0f;
    }
    const float t0 = model.m[0][3];
    const float t1 = model.m[1][3];
    const float t2 = model.m[2][3];
    out[12] = view.m[0][0] * t0 + view.m[0][1] * t1 + view.m[0][2] * t2 + view.m[0][3];
    out[13] = view.m[1][0] * t0 + view.m[1][1] * t1 + view.m[1][2] * t2 + view.m[1][3];
    out[14] = view.m[2][0] * t0 + view.m[2][1] * t1 + view.m[2][2] * t2 + view.m[2][3];
    out[15] = 1.0f;
}

// Converts sonarlib's row-major sl_mat44 (clip Z in [0, w]) to OpenGL column-major 4x4 (clip Z in [-w, w]).
void projection_to_gl(const sl_mat44& p, float out[16]) {
    for (int col = 0; col < 4; ++col) {
        const float r0 = p.m[0][col];
        const float r1 = p.m[1][col];
        const float r2 = p.m[2][col];
        const float r3 = p.m[3][col];
        out[col * 4 + 0] = r0;
        out[col * 4 + 1] = r1;
        out[col * 4 + 2] = 2.0f * r2 - r3; // remap z from [0, w] to [-w, w]
        out[col * 4 + 3] = r3;
    }
}

void transform_point(const sl_mat34& m, const float in[3], float out[3]) {
    out[0] = m.m[0][0] * in[0] + m.m[0][1] * in[1] + m.m[0][2] * in[2] + m.m[0][3];
    out[1] = m.m[1][0] * in[0] + m.m[1][1] * in[1] + m.m[1][2] * in[2] + m.m[1][3];
    out[2] = m.m[2][0] * in[0] + m.m[2][1] * in[1] + m.m[2][2] * in[2] + m.m[2][3];
}

void transform_vector(const sl_mat34& m, const float in[3], float out[3]) {
    out[0] = m.m[0][0] * in[0] + m.m[0][1] * in[1] + m.m[0][2] * in[2];
    out[1] = m.m[1][0] * in[0] + m.m[1][1] * in[1] + m.m[1][2] * in[2];
    out[2] = m.m[2][0] * in[0] + m.m[2][1] * in[1] + m.m[2][2] * in[2];
}

inline float fast_inv_sqrt(float x) {
#if defined(__SH4__)
    float r = x;
    __asm__("fsrra %0" : "+f"(r));
    return r;
#else
    return 1.0f / std::sqrt(x);
#endif
}

inline void fast_sin_cos(float rad, float& s_out, float& c_out) {
#if defined(__SH4__)
    const int32_t ang = static_cast<int32_t>(rad * (32768.0f / 3.14159265358979323846f));
    float s, c;
    __asm__("lds %2, fpul\n\tfsca fpul, dr0\n\tfmov fr0, %0\n\tfmov fr1, %1"
            : "=f"(s), "=f"(c)
            : "r"(ang)
            : "fpul", "fr0", "fr1");
    s_out = s;
    c_out = c;
#else
    s_out = std::sin(rad);
    c_out = std::cos(rad);
#endif
}

inline float scale_pow2_f(float x, uint8_t shift) {
    if (shift == 0u)
        return x;
    const uint32_t bits = static_cast<uint32_t>(127u + shift) << 23;
    float mul;
    std::memcpy(&mul, &bits, sizeof mul);
    return x * mul;
}

inline void normalize_vec3(float v[3]) {
    const float len2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (len2 > 1e-12f && std::fabs(len2 - 1.0f) > 0.01f) {
        const float inv = fast_inv_sqrt(len2);
        v[0] *= inv;
        v[1] *= inv;
        v[2] *= inv;
    }
}

bool mv_is_orthonormal(const float mv[16]) {
    const float c0 = mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2];
    const float c1 = mv[4] * mv[4] + mv[5] * mv[5] + mv[6] * mv[6];
    const float c2 = mv[8] * mv[8] + mv[9] * mv[9] + mv[10] * mv[10];
    if (std::fabs(c0 - 1.0f) > 0.02f || std::fabs(c1 - 1.0f) > 0.02f || std::fabs(c2 - 1.0f) > 0.02f)
        return false;
    const float d01 = mv[0] * mv[4] + mv[1] * mv[5] + mv[2] * mv[6];
    const float d02 = mv[0] * mv[8] + mv[1] * mv[9] + mv[2] * mv[10];
    const float d12 = mv[4] * mv[8] + mv[5] * mv[9] + mv[6] * mv[10];
    return std::fabs(d01) < 0.02f && std::fabs(d02) < 0.02f && std::fabs(d12) < 0.02f;
}

bool mat34_is_orthonormal(const sl_mat34& m) {
    const float r0 = m.m[0][0] * m.m[0][0] + m.m[0][1] * m.m[0][1] + m.m[0][2] * m.m[0][2];
    const float r1 = m.m[1][0] * m.m[1][0] + m.m[1][1] * m.m[1][1] + m.m[1][2] * m.m[1][2];
    const float r2 = m.m[2][0] * m.m[2][0] + m.m[2][1] * m.m[2][1] + m.m[2][2] * m.m[2][2];
    if (std::fabs(r0 - 1.0f) > 0.02f || std::fabs(r1 - 1.0f) > 0.02f || std::fabs(r2 - 1.0f) > 0.02f)
        return false;
    const float d01 = m.m[0][0] * m.m[1][0] + m.m[0][1] * m.m[1][1] + m.m[0][2] * m.m[1][2];
    const float d02 = m.m[0][0] * m.m[2][0] + m.m[0][1] * m.m[2][1] + m.m[0][2] * m.m[2][2];
    const float d12 = m.m[1][0] * m.m[2][0] + m.m[1][1] * m.m[2][1] + m.m[1][2] * m.m[2][2];
    return std::fabs(d01) < 0.02f && std::fabs(d02) < 0.02f && std::fabs(d12) < 0.02f;
}

// Fast per-unique-vertex Lambert diffuse lighting evaluator for FixedDriver backends whose GL_LIGHTING runs slow
// per-indexed-vertex software T&L (e.g. Dreamcast GLdc). Pre-transforms lights into mesh space when the modelview
// matrix is orthonormal so each directional light reduces to a single 3-float dot product per unique vertex.
struct CpuLightEval {
    struct Light {
        float vec[3];
        float vec_i8[3];
        float col[3];
        float k0, k1, k2;
        bool positional;
        bool attenuated;
    };

    gpu::FixedColorMaterial color_mat = gpu::FixedColorMaterial::ambient_and_diffuse;
    bool mv_ortho = true;
    bool any_positional = false;
    uint32_t count = 0;
    uint32_t fixed_alpha = 0xFF000000u;
    float amb[3] = {};
    float mv[16] = {};
    float nrm_mtx[9] = {};
    Light lights[8] = {};

    void prepare(const gpu::FixedLightingState& ls, const float modelview[16], bool ortho) {
        color_mat = ls.color_material;
        mv_ortho = ortho;
        any_positional = false;
        count = 0;
        const bool scale_mat = (color_mat != gpu::FixedColorMaterial::ambient_and_diffuse);
        const float sr = scale_mat ? ls.material_diffuse[0] * 255.0f : 1.0f;
        const float sg = scale_mat ? ls.material_diffuse[1] * 255.0f : 1.0f;
        const float sb = scale_mat ? ls.material_diffuse[2] * 255.0f : 1.0f;
        fixed_alpha = static_cast<uint32_t>(std::lround(std::clamp(ls.material_diffuse[3], 0.0f, 1.0f) * 255.0f)) << 24;
        amb[0] = ls.ambient[0] * sr;
        amb[1] = ls.ambient[1] * sg;
        amb[2] = ls.ambient[2] * sb;

        if (!mv_ortho) {
            std::memcpy(mv, modelview, sizeof mv);
            const float m00 = mv[0], m01 = mv[4], m02 = mv[8];
            const float m10 = mv[1], m11 = mv[5], m12 = mv[9];
            const float m20 = mv[2], m21 = mv[6], m22 = mv[10];
            const float c00 = m11 * m22 - m12 * m21;
            const float c01 = m12 * m20 - m10 * m22;
            const float c02 = m10 * m21 - m11 * m20;
            const float c10 = m02 * m21 - m01 * m22;
            const float c11 = m00 * m22 - m02 * m20;
            const float c12 = m01 * m20 - m00 * m21;
            const float c20 = m01 * m12 - m02 * m11;
            const float c21 = m02 * m10 - m00 * m12;
            const float c22 = m00 * m11 - m01 * m10;
            const float det = m00 * c00 + m01 * c01 + m02 * c02;
            if (std::fabs(det) > 1e-12f) {
                const float s = det < 0.0f ? -1.0f : 1.0f;
                nrm_mtx[0] = c00 * s;
                nrm_mtx[1] = c01 * s;
                nrm_mtx[2] = c02 * s;
                nrm_mtx[3] = c10 * s;
                nrm_mtx[4] = c11 * s;
                nrm_mtx[5] = c12 * s;
                nrm_mtx[6] = c20 * s;
                nrm_mtx[7] = c21 * s;
                nrm_mtx[8] = c22 * s;
            } else {
                nrm_mtx[0] = m00;
                nrm_mtx[1] = m01;
                nrm_mtx[2] = m02;
                nrm_mtx[3] = m10;
                nrm_mtx[4] = m11;
                nrm_mtx[5] = m12;
                nrm_mtx[6] = m20;
                nrm_mtx[7] = m21;
                nrm_mtx[8] = m22;
            }
        }

        const uint32_t n = std::min<uint32_t>(ls.light_count, 8u);
        for (uint32_t i = 0; i < n; ++i) {
            const gpu::FixedLight& fl = ls.lights[i];
            if (!fl.enabled)
                continue;
            Light& dst = lights[count];
            dst.positional = fl.positional;
            dst.k0 = fl.constant_att;
            dst.k1 = fl.linear_att;
            dst.k2 = fl.quad_att;
            dst.attenuated = fl.positional && (fl.linear_att != 0.0f || fl.quad_att != 0.0f);
            float const_scale = 1.0f;
            if (fl.positional && !dst.attenuated && fl.constant_att > 1e-7f && fl.constant_att != 1.0f)
                const_scale = 1.0f / fl.constant_att;
            dst.col[0] = fl.diffuse[0] * sr * const_scale;
            dst.col[1] = fl.diffuse[1] * sg * const_scale;
            dst.col[2] = fl.diffuse[2] * sb * const_scale;

            if (mv_ortho) {
                if (!fl.positional) {
                    const float ex = fl.position[0], ey = fl.position[1], ez = fl.position[2];
                    dst.vec[0] = modelview[0] * ex + modelview[1] * ey + modelview[2] * ez;
                    dst.vec[1] = modelview[4] * ex + modelview[5] * ey + modelview[6] * ez;
                    dst.vec[2] = modelview[8] * ex + modelview[9] * ey + modelview[10] * ez;
                    constexpr float kInv127 = 1.0f / 127.0f;
                    dst.vec_i8[0] = dst.vec[0] * kInv127;
                    dst.vec_i8[1] = dst.vec[1] * kInv127;
                    dst.vec_i8[2] = dst.vec[2] * kInv127;
                } else {
                    const float dx = fl.position[0] - modelview[12];
                    const float dy = fl.position[1] - modelview[13];
                    const float dz = fl.position[2] - modelview[14];
                    dst.vec[0] = modelview[0] * dx + modelview[1] * dy + modelview[2] * dz;
                    dst.vec[1] = modelview[4] * dx + modelview[5] * dy + modelview[6] * dz;
                    dst.vec[2] = modelview[8] * dx + modelview[9] * dy + modelview[10] * dz;
                }
            } else {
                dst.vec[0] = fl.position[0];
                dst.vec[1] = fl.position[1];
                dst.vec[2] = fl.position[2];
            }
            if (fl.positional)
                any_positional = true;
            ++count;
        }
    }

    inline bool is_fast_dir_ortho() const {
        return mv_ortho && !any_positional && color_mat != gpu::FixedColorMaterial::emission;
    }

    inline uint32_t eval_fast_dir_ortho(const float* nrm, uint32_t base_col) const {
        float r = amb[0];
        float g = amb[1];
        float b = amb[2];
        if (nrm) {
            const float nx = nrm[0];
            const float ny = nrm[1];
            const float nz = nrm[2];
            if (count == 1u) {
                const Light& l = lights[0];
                const float ndotl = nx * l.vec[0] + ny * l.vec[1] + nz * l.vec[2];
                if (ndotl > 0.0f) {
                    r += ndotl * l.col[0];
                    g += ndotl * l.col[1];
                    b += ndotl * l.col[2];
                }
            } else {
                for (uint32_t i = 0; i < count; ++i) {
                    const Light& l = lights[i];
                    const float ndotl = nx * l.vec[0] + ny * l.vec[1] + nz * l.vec[2];
                    if (ndotl > 0.0f) {
                        r += ndotl * l.col[0];
                        g += ndotl * l.col[1];
                        b += ndotl * l.col[2];
                    }
                }
            }
        }
        if (color_mat == gpu::FixedColorMaterial::ambient_and_diffuse) {
            if (base_col == 0xFFFFFFFFu) {
                const uint32_t ir = r >= 1.0f ? 255u : (r <= 0.0f ? 0u : static_cast<uint32_t>(r * 255.0f + 0.5f));
                const uint32_t ig = g >= 1.0f ? 255u : (g <= 0.0f ? 0u : static_cast<uint32_t>(g * 255.0f + 0.5f));
                const uint32_t ib = b >= 1.0f ? 255u : (b <= 0.0f ? 0u : static_cast<uint32_t>(b * 255.0f + 0.5f));
                return ir | (ig << 8) | (ib << 16) | 0xFF000000u;
            }
            if (r > 1.0f)
                r = 1.0f;
            if (g > 1.0f)
                g = 1.0f;
            if (b > 1.0f)
                b = 1.0f;
            const uint32_t ir = r <= 0.0f ? 0u : static_cast<uint32_t>(r * static_cast<float>(base_col & 0xFFu) + 0.5f);
            const uint32_t ig =
                g <= 0.0f ? 0u : static_cast<uint32_t>(g * static_cast<float>((base_col >> 8) & 0xFFu) + 0.5f);
            const uint32_t ib =
                b <= 0.0f ? 0u : static_cast<uint32_t>(b * static_cast<float>((base_col >> 16) & 0xFFu) + 0.5f);
            return (ir > 255u ? 255u : ir) | ((ig > 255u ? 255u : ig) << 8) | ((ib > 255u ? 255u : ib) << 16) |
                   (base_col & 0xFF000000u);
        }
        const uint32_t ir = r >= 255.0f ? 255u : (r <= 0.0f ? 0u : static_cast<uint32_t>(r + 0.5f));
        const uint32_t ig = g >= 255.0f ? 255u : (g <= 0.0f ? 0u : static_cast<uint32_t>(g + 0.5f));
        const uint32_t ib = b >= 255.0f ? 255u : (b <= 0.0f ? 0u : static_cast<uint32_t>(b + 0.5f));
        return ir | (ig << 8) | (ib << 16) | fixed_alpha;
    }

    inline uint32_t eval_fast_dir_ortho_i8_f(float nx, float ny, float nz, uint32_t base_col) const {
        float r = amb[0];
        float g = amb[1];
        float b = amb[2];
        if (count == 1u) {
            const Light& l = lights[0];
            const float ndotl = nx * l.vec_i8[0] + ny * l.vec_i8[1] + nz * l.vec_i8[2];
            if (ndotl > 0.0f) {
                r += ndotl * l.col[0];
                g += ndotl * l.col[1];
                b += ndotl * l.col[2];
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const Light& l = lights[i];
                const float ndotl = nx * l.vec_i8[0] + ny * l.vec_i8[1] + nz * l.vec_i8[2];
                if (ndotl > 0.0f) {
                    r += ndotl * l.col[0];
                    g += ndotl * l.col[1];
                    b += ndotl * l.col[2];
                }
            }
        }
        if (color_mat == gpu::FixedColorMaterial::ambient_and_diffuse) {
            if (base_col == 0xFFFFFFFFu) {
                const uint32_t ir = r >= 1.0f ? 255u : (r <= 0.0f ? 0u : static_cast<uint32_t>(r * 255.0f + 0.5f));
                const uint32_t ig = g >= 1.0f ? 255u : (g <= 0.0f ? 0u : static_cast<uint32_t>(g * 255.0f + 0.5f));
                const uint32_t ib = b >= 1.0f ? 255u : (b <= 0.0f ? 0u : static_cast<uint32_t>(b * 255.0f + 0.5f));
                return ir | (ig << 8) | (ib << 16) | 0xFF000000u;
            }
            if (r > 1.0f)
                r = 1.0f;
            if (g > 1.0f)
                g = 1.0f;
            if (b > 1.0f)
                b = 1.0f;
            const uint32_t ir = r <= 0.0f ? 0u : static_cast<uint32_t>(r * static_cast<float>(base_col & 0xFFu) + 0.5f);
            const uint32_t ig =
                g <= 0.0f ? 0u : static_cast<uint32_t>(g * static_cast<float>((base_col >> 8) & 0xFFu) + 0.5f);
            const uint32_t ib =
                b <= 0.0f ? 0u : static_cast<uint32_t>(b * static_cast<float>((base_col >> 16) & 0xFFu) + 0.5f);
            return (ir > 255u ? 255u : ir) | ((ig > 255u ? 255u : ig) << 8) | ((ib > 255u ? 255u : ib) << 16) |
                   (base_col & 0xFF000000u);
        }
        const uint32_t ir = r >= 255.0f ? 255u : (r <= 0.0f ? 0u : static_cast<uint32_t>(r + 0.5f));
        const uint32_t ig = g >= 255.0f ? 255u : (g <= 0.0f ? 0u : static_cast<uint32_t>(g + 0.5f));
        const uint32_t ib = b >= 255.0f ? 255u : (b <= 0.0f ? 0u : static_cast<uint32_t>(b + 0.5f));
        return ir | (ig << 8) | (ib << 16) | fixed_alpha;
    }

    inline uint32_t eval_fast_dir_ortho_i8(const int8_t* nrm, uint32_t base_col) const {
        float r = amb[0];
        float g = amb[1];
        float b = amb[2];
        if (nrm) {
            const float nx = static_cast<float>(nrm[0]);
            const float ny = static_cast<float>(nrm[1]);
            const float nz = static_cast<float>(nrm[2]);
            if (count == 1u) {
                const Light& l = lights[0];
                const float ndotl = nx * l.vec_i8[0] + ny * l.vec_i8[1] + nz * l.vec_i8[2];
                if (ndotl > 0.0f) {
                    r += ndotl * l.col[0];
                    g += ndotl * l.col[1];
                    b += ndotl * l.col[2];
                }
            } else {
                for (uint32_t i = 0; i < count; ++i) {
                    const Light& l = lights[i];
                    const float ndotl = nx * l.vec_i8[0] + ny * l.vec_i8[1] + nz * l.vec_i8[2];
                    if (ndotl > 0.0f) {
                        r += ndotl * l.col[0];
                        g += ndotl * l.col[1];
                        b += ndotl * l.col[2];
                    }
                }
            }
        }
        if (color_mat == gpu::FixedColorMaterial::ambient_and_diffuse) {
            if (base_col == 0xFFFFFFFFu) {
                const uint32_t ir = r >= 1.0f ? 255u : (r <= 0.0f ? 0u : static_cast<uint32_t>(r * 255.0f + 0.5f));
                const uint32_t ig = g >= 1.0f ? 255u : (g <= 0.0f ? 0u : static_cast<uint32_t>(g * 255.0f + 0.5f));
                const uint32_t ib = b >= 1.0f ? 255u : (b <= 0.0f ? 0u : static_cast<uint32_t>(b * 255.0f + 0.5f));
                return ir | (ig << 8) | (ib << 16) | 0xFF000000u;
            }
            if (r > 1.0f)
                r = 1.0f;
            if (g > 1.0f)
                g = 1.0f;
            if (b > 1.0f)
                b = 1.0f;
            const uint32_t ir = r <= 0.0f ? 0u : static_cast<uint32_t>(r * static_cast<float>(base_col & 0xFFu) + 0.5f);
            const uint32_t ig =
                g <= 0.0f ? 0u : static_cast<uint32_t>(g * static_cast<float>((base_col >> 8) & 0xFFu) + 0.5f);
            const uint32_t ib =
                b <= 0.0f ? 0u : static_cast<uint32_t>(b * static_cast<float>((base_col >> 16) & 0xFFu) + 0.5f);
            return (ir > 255u ? 255u : ir) | ((ig > 255u ? 255u : ig) << 8) | ((ib > 255u ? 255u : ib) << 16) |
                   (base_col & 0xFF000000u);
        }
        const uint32_t ir = r >= 255.0f ? 255u : (r <= 0.0f ? 0u : static_cast<uint32_t>(r + 0.5f));
        const uint32_t ig = g >= 255.0f ? 255u : (g <= 0.0f ? 0u : static_cast<uint32_t>(g + 0.5f));
        const uint32_t ib = b >= 255.0f ? 255u : (b <= 0.0f ? 0u : static_cast<uint32_t>(b + 0.5f));
        return ir | (ig << 8) | (ib << 16) | fixed_alpha;
    }

    inline uint32_t eval(const gpu::FixedVertex& fv, const float* nrm, uint32_t base_col) const {
        float nx = 0.0f, ny = 0.0f, nz = 1.0f;
        float px = fv.x, py = fv.y, pz = fv.z;
        if (nrm) {
            if (mv_ortho) {
                nx = nrm[0];
                ny = nrm[1];
                nz = nrm[2];
            } else {
                nx = nrm_mtx[0] * nrm[0] + nrm_mtx[1] * nrm[1] + nrm_mtx[2] * nrm[2];
                ny = nrm_mtx[3] * nrm[0] + nrm_mtx[4] * nrm[1] + nrm_mtx[5] * nrm[2];
                nz = nrm_mtx[6] * nrm[0] + nrm_mtx[7] * nrm[1] + nrm_mtx[8] * nrm[2];
                const float n2 = nx * nx + ny * ny + nz * nz;
                if (n2 > 1e-12f) {
                    const float inv = fast_inv_sqrt(n2);
                    nx *= inv;
                    ny *= inv;
                    nz *= inv;
                }
            }
        }
        if (!mv_ortho && any_positional) {
            px = mv[0] * fv.x + mv[4] * fv.y + mv[8] * fv.z + mv[12];
            py = mv[1] * fv.x + mv[5] * fv.y + mv[9] * fv.z + mv[13];
            pz = mv[2] * fv.x + mv[6] * fv.y + mv[10] * fv.z + mv[14];
        }

        float r = 0.0f, g = 0.0f, b = 0.0f;
        if (color_mat == gpu::FixedColorMaterial::emission) {
            r = static_cast<float>(base_col & 0xFFu);
            g = static_cast<float>((base_col >> 8) & 0xFFu);
            b = static_cast<float>((base_col >> 16) & 0xFFu);
        } else {
            r = amb[0];
            g = amb[1];
            b = amb[2];
        }

        if (nrm) {
            for (uint32_t i = 0; i < count; ++i) {
                const Light& l = lights[i];
                float ndotl;
                if (!l.positional) {
                    ndotl = nx * l.vec[0] + ny * l.vec[1] + nz * l.vec[2];
                    if (ndotl <= 0.0f)
                        continue;
                } else {
                    const float dx = l.vec[0] - px;
                    const float dy = l.vec[1] - py;
                    const float dz = l.vec[2] - pz;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= 1e-12f)
                        continue;
                    const float inv_d = fast_inv_sqrt(d2);
                    ndotl = (nx * dx + ny * dy + nz * dz) * inv_d;
                    if (ndotl <= 0.0f)
                        continue;
                    if (l.attenuated) {
                        const float dist = d2 * inv_d;
                        const float denom = l.k0 + l.k1 * dist + l.k2 * d2;
                        if (denom > 1e-7f)
                            ndotl /= denom;
                    }
                }
                r += ndotl * l.col[0];
                g += ndotl * l.col[1];
                b += ndotl * l.col[2];
            }
        }

        if (color_mat == gpu::FixedColorMaterial::ambient_and_diffuse) {
            if (r > 1.0f)
                r = 1.0f;
            if (g > 1.0f)
                g = 1.0f;
            if (b > 1.0f)
                b = 1.0f;
            const uint32_t ir = r <= 0.0f ? 0u : static_cast<uint32_t>(r * static_cast<float>(base_col & 0xFFu) + 0.5f);
            const uint32_t ig =
                g <= 0.0f ? 0u : static_cast<uint32_t>(g * static_cast<float>((base_col >> 8) & 0xFFu) + 0.5f);
            const uint32_t ib =
                b <= 0.0f ? 0u : static_cast<uint32_t>(b * static_cast<float>((base_col >> 16) & 0xFFu) + 0.5f);
            return (ir > 255u ? 255u : ir) | ((ig > 255u ? 255u : ig) << 8) | ((ib > 255u ? 255u : ib) << 16) |
                   (base_col & 0xFF000000u);
        }

        const uint32_t ir = r >= 255.0f ? 255u : (r <= 0.0f ? 0u : static_cast<uint32_t>(r + 0.5f));
        const uint32_t ig = g >= 255.0f ? 255u : (g <= 0.0f ? 0u : static_cast<uint32_t>(g + 0.5f));
        const uint32_t ib = b >= 255.0f ? 255u : (b <= 0.0f ? 0u : static_cast<uint32_t>(b + 0.5f));
        return ir | (ig << 8) | (ib << 16) | fixed_alpha;
    }
};

// Decodes a generic vertex buffer into 32-byte aligned FixedVertex + optional normals.
#if defined(SL_PLATFORM_DREAMCAST)
using MeshNormalScalar = int8_t;
using MeshMorphPosScalar = int16_t;
using MeshMorphNrmScalar = int8_t;
struct MeshTermEntry {
    float position[3];
    float weight;
    uint16_t joint;
    int8_t normal[3];
    uint8_t pad;
};
inline int8_t pack_mesh_normal(float v) {
    const float s = std::clamp(v, -1.0f, 1.0f) * 127.0f;
    return static_cast<int8_t>(s >= 0.0f ? s + 0.5f : s - 0.5f);
}
inline void unpack_mesh_normal(const int8_t* p, float out[3]) {
    constexpr float kInv127 = 1.0f / 127.0f;
    out[0] = static_cast<float>(p[0]) * kInv127;
    out[1] = static_cast<float>(p[1]) * kInv127;
    out[2] = static_cast<float>(p[2]) * kInv127;
}
inline MeshTermEntry pack_mesh_term(const sl_mesh_term& t) {
    MeshTermEntry out{};
    out.position[0] = t.position[0];
    out.position[1] = t.position[1];
    out.position[2] = t.position[2];
    out.weight = t.weight;
    out.joint = static_cast<uint16_t>(t.joint);
    out.normal[0] = pack_mesh_normal(t.normal[0]);
    out.normal[1] = pack_mesh_normal(t.normal[1]);
    out.normal[2] = pack_mesh_normal(t.normal[2]);
    return out;
}
inline void unpack_term_normal(const MeshTermEntry& t, float out[3]) { unpack_mesh_normal(t.normal, out); }
[[maybe_unused]] inline int8_t pack_morph_normal(float v) {
    const float s = std::clamp(v, -2.0f, 2.0f) * 63.0f;
    return static_cast<int8_t>(s >= 0.0f ? s + 0.5f : s - 0.5f);
}
[[maybe_unused]] inline float unpack_morph_normal(int8_t v) { return static_cast<float>(v) * (1.0f / 63.0f); }
constexpr float kMorphNrmScale = 1.0f / 63.0f;
#else
using MeshNormalScalar = float;
using MeshMorphPosScalar = float;
using MeshMorphNrmScalar = float;
using MeshTermEntry = sl_mesh_term;
inline float pack_mesh_normal(float v) { return v; }
inline void unpack_mesh_normal(const float* p, float out[3]) {
    out[0] = p[0];
    out[1] = p[1];
    out[2] = p[2];
}
inline MeshTermEntry pack_mesh_term(const sl_mesh_term& t) { return t; }
inline void unpack_term_normal(const MeshTermEntry& t, float out[3]) {
    out[0] = t.normal[0];
    out[1] = t.normal[1];
    out[2] = t.normal[2];
}
[[maybe_unused]] inline float pack_morph_normal(float v) { return v; }
[[maybe_unused]] inline float unpack_morph_normal(float v) { return v; }
constexpr float kMorphNrmScale = 1.0f;
#endif

struct ActiveMorphSetup {
    uint32_t target_count = 0;
    uint32_t active_morphs = 0;
    uint32_t active_mt[16] = {};
    float active_mw[16] = {};
    float active_mw_pos[16] = {};
    float active_mw_nrm[16] = {};
    size_t active_m_off[16] = {};
    bool overflow_morphs = false;
};

inline ActiveMorphSetup prepare_active_morphs(uint32_t mesh_targets, const float* weights, uint32_t weight_count,
                                              float mpos_scale, size_t elem_stride) {
    ActiveMorphSetup s{};
    if (mesh_targets == 0 || weight_count == 0 || !weights)
        return s;
    s.target_count = std::min(mesh_targets, weight_count);
    for (uint32_t mt = 0; mt < s.target_count; ++mt) {
        const float w = weights[mt];
        if (w == 0.0f)
            continue;
        if (s.active_morphs < 16u) {
            const uint32_t idx = s.active_morphs;
            s.active_mt[idx] = mt;
            s.active_mw[idx] = w;
            s.active_mw_pos[idx] = w * mpos_scale;
            s.active_mw_nrm[idx] = w * kMorphNrmScale;
            s.active_m_off[idx] = size_t{mt} * elem_stride * 3u;
        } else {
            s.overflow_morphs = true;
        }
        ++s.active_morphs;
    }
    return s;
}

bool pack_vertices(const uint8_t* raw_verts, uint32_t vertex_count, uint32_t stride, const sl_vertex_attribute* attrs,
                   uint32_t attr_count, Vector<gpu::FixedVertex>& out_verts, Vector<MeshNormalScalar>& out_normals,
                   bool& has_normals, bool& has_tex0, bool& has_tex1, bool& all_white_colors) {
    const sl_vertex_attribute* a_pos = mesh_attribute(attrs, attr_count, SL_VERTEX_POSITION);
    const sl_vertex_attribute* a_nrm = mesh_attribute(attrs, attr_count, SL_VERTEX_NORMAL);
    const sl_vertex_attribute* a_col = mesh_attribute(attrs, attr_count, SL_VERTEX_COLOR);
    const sl_vertex_attribute* a_uv0 = mesh_attribute(attrs, attr_count, SL_VERTEX_TEXCOORD);
    const sl_vertex_attribute* a_uv1 = mesh_attribute(attrs, attr_count, SL_VERTEX_TEXCOORD1);

    has_normals = a_nrm != nullptr;
    has_tex0 = a_uv0 != nullptr;
    has_tex1 = a_uv1 != nullptr;
    all_white_colors = true;

    if (!out_verts.resize_uninitialized(vertex_count))
        return false;
    if (has_normals) {
        if (!out_normals.resize_uninitialized(size_t{vertex_count} * 3u))
            return false;
    } else {
        out_normals.clear();
    }

    // Fast path for the common interleaved 2D/3D layout: FLOAT3 position, optional UNORM8X4 color, optional FLOAT2 uv0.
    if (raw_verts && !a_nrm && !a_uv1 && (!a_pos || a_pos->format == SL_VERTEX_FLOAT3) &&
        (!a_col || a_col->format == SL_VERTEX_UNORM8X4) && (!a_uv0 || a_uv0->format == SL_VERTEX_FLOAT2)) {
        const uint32_t pos_off = a_pos ? a_pos->offset : 0;
        const uint32_t col_off = a_col ? a_col->offset : 0;
        const uint32_t uv0_off = a_uv0 ? a_uv0->offset : 0;
        gpu::FixedVertex* dst = out_verts.data();
        const uint8_t* v = raw_verts;
        const bool aligned4 = (reinterpret_cast<uintptr_t>(raw_verts) & 3u) == 0 && (stride & 3u) == 0 &&
                              (pos_off & 3u) == 0 && (uv0_off & 3u) == 0 && (col_off & 3u) == 0;
        if (aligned4 && a_pos && a_uv0 && a_col) {
            uint32_t col_and = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < vertex_count; ++i, v += stride) {
                const auto* fp = reinterpret_cast<const float*>(v + pos_off);
                const auto* fu = reinterpret_cast<const float*>(v + uv0_off);
                const uint32_t c = *reinterpret_cast<const uint32_t*>(v + col_off);
                col_and &= c;
                gpu::FixedVertex& fv = dst[i];
                fv.x = fp[0];
                fv.y = fp[1];
                fv.z = fp[2];
                fv.u = fu[0];
                fv.v = fu[1];
                fv.color = c;
#if !defined(SL_PLATFORM_DREAMCAST)
                fv.u1 = 0.0f;
                fv.v1 = 0.0f;
#endif
            }
            all_white_colors = (col_and == 0xFFFFFFFFu);
            return true;
        }
        uint32_t col_and = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < vertex_count; ++i, v += stride) {
            gpu::FixedVertex& fv = dst[i];
            if (a_pos) {
                if (aligned4) {
                    const auto* fp = reinterpret_cast<const float*>(v + pos_off);
                    fv.x = fp[0];
                    fv.y = fp[1];
                    fv.z = fp[2];
                } else {
                    std::memcpy(&fv.x, v + pos_off, 12);
                }
            } else {
                fv.x = fv.y = fv.z = 0.0f;
            }
            if (a_uv0) {
                if (aligned4) {
                    const auto* fu = reinterpret_cast<const float*>(v + uv0_off);
                    fv.u = fu[0];
                    fv.v = fu[1];
                } else {
                    std::memcpy(&fv.u, v + uv0_off, 8);
                }
            } else {
                fv.u = fv.v = 0.0f;
            }
            if (a_col) {
                uint32_t c = 0xFFFFFFFFu;
                if (aligned4)
                    c = *reinterpret_cast<const uint32_t*>(v + col_off);
                else
                    std::memcpy(&c, v + col_off, 4);
                fv.color = c;
                col_and &= c;
            } else {
                fv.color = 0xFFFFFFFFu;
            }
#if !defined(SL_PLATFORM_DREAMCAST)
            fv.u1 = fv.v1 = 0.0f;
#endif
        }
        all_white_colors = (col_and == 0xFFFFFFFFu);
        return true;
    }

    for (uint32_t i = 0; i < vertex_count; ++i) {
        const uint8_t* v = raw_verts ? raw_verts + size_t{i} * stride : nullptr;
        gpu::FixedVertex fv{};
        fv.color = 0xFFFFFFFFu;
        if (v) {
            if (a_pos) {
                float p[4];
                read_attr(v + a_pos->offset, a_pos->format, p);
                fv.x = p[0];
                fv.y = p[1];
                fv.z = p[2];
            }
            if (a_uv0) {
                float t[4];
                read_attr(v + a_uv0->offset, a_uv0->format, t);
                fv.u = t[0];
                fv.v = t[1];
            }
#if !defined(SL_PLATFORM_DREAMCAST)
            if (a_uv1) {
                float t[4];
                read_attr(v + a_uv1->offset, a_uv1->format, t);
                fv.u1 = t[0];
                fv.v1 = t[1];
            }
#endif
            if (a_col) {
                fv.color = read_color_attr(v + a_col->offset, a_col->format);
                if (fv.color != 0xFFFFFFFFu)
                    all_white_colors = false;
            }
            if (a_nrm) {
                float n[4];
                read_attr(v + a_nrm->offset, a_nrm->format, n);
                out_normals[size_t{i} * 3u + 0] = pack_mesh_normal(n[0]);
                out_normals[size_t{i} * 3u + 1] = pack_mesh_normal(n[1]);
                out_normals[size_t{i} * 3u + 2] = pack_mesh_normal(n[2]);
            }
        }
        out_verts[i] = fv;
    }
    return true;
}

// Smart 16-bit RGBA8 packer (with optional nearest downscale): chooses RGB565 (fully opaque), RGB5A1 (1-bit
// punch-through alpha), or RGBA4444 (smooth alpha) in two tight passes with zero intermediate buffers.
sl_texture_format pack_rgba8_smart_16bit_impl(const uint8_t* rgba, uint32_t src_w, uint32_t src_h, uint32_t dst_w,
                                              uint32_t dst_h, uint16_t* dst16) {
    const bool resized = (dst_w != src_w || dst_h != src_h);
    const uint32_t step_x = resized ? ((src_w << 16) / dst_w) : (1u << 16);
    const uint32_t step_y = resized ? ((src_h << 16) / dst_h) : (1u << 16);

    bool has_zero_alpha = false;
    bool has_mid_alpha = false;
    if (!resized) {
        const size_t count = size_t{dst_w} * dst_h;
        for (size_t i = 0; i < count; ++i) {
            const uint8_t a = rgba[i * 4u + 3u];
            if (a == 0u)
                has_zero_alpha = true;
            else if (a < 255u) {
                has_mid_alpha = true;
                break;
            }
        }
    } else {
        for (uint32_t y = 0, sy_fp = 0; y < dst_h && !has_mid_alpha; ++y, sy_fp += step_y) {
            const uint8_t* srow = rgba + size_t{sy_fp >> 16} * src_w * 4u;
            for (uint32_t x = 0, sx_fp = 0; x < dst_w; ++x, sx_fp += step_x) {
                const uint8_t a = srow[size_t{sx_fp >> 16} * 4u + 3u];
                if (a == 0u)
                    has_zero_alpha = true;
                else if (a < 255u) {
                    has_mid_alpha = true;
                    break;
                }
            }
        }
    }

    const sl_texture_format dst_fmt = (!has_zero_alpha && !has_mid_alpha)
                                          ? SL_TEXTURE_RGB565
                                          : (!has_mid_alpha ? SL_TEXTURE_RGB5A1 : SL_TEXTURE_RGBA4444);

    if (!resized) {
        const size_t count = size_t{dst_w} * dst_h;
        if (dst_fmt == SL_TEXTURE_RGB565) {
            for (size_t i = 0; i < count; ++i) {
                const uint8_t* px = rgba + i * 4u;
                dst16[i] = static_cast<uint16_t>(((px[0] >> 3) << 11) | ((px[1] >> 2) << 5) | (px[2] >> 3));
            }
        } else if (dst_fmt == SL_TEXTURE_RGB5A1) {
            for (size_t i = 0; i < count; ++i) {
                const uint8_t* px = rgba + i * 4u;
                dst16[i] = static_cast<uint16_t>(((uint32_t{px[0]} >> 3) << 11) | ((uint32_t{px[1]} >> 3) << 6) |
                                                 ((uint32_t{px[2]} >> 3) << 1) | (px[3] >= 128u ? 1u : 0u));
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                const uint8_t* px = rgba + i * 4u;
                dst16[i] = static_cast<uint16_t>(((px[0] >> 4) << 12) | ((px[1] >> 4) << 8) | ((px[2] >> 4) << 4) |
                                                 (px[3] >> 4));
            }
        }
        return dst_fmt;
    }

    for (uint32_t y = 0, sy_fp = 0; y < dst_h; ++y, sy_fp += step_y) {
        const uint8_t* srow = rgba + size_t{sy_fp >> 16} * src_w * 4u;
        uint16_t* drow = dst16 + size_t{y} * dst_w;
        if (dst_fmt == SL_TEXTURE_RGB565) {
            for (uint32_t x = 0, sx_fp = 0; x < dst_w; ++x, sx_fp += step_x) {
                const uint8_t* px = srow + size_t{sx_fp >> 16} * 4u;
                drow[x] = static_cast<uint16_t>(((px[0] >> 3) << 11) | ((px[1] >> 2) << 5) | (px[2] >> 3));
            }
        } else if (dst_fmt == SL_TEXTURE_RGB5A1) {
            for (uint32_t x = 0, sx_fp = 0; x < dst_w; ++x, sx_fp += step_x) {
                const uint8_t* px = srow + size_t{sx_fp >> 16} * 4u;
                drow[x] = static_cast<uint16_t>(((uint32_t{px[0]} >> 3) << 11) | ((uint32_t{px[1]} >> 3) << 6) |
                                                ((uint32_t{px[2]} >> 3) << 1) | (px[3] >= 128u ? 1u : 0u));
            }
        } else {
            for (uint32_t x = 0, sx_fp = 0; x < dst_w; ++x, sx_fp += step_x) {
                const uint8_t* px = srow + size_t{sx_fp >> 16} * 4u;
                drow[x] = static_cast<uint16_t>(((px[0] >> 4) << 12) | ((px[1] >> 4) << 8) | ((px[2] >> 4) << 4) |
                                                (px[3] >> 4));
            }
        }
    }
    return dst_fmt;
}

// Multiplies two row-major sl_mat34 transforms (a * b).
sl_mat34 mul_mat34(const sl_mat34& a, const sl_mat34& b) {
    sl_mat34 r{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            r.m[row][col] = a.m[row][0] * b.m[0][col] + a.m[row][1] * b.m[1][col] + a.m[row][2] * b.m[2][col];
        }
        r.m[row][3] = a.m[row][0] * b.m[0][3] + a.m[row][1] * b.m[1][3] + a.m[row][2] * b.m[2][3] + a.m[row][3];
    }
    return r;
}

// Multiplies the upper 3x3 of a by the upper 3x3 of b while preserving a's translation column.
sl_mat34 mul_mat34_normal(const sl_mat34& a, const sl_mat34& b) {
    sl_mat34 r{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            r.m[row][col] = a.m[row][0] * b.m[0][col] + a.m[row][1] * b.m[1][col] + a.m[row][2] * b.m[2][col];
        }
        r.m[row][3] = a.m[row][3];
    }
    return r;
}

bool is_identity_mat34(const sl_mat34& m) {
    return m.m[0][0] == 1.0f && m.m[0][1] == 0.0f && m.m[0][2] == 0.0f && m.m[0][3] == 0.0f && m.m[1][0] == 0.0f &&
           m.m[1][1] == 1.0f && m.m[1][2] == 0.0f && m.m[1][3] == 0.0f && m.m[2][0] == 0.0f && m.m[2][1] == 0.0f &&
           m.m[2][2] == 1.0f && m.m[2][3] == 0.0f;
}

bool is_identity_tex_xform(const sl_mat34& m) {
    return m.m[0][0] == 1.0f && m.m[0][1] == 0.0f && m.m[0][2] == 0.0f && m.m[0][3] == 0.0f && m.m[1][0] == 0.0f &&
           m.m[1][1] == 1.0f && m.m[1][2] == 0.0f && m.m[1][3] == 0.0f;
}

// Converts a 2D GX/core texture matrix (rows 0..1 of sl_mat34 acting on (s, t, 1, 1)) to column-major OpenGL 4x4.
void tex_xform_to_gl(const sl_mat34& m, float out[16]) {
    std::memset(out, 0, 16 * sizeof(float));
    out[0] = m.m[0][0];
    out[1] = m.m[1][0];
    out[4] = m.m[0][1];
    out[5] = m.m[1][1];
    out[10] = 1.0f;
    out[12] = m.m[0][2] + m.m[0][3];
    out[13] = m.m[1][2] + m.m[1][3];
    out[15] = 1.0f;
}

struct LoweredTexgen {
    uint8_t tc = 0;
    uint8_t source = SL_TEXGEN_FROM_TEXCOORD0;
    bool active = false;
    bool projected = false;
    bool abc1 = false;
    bool normalize = false;
};

struct ResolvedTexgen {
    bool active = false;
    uint8_t source = SL_TEXGEN_FROM_TEXCOORD0;
    bool projected = false;
    bool abc1 = false;
    bool normalize = false;
    bool has_post = false;
    sl_mat34 pre = {};
    sl_mat34 post = {};
};

inline void eval_texgen_uv(const ResolvedTexgen& tg, const gpu::FixedVertex& fv, const float* nrm, float& out_u,
                           float& out_v) {
    float c0 = 0.0f, c1 = 0.0f, c2 = 1.0f;
    if (tg.source == SL_TEXGEN_FROM_POSITION) {
        c0 = fv.x;
        c1 = fv.y;
        c2 = tg.abc1 ? fv.z : 1.0f;
    } else if (tg.source == SL_TEXGEN_FROM_NORMAL) {
        if (nrm) {
            c0 = nrm[0];
            c1 = nrm[1];
            c2 = tg.abc1 ? nrm[2] : 1.0f;
        } else {
            c2 = tg.abc1 ? 0.0f : 1.0f;
        }
    } else if (tg.source == SL_TEXGEN_FROM_TEXCOORD0) {
        c0 = fv.u;
        c1 = fv.v;
#if !defined(SL_PLATFORM_DREAMCAST)
    } else if (tg.source == SL_TEXGEN_FROM_TEXCOORD0 + 1) {
        c0 = fv.u1;
        c1 = fv.v1;
#endif
    }
    const sl_mat34& m = tg.pre;
    float s = m.m[0][0] * c0 + m.m[0][1] * c1 + m.m[0][2] * c2 + m.m[0][3];
    float t = m.m[1][0] * c0 + m.m[1][1] * c1 + m.m[1][2] * c2 + m.m[1][3];
    float q = tg.projected ? (m.m[2][0] * c0 + m.m[2][1] * c1 + m.m[2][2] * c2 + m.m[2][3]) : 1.0f;
    if (tg.normalize) {
        const float len2 = s * s + t * t + q * q;
        if (len2 > 0.0f) {
            const float inv = fast_inv_sqrt(len2);
            s *= inv;
            t *= inv;
            q *= inv;
        }
    }
    if (tg.has_post) {
        const sl_mat34& pm = tg.post;
        const float ps = pm.m[0][0] * s + pm.m[0][1] * t + pm.m[0][2] * q + pm.m[0][3];
        const float pt = pm.m[1][0] * s + pm.m[1][1] * t + pm.m[1][2] * q + pm.m[1][3];
        const float pq = pm.m[2][0] * s + pm.m[2][1] * t + pm.m[2][2] * q + pm.m[2][3];
        s = ps;
        t = pt;
        q = pq;
    }
    if (tg.projected && q != 0.0f) {
        const float inv_q = 1.0f / q;
        out_u = s * inv_q;
        out_v = t * inv_q;
    } else {
        out_u = s;
        out_v = t;
    }
}

// Converts a framebuffer RGBA8 pixel per GX sl_copy_desc format and flags (matches shaders/copy.frag.hlsl).
inline void convert_copy_pixel(uint8_t r, uint8_t g, uint8_t b, uint8_t a, sl_copy_format format, uint32_t flags,
                               float gamma_rcp, uint8_t out[4]) {
    auto bits3 = [](uint32_t v) -> uint8_t {
        const uint32_t t = v >> 5;
        return static_cast<uint8_t>((t << 5) | (t << 2) | (t >> 1));
    };
    auto bits4 = [](uint32_t v) -> uint8_t { return static_cast<uint8_t>((v >> 4) * 17u); };
    auto bits5 = [](uint32_t v) -> uint8_t { return static_cast<uint8_t>((v & 0xF8u) | (v >> 5)); };
    auto bits6 = [](uint32_t v) -> uint8_t { return static_cast<uint8_t>((v & 0xFCu) | (v >> 6)); };

    uint32_t cr = r, cg = g, cb = b;
    uint32_t ca = (flags & SL_COPY_FLAG_NO_ALPHA) != 0 ? 255u : a;
    if (gamma_rcp != 1.0f) {
        cr = static_cast<uint32_t>(std::lround(std::pow(static_cast<float>(cr) / 255.0f, gamma_rcp) * 255.0f));
        cg = static_cast<uint32_t>(std::lround(std::pow(static_cast<float>(cg) / 255.0f, gamma_rcp) * 255.0f));
        cb = static_cast<uint32_t>(std::lround(std::pow(static_cast<float>(cb) / 255.0f, gamma_rcp) * 255.0f));
    }
    if ((flags & SL_COPY_FLAG_INTENSITY) != 0) {
        const int32_t vr = static_cast<int32_t>(cr);
        const int32_t vg = static_cast<int32_t>(cg);
        const int32_t vb = static_cast<int32_t>(cb);
        const int32_t y = 66 * vr + 129 * vg + 25 * vb + 16 * 256;
        const int32_t u = -38 * vr - 74 * vg + 112 * vb + 128 * 256;
        const int32_t v = 112 * vr - 94 * vg - 18 * vb + 128 * 256;
        cr = static_cast<uint32_t>(std::clamp<int32_t>((y >> 8) + ((y >> 7) & 1), 0, 255));
        cg = static_cast<uint32_t>(std::clamp<int32_t>((u >> 8) + ((u >> 7) & 1), 0, 255));
        cb = static_cast<uint32_t>(std::clamp<int32_t>((v >> 8) + ((v >> 7) & 1), 0, 255));
    }
    switch (format) {
    case SL_COPY_R4: {
        const uint8_t v = bits4(cr);
        out[0] = out[1] = out[2] = out[3] = v;
        break;
    }
    case SL_COPY_R8_1:
    case SL_COPY_R8: out[0] = out[1] = out[2] = out[3] = static_cast<uint8_t>(cr); break;
    case SL_COPY_RA4: {
        const uint8_t v = bits4(cr);
        out[0] = out[1] = out[2] = v;
        out[3] = bits4(ca);
        break;
    }
    case SL_COPY_RA8:
        out[0] = out[1] = out[2] = static_cast<uint8_t>(cr);
        out[3] = static_cast<uint8_t>(ca);
        break;
    case SL_COPY_RGB565:
        out[0] = bits5(cr);
        out[1] = bits6(cg);
        out[2] = bits5(cb);
        out[3] = 255u;
        break;
    case SL_COPY_RGB5A3:
        if ((ca >> 5) == 7u) {
            out[0] = bits5(cr);
            out[1] = bits5(cg);
            out[2] = bits5(cb);
            out[3] = 255u;
        } else {
            out[0] = bits4(cr);
            out[1] = bits4(cg);
            out[2] = bits4(cb);
            out[3] = bits3(ca);
        }
        break;
    case SL_COPY_A8: out[0] = out[1] = out[2] = out[3] = static_cast<uint8_t>(ca); break;
    case SL_COPY_G8: out[0] = out[1] = out[2] = out[3] = static_cast<uint8_t>(cg); break;
    case SL_COPY_B8: out[0] = out[1] = out[2] = out[3] = static_cast<uint8_t>(cb); break;
    case SL_COPY_RG8:
        out[0] = out[1] = out[2] = static_cast<uint8_t>(cr);
        out[3] = static_cast<uint8_t>(cg);
        break;
    case SL_COPY_GB8:
        out[0] = out[1] = out[2] = static_cast<uint8_t>(cg);
        out[3] = static_cast<uint8_t>(cb);
        break;
    case SL_COPY_XFB:
        out[0] = static_cast<uint8_t>(cr);
        out[1] = static_cast<uint8_t>(cg);
        out[2] = static_cast<uint8_t>(cb);
        out[3] = 255u;
        break;
    default:
        out[0] = static_cast<uint8_t>(cr);
        out[1] = static_cast<uint8_t>(cg);
        out[2] = static_cast<uint8_t>(cb);
        out[3] = static_cast<uint8_t>(ca);
        break;
    }
}

// Lowers a single GX TEV stage into a fixed-function GL_TEXTURE_ENV_MODE.
gpu::FixedTexEnv lower_stage_tex_env(const sl_combiner_stage& s, bool stage0) {
    const uint8_t carg = stage0 ? SL_CC_RASC : SL_CC_CPREV;
    if (s.color.op == SL_TEV_ADD && s.color.a == SL_CC_ZERO && s.color.b == SL_CC_ZERO && s.color.c == SL_CC_ZERO &&
        s.color.d == SL_CC_TEXC) {
        return gpu::FixedTexEnv::replace;
    }
    if (s.color.op == SL_TEV_ADD && s.color.a == carg && s.color.b == SL_CC_TEXC && s.color.c == SL_CC_TEXA &&
        s.color.d == SL_CC_ZERO) {
        return gpu::FixedTexEnv::decal;
    }
    if (s.color.op == SL_TEV_ADD && (s.color.d == SL_CC_TEXC || s.color.d == carg) &&
        (s.color.b == SL_CC_TEXC || s.color.b == carg)) {
        return gpu::FixedTexEnv::add;
    }
    return gpu::FixedTexEnv::modulate;
}

bool alpha_comp_always(uint8_t comp, uint8_t ref) {
    return comp == SL_ALPHA_COMPARE_ALWAYS || (comp == SL_ALPHA_COMPARE_GEQUAL && ref == 0u);
}

// Lowers an sl_material_desc (+ optional GX combiner) into fixed-function raster state, texenv, and pass bucket.
struct LoweredMaterial {
    gpu::FixedRasterState raster{};
    gpu::FixedTexEnv tex_env = gpu::FixedTexEnv::modulate;
    gpu::FixedTexEnv tex_env1 = gpu::FixedTexEnv::modulate;
    float depth_offset = 0.0f;
    uint8_t bucket = bucket_opaque;
    uint8_t tex0_slot = 0;
    uint8_t tex1_slot = 1;
    uint8_t fog_fn = SL_FOG_NONE;
    bool fog_ortho = false;
    bool has_channels = false;
    bool lit = false;
    uint8_t light_mask = 0xFFu;
    uint8_t mat_rgb_src = SL_CHANNEL_FROM_VERTEX;
    uint8_t mat_a_src = SL_CHANNEL_FROM_VERTEX;
    uint8_t amb_rgb_src = SL_CHANNEL_FROM_REGISTER;
    uint8_t light_attn = SL_ATTENUATION_NONE;
    bool uses_texture0 = true;
    bool uses_texture1 = false;
    LoweredTexgen tg0{};
    LoweredTexgen tg1{};
    bool alive = false;
};

LoweredMaterial lower_material(const Material& m) {
    LoweredMaterial out{};
    out.alive = true;
    out.raster.cull = to_gpu_cull(m.cull);
    out.raster.front_face = gpu::FrontFace::counter_clockwise;
    out.raster.depth_test = (m.flags & SL_MATERIAL_NO_DEPTH_TEST) == 0;
    out.raster.depth_write = (m.flags & SL_MATERIAL_NO_DEPTH_WRITE) == 0;
    out.raster.depth_compare = out.raster.depth_test ? to_gpu_depth_compare(m.depth_compare) : gpu::CompareOp::always;
    out.raster.depth_offset = 0.0f;
    out.depth_offset = m.depth_offset;
    out.raster.multisample = true;

    uint8_t mask = 0x0Fu;
    if (m.flags & SL_MATERIAL_NO_COLOR_WRITE)
        mask &= 0x08u;
    if (m.flags & SL_MATERIAL_NO_ALPHA_WRITE)
        mask &= 0x07u;
    out.raster.color_mask = mask;

    switch (m.blend) {
    case SL_BLEND_OPAQUE: out.raster.blend = false; break;
    case SL_BLEND_ALPHA:
        out.raster.blend = true;
        out.raster.src_color = gpu::BlendFactor::src_alpha;
        out.raster.dst_color = gpu::BlendFactor::one_minus_src_alpha;
        out.raster.src_alpha = gpu::BlendFactor::one;
        out.raster.dst_alpha = gpu::BlendFactor::one_minus_src_alpha;
        break;
    case SL_BLEND_ADD:
        out.raster.blend = true;
        out.raster.src_color = gpu::BlendFactor::src_alpha;
        out.raster.dst_color = gpu::BlendFactor::one;
        out.raster.src_alpha = gpu::BlendFactor::one;
        out.raster.dst_alpha = gpu::BlendFactor::one;
        break;
    case SL_BLEND_MULTIPLY:
        out.raster.blend = true;
        out.raster.src_color = gpu::BlendFactor::dst_color;
        out.raster.dst_color = gpu::BlendFactor::zero;
        out.raster.src_alpha = gpu::BlendFactor::dst_alpha;
        out.raster.dst_alpha = gpu::BlendFactor::zero;
        break;
    case SL_BLEND_CUSTOM:
        out.raster.src_color = to_gpu_blend_factor(m.blend_equation.color_src);
        out.raster.dst_color = to_gpu_blend_factor(m.blend_equation.color_dst);
        out.raster.src_alpha = to_gpu_blend_factor(m.blend_equation.alpha_src);
        out.raster.dst_alpha = to_gpu_blend_factor(m.blend_equation.alpha_dst);
        out.raster.color_op =
            m.blend_equation.color_op == SL_BLEND_OP_SUBTRACT ? gpu::BlendOp::reverse_subtract : gpu::BlendOp::add;
        out.raster.alpha_op =
            m.blend_equation.alpha_op == SL_BLEND_OP_SUBTRACT ? gpu::BlendOp::reverse_subtract : gpu::BlendOp::add;
        // GX_BM_BLEND(ONE, ZERO, ADD) overwrites the framebuffer without blending; treat it as opaque/punch-through so
        // alpha-tested draws (e.g. speech bubble text) stay punch-through or promote cleanly to alpha blend.
        out.raster.blend =
            !(out.raster.src_color == gpu::BlendFactor::one && out.raster.dst_color == gpu::BlendFactor::zero &&
              out.raster.color_op == gpu::BlendOp::add);
        break;
    }

    if (m.alpha_cutoff > 0.0f) {
        out.raster.alpha_test = true;
        out.raster.alpha_compare = gpu::CompareOp::greater_equal;
        out.raster.alpha_ref = m.alpha_cutoff;
    }

    if (m.has_combiner) {
        const sl_combiner_desc& c = material_combiner(m);
        // Stage 0 and optional Stage 1+ lowering (maps first textured post-stage, e.g. projected shadow map).
        auto lower_tg = [&](uint8_t tc, LoweredTexgen& dst) {
            if (tc < c.texgen_count && tc < SL_COMBINER_MAX_TEXGENS) {
                const sl_combiner_texgen& g = c.texgens[tc];
                if (g.type == SL_TEXGEN_MATRIX) {
                    dst.tc = tc;
                    dst.source = g.source;
                    dst.active = true;
                    dst.projected = g.projected != 0;
                    dst.abc1 = g.abc1 != 0;
                    dst.normalize = g.normalize != 0;
                }
            }
        };
        if (c.stage_count > 0) {
            const sl_combiner_stage& s0 = c.stages[0];
            out.uses_texture0 = s0.texture != SL_COMBINER_NO_TEXTURE;
            out.tex0_slot = s0.texture;
            out.tex_env = lower_stage_tex_env(s0, true);
            if (out.uses_texture0)
                lower_tg(s0.texcoord, out.tg0);
        }
        for (uint32_t si = 1; si < c.stage_count && si < SL_COMBINER_MAX_STAGES; ++si) {
            const sl_combiner_stage& s1 = c.stages[si];
            if (s1.texture != SL_COMBINER_NO_TEXTURE) {
                out.uses_texture1 = true;
                out.tex1_slot = s1.texture;
                out.tex_env1 = lower_stage_tex_env(s1, false);
                lower_tg(s1.texcoord, out.tg1);
                break;
            }
        }
        // Alpha test from combiner (handles both GX alpha comparisons and maps cleanly to PowerVR2 PT list).
        if (c.alpha_test) {
            const bool a0 = alpha_comp_always(c.alpha_comp[0], c.alpha_ref[0]);
            const bool a1 = alpha_comp_always(c.alpha_comp[1], c.alpha_ref[1]);
            const bool n0 = c.alpha_comp[0] == SL_ALPHA_COMPARE_NEVER;
            const bool n1 = c.alpha_comp[1] == SL_ALPHA_COMPARE_NEVER;
            if (c.alpha_op == SL_AOP_AND) {
                if (n0 || n1) {
                    out.raster.alpha_test = true;
                    out.raster.alpha_compare = gpu::CompareOp::never;
                    out.raster.alpha_ref = 0.0f;
                } else if (!a0) {
                    out.raster.alpha_test = true;
                    out.raster.alpha_compare = to_gpu_alpha_compare(c.alpha_comp[0]);
                    out.raster.alpha_ref = static_cast<float>(c.alpha_ref[0]) / 255.0f;
                } else if (!a1) {
                    out.raster.alpha_test = true;
                    out.raster.alpha_compare = to_gpu_alpha_compare(c.alpha_comp[1]);
                    out.raster.alpha_ref = static_cast<float>(c.alpha_ref[1]) / 255.0f;
                }
            } else if (c.alpha_op == SL_AOP_OR) {
                if (!a0 && !a1) {
                    if (!n0) {
                        out.raster.alpha_test = true;
                        out.raster.alpha_compare = to_gpu_alpha_compare(c.alpha_comp[0]);
                        out.raster.alpha_ref = static_cast<float>(c.alpha_ref[0]) / 255.0f;
                    } else if (!n1) {
                        out.raster.alpha_test = true;
                        out.raster.alpha_compare = to_gpu_alpha_compare(c.alpha_comp[1]);
                        out.raster.alpha_ref = static_cast<float>(c.alpha_ref[1]) / 255.0f;
                    } else {
                        out.raster.alpha_test = true;
                        out.raster.alpha_compare = gpu::CompareOp::never;
                        out.raster.alpha_ref = 0.0f;
                    }
                }
            } else if (!a0) {
                out.raster.alpha_test = true;
                out.raster.alpha_compare = to_gpu_alpha_compare(c.alpha_comp[0]);
                out.raster.alpha_ref = static_cast<float>(c.alpha_ref[0]) / 255.0f;
            }
        }
        out.fog_fn = c.fog & ~uint8_t{SL_FOG_ORTHO};
        out.fog_ortho = (c.fog & SL_FOG_ORTHO) != 0;
        if (c.channel_count > 0) {
            out.has_channels = true;
            out.lit = c.lighting[0].lit != 0;
            out.light_mask = c.lighting[0].lights;
            out.mat_rgb_src = c.lighting[0].material_source;
            out.mat_a_src = c.lighting[2].material_source;
            out.amb_rgb_src = c.lighting[0].ambient_source;
            out.light_attn = c.lighting[0].attenuation;
        }
    }

    if (out.raster.blend)
        out.bucket = bucket_translucent;
    else if (out.raster.alpha_test)
        out.bucket = bucket_punch_through;
    else
        out.bucket = bucket_opaque;

    return out;
}

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324) // structure was padded due to alignment specifier: holds alignas(64) NullSink
#endif
class FixedSink final : public RenderSink, public PresentTarget {
  public:
    FixedSink(bool hash, uint32_t width, uint32_t height, gpu::FixedDriver* driver)
        : checker_(hash, width, height), hash_(hash), driver_(driver), logical_width_(width ? width : 640),
          logical_height_(height ? height : 480) {}

    ~FixedSink() override { cleanup(); }

    sl_result init(uint32_t max_meshes, uint32_t max_materials, uint32_t max_textures, uint32_t samples) {
        main_thread_id_ = std::this_thread::get_id();
        if (!driver_)
            return SL_ERROR_UNSUPPORTED;
        if (!meshes_.resize(max_meshes, nullptr) || !materials_.resize(max_materials) ||
            !textures_.resize(max_textures))
            return SL_ERROR_OUT_OF_MEMORY;

        samples_ = std::min<uint32_t>(std::max<uint32_t>(samples, 1u), driver_->caps().max_samples);
        (void)driver_->set_samples(samples_);

#if defined(SONAR_WITH_UI)
        ui_renderer_ = mem_new<FixedUiRenderer>(*driver_);
        if (!ui_renderer_ || !ui_renderer_->init()) {
            mem_delete(ui_renderer_);
            ui_renderer_ = nullptr;
            return SL_ERROR_OUT_OF_MEMORY;
        }
        ui_set_default_renderer(ui_renderer_);
#endif

        if (WindowSystem* ws = window_system()) {
            ws->set_custom_present_target(this);
            attached_ws_ = true;
        }
        return SL_OK;
    }

    void destroy() override { mem_delete(this); }
    void release_driver_ownership() { driver_ = nullptr; }

    // ---- PresentTarget (direct-to-backbuffer presentation + RmlUi overlay) ----
    uint32_t swap_modes() const override {
        return Pacer::swap_immediate | (driver_->caps().has_vsync ? Pacer::swap_fifo : 0u);
    }

    bool set_swap(uint32_t swap) override {
        const bool vsync = (swap & Pacer::swap_fifo) != 0;
        return driver_->set_vsync(vsync);
    }

    bool present() override {
        if (driver_->caps().compact_scratch && !frame_drawn_since_swap_ && !WindowSystem::overlay_visible()) {
            last_present_swapped_ = false;
            if (last_presented_serial_ == 0 || !sl_runtime_is_running())
                sl_time_sleep_ns(4000000ull);
            return true;
        }
        frame_drawn_since_swap_ = false;
        uint32_t w = logical_width_, h = logical_height_;
        (void)driver_->window_size(w, h);
#if defined(SONAR_WITH_UI)
        if (ui_renderer_)
            ui_renderer_->draw_over(w, h);
#endif
        last_present_swapped_ = driver_->swap_buffers();
        return last_present_swapped_;
    }

    bool shown() const override { return last_present_swapped_; }

    // ---- RenderSink resource lifecycle (game thread) ----
    void mesh_created(uint32_t id, const Mesh& mesh, const void* vertices, const void* indices,
                      const uint32_t* term_starts, const sl_mesh_term* terms, const float* morph_positions,
                      const float* morph_normals) override {
        const uint32_t idx = handle_index(id);
        if (idx >= meshes_.size())
            return;
        if (!meshes_[idx]) {
            meshes_[idx] = mem_new<MeshEntry>();
            if (!meshes_[idx])
                return;
        }
        MeshEntry& e = *meshes_[idx];
        e = MeshEntry{};
        e.alive = true;
        e.vertex_count = mesh.vertex_count;
        e.vertex_stride = mesh.vertex_stride;
        e.index_count = mesh.index_count;
        e.index_format = mesh.index_format;
        e.primitive = mesh.primitive;
        e.has_joints = mesh.has_joints;
        e.has_terms = mesh.terms;
        e.morph_target_count = mesh.morph_target_count;
        e.morph_flags = mesh.morph_flags;
        e.has_morph_normals = mesh.morph_normals;

        const sl_vertex_attribute* const attrs = mesh_attributes(mesh);
        const auto* vbytes = static_cast<const uint8_t*>(vertices);
        if (!pack_vertices(vbytes, mesh.vertex_count, mesh.vertex_stride, attrs, mesh.attribute_count, e.packed,
                           e.normals, e.has_normals, e.has_tex0, e.has_tex1, e.all_white_colors)) {
            e.alive = false;
            return;
        }
        // Compute a conservative local bounding sphere for rigid / single-joint frustum culling.
        if (!mesh.terms && mesh.morph_target_count == 0 && !e.packed.empty()) {
            float min_x = e.packed[0].x, max_x = min_x;
            float min_y = e.packed[0].y, max_y = min_y;
            float min_z = e.packed[0].z, max_z = min_z;
            for (size_t i = 1; i < e.packed.size(); ++i) {
                const gpu::FixedVertex& v = e.packed[i];
                if (v.x < min_x)
                    min_x = v.x;
                else if (v.x > max_x)
                    max_x = v.x;
                if (v.y < min_y)
                    min_y = v.y;
                else if (v.y > max_y)
                    max_y = v.y;
                if (v.z < min_z)
                    min_z = v.z;
                else if (v.z > max_z)
                    max_z = v.z;
            }
            e.bound_center[0] = (min_x + max_x) * 0.5f;
            e.bound_center[1] = (min_y + max_y) * 0.5f;
            e.bound_center[2] = (min_z + max_z) * 0.5f;
            const float dx = max_x - e.bound_center[0];
            const float dy = max_y - e.bound_center[1];
            const float dz = max_z - e.bound_center[2];
            e.bound_radius = std::sqrt(dx * dx + dy * dy + dz * dz);
        }
        if (mesh.index_format == SL_INDEX_U16 && indices) {
            if (!e.indices_u16.assign(static_cast<const uint16_t*>(indices), mesh.index_count)) {
                e.alive = false;
                return;
            }
        } else if (mesh.index_format == SL_INDEX_U32 && indices) {
            // Narrow 32-bit indices to 16-bit once at creation whenever vertex_count fits, halving index memory and
            // avoiding per-draw conversion on 16-bit console GPUs (PowerVR2, PSP GU, etc.).
            if (mesh.vertex_count <= 65536u) {
                if (!e.indices_u16.resize(mesh.index_count)) {
                    e.alive = false;
                    return;
                }
                const auto* src32 = static_cast<const uint32_t*>(indices);
                uint16_t* dst16 = e.indices_u16.data();
                for (uint32_t i = 0; i < mesh.index_count; ++i)
                    dst16[i] = static_cast<uint16_t>(src32[i]);
                e.index_format = SL_INDEX_U16;
            } else if (!e.indices_u32.assign(static_cast<const uint32_t*>(indices), mesh.index_count)) {
                e.alive = false;
                return;
            }
        }

        // Keep raw joints/weights, terms, or morph deltas for CPU skinning/morphing.
        // For rigid-joint meshes (no weights attribute), store 1 byte/vertex in e.joints and leave e.weights empty,
        // saving 19 bytes/vertex and enabling a single-matrix skinning fast path on fixed-function consoles.
        if (mesh.has_joints && vbytes) {
            const sl_vertex_attribute* a_j = mesh_attribute(attrs, mesh.attribute_count, SL_VERTEX_JOINTS);
            const sl_vertex_attribute* a_w = mesh_attribute(attrs, mesh.attribute_count, SL_VERTEX_WEIGHTS);
            if (a_j && !a_w) {
                if (e.joints.resize(mesh.vertex_count)) {
                    int16_t uniform_j = mesh.vertex_count > 0 ? -2 : -1;
                    for (uint32_t i = 0; i < mesh.vertex_count; ++i) {
                        const uint8_t* v = vbytes + size_t{i} * mesh.vertex_stride;
                        const uint8_t j = v[a_j->offset];
                        e.joints[i] = j;
                        if (uniform_j == -2)
                            uniform_j = j;
                        else if (uniform_j != j)
                            uniform_j = -1;
                    }
                    e.single_joint = uniform_j >= 0 ? uniform_j : -1;
                }
            } else if (a_j && e.joints.resize(size_t{mesh.vertex_count} * 4u) &&
                       e.weights.resize(size_t{mesh.vertex_count} * 4u)) {
                for (uint32_t i = 0; i < mesh.vertex_count; ++i) {
                    const uint8_t* v = vbytes + size_t{i} * mesh.vertex_stride;
                    std::memcpy(e.joints.data() + size_t{i} * 4u, v + a_j->offset, 4);
                    vertex_weights(v + a_w->offset, raw(a_w->format), e.weights.data() + size_t{i} * 4u);
                }
            }
        }
        if (mesh.terms && term_starts) {
            (void)e.term_starts.assign(term_starts, mesh.vertex_count + 1);
            if (terms && mesh.term_count && e.terms.resize_uninitialized(mesh.term_count)) {
                for (uint32_t i = 0; i < mesh.term_count; ++i)
                    e.terms[i] = pack_mesh_term(terms[i]);
            }
        }
        if (mesh.morph_target_count && morph_positions) {
            const size_t count =
                size_t{mesh.morph_target_count} * (mesh.terms ? mesh.term_count : mesh.vertex_count) * 3u;
#if defined(SL_PLATFORM_DREAMCAST)
            float max_abs = 0.0f;
            for (size_t i = 0; i < count; ++i) {
                const float a = std::fabs(morph_positions[i]);
                if (a > max_abs)
                    max_abs = a;
            }
            e.morph_pos_scale = max_abs > 0.0f ? (max_abs / 32767.0f) : 0.0f;
            const float inv_scale = max_abs > 0.0f ? (32767.0f / max_abs) : 0.0f;
            if (e.morph_positions.resize_uninitialized(count)) {
                for (size_t i = 0; i < count; ++i) {
                    const float s = std::clamp(morph_positions[i] * inv_scale, -32767.0f, 32767.0f);
                    e.morph_positions[i] = static_cast<int16_t>(s >= 0.0f ? s + 0.5f : s - 0.5f);
                }
            }
            if (mesh.morph_normals && morph_normals && e.morph_normals.resize_uninitialized(count)) {
                for (size_t i = 0; i < count; ++i)
                    e.morph_normals[i] = pack_morph_normal(morph_normals[i]);
            }
#else
            e.morph_pos_scale = 1.0f;
            (void)e.morph_positions.assign(morph_positions, count);
            if (mesh.morph_normals && morph_normals)
                (void)e.morph_normals.assign(morph_normals, count);
#endif
        }
    }

    void mesh_destroyed(uint32_t id) override {
        const uint32_t idx = handle_index(id);
        if (idx < meshes_.size() && meshes_[idx]) {
            mem_delete(meshes_[idx]);
            meshes_[idx] = nullptr;
        }
    }

    void material_created(uint32_t id, const Material& material) override {
        const uint32_t idx = handle_index(id);
        if (idx < materials_.size())
            materials_[idx] = lower_material(material);
    }

    void material_destroyed(uint32_t id) override {
        const uint32_t idx = handle_index(id);
        if (idx < materials_.size())
            materials_[idx] = LoweredMaterial{};
    }

    void texture_created(uint32_t id, const Texture& texture, const void* data) override {
        const uint32_t idx = handle_index(id);
        if (idx >= textures_.size())
            return;
#if defined(SL_PLATFORM_CONSOLE)
        // Throttle pending texture uploads so GVM archive loads do not queue megabytes of decoded pixels in RAM
        // before the main thread drains them to VRAM. Use zero-sleep thread yields (never thd_sleep, which adds
        // 10-20 ms KOS tick stalls per texture).
        if (data && std::this_thread::get_id() != main_thread_id_) {
            for (int tries = 0; tries < 8; ++tries) {
                {
                    std::lock_guard lock(tex_mutex_);
                    if (pending_tex_bytes_ < 131072u)
                        break;
                }
                std::this_thread::yield();
            }
        }
#endif
        const gpu::FixedCaps& caps = driver_->caps();
        PendingTex op{};
        op.kind = PendingTex::Kind::create;
        op.slot = idx;
        op.width = texture.width;
        op.height = texture.height;
        op.mip_count = std::max<uint32_t>(texture.mip_count, 1u);
        op.src_format = texture.format;
        op.copy_target = (texture.flags & SL_TEXTURE_COPY_TARGET) != 0;
        op.dynamic = (texture.flags & SL_TEXTURE_DYNAMIC) != 0;
        if (!data && (texture.flags & (SL_TEXTURE_DYNAMIC | SL_TEXTURE_COPY_TARGET)) != 0 &&
            caps.prefer_16bit_textures && texture.format == SL_TEXTURE_RGBA8) {
            op.src_format = SL_TEXTURE_RGBA4444;
            op.mip_count = 1;
        }
        if (data) {
            uint32_t dst_w = texture.width;
            uint32_t dst_h = texture.height;
            const uint32_t min_dim = std::max<uint32_t>(caps.min_texture_size, 8u);
            if (caps.max_texture_texels > 0 && !op.dynamic) {
                while (uint64_t{dst_w} * dst_h > caps.max_texture_texels && (dst_w > min_dim || dst_h > min_dim)) {
                    if (dst_w >= dst_h && dst_w > min_dim)
                        dst_w = (dst_w + 1u) >> 1;
                    else if (dst_h > min_dim)
                        dst_h = (dst_h + 1u) >> 1;
                }
            }
            const bool resized = (dst_w != texture.width || dst_h != texture.height);
            if (caps.prefer_16bit_textures && texture.format == SL_TEXTURE_RGBA8) {
                size_t n = size_t{dst_w} * dst_h;
                if (!op.bytes.resize(n * sizeof(uint16_t))) {
                    if (caps.compact_scratch && dst_w >= 16u && dst_h >= 16u) {
                        dst_w >>= 1;
                        dst_h >>= 1;
                        n = size_t{dst_w} * dst_h;
                    }
                    if (!op.bytes.resize(n * sizeof(uint16_t)))
                        return;
                }
                op.width = dst_w;
                op.height = dst_h;
                op.mip_count = 1;
                if (op.dynamic) {
                    const auto* src = static_cast<const uint8_t*>(data);
                    auto* dst16 = reinterpret_cast<uint16_t*>(op.bytes.data());
                    const uint32_t step_x = (texture.width << 16) / dst_w;
                    const uint32_t step_y = (texture.height << 16) / dst_h;
                    for (uint32_t y = 0, sy_fp = 0; y < dst_h; ++y, sy_fp += step_y) {
                        const uint8_t* srow = src + size_t{sy_fp >> 16} * texture.width * 4u;
                        uint16_t* drow = dst16 + size_t{y} * dst_w;
                        for (uint32_t x = 0, sx_fp = 0; x < dst_w; ++x, sx_fp += step_x) {
                            const uint8_t* px = srow + size_t{sx_fp >> 16} * 4u;
                            drow[x] = static_cast<uint16_t>(((px[0] >> 4) << 12) | ((px[1] >> 4) << 8) |
                                                            ((px[2] >> 4) << 4) | (px[3] >> 4));
                        }
                    }
                    op.src_format = SL_TEXTURE_RGBA4444;
                } else {
                    op.src_format =
                        pack_rgba8_smart_16bit_impl(static_cast<const uint8_t*>(data), texture.width, texture.height,
                                                    dst_w, dst_h, reinterpret_cast<uint16_t*>(op.bytes.data()));
                }
                enqueue_pending_tex(std::move(op));
                return;
            }
            const bool is_16bit_fmt = texture.format == SL_TEXTURE_RGB565 || texture.format == SL_TEXTURE_RGB5A1 ||
                                      texture.format == SL_TEXTURE_RGBA4444 || texture.format == SL_TEXTURE_RG8;
            if (resized && texture.format == SL_TEXTURE_R8) {
                size_t n = size_t{dst_w} * dst_h;
                if (!op.bytes.resize(n))
                    return;
                const auto* src8 = static_cast<const uint8_t*>(data);
                uint8_t* dst8 = op.bytes.data();
                const uint32_t step_x = (texture.width << 16) / dst_w;
                const uint32_t step_y = (texture.height << 16) / dst_h;
                for (uint32_t y = 0, sy_fp = 0; y < dst_h; ++y, sy_fp += step_y) {
                    const uint32_t sy0 = sy_fp >> 16;
                    const uint32_t sy1 = std::min(sy0 + 1u, texture.height - 1u);
                    const uint8_t* r0 = src8 + size_t{sy0} * texture.width;
                    const uint8_t* r1 = src8 + size_t{sy1} * texture.width;
                    uint8_t* drow = dst8 + size_t{y} * dst_w;
                    for (uint32_t x = 0, sx_fp = 0; x < dst_w; ++x, sx_fp += step_x) {
                        const uint32_t sx0 = sx_fp >> 16;
                        const uint32_t sx1 = std::min(sx0 + 1u, texture.width - 1u);
                        drow[x] = static_cast<uint8_t>((uint32_t{r0[sx0]} + r0[sx1] + r1[sx0] + r1[sx1] + 2u) >> 2);
                    }
                }
                op.width = dst_w;
                op.height = dst_h;
                op.mip_count = 1;
                enqueue_pending_tex(std::move(op));
                return;
            }
            if (resized && is_16bit_fmt) {
                const auto* src16 = static_cast<const uint16_t*>(data);
                size_t n = size_t{dst_w} * dst_h;
                if (!op.bytes.resize(n * sizeof(uint16_t))) {
                    if (caps.compact_scratch && dst_w >= 16u && dst_h >= 16u) {
                        dst_w >>= 1;
                        dst_h >>= 1;
                        n = size_t{dst_w} * dst_h;
                    }
                    if (!op.bytes.resize(n * sizeof(uint16_t)))
                        return;
                }
                auto* dst16 = reinterpret_cast<uint16_t*>(op.bytes.data());
                const uint32_t step_x = (texture.width << 16) / dst_w;
                const uint32_t step_y = (texture.height << 16) / dst_h;
                for (uint32_t y = 0, sy_fp = 0; y < dst_h; ++y, sy_fp += step_y) {
                    const uint16_t* srow = src16 + size_t{sy_fp >> 16} * texture.width;
                    uint16_t* drow = dst16 + size_t{y} * dst_w;
                    for (uint32_t x = 0, sx_fp = 0; x < dst_w; ++x, sx_fp += step_x)
                        drow[x] = srow[sx_fp >> 16];
                }
                op.width = dst_w;
                op.height = dst_h;
                op.mip_count = 1;
                enqueue_pending_tex(std::move(op));
                return;
            }
            const bool level0_only = caps.max_texture_texels > 0;
            if (level0_only)
                op.mip_count = 1;
            const size_t bytes =
                level0_only ? static_cast<size_t>(texture_level_bytes(texture.format, texture.width, texture.height))
                            : static_cast<size_t>(texture.data_bytes());
            if (bytes) {
                if (!op.bytes.assign(static_cast<const uint8_t*>(data), bytes)) {
                    if (caps.compact_scratch && (is_16bit_fmt || texture.format == SL_TEXTURE_R8) &&
                        texture.width >= 16u && texture.height >= 16u) {
                        const uint32_t hw = texture.width >> 1;
                        const uint32_t hh = texture.height >> 1;
                        if (is_16bit_fmt && op.bytes.resize(size_t{hw} * hh * sizeof(uint16_t))) {
                            const auto* src16 = static_cast<const uint16_t*>(data);
                            auto* dst16 = reinterpret_cast<uint16_t*>(op.bytes.data());
                            for (uint32_t y = 0; y < hh; ++y) {
                                const uint16_t* srow = src16 + size_t{y * 2u} * texture.width;
                                uint16_t* drow = dst16 + size_t{y} * hw;
                                for (uint32_t x = 0; x < hw; ++x)
                                    drow[x] = srow[x * 2u];
                            }
                            op.width = hw;
                            op.height = hh;
                            op.mip_count = 1;
                            enqueue_pending_tex(std::move(op));
                        } else if (texture.format == SL_TEXTURE_R8 && op.bytes.resize(size_t{hw} * hh)) {
                            const auto* src8 = static_cast<const uint8_t*>(data);
                            uint8_t* dst8 = op.bytes.data();
                            for (uint32_t y = 0; y < hh; ++y) {
                                const uint8_t* r0 = src8 + size_t{y * 2u} * texture.width;
                                const uint8_t* r1 = r0 + texture.width;
                                uint8_t* drow = dst8 + size_t{y} * hw;
                                for (uint32_t x = 0; x < hw; ++x) {
                                    const size_t sx = size_t{x} * 2u;
                                    drow[x] = static_cast<uint8_t>(
                                        (uint32_t{r0[sx]} + r0[sx + 1u] + r1[sx] + r1[sx + 1u] + 2u) >> 2);
                                }
                            }
                            op.width = hw;
                            op.height = hh;
                            op.mip_count = 1;
                            enqueue_pending_tex(std::move(op));
                        }
                    }
                    return;
                }
            }
        }
        enqueue_pending_tex(std::move(op));
    }

    void texture_updated(uint32_t id, const Texture& texture, const void* data) override {
        const uint32_t idx = handle_index(id);
        if (idx >= textures_.size() || !data)
            return;
        PendingTex op{};
        op.kind = PendingTex::Kind::update;
        op.slot = idx;
        op.width = texture.width;
        op.height = texture.height;
        op.mip_count = 1;
        op.src_format = texture.format;
        // Pack dynamic RGBA8 updates directly into 16-bit RGBA4444 on 16-bit VRAM targets so pending queues use half
        // the RAM and match the slot's 16-bit format for in-place GPU updates.
        if (driver_->caps().prefer_16bit_textures && texture.format == SL_TEXTURE_RGBA8) {
            uint32_t dst_w = texture.width;
            uint32_t dst_h = texture.height;
            size_t n = size_t{dst_w} * dst_h;
            if (!n)
                return;
            bool half_res = false;
            if (!op.bytes.resize(n * sizeof(uint16_t))) {
                if (driver_->caps().compact_scratch && dst_w >= 16u && dst_h >= 16u) {
                    dst_w >>= 1;
                    dst_h >>= 1;
                    n = size_t{dst_w} * dst_h;
                    half_res = true;
                }
                if (!half_res || !op.bytes.resize(n * sizeof(uint16_t)))
                    return;
            }
            const auto* src = static_cast<const uint8_t*>(data);
            auto* dst16 = reinterpret_cast<uint16_t*>(op.bytes.data());
            if (!half_res) {
                for (size_t i = 0; i < n; ++i) {
                    const uint8_t* px = src + i * 4u;
                    dst16[i] = static_cast<uint16_t>(((px[0] >> 4) << 12) | ((px[1] >> 4) << 8) | ((px[2] >> 4) << 4) |
                                                     (px[3] >> 4));
                }
            } else {
                for (uint32_t y = 0; y < dst_h; ++y) {
                    const uint8_t* srow = src + size_t{y * 2u} * texture.width * 4u;
                    uint16_t* drow = dst16 + size_t{y} * dst_w;
                    for (uint32_t x = 0; x < dst_w; ++x) {
                        const uint8_t* px = srow + size_t{x * 2u} * 4u;
                        drow[x] = static_cast<uint16_t>(((px[0] >> 4) << 12) | ((px[1] >> 4) << 8) |
                                                        ((px[2] >> 4) << 4) | (px[3] >> 4));
                    }
                }
            }
            op.width = dst_w;
            op.height = dst_h;
            op.src_format = SL_TEXTURE_RGBA4444;
            enqueue_pending_tex(std::move(op));
            return;
        }
        const size_t bytes = static_cast<size_t>(texture_level_bytes(texture.format, texture.width, texture.height));
        if (!bytes)
            return;
        if (driver_->caps().compact_scratch) {
            std::lock_guard lock(tex_mutex_);
            if (dyn_update_pool_.capacity() >= bytes)
                op.bytes.swap(dyn_update_pool_);
        }
        bool copied = false;
        if (op.bytes.resize_uninitialized(bytes)) {
            std::memcpy(op.bytes.data(), data, bytes);
            copied = true;
        }
        if (!copied) {
            const bool is_16bit_fmt = texture.format == SL_TEXTURE_RGB565 || texture.format == SL_TEXTURE_RGB5A1 ||
                                      texture.format == SL_TEXTURE_RGBA4444 || texture.format == SL_TEXTURE_RG8;
            if (driver_->caps().compact_scratch && (is_16bit_fmt || texture.format == SL_TEXTURE_R8) &&
                texture.width >= 16u && texture.height >= 16u) {
                const uint32_t hw = texture.width >> 1;
                const uint32_t hh = texture.height >> 1;
                if (is_16bit_fmt && op.bytes.resize(size_t{hw} * hh * sizeof(uint16_t))) {
                    const auto* src16 = static_cast<const uint16_t*>(data);
                    auto* dst16 = reinterpret_cast<uint16_t*>(op.bytes.data());
                    for (uint32_t y = 0; y < hh; ++y) {
                        const uint16_t* srow = src16 + size_t{y * 2u} * texture.width;
                        uint16_t* drow = dst16 + size_t{y} * hw;
                        for (uint32_t x = 0; x < hw; ++x)
                            drow[x] = srow[x * 2u];
                    }
                    op.width = hw;
                    op.height = hh;
                    SL_WARN(log_module, "texture_updated: OOM stepped down dynamic update %ux%u -> %ux%u",
                            static_cast<unsigned>(texture.width), static_cast<unsigned>(texture.height),
                            static_cast<unsigned>(hw), static_cast<unsigned>(hh));
                    enqueue_pending_tex(std::move(op));
                } else if (texture.format == SL_TEXTURE_R8 && op.bytes.resize(size_t{hw} * hh)) {
                    const auto* src8 = static_cast<const uint8_t*>(data);
                    uint8_t* dst8 = op.bytes.data();
                    for (uint32_t y = 0; y < hh; ++y) {
                        const uint8_t* r0 = src8 + size_t{y * 2u} * texture.width;
                        const uint8_t* r1 = r0 + texture.width;
                        uint8_t* drow = dst8 + size_t{y} * hw;
                        for (uint32_t x = 0; x < hw; ++x) {
                            const size_t sx = size_t{x} * 2u;
                            drow[x] =
                                static_cast<uint8_t>((uint32_t{r0[sx]} + r0[sx + 1u] + r1[sx] + r1[sx + 1u] + 2u) >> 2);
                        }
                    }
                    op.width = hw;
                    op.height = hh;
                    SL_WARN(log_module, "texture_updated: OOM stepped down dynamic update %ux%u -> %ux%u",
                            static_cast<unsigned>(texture.width), static_cast<unsigned>(texture.height),
                            static_cast<unsigned>(hw), static_cast<unsigned>(hh));
                    enqueue_pending_tex(std::move(op));
                } else {
                    SL_WARN(log_module, "texture_updated: OOM dropping dynamic update (%ux%u fmt=%u)",
                            static_cast<unsigned>(texture.width), static_cast<unsigned>(texture.height),
                            static_cast<unsigned>(texture.format));
                }
            } else {
                SL_WARN(log_module, "texture_updated: OOM dropping update (%ux%u fmt=%u)",
                        static_cast<unsigned>(texture.width), static_cast<unsigned>(texture.height),
                        static_cast<unsigned>(texture.format));
            }
            return;
        }
        enqueue_pending_tex(std::move(op));
    }

    void texture_destroyed(uint32_t id) override {
        const uint32_t idx = handle_index(id);
        if (idx >= textures_.size())
            return;
        PendingTex op{};
        op.kind = PendingTex::Kind::destroy;
        op.slot = idx;
        enqueue_pending_tex(std::move(op));
    }

    bool can_sample(sl_texture_format format) const override {
        return raw(format) <= SL_TEXTURE_RGB5A1 && format != SL_TEXTURE_BC7;
    }

    void submitted(Frame& frame, const Resources& resources) override {
#if defined(SL_PLATFORM_CONSOLE)
        if (!hash_) {
            if (frame.draw_count)
                std::memset(frame.draw_ok.data(), 1, frame.draw_count);
            if (frame.copy_count)
                std::memset(frame.copy_ok.data(), 1, frame.copy_count);
            frame.problems = 0;
            return;
        }
#endif
        checker_.submitted(frame, resources);
    }

    void drain_uploads() override { drain_pending_textures(); }

    void present(const sl_resolved_frame& frame, const Frame& current, const Frame*, const Pairing*) override {
        if (!window_attached_) {
            if (WindowSystem* ws = window_system()) {
                if (void* nw = ws->primary_native_window())
                    window_attached_ = driver_->attach_window(nw, logical_width_, logical_height_);
            }
        }
        if (driver_->caps().compact_scratch && frame.serial != 0 && frame.serial == last_presented_serial_ &&
            frame.alpha == last_presented_alpha_ && !WindowSystem::overlay_visible()) {
            drain_pending_textures();
            return;
        }
        last_presented_serial_ = frame.serial;
        last_presented_alpha_ = frame.alpha;
        frame_drawn_since_swap_ = true;
        drain_pending_textures();
        if (!driver_->begin_frame())
            return;

        uint32_t fb_w = logical_width_, fb_h = logical_height_;
        (void)driver_->window_size(fb_w, fb_h);
        if (!fb_w || !fb_h) {
            driver_->end_frame();
            return;
        }

        // Start each frame with a clean backbuffer.
        fog_active_ = true;      // force reset on first un-fogged draw of the frame
        lighting_active_ = true; // force reset on first unlit draw of the frame
        tex_mtx_identity_ = true;
        dyn_cache_count_ = 0;
        dyn_arena_verts_ = 0;
        dyn_arena_nrms_ = 0;
        if (frame.xform_count > 0) {
            if (xform_ortho_cache_.size() < frame.xform_count)
                (void)xform_ortho_cache_.resize_uninitialized(frame.xform_count);
            if (xform_ortho_cache_.size() >= frame.xform_count)
                std::memset(xform_ortho_cache_.data(), 0, frame.xform_count);
        }
        const float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        driver_->set_scissor(false, 0, 0, 0, 0);
        driver_->set_viewport(0, 0, static_cast<int32_t>(fb_w), static_cast<int32_t>(fb_h));
        driver_->clear(true, black, true, 1.0f);
        fog_cache_valid_ = false;

        const float scale_x = static_cast<float>(fb_w) / static_cast<float>(logical_width_);
        const float scale_y = static_cast<float>(fb_h) / static_cast<float>(logical_height_);

        auto setup_view = [&](const sl_view_desc& vd) {
            const float vx = vd.viewport.width > 0.0f ? vd.viewport.x * scale_x : 0.0f;
            const float vy_top = vd.viewport.height > 0.0f ? vd.viewport.y * scale_y : 0.0f;
            const float vw = vd.viewport.width > 0.0f ? vd.viewport.width * scale_x : static_cast<float>(fb_w);
            const float vh = vd.viewport.height > 0.0f ? vd.viewport.height * scale_y : static_cast<float>(fb_h);
            const int32_t ivx = static_cast<int32_t>(std::lround(vx));
            const int32_t ivw = std::max<int32_t>(1, static_cast<int32_t>(std::lround(vw)));
            const int32_t ivh = std::max<int32_t>(1, static_cast<int32_t>(std::lround(vh)));
            const int32_t ivy = static_cast<int32_t>(fb_h) - (static_cast<int32_t>(std::lround(vy_top)) + ivh);
            driver_->set_viewport(ivx, ivy, ivw, ivh);

            const bool has_sc = vd.scissor.width > 0;
            if (has_sc && driver_->caps().has_scissor) {
                const int32_t sx = static_cast<int32_t>(std::lround(static_cast<float>(vd.scissor.x) * scale_x));
                const int32_t sw = static_cast<int32_t>(std::lround(static_cast<float>(vd.scissor.width) * scale_x));
                const int32_t sy_top = static_cast<int32_t>(std::lround(static_cast<float>(vd.scissor.y) * scale_y));
                const int32_t sh = static_cast<int32_t>(std::lround(static_cast<float>(vd.scissor.height) * scale_y));
                const int32_t sy_gl = static_cast<int32_t>(fb_h) - (sy_top + sh);
                driver_->set_scissor(true, sx, std::max<int32_t>(0, sy_gl), std::max<int32_t>(0, sw),
                                     std::max<int32_t>(0, sh));
            } else {
                driver_->set_scissor(false, 0, 0, 0, 0);
            }

            projection_to_gl(vd.camera.projection, view_base_proj_);
            proj_offset_active_ = false;
            driver_->set_projection(view_base_proj_);

            // Extract normalized eye-space frustum planes (Gribb-Hartmann) for perspective views on software-T&L
            // low-RAM console targets (where CPU culling avoids expensive per-vertex transforms and lighting).
            view_is_ortho_ = mat34_is_orthonormal(vd.camera.view);
            view_frustum_valid_ = driver_->caps().compact_scratch && (vd.flags & SL_VIEW_2D) == 0 &&
                                  std::fabs(view_base_proj_[11]) > 1e-6f && std::fabs(view_base_proj_[15]) < 1e-6f;
            if (view_frustum_valid_) {
                const float* p = view_base_proj_;
                auto set_plane = [&](int idx, float a, float b, float c, float d) {
                    const float len2 = a * a + b * b + c * c;
                    if (len2 > 1e-12f) {
                        const float inv = 1.0f / std::sqrt(len2);
                        view_frustum_[idx][0] = a * inv;
                        view_frustum_[idx][1] = b * inv;
                        view_frustum_[idx][2] = c * inv;
                        view_frustum_[idx][3] = d * inv;
                    } else {
                        view_frustum_[idx][0] = 0.0f;
                        view_frustum_[idx][1] = 0.0f;
                        view_frustum_[idx][2] = 0.0f;
                        view_frustum_[idx][3] = 1e9f; // always inside
                    }
                };
                // Row r of column-major p is (p[r], p[4+r], p[8+r], p[12+r]).
                set_plane(0, p[3] + p[0], p[7] + p[4], p[11] + p[8], p[15] + p[12]);  // Left
                set_plane(1, p[3] - p[0], p[7] - p[4], p[11] - p[8], p[15] - p[12]);  // Right
                set_plane(2, p[3] + p[1], p[7] + p[5], p[11] + p[9], p[15] + p[13]);  // Bottom
                set_plane(3, p[3] - p[1], p[7] - p[5], p[11] - p[9], p[15] - p[13]);  // Top
                set_plane(4, p[3] + p[2], p[7] + p[6], p[11] + p[10], p[15] + p[14]); // Near
                set_plane(5, p[3] - p[2], p[7] - p[6], p[11] - p[10], p[15] - p[14]); // Far
            }
        };

        const bool split_lists = driver_->caps().has_split_translucent_list;
        const bool can_copy_fb = driver_->caps().has_framebuffer_copy;
        // Split-list GPUs (PowerVR2 TA) flush Opaque -> Punch-Through -> Translucent across the entire frame, not per
        // view; track whether any translucent polygon has been submitted so later 2D/layer draws stay in painter's
        // order on top of earlier translucent geometry.
        if (!split_lists) {
            for (uint32_t v = 0; v < frame.view_count; ++v) {
                const sl_view_desc& vd = frame.views[v];
                if (vd.target != SL_TARGET_MAIN && vd.target != SL_TARGET_LAYER)
                    continue;
                if (!can_copy_fb && (vd.flags & SL_VIEW_SHADOW_MAP) != 0)
                    continue;
                const bool is_layer = vd.target == SL_TARGET_LAYER;
                setup_view(vd);
                const bool clear_col = (vd.flags & SL_VIEW_CLEAR_COLOR) != 0;
                const bool clear_dep = !is_layer && (vd.flags & SL_VIEW_CLEAR_DEPTH) != 0;
                if (clear_col || clear_dep) {
                    const float cc[4] = {vd.clear_color.x, vd.clear_color.y, vd.clear_color.z, vd.clear_color.w};
                    const float cd = std::isfinite(vd.clear_depth) ? std::clamp(vd.clear_depth, 0.0f, 1.0f) : 1.0f;
                    driver_->clear(clear_col, cc, clear_dep, cd);
                }
                const uint32_t start = v < current.view_first.size() ? current.view_first[v] : 0;
                const uint32_t end = v + 1 < current.view_first.size() ? current.view_first[v + 1] : 0;
                for (uint32_t oi = start; oi < end; ++oi) {
                    const uint32_t di = current.order[oi];
                    if (di >= frame.draw_count || !current.draw_ok[di])
                        continue;
                    if (di < current.unseen.size() && current.unseen[di])
                        continue;
                    draw_one(frame, current, vd, is_layer, frame.draws[di].desc, false);
                }
                if (frame.copy_count > 0 && frame.copies)
                    execute_view_copies(frame, v, fb_w, fb_h, scale_x, scale_y);
            }
        } else {
            auto flush_buckets = [&]() {
                for (uint32_t b = 0; b < 3; ++b) {
                    if (buckets_[b].empty())
                        continue;
                    uint32_t active_view = UINT32_MAX;
                    for (const BucketItem& it : buckets_[b]) {
                        if (it.view != active_view) {
                            setup_view(frame.views[it.view]);
                            active_view = it.view;
                        }
                        draw_one(frame, current, frame.views[it.view], it.is_layer != 0, frame.draws[it.draw].desc,
                                 it.promote != 0);
                    }
                    buckets_[b].clear();
                }
            };
            buckets_[0].clear();
            buckets_[1].clear();
            buckets_[2].clear();
            bool seen_tr_frame = false;
            for (uint32_t v = 0; v < frame.view_count; ++v) {
                const sl_view_desc& vd = frame.views[v];
                if (vd.target != SL_TARGET_MAIN && vd.target != SL_TARGET_LAYER)
                    continue;
                if (!can_copy_fb && (vd.flags & SL_VIEW_SHADOW_MAP) != 0)
                    continue;
                const bool is_layer = vd.target == SL_TARGET_LAYER;
                const bool is_2d_view = (vd.flags & SL_VIEW_2D) != 0;
                if ((vd.flags & SL_VIEW_CLEAR_COLOR) != 0) {
                    const float cc[4] = {vd.clear_color.x, vd.clear_color.y, vd.clear_color.z, vd.clear_color.w};
                    driver_->clear(true, cc, false, 1.0f);
                }
                const uint32_t start = v < current.view_first.size() ? current.view_first[v] : 0;
                const uint32_t end = v + 1 < current.view_first.size() ? current.view_first[v + 1] : 0;
                for (uint32_t oi = start; oi < end; ++oi) {
                    const uint32_t di = current.order[oi];
                    if (di >= frame.draw_count || !current.draw_ok[di])
                        continue;
                    if (di < current.unseen.size() && current.unseen[di])
                        continue;
                    const sl_draw_desc& dd = frame.draws[di].desc;
                    const uint32_t midx = handle_index(dd.material.id);
                    if (midx >= materials_.size() || !materials_[midx].alive)
                        continue;
                    const LoweredMaterial& m = materials_[midx];
                    const bool need_promote =
                        !m.raster.blend && (is_layer || (seen_tr_frame && (is_2d_view || !m.raster.depth_test)));
                    const uint8_t b = (is_layer || need_promote) ? bucket_translucent : m.bucket;
                    if (b == bucket_translucent)
                        seen_tr_frame = true;
                    (void)buckets_[b].push_back(BucketItem{static_cast<uint16_t>(v), static_cast<uint16_t>(di),
                                                           static_cast<uint8_t>(need_promote ? 1 : 0),
                                                           static_cast<uint8_t>(is_layer ? 1 : 0)});
                }
                if (can_copy_fb && frame.copy_count > 0 && frame.copies) {
                    bool has_copy = false;
                    for (uint32_t ci = 0; ci < frame.copy_count; ++ci) {
                        if (sl_frame_number(frame.copies[ci].view.id) == v + 1u) {
                            has_copy = true;
                            break;
                        }
                    }
                    if (has_copy) {
                        flush_buckets();
                        execute_view_copies(frame, v, fb_w, fb_h, scale_x, scale_y);
                    }
                }
            }
            flush_buckets();
        }

        driver_->set_constant_color(false, 0xFFFFFFFFu);
        driver_->set_scissor(false, 0, 0, 0, 0);
        if (driver_->caps().compact_scratch) {
            if (dyn_arena_verts_ == 0) {
                if (vert_scratch_.capacity() > 1024u)
                    Vector<gpu::FixedVertex>{}.swap(vert_scratch_);
                if (nrm_scratch_.capacity() > 3072u)
                    Vector<float>{}.swap(nrm_scratch_);
            }
            if (section_vert_scratch_.capacity() > 512u)
                Vector<gpu::FixedVertex>{}.swap(section_vert_scratch_);
            if (section_nrm_scratch_.capacity() > 1536u)
                Vector<float>{}.swap(section_nrm_scratch_);
            if (idx_rebase_scratch_.capacity() > 2048u)
                Vector<uint16_t>{}.swap(idx_rebase_scratch_);
            if (frame_vert_scratch_.capacity() > 512u)
                Vector<gpu::FixedVertex>{}.swap(frame_vert_scratch_);
            if (frame_nrm_scratch_.capacity() > 1536u)
                Vector<MeshNormalScalar>{}.swap(frame_nrm_scratch_);
        }
        driver_->end_frame();
    }

    sl_result read_pixels(void* out, size_t capacity, uint32_t row_bytes) override {
        uint32_t w = logical_width_, h = logical_height_;
        (void)driver_->window_size(w, h);
        if (!w || !h)
            return SL_ERROR_NOT_FOUND;
        const uint32_t min_row = w * 4u;
        const uint32_t stride = row_bytes ? row_bytes : min_row;
        if (stride < min_row || capacity < size_t{stride} * h)
            return SL_ERROR_INVALID_ARGUMENT;
        return driver_->read_pixels(out, w, h, stride) ? SL_OK : SL_ERROR_UNSUPPORTED;
    }

    // ---- Queries & settings ----
    bool target_size(uint32_t& width, uint32_t& height) const override { return driver_->window_size(width, height); }

    bool target_layout(sl_target_layout& layout) const override {
        uint32_t w = logical_width_, h = logical_height_;
        (void)driver_->window_size(w, h);
        layout = sl_target_layout{};
        layout.width = logical_width_;
        layout.height = logical_height_;
        layout.scale = 1;
        layout.ui_scale = 100;
        layout.target_width = w;
        layout.target_height = h;
        layout.drawn_width = w;
        layout.drawn_height = h;
        layout.draw_scale = 16;
        return true;
    }

    uint32_t samples() const override { return driver_->active_samples(); }

    uint32_t features() const override {
        uint32_t f = SL_RENDER_FEATURE_MORPH;
        if (driver_->caps().max_samples > 1)
            f |= SL_RENDER_FEATURE_MSAA;
        return f;
    }

    sl_render_texture_caps texture_caps() const override {
        const gpu::FixedCaps& c = driver_->caps();
        sl_render_texture_caps out{};
        out.max_texture_texels = c.max_texture_texels;
        out.cache_frames_kept = c.compact_scratch ? 6u : 1800u;
        out.prefer_16bit = c.prefer_16bit_textures ? 1u : 0u;
        out.supports_bc1 = 0u;
        out.supports_mipmaps = c.max_texture_texels > 0 ? 0u : 1u;
        out.compact_scratch = c.compact_scratch ? 1u : 0u;
        return out;
    }

    sl_result set_samples(uint32_t samples) override {
        if (!valid_samples(samples))
            return SL_ERROR_INVALID_ARGUMENT;
        const uint32_t want = samples == 0 ? 1u : samples;
        samples_ = std::min(want, driver_->caps().max_samples);
        (void)driver_->set_samples(samples_);
        return SL_OK;
    }

    void stats(sl_render_stats& out) const override {
        out.draws = stat_draws_.load(std::memory_order_relaxed);
        out.draw_calls = stat_draw_calls_.load(std::memory_order_relaxed);
        out.texture_binds = stat_tex_binds_.load(std::memory_order_relaxed);
        out.draw_scale = 16;
    }

    void save_state(SinkState& out) const override { out.samples = samples_; }
    void restore_state(const SinkState& in) override { (void)set_samples(in.samples); }

    const char* backend_driver() const override { return driver_->caps().driver; }
    sl_gpu_backend active_backend() const override { return SL_GPU_BACKEND_GL1; }

  private:
    struct MeshEntry {
        bool alive = false;
        uint32_t vertex_count = 0;
        uint32_t vertex_stride = 0;
        uint32_t index_count = 0;
        sl_index_format index_format = SL_INDEX_NONE;
        sl_primitive primitive = SL_PRIMITIVE_TRIANGLES;
        bool has_normals = false;
        bool has_tex0 = false;
        bool has_tex1 = false;
        bool all_white_colors = true;
        bool has_joints = false;
        int16_t single_joint = -1; // >= 0 when every unweighted vertex uses the same joint index
        bool has_terms = false;
        uint32_t morph_target_count = 0;
        uint32_t morph_flags = 0;
        bool has_morph_normals = false;
        float morph_pos_scale = 1.0f;
        float bound_center[3] = {0.0f, 0.0f, 0.0f};
        float bound_radius = -1.0f;
        Vector<gpu::FixedVertex> packed;
        Vector<MeshNormalScalar> normals;
        Vector<uint16_t> indices_u16;
        Vector<uint32_t> indices_u32;
        Vector<uint8_t> joints;
        Vector<float> weights;
        Vector<uint32_t> term_starts;
        Vector<MeshTermEntry> terms;
        Vector<MeshMorphPosScalar> morph_positions;
        Vector<MeshMorphNrmScalar> morph_normals;
    };

    struct TextureSlot {
        uint32_t handle = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        gpu::FixedTexFormat format = gpu::FixedTexFormat::rgba8;
        bool has_mips = false;
        bool copy_target = false;
        bool copy_written = false;
        bool dynamic = false;
    };

    struct PendingTex {
        enum class Kind : uint8_t { create, update, destroy };
        Kind kind = Kind::create;
        uint32_t slot = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mip_count = 1;
        sl_texture_format src_format = SL_TEXTURE_RGBA8;
        bool copy_target = false;
        bool dynamic = false;
        Vector<uint8_t> bytes;
    };

    void cleanup() {
        if (attached_ws_) {
            if (WindowSystem* ws = window_system())
                ws->set_custom_present_target(nullptr);
            attached_ws_ = false;
        }
#if defined(SONAR_WITH_UI)
        if (ui_renderer_) {
            ui_set_default_renderer(nullptr);
            mem_delete(ui_renderer_);
            ui_renderer_ = nullptr;
        }
#endif
        for (MeshEntry*& m : meshes_) {
            if (m) {
                mem_delete(m);
                m = nullptr;
            }
        }
        if (driver_) {
            for (const TextureSlot& t : textures_)
                if (t.handle)
                    driver_->destroy_texture(t.handle);
            driver_->destroy();
            driver_ = nullptr;
        }
    }

    // Converts source texture bytes into the driver's optimal FixedTexFormat (16-bit on low-VRAM consoles).
    bool prepare_texture_upload(sl_texture_format src_fmt, uint32_t width, uint32_t height, uint32_t mip_count,
                                const uint8_t* src, size_t src_bytes, gpu::FixedTexFormat& out_fmt,
                                const void*& out_ptr, size_t& out_bytes, uint32_t& out_mips) {
        out_mips = 1;
        // Handle native 16-bit & single/dual-channel formats directly.
        if (src_fmt == SL_TEXTURE_RGB565) {
            out_fmt = gpu::FixedTexFormat::rgb565;
            out_ptr = src;
            out_bytes = src_bytes;
            out_mips = mip_count;
            return true;
        }
        if (src_fmt == SL_TEXTURE_RGBA4444) {
            out_fmt = gpu::FixedTexFormat::rgba4444;
            out_ptr = src;
            out_bytes = src_bytes;
            out_mips = mip_count;
            return true;
        }
        if (src_fmt == SL_TEXTURE_RGB5A1) {
            out_fmt = gpu::FixedTexFormat::rgb5a1;
            out_ptr = src;
            out_bytes = src_bytes;
            out_mips = mip_count;
            return true;
        }
        if (src_fmt == SL_TEXTURE_R8) {
            out_fmt = gpu::FixedTexFormat::r8;
            out_ptr = src;
            out_bytes = src_bytes;
            out_mips = mip_count;
            return true;
        }
        if (src_fmt == SL_TEXTURE_RG8) {
            out_fmt = gpu::FixedTexFormat::rg8;
            out_ptr = src;
            out_bytes = src_bytes;
            out_mips = mip_count;
            return true;
        }

        const uint8_t* rgba = src;
        size_t rgba_bytes = src_bytes;
        uint32_t rgba_mips = mip_count;

        // Decode BC1/BC2/BC3 mip levels to RGBA8 for fixed-function GPUs without S3TC.
        if (src_fmt == SL_TEXTURE_BC1 || src_fmt == SL_TEXTURE_BC2 || src_fmt == SL_TEXTURE_BC3) {
            if (!src)
                return false;
            const uint32_t decode_mips = driver_->caps().prefer_16bit_textures ? 1u : std::max<uint32_t>(mip_count, 1u);
            size_t total_decoded = 0;
            size_t check_src = 0;
            uint32_t actual_mips = 0;
            for (uint32_t lvl = 0; lvl < decode_mips; ++lvl) {
                const uint32_t lw = texture_level_side(width, lvl);
                const uint32_t lh = texture_level_side(height, lvl);
                const size_t sb = static_cast<size_t>(texture_level_bytes(src_fmt, lw, lh));
                if (check_src + sb > src_bytes)
                    break;
                check_src += sb;
                total_decoded += size_t{lw} * lh * 4u;
                ++actual_mips;
            }
            if (!actual_mips || !tex_rgba_scratch_.resize_uninitialized(total_decoded))
                return false;
            size_t src_off = 0;
            size_t dst_off = 0;
            for (uint32_t lvl = 0; lvl < actual_mips; ++lvl) {
                const uint32_t lw = texture_level_side(width, lvl);
                const uint32_t lh = texture_level_side(height, lvl);
                if (src_fmt == SL_TEXTURE_BC1)
                    bc1_to_rgba8(src + src_off, lw, lh, tex_rgba_scratch_.data() + dst_off);
                else if (src_fmt == SL_TEXTURE_BC2)
                    bc2_to_rgba8(src + src_off, lw, lh, tex_rgba_scratch_.data() + dst_off);
                else
                    bc3_to_rgba8(src + src_off, lw, lh, tex_rgba_scratch_.data() + dst_off);
                src_off += static_cast<size_t>(texture_level_bytes(src_fmt, lw, lh));
                dst_off += size_t{lw} * lh * 4u;
            }
            rgba = tex_rgba_scratch_.data();
            rgba_bytes = total_decoded;
            rgba_mips = actual_mips;
        } else if (src_fmt != SL_TEXTURE_RGBA8) {
            return false;
        }

        if (driver_->caps().prefer_16bit_textures && rgba) {
            out_fmt = pack_rgba8_smart_16bit(rgba, width, height, tex_16_scratch_);
            out_ptr = tex_16_scratch_.data();
            out_bytes = tex_16_scratch_.size() * sizeof(uint16_t);
            out_mips = 1;
            return !tex_16_scratch_.empty();
        }
        out_fmt = gpu::FixedTexFormat::rgba8;
        out_ptr = rgba;
        out_bytes = rgba_bytes;
        out_mips = rgba_mips;
        return true;
    }

    void enqueue_pending_tex(PendingTex&& op) {
        std::lock_guard lock(tex_mutex_);
        if (op.kind == PendingTex::Kind::update) {
            for (size_t i = pending_tex_.size(); i > 0; --i) {
                PendingTex& prev = pending_tex_[i - 1u];
                if (prev.slot != op.slot)
                    continue;
                if (prev.kind == PendingTex::Kind::update) {
                    pending_tex_bytes_ -= std::min(pending_tex_bytes_, prev.bytes.size());
                    Vector<uint8_t>{}.swap(prev.bytes);
                    pending_tex_bytes_ += op.bytes.size();
                    prev = std::move(op);
                    return;
                }
                break;
            }
        }
        pending_tex_bytes_ += op.bytes.size();
        (void)pending_tex_.push_back(std::move(op));
    }

    void drain_pending_textures() {
        Vector<PendingTex> ops;
        {
            std::lock_guard lock(tex_mutex_);
            if (pending_tex_.empty())
                return;
            ops.swap(pending_tex_);
            pending_tex_bytes_ = 0;
        }
        for (PendingTex& op : ops) {
            if (op.slot >= textures_.size()) {
                Vector<uint8_t>{}.swap(op.bytes);
                continue;
            }
            TextureSlot& slot = textures_[op.slot];
            if (op.kind == PendingTex::Kind::destroy) {
                if (slot.handle)
                    driver_->destroy_texture(slot.handle);
                slot = TextureSlot{};
                Vector<uint8_t>{}.swap(op.bytes);
                continue;
            }
            gpu::FixedTexFormat fmt = gpu::FixedTexFormat::rgba8;
            const void* ptr = nullptr;
            size_t bytes = 0;
            uint32_t mips = 1;
            const uint8_t* raw_ptr = op.bytes.empty() ? nullptr : op.bytes.data();
            if (!prepare_texture_upload(op.src_format, op.width, op.height, op.mip_count, raw_ptr, op.bytes.size(), fmt,
                                        ptr, bytes, mips)) {
                Vector<uint8_t>{}.swap(op.bytes);
                continue;
            }

            const bool can_update_in_place = op.kind == PendingTex::Kind::update && slot.handle && slot.format == fmt &&
                                             ((slot.width == op.width && slot.height == op.height) || slot.dynamic);
            if (!can_update_in_place) {
                if (slot.handle)
                    driver_->destroy_texture(slot.handle);
                // Zero-initialize unpopulated copy targets so sampling before any copy sees transparent black.
                if (!ptr && op.copy_target && op.width && op.height) {
                    const size_t px = size_t{op.width} * op.height;
                    if (fmt == gpu::FixedTexFormat::rgba8) {
                        if (tex_rgba_scratch_.resize(px * 4u)) {
                            std::memset(tex_rgba_scratch_.data(), 0, px * 4u);
                            ptr = tex_rgba_scratch_.data();
                            bytes = px * 4u;
                        }
                    } else if (fmt == gpu::FixedTexFormat::rgba4444 || fmt == gpu::FixedTexFormat::rgb565 ||
                               fmt == gpu::FixedTexFormat::rgb5a1) {
                        if (tex_16_scratch_.resize(px)) {
                            std::memset(tex_16_scratch_.data(), 0, px * sizeof(uint16_t));
                            ptr = tex_16_scratch_.data();
                            bytes = px * sizeof(uint16_t);
                        }
                    }
                }
                gpu::FixedSamplerState s{};
                s.mipmaps = mips > 1;
                slot.handle = driver_->create_texture(op.width, op.height, fmt, mips, ptr, bytes, s);
                slot.width = op.width;
                slot.height = op.height;
                slot.format = fmt;
                slot.has_mips = mips > 1;
                slot.copy_target = op.copy_target;
                slot.copy_written = false;
                slot.dynamic = op.dynamic || (op.kind == PendingTex::Kind::update && slot.dynamic);
            } else if (ptr) {
                driver_->update_texture(slot.handle, 0, 0, op.width, op.height, slot.format, ptr);
            }
            // Return reusable dynamic-update buffers to the pool (zero fragmentation), and release one-shot copies
            // immediately rather than holding the whole batch until the loop ends.
            if (driver_->caps().compact_scratch && op.kind == PendingTex::Kind::update &&
                op.bytes.capacity() >= 65536u && op.bytes.capacity() <= 131072u) {
                op.bytes.clear();
                std::lock_guard lock(tex_mutex_);
                if (op.bytes.capacity() > dyn_update_pool_.capacity())
                    dyn_update_pool_.swap(op.bytes);
            }
            Vector<uint8_t>{}.swap(op.bytes);
        }
        if (driver_->caps().compact_scratch) {
            if (tex_rgba_scratch_.capacity() > 16384u)
                Vector<uint8_t>{}.swap(tex_rgba_scratch_);
            if (tex_16_scratch_.capacity() > 8192u)
                Vector<uint16_t>{}.swap(tex_16_scratch_);
            {
                std::lock_guard lock(tex_mutex_);
                if (dyn_update_pool_.capacity() > 16384u)
                    Vector<uint8_t>{}.swap(dyn_update_pool_);
            }
        }
    }

    // Inverts GX hardware fog registers (fog_a, fog_b_shift, fog_c) against the view's projection matrix into
    // eye-space linear/exponential distances for fixed-function GL_FOG / PowerVR2 hardware fog tables.
    void configure_draw_fog(const LoweredMaterial& mat, const sl_view_desc& vd, const sl_draw_desc& dd) {
        const sl_combiner_params* const cp_ptr = dd.combiner_params;
        const sl_mat44& p = vd.camera.projection;
        if (fog_cache_valid_ && cp_ptr == last_fog_cp_ && mat.fog_fn == last_fog_fn_ &&
            mat.fog_ortho == last_fog_ortho_ && p.m[2][3] == last_fog_p23_ && p.m[2][2] == last_fog_p22_ &&
            p.m[3][3] == last_fog_p33_)
            return;
        fog_cache_valid_ = true;
        last_fog_cp_ = cp_ptr;
        last_fog_fn_ = mat.fog_fn;
        last_fog_ortho_ = mat.fog_ortho;
        last_fog_p23_ = p.m[2][3];
        last_fog_p22_ = p.m[2][2];
        last_fog_p33_ = p.m[3][3];
        bool want = mat.fog_fn != SL_FOG_NONE && cp_ptr != nullptr;
        gpu::FixedFogState fog{};
        if (want) {
            const sl_combiner_params& cp = *cp_ptr;
            if (!std::isfinite(cp.fog_a) || !std::isfinite(cp.fog_c) || std::fabs(cp.fog_a) < 1e-12f) {
                want = false;
            } else {
                const bool ortho = mat.fog_ortho || p.m[3][3] != 0.0f;
                float startz = 0.0f;
                float endz = 1.0f;
                if (!ortho) {
                    const float a_full = scale_pow2_f(cp.fog_a, cp.fog_b_shift);
                    const float p23 = std::fabs(p.m[2][3]);
                    if (std::fabs(a_full) > 1e-12f) {
                        const float range = (p23 > 1e-6f ? p23 : 1.0f) / a_full;
                        startz = cp.fog_c * range;
                        endz = (cp.fog_c + 1.0f) * range;
                    }
                } else {
                    const float p22 = p.m[2][2];
                    const float p23 = p.m[2][3];
                    if (std::fabs(p22) > 1e-6f) {
                        const float inv_a = 1.0f / cp.fog_a;
                        const float inv_p22 = 1.0f / p22;
                        startz = (p23 - cp.fog_c * inv_a) * inv_p22;
                        endz = (p23 - (cp.fog_c + 1.0f) * inv_a) * inv_p22;
                    } else {
                        const float inv_a = 1.0f / cp.fog_a;
                        startz = cp.fog_c * inv_a;
                        endz = (cp.fog_c + 1.0f) * inv_a;
                    }
                }
                if (endz < startz)
                    std::swap(startz, endz);
                if (!std::isfinite(startz) || !std::isfinite(endz) || endz <= 0.0f) {
                    want = false;
                } else {
                    fog.enabled = true;
                    const float clamped_start = std::max(0.0f, startz);
                    const float clamped_end = std::max(clamped_start + 1e-3f, endz);
                    const float span = clamped_end - clamped_start;
                    // GX EXP/EXP2 curves start at startz (1 - 2^(-8*t)), whereas GL_EXP/GL_EXP2 always start at eye
                    // distance 0. Use exact GL_EXP/GL_EXP2 density when startz ~= 0, and a matched linear ramp
                    // starting at startz otherwise so near geometry never washes out.
                    constexpr float kExp8 = 5.5451774f;     // 8 * ln(2)
                    constexpr float kSqrtExp8 = 2.3548200f; // sqrt(8 * ln(2))
                    if (mat.fog_fn == SL_FOG_EXP && startz <= 0.01f) {
                        fog.exp = true;
                        fog.density = kExp8 / clamped_end;
                    } else if (mat.fog_fn == SL_FOG_EXP2 && startz <= 0.01f) {
                        fog.exp2 = true;
                        fog.density = kSqrtExp8 / clamped_end;
                    } else if (mat.fog_fn == SL_FOG_EXP) {
                        fog.start = clamped_start;
                        fog.end = clamped_start + std::max(1e-3f, span * 0.40f);
                    } else if (mat.fog_fn == SL_FOG_EXP2) {
                        fog.start = clamped_start;
                        fog.end = clamped_start + std::max(1e-3f, span * 0.62f);
                    } else if (mat.fog_fn == SL_FOG_REVEXP) {
                        fog.start = clamped_start + span * 0.60f;
                        fog.end = std::max(fog.start + 1e-3f, clamped_end);
                    } else if (mat.fog_fn == SL_FOG_REVEXP2) {
                        fog.start = clamped_start + span * 0.38f;
                        fog.end = std::max(fog.start + 1e-3f, clamped_end);
                    } else {
                        fog.start = clamped_start;
                        fog.end = clamped_end;
                    }
                    fog.color[0] = static_cast<float>(cp.fog_color[0]) / 255.0f;
                    fog.color[1] = static_cast<float>(cp.fog_color[1]) / 255.0f;
                    fog.color[2] = static_cast<float>(cp.fog_color[2]) / 255.0f;
                    fog.color[3] = 1.0f;
                }
            }
        }
        if (!want && !fog_active_)
            return;
        fog_active_ = want;
        driver_->set_fog(fog);
    }

    // Configures GX channel lighting in eye space. Returns true when lighting is active for this draw (either via
    // GL_LIGHTING or, when out_cpu_lighting is non-null, via FixedSink's CPU vertex lighting evaluator); when a lit
    // draw has no active lights (or no normals), returns false and leaves `ambient_rgb_fallback` set so the caller can
    // fold ambient directly into color without lighting overhead.
    bool configure_draw_lighting(const LoweredMaterial& mat, const sl_resolved_frame& frame, const sl_view_desc& vd,
                                 const sl_draw_desc& dd, bool mesh_has_normals, bool need_normalize,
                                 uint32_t reg_mat_rgba, gpu::FixedColorMaterial color_mat,
                                 uint32_t& ambient_rgb_fallback, gpu::FixedLightingState* out_cpu_lighting) {
        ambient_rgb_fallback = 0xFFFFFFFFu;
        if (!mat.lit) {
            if (lighting_active_) {
                gpu::FixedLightingState off{};
                driver_->set_lighting(off);
                lighting_active_ = false;
            }
            return false;
        }

        gpu::FixedLightingState local_ls{};
        gpu::FixedLightingState& ls = out_cpu_lighting ? *out_cpu_lighting : local_ls;
        uint32_t active_lights = 0;
        if (mesh_has_normals && dd.light_count > 0 && dd.lights != nullptr) {
            const uint32_t count = std::min<uint32_t>(dd.light_count, 8u);
            for (uint32_t i = 0; i < count; ++i) {
                if (((mat.light_mask >> i) & 1u) == 0u)
                    continue;
                const uint32_t lnum = sl_frame_number(dd.lights[i].id);
                if (!lnum || lnum > frame.light_count)
                    continue;
                const sl_light_desc& ld = frame.lights[lnum - 1];
                const uint32_t xnum = sl_frame_number(ld.xform.id);
                if (!xnum || xnum > frame.xform_count)
                    continue;
                const sl_mat34& xm = frame.xforms[xnum - 1];
                const float world_pos[3] = {xm.m[0][3], xm.m[1][3], xm.m[2][3]};
                float eye_pos[3];
                transform_point(vd.camera.view, world_pos, eye_pos);

                gpu::FixedLight& fl = ls.lights[active_lights];
                fl.enabled = true;
                for (int c = 0; c < 4; ++c)
                    fl.diffuse[c] = static_cast<float>(ld.color[c]) / 255.0f;

                if (mat.light_attn == SL_ATTENUATION_NONE) {
                    const float len2 = eye_pos[0] * eye_pos[0] + eye_pos[1] * eye_pos[1] + eye_pos[2] * eye_pos[2];
                    if (len2 > 25000000.0f) {
                        // GX distant directional light (e.g. pos = -dir * 1e4..1e6 with AF_NONE): convert to an
                        // infinite directional light (w=0) for numerical precision and faster software T&L.
                        const float inv = 1.0f / std::sqrt(len2);
                        fl.positional = false;
                        fl.position[0] = eye_pos[0] * inv;
                        fl.position[1] = eye_pos[1] * inv;
                        fl.position[2] = eye_pos[2] * inv;
                        fl.position[3] = 0.0f;
                    } else {
                        fl.positional = true;
                        fl.position[0] = eye_pos[0];
                        fl.position[1] = eye_pos[1];
                        fl.position[2] = eye_pos[2];
                        fl.position[3] = 1.0f;
                        fl.constant_att = 1.0f;
                        fl.linear_att = 0.0f;
                        fl.quad_att = 0.0f;
                    }
                } else {
                    fl.positional = true;
                    fl.position[0] = eye_pos[0];
                    fl.position[1] = eye_pos[1];
                    fl.position[2] = eye_pos[2];
                    fl.position[3] = 1.0f;
                    const float k0 = std::max(0.0f, ld.distance_attenuation[0]);
                    const float k1 = std::max(0.0f, ld.distance_attenuation[1]);
                    const float k2 = std::max(0.0f, ld.distance_attenuation[2]);
                    if (k0 + k1 + k2 <= 1e-7f) {
                        fl.constant_att = 1.0f;
                        fl.linear_att = 0.0f;
                        fl.quad_att = 0.0f;
                    } else {
                        fl.constant_att = k0;
                        fl.linear_att = k1;
                        fl.quad_att = k2;
                    }
                }
                ++active_lights;
            }
        }

        if (active_lights == 0) {
            if (lighting_active_) {
                gpu::FixedLightingState off{};
                driver_->set_lighting(off);
                lighting_active_ = false;
            }
            // No active lights (or missing normals): GX lighting reduces to material * ambient (RGB only; ALPHA0 is
            // unlit), so fold ambient into the draw tint and skip GL_LIGHTING completely.
            if (mat.amb_rgb_src == SL_CHANNEL_FROM_REGISTER && dd.combiner_params) {
                const uint8_t* amb = dd.combiner_params->ambient[0];
                ambient_rgb_fallback = pack_rgba_u8(amb[0], amb[1], amb[2], 255u);
            }
            return false;
        }

        ls.enabled = true;
        ls.normalize = need_normalize;
        ls.color_material = color_mat;
        ls.light_count = active_lights;
        ls.material_diffuse[0] = static_cast<float>(reg_mat_rgba & 0xFFu) / 255.0f;
        ls.material_diffuse[1] = static_cast<float>((reg_mat_rgba >> 8) & 0xFFu) / 255.0f;
        ls.material_diffuse[2] = static_cast<float>((reg_mat_rgba >> 16) & 0xFFu) / 255.0f;
        ls.material_diffuse[3] = static_cast<float>((reg_mat_rgba >> 24) & 0xFFu) / 255.0f;
        if (color_mat == gpu::FixedColorMaterial::emission) {
            ls.ambient[0] = ls.ambient[1] = ls.ambient[2] = 0.0f;
            ls.ambient[3] = 1.0f;
        } else if (dd.combiner_params) {
            for (int c = 0; c < 4; ++c)
                ls.ambient[c] = static_cast<float>(dd.combiner_params->ambient[0][c]) / 255.0f;
        } else {
            ls.ambient[0] = ls.ambient[1] = ls.ambient[2] = 0.0f;
            ls.ambient[3] = 1.0f;
        }
        if (out_cpu_lighting) {
            if (lighting_active_) {
                gpu::FixedLightingState off{};
                driver_->set_lighting(off);
                lighting_active_ = false;
            }
            return true;
        }
        lighting_active_ = true;
        driver_->set_lighting(ls);
        return true;
    }

    static uint64_t hash_dynamic_key(const sl_draw_desc& dd, uint32_t draw_tint, bool need_skin, uint32_t v_start,
                                     uint32_t v_count) {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(dd.mesh.id);
        mix(draw_tint);
        mix((uint64_t{v_start} << 32) | v_count);
        if (need_skin) {
            mix(dd.xform_count);
            for (uint32_t i = 0; i < dd.xform_count; ++i)
                mix(dd.xforms[i].id);
        }
        mix(dd.morph_weight_count);
        for (uint32_t i = 0; i < dd.morph_weight_count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &dd.morph_weights[i], 4);
            mix(bits);
        }
        return h;
    }

    bool is_nxf_ortho(const sl_mat34* nxf_base, uint32_t xnum) {
        const uint32_t idx = xnum - 1u;
        if (idx < xform_ortho_cache_.size()) {
            uint8_t& c = xform_ortho_cache_[idx];
            if (c != 0u)
                return c == 2u;
            const bool o = mat34_is_orthonormal(nxf_base[idx]);
            c = o ? 2u : 1u;
            return o;
        }
        return mat34_is_orthonormal(nxf_base[idx]);
    }

    // Evaluates CPU morphing + linear-blend skinning (joints/weights or terms) + draw color tint into scratch buffers
    // over vertex range [v_start, v_start + v_count).
    bool build_dynamic_vertices(const MeshEntry& m, const sl_resolved_frame& frame, const sl_draw_desc& dd,
                                uint32_t draw_tint, bool allow_skin, bool need_normals, uint32_t v_start,
                                uint32_t v_count, const gpu::FixedVertex*& out_verts, const float*& out_normals) {
        if (v_count == 0 || v_start + v_count > m.vertex_count) {
            v_start = 0;
            v_count = m.vertex_count;
        }
        const bool need_skin =
            allow_skin && (m.has_joints || m.has_terms) && dd.xform_count > 0 && dd.xforms != nullptr;
        const size_t morph_stride = (m.has_terms && need_skin) ? m.terms.size() : size_t{m.vertex_count};
        const ActiveMorphSetup ms = prepare_active_morphs(m.morph_target_count, dd.morph_weights, dd.morph_weight_count,
                                                          m.morph_pos_scale, morph_stride);
        const bool need_morph = ms.active_morphs > 0;
        const bool need_tint = draw_tint != 0xFFFFFFFFu;

        if (!need_morph && !need_skin && !need_tint) {
            out_verts = m.packed.data() + v_start;
#if defined(SL_PLATFORM_DREAMCAST)
            out_normals = nullptr;
#else
            out_normals = (need_normals && m.has_normals) ? (m.normals.data() + size_t{v_start} * 3u) : nullptr;
#endif
            return true;
        }
        const bool want_nrm = need_normals && (need_morph || need_skin) && (m.has_normals || m.has_terms);
        const uint32_t eff_xf_count = need_skin ? dd.xform_count : 0u;
        const uint64_t key = hash_dynamic_key(dd, draw_tint, need_skin, v_start, v_count);
        for (uint32_t ci = 0; ci < dyn_cache_count_; ++ci) {
            const DynCacheEntry& ce = dyn_cache_[ci];
            if (ce.key == key && ce.mesh_id == dd.mesh.id && ce.tint == draw_tint && ce.xform_count == eff_xf_count &&
                ce.morph_count == dd.morph_weight_count && ce.vert_start == v_start && ce.vert_count == v_count &&
                (!want_nrm || ce.has_nrm) && ce.vert_off + v_count <= vert_scratch_.size()) {
                out_verts = vert_scratch_.data() + ce.vert_off;
#if defined(SL_PLATFORM_DREAMCAST)
                out_normals = want_nrm ? (nrm_scratch_.data() + ce.nrm_off) : nullptr;
#else
                out_normals =
                    want_nrm ? (nrm_scratch_.data() + ce.nrm_off)
                             : ((need_normals && m.has_normals) ? (m.normals.data() + size_t{v_start} * 3u) : nullptr);
#endif
                return true;
            }
        }
        const uint32_t max_arena_verts = driver_->caps().compact_scratch ? 2048u : 65536u;
        const size_t nrm_need = want_nrm ? size_t{v_count} * 3u : 0u;
        if (dyn_cache_count_ >= kDynCacheSlots ||
            (dyn_arena_verts_ > 0 && dyn_arena_verts_ + v_count > max_arena_verts)) {
            dyn_cache_count_ = 0;
            dyn_arena_verts_ = 0;
            dyn_arena_nrms_ = 0;
        }
        const uint32_t vert_off = dyn_arena_verts_;
        const size_t nrm_off = dyn_arena_nrms_;
        const uint32_t new_vert_total = vert_off + v_count;
        const size_t new_nrm_total = nrm_off + nrm_need;
        if (vert_scratch_.size() < new_vert_total) {
            if (!vert_scratch_.resize_uninitialized(new_vert_total))
                return false;
        }
        if (want_nrm && nrm_scratch_.size() < new_nrm_total) {
            if (!nrm_scratch_.resize_uninitialized(new_nrm_total))
                return false;
        }

        auto record_cache = [&](bool has_nrm) {
            DynCacheEntry& ce = dyn_cache_[dyn_cache_count_++];
            ce.key = key;
            ce.mesh_id = dd.mesh.id;
            ce.tint = draw_tint;
            ce.xform_count = eff_xf_count;
            ce.morph_count = dd.morph_weight_count;
            ce.vert_start = v_start;
            ce.vert_count = v_count;
            ce.vert_off = vert_off;
            ce.nrm_off = nrm_off;
            ce.has_nrm = has_nrm;
            dyn_arena_verts_ = new_vert_total;
            dyn_arena_nrms_ = new_nrm_total;
        };

        if (!need_morph && !need_skin) {
            const gpu::FixedVertex* src = m.packed.data() + v_start;
            gpu::FixedVertex* dst = vert_scratch_.data() + vert_off;
            for (uint32_t li = 0; li < v_count; ++li) {
                gpu::FixedVertex fv = src[li];
                fv.color = modulate_rgba8(fv.color, draw_tint);
                dst[li] = fv;
            }
            record_cache(false);
            out_verts = dst;
#if defined(SL_PLATFORM_DREAMCAST)
            out_normals = nullptr;
#else
            out_normals = (need_normals && m.has_normals) ? (m.normals.data() + size_t{v_start} * 3u) : nullptr;
#endif
            return true;
        }

        // Pre-resolve bone matrix pointers and orthonormality once per draw instead of per vertex/term.
        static constexpr uint32_t kFastJoints = 64u;
        const sl_mat34* fast_xf[kFastJoints];
        const sl_mat34* fast_nxf[kFastJoints];
        bool fast_nxf_ortho[kFastJoints];
        const uint32_t resolved_joints = need_skin ? std::min(dd.xform_count, kFastJoints) : 0u;
        const sl_mat34* const nxf_base = frame.normal_xforms ? frame.normal_xforms : frame.xforms;
        for (uint32_t j = 0; j < resolved_joints; ++j) {
            const uint32_t xnum = sl_frame_number(dd.xforms[j].id);
            if (xnum && xnum <= frame.xform_count) {
                fast_xf[j] = &frame.xforms[xnum - 1];
                fast_nxf[j] = &nxf_base[xnum - 1];
                fast_nxf_ortho[j] = want_nrm ? is_nxf_ortho(nxf_base, xnum) : true;
            } else {
                fast_xf[j] = nullptr;
                fast_nxf[j] = nullptr;
                fast_nxf_ortho[j] = false;
            }
        }
        auto get_joint = [&](uint32_t joint, const sl_mat34*& out_xf, const sl_mat34*& out_nxf,
                             bool& out_ortho) -> bool {
            if (joint < resolved_joints) {
                out_xf = fast_xf[joint];
                out_nxf = fast_nxf[joint];
                out_ortho = fast_nxf_ortho[joint];
                return out_xf != nullptr;
            }
            if (joint >= dd.xform_count)
                return false;
            const uint32_t xnum = sl_frame_number(dd.xforms[joint].id);
            if (!xnum || xnum > frame.xform_count)
                return false;
            out_xf = &frame.xforms[xnum - 1];
            out_nxf = &nxf_base[xnum - 1];
            out_ortho = false;
            return true;
        };

        const gpu::FixedVertex* const src_packed = m.packed.data();
        gpu::FixedVertex* const dst_verts = vert_scratch_.data() + vert_off;
        float* const dst_nrms = want_nrm ? (nrm_scratch_.data() + nrm_off) : nullptr;
        const bool norm_morph = (m.morph_flags & SL_MESH_MORPH_NORMALIZE) != 0;

        if (m.has_terms && need_skin) {
            const size_t term_count = m.terms.size();
            const MeshTermEntry* const terms = m.terms.data();
            const uint32_t* const tstarts = m.term_starts.data();
            const size_t tstarts_sz = m.term_starts.size();
            const MeshMorphPosScalar* const mpos = m.morph_positions.data();
            const size_t mpos_sz = m.morph_positions.size();
            const float mpos_scale = m.morph_pos_scale;
            const MeshMorphNrmScalar* const mnrm = m.morph_normals.data();
            const size_t mnrm_sz = m.morph_normals.size();
            const bool do_morph_nrm = want_nrm && m.has_morph_normals && mnrm_sz > 0;
            for (uint32_t li = 0; li < v_count; ++li) {
                const uint32_t vi = v_start + li;
                gpu::FixedVertex fv = src_packed[vi];
                const uint32_t ts = vi < tstarts_sz ? tstarts[vi] : 0u;
                const uint32_t te = vi + 1 < tstarts_sz ? tstarts[vi + 1] : ts;
                if (te == ts + 1u && ts < term_count) {
                    // Fast path for single-bone vertices (~80% of character mesh vertices, with or without morphing).
                    const MeshTermEntry& term = terms[ts];
                    const sl_mat34* xf = nullptr;
                    const sl_mat34* nxf = nullptr;
                    bool nxf_ortho = false;
                    if (term.weight != 0.0f && get_joint(term.joint, xf, nxf, nxf_ortho)) {
                        float tp[3] = {term.position[0], term.position[1], term.position[2]};
                        float tn[3];
                        if (want_nrm)
                            unpack_term_normal(term, tn);
                        bool n_moved = false;
                        if (need_morph) {
                            const uint32_t mloop = ms.overflow_morphs ? ms.target_count : ms.active_morphs;
                            for (uint32_t mi = 0; mi < mloop; ++mi) {
                                const float w = ms.overflow_morphs ? dd.morph_weights[mi] : ms.active_mw[mi];
                                if (ms.overflow_morphs && w == 0.0f)
                                    continue;
                                const size_t base = ms.overflow_morphs ? (size_t{mi} * term_count + ts) * 3u
                                                                       : (ms.active_m_off[mi] + size_t{ts} * 3u);
                                const float ws = ms.overflow_morphs ? (w * mpos_scale) : ms.active_mw_pos[mi];
                                if (base + 2 < mpos_sz) {
                                    tp[0] += ws * static_cast<float>(mpos[base + 0]);
                                    tp[1] += ws * static_cast<float>(mpos[base + 1]);
                                    tp[2] += ws * static_cast<float>(mpos[base + 2]);
                                }
                                if (do_morph_nrm && base + 2 < mnrm_sz) {
                                    const auto rdx = mnrm[base + 0];
                                    const auto rdy = mnrm[base + 1];
                                    const auto rdz = mnrm[base + 2];
                                    if (rdx != 0 || rdy != 0 || rdz != 0) {
                                        const float wn =
                                            ms.overflow_morphs ? (w * kMorphNrmScale) : ms.active_mw_nrm[mi];
                                        tn[0] += wn * static_cast<float>(rdx);
                                        tn[1] += wn * static_cast<float>(rdy);
                                        tn[2] += wn * static_cast<float>(rdz);
                                        n_moved = true;
                                    }
                                }
                            }
                            if (n_moved && norm_morph) {
                                const float len2 = tn[0] * tn[0] + tn[1] * tn[1] + tn[2] * tn[2];
                                if (len2 > 1e-12f) {
                                    const float inv = fast_inv_sqrt(len2);
                                    tn[0] *= inv;
                                    tn[1] *= inv;
                                    tn[2] *= inv;
                                }
                            }
                        }
                        float wp[3];
                        transform_point(*xf, tp, wp);
                        if (term.weight == 1.0f) {
                            fv.x = wp[0];
                            fv.y = wp[1];
                            fv.z = wp[2];
                            if (want_nrm) {
                                float* dn = dst_nrms + size_t{li} * 3u;
                                transform_vector(*nxf, tn, dn);
                                if (!nxf_ortho || (n_moved && !norm_morph))
                                    normalize_vec3(dn);
                            }
                        } else {
                            fv.x = term.weight * wp[0];
                            fv.y = term.weight * wp[1];
                            fv.z = term.weight * wp[2];
                            if (want_nrm) {
                                float wn[3];
                                transform_vector(*nxf, tn, wn);
                                float* dn = dst_nrms + size_t{li} * 3u;
                                dn[0] = term.weight * wn[0];
                                dn[1] = term.weight * wn[1];
                                dn[2] = term.weight * wn[2];
                                normalize_vec3(dn);
                            }
                        }
                    } else {
                        fv.x = fv.y = fv.z = 0.0f;
                        if (want_nrm) {
                            float* dn = dst_nrms + size_t{li} * 3u;
                            dn[0] = dn[1] = dn[2] = 0.0f;
                        }
                    }
                    if (need_tint)
                        fv.color = modulate_rgba8(fv.color, draw_tint);
                    dst_verts[li] = fv;
                    continue;
                }
                float px = 0.0f, py = 0.0f, pz = 0.0f;
                float nx = 0.0f, ny = 0.0f, nz = 0.0f;
                for (uint32_t ti = ts; ti < te && ti < term_count; ++ti) {
                    const MeshTermEntry& term = terms[ti];
                    const sl_mat34* xf = nullptr;
                    const sl_mat34* nxf = nullptr;
                    bool nxf_ortho = false;
                    if (term.weight == 0.0f || !get_joint(term.joint, xf, nxf, nxf_ortho))
                        continue;
                    float tp[3] = {term.position[0], term.position[1], term.position[2]};
                    float tn[3];
                    if (want_nrm)
                        unpack_term_normal(term, tn);
                    if (need_morph) {
                        bool n_moved = false;
                        const uint32_t mloop = ms.overflow_morphs ? ms.target_count : ms.active_morphs;
                        for (uint32_t mi = 0; mi < mloop; ++mi) {
                            const float w = ms.overflow_morphs ? dd.morph_weights[mi] : ms.active_mw[mi];
                            if (ms.overflow_morphs && w == 0.0f)
                                continue;
                            const size_t base = ms.overflow_morphs ? (size_t{mi} * term_count + ti) * 3u
                                                                   : (ms.active_m_off[mi] + size_t{ti} * 3u);
                            const float ws = ms.overflow_morphs ? (w * mpos_scale) : ms.active_mw_pos[mi];
                            if (base + 2 < mpos_sz) {
                                tp[0] += ws * static_cast<float>(mpos[base + 0]);
                                tp[1] += ws * static_cast<float>(mpos[base + 1]);
                                tp[2] += ws * static_cast<float>(mpos[base + 2]);
                            }
                            if (do_morph_nrm && base + 2 < mnrm_sz) {
                                const auto rdx = mnrm[base + 0];
                                const auto rdy = mnrm[base + 1];
                                const auto rdz = mnrm[base + 2];
                                if (rdx != 0 || rdy != 0 || rdz != 0) {
                                    const float wn = ms.overflow_morphs ? (w * kMorphNrmScale) : ms.active_mw_nrm[mi];
                                    tn[0] += wn * static_cast<float>(rdx);
                                    tn[1] += wn * static_cast<float>(rdy);
                                    tn[2] += wn * static_cast<float>(rdz);
                                    n_moved = true;
                                }
                            }
                        }
                        if (n_moved && norm_morph) {
                            const float len2 = tn[0] * tn[0] + tn[1] * tn[1] + tn[2] * tn[2];
                            if (len2 > 1e-12f) {
                                const float inv = fast_inv_sqrt(len2);
                                tn[0] *= inv;
                                tn[1] *= inv;
                                tn[2] *= inv;
                            }
                        }
                    }
                    float wp[3];
                    transform_point(*xf, tp, wp);
                    px += term.weight * wp[0];
                    py += term.weight * wp[1];
                    pz += term.weight * wp[2];
                    if (want_nrm) {
                        float wn[3];
                        transform_vector(*nxf, tn, wn);
                        nx += term.weight * wn[0];
                        ny += term.weight * wn[1];
                        nz += term.weight * wn[2];
                    }
                }
                fv.x = px;
                fv.y = py;
                fv.z = pz;
                if (need_tint)
                    fv.color = modulate_rgba8(fv.color, draw_tint);
                dst_verts[li] = fv;
                if (want_nrm) {
                    float* dn = dst_nrms + size_t{li} * 3u;
                    dn[0] = nx;
                    dn[1] = ny;
                    dn[2] = nz;
                    normalize_vec3(dn);
                }
            }
        } else {
            const MeshMorphPosScalar* const mpos = m.morph_positions.data();
            const size_t mpos_sz = m.morph_positions.size();
            const float mpos_scale = m.morph_pos_scale;
            const MeshMorphNrmScalar* const mnrm = m.morph_normals.data();
            const size_t mnrm_sz = m.morph_normals.size();
            const bool do_morph_nrm = want_nrm && m.has_normals && m.has_morph_normals && mnrm_sz > 0;
            const MeshNormalScalar* const src_nrms = m.has_normals ? m.normals.data() : nullptr;
            for (uint32_t li = 0; li < v_count; ++li) {
                const uint32_t vi = v_start + li;
                gpu::FixedVertex fv = src_packed[vi];
                float p[3] = {fv.x, fv.y, fv.z};
                float n[3] = {0.0f, 0.0f, 1.0f};
                if (want_nrm && src_nrms)
                    unpack_mesh_normal(src_nrms + size_t{vi} * 3u, n);
                if (need_morph) {
                    bool n_moved = false;
                    const uint32_t mloop = ms.overflow_morphs ? ms.target_count : ms.active_morphs;
                    for (uint32_t mi = 0; mi < mloop; ++mi) {
                        const float w = ms.overflow_morphs ? dd.morph_weights[mi] : ms.active_mw[mi];
                        if (ms.overflow_morphs && w == 0.0f)
                            continue;
                        const size_t base = ms.overflow_morphs ? (size_t{mi} * m.vertex_count + vi) * 3u
                                                               : (ms.active_m_off[mi] + size_t{vi} * 3u);
                        const float ws = ms.overflow_morphs ? (w * mpos_scale) : ms.active_mw_pos[mi];
                        if (base + 2 < mpos_sz) {
                            p[0] += ws * static_cast<float>(mpos[base + 0]);
                            p[1] += ws * static_cast<float>(mpos[base + 1]);
                            p[2] += ws * static_cast<float>(mpos[base + 2]);
                        }
                        if (do_morph_nrm && base + 2 < mnrm_sz) {
                            const auto rdx = mnrm[base + 0];
                            const auto rdy = mnrm[base + 1];
                            const auto rdz = mnrm[base + 2];
                            if (rdx != 0 || rdy != 0 || rdz != 0) {
                                const float wn = ms.overflow_morphs ? (w * kMorphNrmScale) : ms.active_mw_nrm[mi];
                                n[0] += wn * static_cast<float>(rdx);
                                n[1] += wn * static_cast<float>(rdy);
                                n[2] += wn * static_cast<float>(rdz);
                                n_moved = true;
                            }
                        }
                    }
                    if (n_moved && norm_morph) {
                        const float len2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
                        if (len2 > 1e-12f) {
                            const float inv = fast_inv_sqrt(len2);
                            n[0] *= inv;
                            n[1] *= inv;
                            n[2] *= inv;
                        }
                    }
                }
                bool nrm_already_unit = false;
                if (need_skin && m.has_joints) {
                    if (m.weights.empty() && vi < m.joints.size()) {
                        const sl_mat34* xf = nullptr;
                        const sl_mat34* nxf = nullptr;
                        bool nxf_ortho = false;
                        if (get_joint(m.joints[vi], xf, nxf, nxf_ortho)) {
                            float wp[3];
                            transform_point(*xf, p, wp);
                            p[0] = wp[0];
                            p[1] = wp[1];
                            p[2] = wp[2];
                            if (want_nrm) {
                                float wn[3];
                                transform_vector(*nxf, n, wn);
                                n[0] = wn[0];
                                n[1] = wn[1];
                                n[2] = wn[2];
                                nrm_already_unit = nxf_ortho && !need_morph;
                            }
                        } else {
                            p[0] = p[1] = p[2] = 0.0f;
                            n[0] = n[1] = n[2] = 0.0f;
                        }
                    } else if (size_t{vi} * 4u + 3 < m.joints.size()) {
                        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                        float snx = 0.0f, sny = 0.0f, snz = 0.0f;
                        for (uint32_t k = 0; k < 4; ++k) {
                            const float w = m.weights[size_t{vi} * 4u + k];
                            if (w == 0.0f)
                                continue;
                            const sl_mat34* xf = nullptr;
                            const sl_mat34* nxf = nullptr;
                            bool nxf_ortho = false;
                            if (!get_joint(m.joints[size_t{vi} * 4u + k], xf, nxf, nxf_ortho))
                                continue;
                            float wp[3];
                            transform_point(*xf, p, wp);
                            sx += w * wp[0];
                            sy += w * wp[1];
                            sz += w * wp[2];
                            if (want_nrm) {
                                float wn[3];
                                transform_vector(*nxf, n, wn);
                                snx += w * wn[0];
                                sny += w * wn[1];
                                snz += w * wn[2];
                            }
                        }
                        p[0] = sx;
                        p[1] = sy;
                        p[2] = sz;
                        n[0] = snx;
                        n[1] = sny;
                        n[2] = snz;
                    }
                }
                fv.x = p[0];
                fv.y = p[1];
                fv.z = p[2];
                if (need_tint)
                    fv.color = modulate_rgba8(fv.color, draw_tint);
                dst_verts[li] = fv;
                if (want_nrm) {
                    float* dn = dst_nrms + size_t{li} * 3u;
                    dn[0] = n[0];
                    dn[1] = n[1];
                    dn[2] = n[2];
                    if (!nrm_already_unit)
                        normalize_vec3(dn);
                }
            }
        }
        record_cache(want_nrm);
        out_verts = dst_verts;
        out_normals = want_nrm ? dst_nrms : nullptr;
        return true;
    }

    void execute_view_copies(const sl_resolved_frame& frame, uint32_t view_idx, uint32_t fb_w, uint32_t fb_h,
                             float scale_x, float scale_y) {
        const uint32_t view_num = view_idx + 1u;
        for (uint32_t ci = 0; ci < frame.copy_count; ++ci) {
            const sl_copy_desc& copy = frame.copies[ci];
            if (sl_frame_number(copy.view.id) != view_num)
                continue;

            const int32_t lx = copy.source.width > 0 ? copy.source.x : 0;
            const int32_t ly = copy.source.width > 0 ? copy.source.y : 0;
            const uint32_t lw = copy.source.width > 0 ? copy.source.width : logical_width_;
            const uint32_t lh = copy.source.height > 0 ? copy.source.height : logical_height_;
            const int32_t px = std::clamp<int32_t>(static_cast<int32_t>(std::lround(static_cast<float>(lx) * scale_x)),
                                                   0, static_cast<int32_t>(fb_w));
            const int32_t py = std::clamp<int32_t>(static_cast<int32_t>(std::lround(static_cast<float>(ly) * scale_y)),
                                                   0, static_cast<int32_t>(fb_h));
            const uint32_t pw = std::min<uint32_t>(
                std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<float>(lw) * scale_x))),
                fb_w > static_cast<uint32_t>(px) ? fb_w - static_cast<uint32_t>(px) : 0u);
            const uint32_t ph = std::min<uint32_t>(
                std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<float>(lh) * scale_y))),
                fb_h > static_cast<uint32_t>(py) ? fb_h - static_cast<uint32_t>(py) : 0u);

            if (driver_->caps().has_framebuffer_copy && pw > 0 && ph > 0 && copy.texture.id != 0 &&
                (copy.flags & SL_COPY_FLAG_DEPTH) == 0) {
                const uint32_t tidx = handle_index(copy.texture.id);
                if (tidx < textures_.size() && textures_[tidx].handle) {
                    TextureSlot& slot = textures_[tidx];
                    const bool half = (copy.flags & SL_COPY_FLAG_HALF) != 0;
                    const uint32_t out_w = std::min(slot.width, std::max<uint32_t>(1u, half ? lw / 2u : lw));
                    const uint32_t out_h = std::min(slot.height, std::max<uint32_t>(1u, half ? lh / 2u : lh));
                    if (copy_rgba_scratch_.resize_uninitialized(size_t{pw} * ph * 4u) &&
                        copy_out_scratch_.resize_uninitialized(size_t{out_w} * out_h * 4u) &&
                        driver_->read_framebuffer_rect(px, py, pw, ph, copy_rgba_scratch_.data())) {
                        const float gamma_rcp =
                            (copy.gamma > 0.0f && std::isfinite(copy.gamma)) ? (1.0f / copy.gamma) : 1.0f;
                        const uint8_t* src = copy_rgba_scratch_.data();
                        uint8_t* dst = copy_out_scratch_.data();
                        const bool exact_1to1 = !half && pw == out_w && ph == out_h;
                        const bool exact_half = half && pw == out_w * 2u && ph == out_h * 2u;
                        for (uint32_t y = 0; y < out_h; ++y) {
                            for (uint32_t x = 0; x < out_w; ++x) {
                                uint32_t r = 0, g = 0, b = 0, a = 0;
                                if (exact_1to1) {
                                    const uint8_t* p = src + (size_t{y} * pw + x) * 4u;
                                    r = p[0];
                                    g = p[1];
                                    b = p[2];
                                    a = p[3];
                                } else if (exact_half) {
                                    const uint8_t* p00 = src + (size_t{y * 2u} * pw + x * 2u) * 4u;
                                    const uint8_t* p10 = p00 + 4u;
                                    const uint8_t* p01 = p00 + size_t{pw} * 4u;
                                    const uint8_t* p11 = p01 + 4u;
                                    r = (p00[0] + p10[0] + p01[0] + p11[0]) >> 2;
                                    g = (p00[1] + p10[1] + p01[1] + p11[1]) >> 2;
                                    b = (p00[2] + p10[2] + p01[2] + p11[2]) >> 2;
                                    a = (p00[3] + p10[3] + p01[3] + p11[3]) >> 2;
                                } else {
                                    const uint32_t sx = std::min(pw - 1u, (x * pw) / out_w);
                                    const uint32_t sy = std::min(ph - 1u, (y * ph) / out_h);
                                    const uint8_t* p = src + (size_t{sy} * pw + sx) * 4u;
                                    r = p[0];
                                    g = p[1];
                                    b = p[2];
                                    a = p[3];
                                }
                                convert_copy_pixel(static_cast<uint8_t>(r), static_cast<uint8_t>(g),
                                                   static_cast<uint8_t>(b), static_cast<uint8_t>(a), copy.format,
                                                   copy.flags, gamma_rcp, dst + (size_t{y} * out_w + x) * 4u);
                            }
                        }
                        if (slot.format == gpu::FixedTexFormat::rgba8) {
                            driver_->update_texture(slot.handle, 0, 0, out_w, out_h, slot.format, dst);
                        } else if (slot.format == gpu::FixedTexFormat::rgba4444) {
                            const size_t n = size_t{out_w} * out_h;
                            if (tex_16_scratch_.resize_uninitialized(n)) {
                                uint16_t* d16 = tex_16_scratch_.data();
                                for (size_t i = 0; i < n; ++i) {
                                    const uint8_t* p = dst + i * 4u;
                                    d16[i] = static_cast<uint16_t>(((p[0] >> 4) << 12) | ((p[1] >> 4) << 8) |
                                                                   ((p[2] >> 4) << 4) | (p[3] >> 4));
                                }
                                driver_->update_texture(slot.handle, 0, 0, out_w, out_h, slot.format, d16);
                            }
                        }
                        slot.copy_written = true;
                    }
                }
            }

            const bool clear_col = (copy.flags & SL_COPY_FLAG_CLEAR_COLOR) != 0;
            const bool clear_dep = (copy.flags & SL_COPY_FLAG_CLEAR_DEPTH) != 0;
            if ((clear_col || clear_dep) && pw > 0 && ph > 0) {
                const int32_t sy_gl = static_cast<int32_t>(fb_h) - (py + static_cast<int32_t>(ph));
                if (driver_->caps().has_scissor)
                    driver_->set_scissor(true, px, std::max<int32_t>(0, sy_gl), static_cast<int32_t>(pw),
                                         static_cast<int32_t>(ph));
                const float cc[4] = {copy.clear_color.x, copy.clear_color.y, copy.clear_color.z, copy.clear_color.w};
                const float cd = std::isfinite(copy.clear_depth) ? std::clamp(copy.clear_depth, 0.0f, 1.0f) : 1.0f;
                driver_->clear(clear_col, cc, clear_dep, cd);
            }
        }
    }

    void draw_one(const sl_resolved_frame& frame, const Frame& current, const sl_view_desc& vd, bool is_layer,
                  const sl_draw_desc& dd, bool promote_translucent) {
        (void)current;
        const uint32_t midx = handle_index(dd.material.id);
        if (midx >= materials_.size() || !materials_[midx].alive)
            return;
        const LoweredMaterial& mat = materials_[midx];

        // Resolve mesh: either a persistent mesh or a per-frame mesh (handle_generation == 0).
        const bool is_frame_mesh = handle_generation(dd.mesh.id) == 0 && dd.mesh.id > 0;
        const MeshEntry* mesh = nullptr;
        if (is_frame_mesh) {
            const uint32_t fm_idx = dd.mesh.id - 1;
            if (fm_idx >= frame.frame_mesh_count)
                return;
            const sl_mesh_desc& fmd = frame.frame_meshes[fm_idx];
            if (fmd.primitive == SL_PRIMITIVE_PARTICLES) {
                draw_particles(frame, vd, is_layer, dd, fmd, mat);
                return;
            }
            frame_mesh_tmp_.alive = true;
            frame_mesh_tmp_.vertex_count = fmd.vertex_count;
            frame_mesh_tmp_.vertex_stride = fmd.vertex_stride;
            frame_mesh_tmp_.index_count = fmd.index_count;
            frame_mesh_tmp_.index_format = fmd.index_format;
            frame_mesh_tmp_.primitive = fmd.primitive;
            if (!pack_vertices(static_cast<const uint8_t*>(fmd.vertices), fmd.vertex_count, fmd.vertex_stride,
                               fmd.attributes, fmd.attribute_count, frame_vert_scratch_, frame_nrm_scratch_,
                               frame_mesh_tmp_.has_normals, frame_mesh_tmp_.has_tex0, frame_mesh_tmp_.has_tex1,
                               frame_mesh_tmp_.all_white_colors))
                return;
            mesh = &frame_mesh_tmp_;
        } else {
            const uint32_t idx = handle_index(dd.mesh.id);
            if (idx >= meshes_.size() || !meshes_[idx] || !meshes_[idx]->alive)
                return;
            mesh = meshes_[idx];
        }

        const bool need_morph =
            !is_frame_mesh && mesh->morph_target_count > 0 && dd.morph_weight_count > 0 && dd.morph_weights != nullptr;
        // Single-joint unweighted meshes (or single-xform sections) render directly through the modelview matrix
        // without CPU matrix skinning, even when morph targets are active (M * (p + dp) == M * p_morphed), allowing
        // all sections of a morphed rigid part to share one cached local-space morph evaluation.
        int32_t rigid_joint = -1;
        if (!is_frame_mesh && mesh->has_joints && !mesh->has_terms && mesh->weights.empty() && dd.xform_count > 0 &&
            dd.xforms) {
            if (mesh->single_joint >= 0 && static_cast<uint32_t>(mesh->single_joint) < dd.xform_count)
                rigid_joint = mesh->single_joint;
            else if (dd.xform_count == 1)
                rigid_joint = 0;
        }
        const bool need_skin = !is_frame_mesh && (mesh->has_joints || mesh->has_terms) && dd.xform_count > 0 &&
                               dd.xforms != nullptr && rigid_joint < 0;

        // Modelview matrix: CPU-skinned meshes are transformed into world space, while rigid and single-joint draws
        // multiply view * model directly.
        float mv[16];
        if (!need_skin && dd.xform_count > 0 && dd.xforms) {
            const uint32_t xi = rigid_joint >= 0 ? static_cast<uint32_t>(rigid_joint) : 0u;
            const uint32_t xnum = sl_frame_number(dd.xforms[xi].id);
            if (xnum && xnum <= frame.xform_count)
                mul_view_model_to_gl(vd.camera.view, frame.xforms[xnum - 1], mv);
            else
                mat34_to_gl(vd.camera.view, mv);
        } else {
            mat34_to_gl(vd.camera.view, mv);
        }

        // Conservative eye-space frustum rejection before state setup, lighting, texture binds, or vertex submission.
        if (view_frustum_valid_ && !is_layer && !is_frame_mesh && !need_skin && !need_morph &&
            mesh->bound_radius >= 0.0f && mat.depth_offset == 0.0f) {
            const float bx = mesh->bound_center[0];
            const float by = mesh->bound_center[1];
            const float bz = mesh->bound_center[2];
            const float ex = mv[0] * bx + mv[4] * by + mv[8] * bz + mv[12];
            const float ey = mv[1] * bx + mv[5] * by + mv[9] * bz + mv[13];
            const float ez = mv[2] * bx + mv[6] * by + mv[10] * bz + mv[14];
            const float s0 = mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2];
            const float s1 = mv[4] * mv[4] + mv[5] * mv[5] + mv[6] * mv[6];
            const float s2 = mv[8] * mv[8] + mv[9] * mv[9] + mv[10] * mv[10];
            const float smax = std::max(s0, std::max(s1, s2));
            const float scale = (std::fabs(smax - 1.0f) < 1e-3f) ? 1.0f : std::sqrt(smax);
            const float r_eye = mesh->bound_radius * scale * 1.05f + 0.05f;
            for (int pi = 0; pi < 6; ++pi) {
                const float* pl = view_frustum_[pi];
                if (pl[0] * ex + pl[1] * ey + pl[2] * ez + pl[3] < -r_eye)
                    return;
            }
        }

        // Raster state.
        gpu::FixedRasterState rs = mat.raster;
        if (is_layer) {
            rs.depth_test = false;
            rs.depth_write = false;
        }
        if (promote_translucent) {
            rs.blend = true;
            if (rs.alpha_test) {
                rs.alpha_test = false;
                rs.src_color = gpu::BlendFactor::src_alpha;
                rs.dst_color = gpu::BlendFactor::one_minus_src_alpha;
                rs.src_alpha = gpu::BlendFactor::src_alpha;
                rs.dst_alpha = gpu::BlendFactor::one_minus_src_alpha;
            } else {
                rs.src_color = gpu::BlendFactor::one;
                rs.dst_color = gpu::BlendFactor::zero;
                rs.src_alpha = gpu::BlendFactor::one;
                rs.dst_alpha = gpu::BlendFactor::zero;
            }
            rs.color_op = gpu::BlendOp::add;
            rs.alpha_op = gpu::BlendOp::add;
        }
        if (mesh->primitive == SL_PRIMITIVE_LINES || mesh->primitive == SL_PRIMITIVE_POINTS)
            rs.cull = gpu::CullMode::none;
        driver_->set_raster_state(rs);

        // Material clip-space depth offset folded into projection row 2 (exact match to GpuSink::offset_depth).
        if (mat.depth_offset != 0.0f) {
            sl_mat44 p = vd.camera.projection;
            for (int c = 0; c < 4; ++c)
                p.m[2][c] += mat.depth_offset * p.m[3][c];
            float off_proj[16];
            projection_to_gl(p, off_proj);
            driver_->set_projection(off_proj);
            proj_offset_active_ = true;
        } else if (proj_offset_active_) {
            driver_->set_projection(view_base_proj_);
            proj_offset_active_ = false;
        }

        driver_->set_modelview(mv);

        configure_draw_fog(mat, vd, dd);

        const uint32_t raw_tint = (dd.color.x == 1.0f && dd.color.y == 1.0f && dd.color.z == 1.0f && dd.color.w == 1.0f)
                                      ? 0xFFFFFFFFu
                                      : pack_rgba_f(dd.color.x, dd.color.y, dd.color.z, dd.color.w);

        bool replace_all_vtx_color = false;
        uint32_t const_replace_color = 0xFFFFFFFFu;
        bool replace_rgb_only = false;
        bool replace_a_only = false;
        uint32_t eff_tint = raw_tint;
        uint32_t reg_override_rgba = 0xFFFFFFFFu;

        bool mv_ortho = view_is_ortho_;
        if (mat.lit && !need_skin && dd.xform_count > 0 && dd.xforms) {
            const uint32_t xi = rigid_joint >= 0 ? static_cast<uint32_t>(rigid_joint) : 0u;
            const uint32_t xnum = sl_frame_number(dd.xforms[xi].id);
            if (xnum > 0 && xnum <= xform_ortho_cache_.size()) {
                uint8_t& cached = xform_ortho_cache_[xnum - 1];
                if (cached == 0)
                    cached = mat34_is_orthonormal(frame.xforms[xnum - 1]) ? 2u : 1u;
                mv_ortho = mv_ortho && (cached == 2u);
            } else {
                mv_ortho = mv_is_orthonormal(mv);
            }
        }
        const bool need_normalize = mat.lit && !mv_ortho;
        const bool use_cpu_lighting = driver_->caps().software_lighting;
        gpu::FixedLightingState& cpu_ls = cpu_ls_;
        bool lit_active = false;
        if (mat.has_channels && dd.combiner_params != nullptr) {
            const uint8_t* m0 = dd.combiner_params->material[0];
            const uint32_t reg_rgba = pack_rgba_u8(m0[0], m0[1], m0[2], m0[3]);
            const uint32_t eff_reg_rgba = modulate_rgba8(reg_rgba, raw_tint);
            const bool rgb_from_reg = mat.mat_rgb_src == SL_CHANNEL_FROM_REGISTER;
            const bool a_from_reg = mat.mat_a_src == SL_CHANNEL_FROM_REGISTER;
            const gpu::FixedColorMaterial color_mat =
                (rgb_from_reg && a_from_reg)
                    ? (mat.amb_rgb_src == SL_CHANNEL_FROM_VERTEX ? gpu::FixedColorMaterial::emission
                                                                 : gpu::FixedColorMaterial::none)
                    : gpu::FixedColorMaterial::ambient_and_diffuse;

            uint32_t amb_fallback = 0xFFFFFFFFu;
            lit_active =
                configure_draw_lighting(mat, frame, vd, dd, mesh->has_normals || mesh->has_terms, need_normalize,
                                        eff_reg_rgba, color_mat, amb_fallback, use_cpu_lighting ? &cpu_ls : nullptr);
            if (!lit_active) {
                if (rgb_from_reg && a_from_reg) {
                    replace_all_vtx_color = true;
                    const_replace_color = modulate_rgba8(eff_reg_rgba, amb_fallback);
                    eff_tint = 0xFFFFFFFFu;
                } else if (rgb_from_reg) {
                    replace_rgb_only = true;
                    reg_override_rgba = modulate_rgba8(eff_reg_rgba, amb_fallback);
                    eff_tint = raw_tint;
                } else if (a_from_reg) {
                    replace_a_only = true;
                    reg_override_rgba = eff_reg_rgba;
                    eff_tint = modulate_rgba8(raw_tint, amb_fallback);
                } else {
                    eff_tint = modulate_rgba8(raw_tint, amb_fallback);
                }
            } else if (color_mat == gpu::FixedColorMaterial::none) {
                // Material carries eff_reg_rgba directly; vertex color array is unused.
                replace_all_vtx_color = true;
                const_replace_color = 0xFFFFFFFFu;
                eff_tint = 0xFFFFFFFFu;
            } else if (color_mat == gpu::FixedColorMaterial::emission) {
                // Vertex colors supply ambient (emissive); modulate by eff_reg_rgba when non-white.
                eff_tint = eff_reg_rgba;
            } else {
                // Color material tracks vertex color for ambient+diffuse.
                if (rgb_from_reg) {
                    replace_rgb_only = true;
                    reg_override_rgba = eff_reg_rgba;
                } else if (a_from_reg) {
                    replace_a_only = true;
                    reg_override_rgba = eff_reg_rgba;
                }
                eff_tint = raw_tint;
            }
        } else {
            uint32_t unused_amb = 0xFFFFFFFFu;
            lit_active = configure_draw_lighting(mat, frame, vd, dd, mesh->has_normals || mesh->has_terms,
                                                 need_normalize, raw_tint, gpu::FixedColorMaterial::ambient_and_diffuse,
                                                 unused_amb, use_cpu_lighting ? &cpu_ls : nullptr);
        }
        const bool cpu_lit = lit_active && use_cpu_lighting;
        const bool gl_lit = lit_active && !use_cpu_lighting;
        CpuLightEval cpu_light{};
        if (cpu_lit)
            cpu_light.prepare(cpu_ls, mv, !need_normalize);

        // Bind texture unit 0 (and unit 1 when stage 1 samples an active texture).
        auto bind_unit = [&](uint32_t unit, bool enable, uint8_t slot_idx, gpu::FixedTexEnv env) -> bool {
            uint32_t tex_h = 0;
            gpu::FixedSamplerState samp{};
            if (enable && slot_idx < dd.texture_count && dd.textures && dd.textures[slot_idx].texture.id) {
                const uint32_t tidx = handle_index(dd.textures[slot_idx].texture.id);
                if (tidx < textures_.size() && textures_[tidx].handle) {
                    // An unwritten copy target is transparent black, so a DECAL post-stage (e.g. shadow map on
                    // hardware without framebuffer copy) is an exact no-op; skip the extra texture pass and texgen.
                    if (unit == 1 && env == gpu::FixedTexEnv::decal && textures_[tidx].copy_target &&
                        !textures_[tidx].copy_written) {
                        driver_->bind_texture(unit, 0, nullptr, env);
                        return false;
                    }
                    tex_h = textures_[tidx].handle;
                    samp.wrap_u = to_gpu_wrap(dd.textures[slot_idx].sampler.wrap_u);
                    samp.wrap_v = to_gpu_wrap(dd.textures[slot_idx].sampler.wrap_v);
                    samp.min_filter = to_gpu_filter(dd.textures[slot_idx].sampler.min_filter);
                    samp.mag_filter = to_gpu_filter(dd.textures[slot_idx].sampler.mag_filter);
                    samp.mipmaps = textures_[tidx].has_mips;
                    stat_tex_binds_.fetch_add(1, std::memory_order_relaxed);
                }
            }
            driver_->bind_texture(unit, tex_h, tex_h ? &samp : nullptr, env);
            return tex_h != 0;
        };
        // Skip draws whose primary texture is an unwritten framebuffer copy target on hardware without framebuffer
        // readback (avoids drawing an opaque blank square for uncaptured portraits/overlays).
        if (!driver_->caps().has_framebuffer_copy && mat.uses_texture0 && mat.tex0_slot < dd.texture_count &&
            dd.textures && dd.textures[mat.tex0_slot].texture.id) {
            const uint32_t tidx0 = handle_index(dd.textures[mat.tex0_slot].texture.id);
            if (tidx0 < textures_.size() && textures_[tidx0].copy_target && !textures_[tidx0].copy_written)
                return;
        }
        const bool stage0_bound = bind_unit(0, mat.uses_texture0, mat.tex0_slot, mat.tex_env);
        bool stage1_bound = false;
        if (driver_->caps().max_texture_units > 1)
            stage1_bound = bind_unit(1, mat.uses_texture1, mat.tex1_slot, mat.tex_env1);

        // Resolve stage 0 and stage 1 coordinate generators (2D UV transforms, normal envmaps, projected shadows).
        auto fetch_tex_xform = [&](uint32_t entry) -> sl_mat34 {
            if (entry < dd.texture_xform_count && dd.texture_xforms) {
                const uint32_t id = sl_frame_number(dd.texture_xforms[entry].id);
                if (id && id <= frame.xform_count)
                    return frame.xforms[id - 1];
            }
            return sl_mat34_identity();
        };
        ResolvedTexgen cpu_tg0{};
        ResolvedTexgen cpu_tg1{};
        bool applied_gpu_tex_mtx = false;
        auto resolve_stage_tg = [&](const LoweredTexgen& ltg, bool bound, uint32_t unit, ResolvedTexgen& out_cpu) {
            if (!bound)
                return;
            if (!ltg.active) {
                if (unit == 0 && dd.texture_xform_count > 0 && dd.texture_xforms) {
                    const sl_mat34 pre = fetch_tex_xform(0);
                    if (!is_identity_tex_xform(pre)) {
                        if (driver_->caps().has_texture_matrix) {
                            float tm[16];
                            tex_xform_to_gl(pre, tm);
                            driver_->set_texture_matrix(tm);
                            tex_mtx_identity_ = false;
                            applied_gpu_tex_mtx = true;
                        } else {
                            out_cpu.active = true;
                            out_cpu.source = SL_TEXGEN_FROM_TEXCOORD0;
                            out_cpu.pre = pre;
                        }
                    }
                }
                return;
            }
            sl_mat34 pre = fetch_tex_xform(ltg.tc);
            const sl_mat34 post = fetch_tex_xform(SL_COMBINER_MAX_TEXGENS + ltg.tc);
            const bool has_post = !is_identity_mat34(post);
            const uint8_t native_src = static_cast<uint8_t>(SL_TEXGEN_FROM_TEXCOORD0 + unit);
            if (ltg.source == SL_TEXGEN_FROM_POSITION || ltg.source == SL_TEXGEN_FROM_NORMAL) {
                // Single-joint rigid meshes skip CPU skinning, so fold the joint's local->world transform into pre.
                if (rigid_joint >= 0 && dd.xforms) {
                    const uint32_t xnum = sl_frame_number(dd.xforms[rigid_joint].id);
                    if (xnum && xnum <= frame.xform_count) {
                        if (ltg.source == SL_TEXGEN_FROM_POSITION) {
                            pre = mul_mat34(pre, frame.xforms[xnum - 1]);
                        } else {
                            const sl_mat34& nm =
                                frame.normal_xforms ? frame.normal_xforms[xnum - 1] : frame.xforms[xnum - 1];
                            pre = mul_mat34_normal(pre, nm);
                        }
                    }
                }
                out_cpu.active = true;
                out_cpu.source = ltg.source;
                out_cpu.projected = ltg.projected;
                out_cpu.abc1 = ltg.abc1;
                out_cpu.normalize = ltg.normalize;
                out_cpu.has_post = has_post;
                out_cpu.pre = pre;
                out_cpu.post = post;
            } else if (ltg.source == native_src && !ltg.projected && !ltg.normalize && !has_post) {
                if (!is_identity_tex_xform(pre)) {
                    if (unit == 0 && driver_->caps().has_texture_matrix) {
                        float tm[16];
                        tex_xform_to_gl(pre, tm);
                        driver_->set_texture_matrix(tm);
                        tex_mtx_identity_ = false;
                        applied_gpu_tex_mtx = true;
                    } else {
                        out_cpu.active = true;
                        out_cpu.source = ltg.source;
                        out_cpu.pre = pre;
                    }
                }
            } else {
                out_cpu.active = true;
                out_cpu.source = ltg.source;
                out_cpu.projected = ltg.projected;
                out_cpu.abc1 = ltg.abc1;
                out_cpu.normalize = ltg.normalize;
                out_cpu.has_post = has_post;
                out_cpu.pre = pre;
                out_cpu.post = post;
            }
        };
        resolve_stage_tg(mat.tg0, stage0_bound, 0, cpu_tg0);
        resolve_stage_tg(mat.tg1, stage1_bound, 1, cpu_tg1);
        if (!applied_gpu_tex_mtx && !tex_mtx_identity_) {
            static constexpr float ident[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            driver_->set_texture_matrix(ident);
            tex_mtx_identity_ = true;
        }

        const gpu::Primitive prim = to_gpu_primitive(mesh->primitive);
        const uint32_t total = mesh->index_format == SL_INDEX_NONE ? mesh->vertex_count : mesh->index_count;
        const uint32_t first = dd.range.first;
        const uint32_t count = dd.range.count ? dd.range.count : (first < total ? total - first : 0u);
        if (!count || first + count > total)
            return;

        auto apply_channel_override = [&](uint32_t vcol) -> uint32_t {
            if (replace_all_vtx_color)
                return const_replace_color;
            uint32_t c = modulate_rgba8(vcol, eff_tint);
            if (replace_rgb_only)
                c = (c & 0xFF000000u) | (reg_override_rgba & 0x00FFFFFFu);
            else if (replace_a_only)
                c = (c & 0x00FFFFFFu) | (reg_override_rgba & 0xFF000000u);
            return c;
        };
        auto apply_cpu_uv = [&](gpu::FixedVertex& fv, const float* nrm) {
            float nu0 = fv.u, nv0 = fv.v;
#if !defined(SL_PLATFORM_DREAMCAST)
            float nu1 = fv.u1, nv1 = fv.v1;
#endif
            if (cpu_tg0.active)
                eval_texgen_uv(cpu_tg0, fv, nrm, nu0, nv0);
#if !defined(SL_PLATFORM_DREAMCAST)
            if (cpu_tg1.active)
                eval_texgen_uv(cpu_tg1, fv, nrm, nu1, nv1);
#endif
            fv.u = nu0;
            fv.v = nv0;
#if !defined(SL_PLATFORM_DREAMCAST)
            fv.u1 = nu1;
            fv.v1 = nv1;
#endif
        };
        const bool need_channel_mix = replace_rgb_only || replace_a_only;
        const bool need_cpu_uv = cpu_tg0.active || cpu_tg1.active;
        const bool need_normals = lit_active || (cpu_tg0.active && cpu_tg0.source == SL_TEXGEN_FROM_NORMAL) ||
                                  (cpu_tg1.active && cpu_tg1.source == SL_TEXGEN_FROM_NORMAL);

        const gpu::FixedVertex* verts = nullptr;
        const float* normals = nullptr;
        uint32_t draw_first = first;
        uint32_t draw_vert_count = mesh->vertex_count;
        bool use_rebased_u16 = false;
        bool already_drawn = false;
        uint32_t emitted_draw_calls = 0;

        // Bounded staging limits (~32 KiB vertices + 8 KiB indices) so sparse multi-thousand-vertex shared buffers
        // never allocate huge scratch spans or OOM-drop characters/stage geometry on 16 MB consoles.
        static constexpr uint32_t kMaxStageVerts = 1020u;
        static constexpr uint32_t kMaxStageIndices = 4096u;
        const bool fast_cpu_lit = cpu_lit && cpu_light.is_fast_dir_ortho();
        const bool cpu_lit_no_color_mat = cpu_lit && cpu_light.color_mat == gpu::FixedColorMaterial::none;

        auto shade_vertex = [&](gpu::FixedVertex& fv, const float* vn, bool apply_color) {
            if (cpu_lit) {
                const uint32_t base_c = cpu_lit_no_color_mat ? 0xFFFFFFFFu : apply_channel_override(fv.color);
                fv.color = fast_cpu_lit ? cpu_light.eval_fast_dir_ortho(vn, base_c) : cpu_light.eval(fv, vn, base_c);
            } else if (apply_color) {
                fv.color = apply_channel_override(fv.color);
            }
            if (need_cpu_uv)
                apply_cpu_uv(fv, vn);
        };

        // Emits an indexed draw in bounded <=kMaxStageVerts chunks using a 256-entry L1-resident direct-mapped remap
        // cache, invoking `eval_vert(src_vi, out_fv, out_nrm)` ONLY for unique referenced vertices.
        auto emit_chunked_indexed = [&](bool want_chunk_nrm, auto&& fetch_idx, auto&& eval_vert) -> bool {
            const uint32_t max_v = std::min<uint32_t>(kMaxStageVerts, std::max<uint32_t>(count, 4u));
            const uint32_t max_i = std::min<uint32_t>(kMaxStageIndices, count + 4u);
            if (!section_vert_scratch_.resize_uninitialized(max_v) || !idx_rebase_scratch_.resize_uninitialized(max_i))
                return false;
            float* chunk_nrms = nullptr;
            if (want_chunk_nrm) {
                if (!section_nrm_scratch_.resize_uninitialized(size_t{max_v} * 3u))
                    return false;
                chunk_nrms = section_nrm_scratch_.data();
            }
            gpu::FixedVertex* const dst_v = section_vert_scratch_.data();
            uint16_t* const ridx = idx_rebase_scratch_.data();

            static constexpr uint32_t kRemapMask = kRemapSize - 1u;
            uint32_t chunk_v = 0u;
            uint32_t chunk_i = 0u;
            auto reset_chunk = [&]() {
                chunk_v = 0u;
                chunk_i = 0u;
                ++remap_cur_gen_;
                if (remap_cur_gen_ == 0u) {
                    std::memset(remap_gen_, 0, sizeof remap_gen_);
                    remap_cur_gen_ = 1u;
                }
            };
            reset_chunk();
            auto flush_chunk = [&]() {
                if (chunk_i == 0u)
                    return;
                driver_->draw_indexed_u16(prim, dst_v, chunk_nrms, chunk_v, ridx, chunk_i);
                ++emitted_draw_calls;
                reset_chunk();
            };
            auto emit_v = [&](uint32_t src_vi) -> uint16_t {
                const uint32_t slot = src_vi & kRemapMask;
                if (remap_gen_[slot] == remap_cur_gen_ && remap_src_[slot] == src_vi)
                    return remap_dst_[slot];
                const uint16_t dv = static_cast<uint16_t>(chunk_v++);
                eval_vert(src_vi, dst_v[dv], chunk_nrms ? chunk_nrms + size_t{dv} * 3u : nullptr);
                remap_gen_[slot] = remap_cur_gen_;
                remap_src_[slot] = src_vi;
                remap_dst_[slot] = dv;
                return dv;
            };

            if (prim == gpu::Primitive::triangle_list) {
                for (uint32_t i = 0; i + 2u < count; i += 3u) {
                    if (chunk_v + 3u > max_v || chunk_i + 3u > max_i)
                        flush_chunk();
                    ridx[chunk_i++] = emit_v(fetch_idx(i));
                    ridx[chunk_i++] = emit_v(fetch_idx(i + 1u));
                    ridx[chunk_i++] = emit_v(fetch_idx(i + 2u));
                }
            } else if (prim == gpu::Primitive::triangle_strip) {
                for (uint32_t i = 0; i < count; ++i) {
                    if (i >= 2u && (chunk_v + 1u > max_v || chunk_i + 1u > max_i)) {
                        flush_chunk();
                        const uint16_t a = emit_v(fetch_idx(i - 2u));
                        const uint16_t b = emit_v(fetch_idx(i - 1u));
                        ridx[chunk_i++] = a;
                        if ((i & 1u) != 0u)
                            ridx[chunk_i++] = a;
                        ridx[chunk_i++] = b;
                    }
                    ridx[chunk_i++] = emit_v(fetch_idx(i));
                }
            } else if (prim == gpu::Primitive::line_list) {
                for (uint32_t i = 0; i + 1u < count; i += 2u) {
                    if (chunk_v + 2u > max_v || chunk_i + 2u > max_i)
                        flush_chunk();
                    ridx[chunk_i++] = emit_v(fetch_idx(i));
                    ridx[chunk_i++] = emit_v(fetch_idx(i + 1u));
                }
            } else {
                for (uint32_t i = 0; i < count; ++i) {
                    if (chunk_v + 1u > max_v || chunk_i + 1u > max_i)
                        flush_chunk();
                    ridx[chunk_i++] = emit_v(fetch_idx(i));
                }
            }
            flush_chunk();
            already_drawn = true;
            return true;
        };

        // Emits a non-indexed draw in bounded <=kMaxStageVerts chunks (preserving triangle strip winding).
        auto emit_chunked_arrays = [&](bool want_chunk_nrm, auto&& eval_vert) -> bool {
            const uint32_t max_v = std::min<uint32_t>(kMaxStageVerts, count);
            if (!section_vert_scratch_.resize_uninitialized(max_v))
                return false;
            float* chunk_nrms = nullptr;
            if (want_chunk_nrm) {
                if (!section_nrm_scratch_.resize_uninitialized(size_t{max_v} * 3u))
                    return false;
                chunk_nrms = section_nrm_scratch_.data();
            }
            gpu::FixedVertex* const dst_v = section_vert_scratch_.data();
            uint32_t pos = 0u;
            while (pos < count) {
                uint32_t n = std::min<uint32_t>(count - pos, max_v);
                if (prim == gpu::Primitive::triangle_list) {
                    if (n < 3u)
                        break;
                    n -= n % 3u;
                } else if (prim == gpu::Primitive::line_list) {
                    if (n < 2u)
                        break;
                    n -= n % 2u;
                } else if (prim == gpu::Primitive::triangle_strip) {
                    if (n < 3u)
                        break;
                    if (pos + n < count && (n & 1u) != 0u)
                        --n; // keep next overlap start index even so winding stays identical
                }
                for (uint32_t i = 0; i < n; ++i)
                    eval_vert(first + pos + i, dst_v[i], chunk_nrms ? chunk_nrms + size_t{i} * 3u : nullptr);
                driver_->draw_arrays(prim, dst_v, chunk_nrms, n);
                ++emitted_draw_calls;
                if (prim == gpu::Primitive::triangle_strip && pos + n < count)
                    pos += n - 2u;
                else
                    pos += n;
            }
            already_drawn = true;
            return true;
        };

        // Stages a pre-evaluated vertex/normal buffer (either full mesh or a [base_offset .. base_offset+base_count)
        // slice) through shading/UV gen, using a fast contiguous copy for dense small spans and bounded chunked
        // vertex-remapping for sparse or large spans.
        auto stage_and_draw = [&]<class NrmScalar>(const gpu::FixedVertex* base_verts, const NrmScalar* base_nrms,
                                                   uint32_t base_offset, uint32_t base_count,
                                                   bool apply_color) -> bool {
            const bool want_chunk_nrm = gl_lit && base_nrms != nullptr;
            auto eval_from_base = [&](uint32_t src_vi, gpu::FixedVertex& out_fv, float* out_nrm) {
                const uint32_t li = src_vi - base_offset;
                out_fv = base_verts[li];
                if constexpr (std::is_same_v<NrmScalar, int8_t>) {
                    if (fast_cpu_lit && !need_cpu_uv && !out_nrm) {
                        const uint32_t base_c =
                            cpu_lit_no_color_mat ? 0xFFFFFFFFu : apply_channel_override(out_fv.color);
                        out_fv.color =
                            cpu_light.eval_fast_dir_ortho_i8(base_nrms ? base_nrms + size_t{li} * 3u : nullptr, base_c);
                        return;
                    }
                }
                float nrm_tmp[3];
                const float* vn = nullptr;
                if (base_nrms) {
                    if constexpr (std::is_same_v<NrmScalar, float>) {
                        vn = base_nrms + size_t{li} * 3u;
                    } else {
                        unpack_mesh_normal(base_nrms + size_t{li} * 3u, nrm_tmp);
                        vn = nrm_tmp;
                    }
                }
                shade_vertex(out_fv, vn, apply_color);
                if (out_nrm && vn) {
                    out_nrm[0] = vn[0];
                    out_nrm[1] = vn[1];
                    out_nrm[2] = vn[2];
                }
            };
            if (mesh->index_format == SL_INDEX_NONE) {
                if (first < base_offset || first + count > base_offset + base_count)
                    return false;
                if (count <= kMaxStageVerts) {
                    if (!section_vert_scratch_.resize_uninitialized(count))
                        return false;
                    const gpu::FixedVertex* src = base_verts + (first - base_offset);
                    const NrmScalar* nrm_src = base_nrms ? (base_nrms + size_t{first - base_offset} * 3u) : nullptr;
                    gpu::FixedVertex* dst = section_vert_scratch_.data();
                    for (uint32_t i = 0; i < count; ++i) {
                        gpu::FixedVertex fv = src[i];
                        if (nrm_src) {
                            if constexpr (std::is_same_v<NrmScalar, float>) {
                                shade_vertex(fv, nrm_src + size_t{i} * 3u, apply_color);
                            } else {
                                float nrm_tmp[3];
                                unpack_mesh_normal(nrm_src + size_t{i} * 3u, nrm_tmp);
                                shade_vertex(fv, nrm_tmp, apply_color);
                            }
                        } else {
                            shade_vertex(fv, nullptr, apply_color);
                        }
                        dst[i] = fv;
                    }
                    verts = dst;
                    if constexpr (std::is_same_v<NrmScalar, float>)
                        normals = nrm_src;
                    else
                        normals = nullptr;
                    draw_first = 0;
                    draw_vert_count = count;
                    return true;
                }
                return emit_chunked_arrays(want_chunk_nrm, eval_from_base);
            }
            if (mesh->index_format == SL_INDEX_U16) {
                const uint16_t* const idx_ptr = mesh->indices_u16.data() + first;
                uint32_t min_v = mesh->vertex_count;
                uint32_t max_v = 0u;
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t vi = idx_ptr[i];
                    if (vi < min_v)
                        min_v = vi;
                    if (vi > max_v)
                        max_v = vi;
                }
                if (min_v > max_v || min_v < base_offset || max_v >= base_offset + base_count)
                    return false;
                const uint32_t span = max_v - min_v + 1u;
                if (span <= count && span <= kMaxStageVerts && count <= kMaxStageIndices) {
                    if (!section_vert_scratch_.resize_uninitialized(span) ||
                        !idx_rebase_scratch_.resize_uninitialized(count))
                        return false;
                    const gpu::FixedVertex* src = base_verts + (min_v - base_offset);
                    const NrmScalar* nrm_src = base_nrms ? (base_nrms + size_t{min_v - base_offset} * 3u) : nullptr;
                    gpu::FixedVertex* dst = section_vert_scratch_.data();
                    if constexpr (std::is_same_v<NrmScalar, int8_t>) {
                        if (fast_cpu_lit && !need_cpu_uv) {
                            for (uint32_t i = 0; i < span; ++i) {
                                gpu::FixedVertex fv = src[i];
                                const uint32_t base_c =
                                    cpu_lit_no_color_mat ? 0xFFFFFFFFu : apply_channel_override(fv.color);
                                fv.color = cpu_light.eval_fast_dir_ortho_i8(
                                    nrm_src ? nrm_src + size_t{i} * 3u : nullptr, base_c);
                                dst[i] = fv;
                            }
                        } else {
                            for (uint32_t i = 0; i < span; ++i) {
                                gpu::FixedVertex fv = src[i];
                                if (nrm_src) {
                                    float nrm_tmp[3];
                                    unpack_mesh_normal(nrm_src + size_t{i} * 3u, nrm_tmp);
                                    shade_vertex(fv, nrm_tmp, apply_color);
                                } else {
                                    shade_vertex(fv, nullptr, apply_color);
                                }
                                dst[i] = fv;
                            }
                        }
                    } else {
                        for (uint32_t i = 0; i < span; ++i) {
                            gpu::FixedVertex fv = src[i];
                            shade_vertex(fv, nrm_src ? nrm_src + size_t{i} * 3u : nullptr, apply_color);
                            dst[i] = fv;
                        }
                    }
                    uint16_t* ridx = idx_rebase_scratch_.data();
                    for (uint32_t i = 0; i < count; ++i)
                        ridx[i] = static_cast<uint16_t>(idx_ptr[i] - min_v);
                    verts = dst;
                    if constexpr (std::is_same_v<NrmScalar, float>)
                        normals = nrm_src;
                    else
                        normals = nullptr;
                    draw_vert_count = span;
                    use_rebased_u16 = true;
                    return true;
                }
                return emit_chunked_indexed(
                    want_chunk_nrm, [&](uint32_t i) -> uint32_t { return idx_ptr[i]; }, eval_from_base);
            }
            const uint32_t* const idx_ptr = mesh->indices_u32.data() + first;
            for (uint32_t i = 0; i < count; ++i) {
                if (idx_ptr[i] < base_offset || idx_ptr[i] >= base_offset + base_count)
                    return false;
            }
            return emit_chunked_indexed(
                want_chunk_nrm, [&](uint32_t i) -> uint32_t { return idx_ptr[i]; }, eval_from_base);
        };

        // Fused single-pass skinning/morphing + lighting + UV gen for sparse/large/compact-scratch dynamic meshes:
        // touches ONLY unique referenced vertices with <= 32 KiB scratch and zero vert_scratch_/nrm_scratch_ copies.
        auto draw_dynamic_fused = [&](bool apply_color) -> bool {
            const MeshEntry& m = *mesh;
            const size_t morph_stride = (m.has_terms && need_skin) ? m.terms.size() : size_t{m.vertex_count};
            const ActiveMorphSetup ms = prepare_active_morphs(m.morph_target_count, dd.morph_weights,
                                                              dd.morph_weight_count, m.morph_pos_scale, morph_stride);
            const bool do_morph = ms.active_morphs > 0;
            const bool want_nrm = need_normals && (m.has_normals || (m.has_terms && need_skin));
            const bool want_chunk_nrm = gl_lit && want_nrm;

            static constexpr uint32_t kFastJoints = 64u;
            const sl_mat34* fast_xf[kFastJoints];
            const sl_mat34* fast_nxf[kFastJoints];
            bool fast_nxf_ortho[kFastJoints];
            const uint32_t resolved_joints = need_skin ? std::min(dd.xform_count, kFastJoints) : 0u;
            const sl_mat34* const nxf_base = frame.normal_xforms ? frame.normal_xforms : frame.xforms;
            for (uint32_t j = 0; j < resolved_joints; ++j) {
                const uint32_t xnum = sl_frame_number(dd.xforms[j].id);
                if (xnum && xnum <= frame.xform_count) {
                    fast_xf[j] = &frame.xforms[xnum - 1];
                    fast_nxf[j] = &nxf_base[xnum - 1];
                    fast_nxf_ortho[j] = want_nrm ? is_nxf_ortho(nxf_base, xnum) : true;
                } else {
                    fast_xf[j] = nullptr;
                    fast_nxf[j] = nullptr;
                    fast_nxf_ortho[j] = false;
                }
            }
            auto get_joint = [&](uint32_t joint, const sl_mat34*& out_xf, const sl_mat34*& out_nxf,
                                 bool& out_ortho) -> bool {
                if (joint < resolved_joints) {
                    out_xf = fast_xf[joint];
                    out_nxf = fast_nxf[joint];
                    out_ortho = fast_nxf_ortho[joint];
                    return out_xf != nullptr;
                }
                if (joint >= dd.xform_count)
                    return false;
                const uint32_t xnum = sl_frame_number(dd.xforms[joint].id);
                if (!xnum || xnum > frame.xform_count)
                    return false;
                out_xf = &frame.xforms[xnum - 1];
                out_nxf = &nxf_base[xnum - 1];
                out_ortho = false;
                return true;
            };

            const gpu::FixedVertex* const src_packed = m.packed.data();
            const bool norm_morph = (m.morph_flags & SL_MESH_MORPH_NORMALIZE) != 0;
            const size_t term_count = m.terms.size();
            const MeshTermEntry* const terms = m.terms.data();
            const uint32_t* const tstarts = m.term_starts.data();
            const size_t tstarts_sz = m.term_starts.size();
            const MeshMorphPosScalar* const mpos = m.morph_positions.data();
            const size_t mpos_sz = m.morph_positions.size();
            const float mpos_scale = m.morph_pos_scale;
            const MeshMorphNrmScalar* const mnrm = m.morph_normals.data();
            const size_t mnrm_sz = m.morph_normals.size();
            const bool do_morph_nrm = want_nrm && m.has_morph_normals && mnrm_sz > 0;
            const MeshNormalScalar* const src_nrms = m.has_normals ? m.normals.data() : nullptr;

            auto eval_dyn_vert = [&](uint32_t vi, gpu::FixedVertex& fv, float* out_nrm) {
                fv = src_packed[vi];
                float nrm_local[3] = {0.0f, 0.0f, 1.0f};
                const float* vn = want_nrm ? nrm_local : nullptr;

                if (m.has_terms && need_skin) {
                    const uint32_t ts = vi < tstarts_sz ? tstarts[vi] : 0u;
                    const uint32_t te = vi + 1 < tstarts_sz ? tstarts[vi + 1] : ts;
                    if (te == ts + 1u && ts < term_count) {
                        const MeshTermEntry& term = terms[ts];
                        const sl_mat34* xf = nullptr;
                        const sl_mat34* nxf = nullptr;
                        bool nxf_ortho = false;
                        if (term.weight != 0.0f && get_joint(term.joint, xf, nxf, nxf_ortho)) {
                            float tp[3] = {term.position[0], term.position[1], term.position[2]};
                            float tn[3];
                            if (want_nrm)
                                unpack_term_normal(term, tn);
                            bool n_moved = false;
                            if (do_morph) {
                                const uint32_t mloop = ms.overflow_morphs ? ms.target_count : ms.active_morphs;
                                for (uint32_t mi = 0; mi < mloop; ++mi) {
                                    const float w = ms.overflow_morphs ? dd.morph_weights[mi] : ms.active_mw[mi];
                                    if (ms.overflow_morphs && w == 0.0f)
                                        continue;
                                    const size_t base = ms.overflow_morphs ? (size_t{mi} * term_count + ts) * 3u
                                                                           : (ms.active_m_off[mi] + size_t{ts} * 3u);
                                    const float ws = ms.overflow_morphs ? (w * mpos_scale) : ms.active_mw_pos[mi];
                                    if (base + 2 < mpos_sz) {
                                        tp[0] += ws * static_cast<float>(mpos[base + 0]);
                                        tp[1] += ws * static_cast<float>(mpos[base + 1]);
                                        tp[2] += ws * static_cast<float>(mpos[base + 2]);
                                    }
                                    if (do_morph_nrm && base + 2 < mnrm_sz) {
                                        const auto rdx = mnrm[base + 0];
                                        const auto rdy = mnrm[base + 1];
                                        const auto rdz = mnrm[base + 2];
                                        if (rdx != 0 || rdy != 0 || rdz != 0) {
                                            const float wn =
                                                ms.overflow_morphs ? (w * kMorphNrmScale) : ms.active_mw_nrm[mi];
                                            tn[0] += wn * static_cast<float>(rdx);
                                            tn[1] += wn * static_cast<float>(rdy);
                                            tn[2] += wn * static_cast<float>(rdz);
                                            n_moved = true;
                                        }
                                    }
                                }
                                if (n_moved && norm_morph) {
                                    const float len2 = tn[0] * tn[0] + tn[1] * tn[1] + tn[2] * tn[2];
                                    if (len2 > 1e-12f) {
                                        const float inv = fast_inv_sqrt(len2);
                                        tn[0] *= inv;
                                        tn[1] *= inv;
                                        tn[2] *= inv;
                                    }
                                }
                            }
                            float wp[3];
                            transform_point(*xf, tp, wp);
                            if (term.weight == 1.0f) {
                                fv.x = wp[0];
                                fv.y = wp[1];
                                fv.z = wp[2];
                                if (want_nrm) {
                                    transform_vector(*nxf, tn, nrm_local);
                                    if (!nxf_ortho || (n_moved && !norm_morph))
                                        normalize_vec3(nrm_local);
                                }
                            } else {
                                fv.x = term.weight * wp[0];
                                fv.y = term.weight * wp[1];
                                fv.z = term.weight * wp[2];
                                if (want_nrm) {
                                    float wn[3];
                                    transform_vector(*nxf, tn, wn);
                                    nrm_local[0] = term.weight * wn[0];
                                    nrm_local[1] = term.weight * wn[1];
                                    nrm_local[2] = term.weight * wn[2];
                                    normalize_vec3(nrm_local);
                                }
                            }
                        } else {
                            fv.x = fv.y = fv.z = 0.0f;
                            nrm_local[0] = nrm_local[1] = nrm_local[2] = 0.0f;
                        }
                    } else {
                        float px = 0.0f, py = 0.0f, pz = 0.0f;
                        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
                        for (uint32_t ti = ts; ti < te && ti < term_count; ++ti) {
                            const MeshTermEntry& term = terms[ti];
                            const sl_mat34* xf = nullptr;
                            const sl_mat34* nxf = nullptr;
                            bool nxf_ortho = false;
                            if (term.weight == 0.0f || !get_joint(term.joint, xf, nxf, nxf_ortho))
                                continue;
                            float tp[3] = {term.position[0], term.position[1], term.position[2]};
                            float tn[3];
                            if (want_nrm)
                                unpack_term_normal(term, tn);
                            if (do_morph) {
                                bool n_moved = false;
                                const uint32_t mloop = ms.overflow_morphs ? ms.target_count : ms.active_morphs;
                                for (uint32_t mi = 0; mi < mloop; ++mi) {
                                    const float w = ms.overflow_morphs ? dd.morph_weights[mi] : ms.active_mw[mi];
                                    if (ms.overflow_morphs && w == 0.0f)
                                        continue;
                                    const size_t base = ms.overflow_morphs ? (size_t{mi} * term_count + ti) * 3u
                                                                           : (ms.active_m_off[mi] + size_t{ti} * 3u);
                                    const float ws = ms.overflow_morphs ? (w * mpos_scale) : ms.active_mw_pos[mi];
                                    if (base + 2 < mpos_sz) {
                                        tp[0] += ws * static_cast<float>(mpos[base + 0]);
                                        tp[1] += ws * static_cast<float>(mpos[base + 1]);
                                        tp[2] += ws * static_cast<float>(mpos[base + 2]);
                                    }
                                    if (do_morph_nrm && base + 2 < mnrm_sz) {
                                        const auto rdx = mnrm[base + 0];
                                        const auto rdy = mnrm[base + 1];
                                        const auto rdz = mnrm[base + 2];
                                        if (rdx != 0 || rdy != 0 || rdz != 0) {
                                            const float wn =
                                                ms.overflow_morphs ? (w * kMorphNrmScale) : ms.active_mw_nrm[mi];
                                            tn[0] += wn * static_cast<float>(rdx);
                                            tn[1] += wn * static_cast<float>(rdy);
                                            tn[2] += wn * static_cast<float>(rdz);
                                            n_moved = true;
                                        }
                                    }
                                }
                                if (n_moved && norm_morph) {
                                    const float len2 = tn[0] * tn[0] + tn[1] * tn[1] + tn[2] * tn[2];
                                    if (len2 > 1e-12f) {
                                        const float inv = fast_inv_sqrt(len2);
                                        tn[0] *= inv;
                                        tn[1] *= inv;
                                        tn[2] *= inv;
                                    }
                                }
                            }
                            float wp[3];
                            transform_point(*xf, tp, wp);
                            px += term.weight * wp[0];
                            py += term.weight * wp[1];
                            pz += term.weight * wp[2];
                            if (want_nrm) {
                                float wn[3];
                                transform_vector(*nxf, tn, wn);
                                nx += term.weight * wn[0];
                                ny += term.weight * wn[1];
                                nz += term.weight * wn[2];
                            }
                        }
                        fv.x = px;
                        fv.y = py;
                        fv.z = pz;
                        if (want_nrm) {
                            nrm_local[0] = nx;
                            nrm_local[1] = ny;
                            nrm_local[2] = nz;
                            normalize_vec3(nrm_local);
                        }
                    }
                } else {
                    float p[3] = {fv.x, fv.y, fv.z};
                    if (want_nrm && src_nrms)
                        unpack_mesh_normal(src_nrms + size_t{vi} * 3u, nrm_local);
                    if (do_morph) {
                        bool n_moved = false;
                        const uint32_t mloop = ms.overflow_morphs ? ms.target_count : ms.active_morphs;
                        for (uint32_t mi = 0; mi < mloop; ++mi) {
                            const float w = ms.overflow_morphs ? dd.morph_weights[mi] : ms.active_mw[mi];
                            if (ms.overflow_morphs && w == 0.0f)
                                continue;
                            const size_t base = ms.overflow_morphs ? (size_t{mi} * m.vertex_count + vi) * 3u
                                                                   : (ms.active_m_off[mi] + size_t{vi} * 3u);
                            const float ws = ms.overflow_morphs ? (w * mpos_scale) : ms.active_mw_pos[mi];
                            if (base + 2 < mpos_sz) {
                                p[0] += ws * static_cast<float>(mpos[base + 0]);
                                p[1] += ws * static_cast<float>(mpos[base + 1]);
                                p[2] += ws * static_cast<float>(mpos[base + 2]);
                            }
                            if (do_morph_nrm && m.has_normals && base + 2 < mnrm_sz) {
                                const auto rdx = mnrm[base + 0];
                                const auto rdy = mnrm[base + 1];
                                const auto rdz = mnrm[base + 2];
                                if (rdx != 0 || rdy != 0 || rdz != 0) {
                                    const float wn = ms.overflow_morphs ? (w * kMorphNrmScale) : ms.active_mw_nrm[mi];
                                    nrm_local[0] += wn * static_cast<float>(rdx);
                                    nrm_local[1] += wn * static_cast<float>(rdy);
                                    nrm_local[2] += wn * static_cast<float>(rdz);
                                    n_moved = true;
                                }
                            }
                        }
                        if (n_moved && norm_morph) {
                            const float len2 =
                                nrm_local[0] * nrm_local[0] + nrm_local[1] * nrm_local[1] + nrm_local[2] * nrm_local[2];
                            if (len2 > 1e-12f) {
                                const float inv = fast_inv_sqrt(len2);
                                nrm_local[0] *= inv;
                                nrm_local[1] *= inv;
                                nrm_local[2] *= inv;
                            }
                        }
                    }
                    bool nrm_already_unit = false;
                    if (need_skin && m.has_joints) {
                        if (m.weights.empty() && vi < m.joints.size()) {
                            const sl_mat34* xf = nullptr;
                            const sl_mat34* nxf = nullptr;
                            bool nxf_ortho = false;
                            if (get_joint(m.joints[vi], xf, nxf, nxf_ortho)) {
                                float wp[3];
                                transform_point(*xf, p, wp);
                                p[0] = wp[0];
                                p[1] = wp[1];
                                p[2] = wp[2];
                                if (want_nrm) {
                                    float wn[3];
                                    transform_vector(*nxf, nrm_local, wn);
                                    nrm_local[0] = wn[0];
                                    nrm_local[1] = wn[1];
                                    nrm_local[2] = wn[2];
                                    nrm_already_unit = nxf_ortho && !do_morph;
                                }
                            } else {
                                p[0] = p[1] = p[2] = 0.0f;
                                nrm_local[0] = nrm_local[1] = nrm_local[2] = 0.0f;
                            }
                        } else if (size_t{vi} * 4u + 3 < m.joints.size()) {
                            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                            float snx = 0.0f, sny = 0.0f, snz = 0.0f;
                            for (uint32_t k = 0; k < 4; ++k) {
                                const float w = m.weights[size_t{vi} * 4u + k];
                                if (w == 0.0f)
                                    continue;
                                const sl_mat34* xf = nullptr;
                                const sl_mat34* nxf = nullptr;
                                bool nxf_ortho = false;
                                if (!get_joint(m.joints[size_t{vi} * 4u + k], xf, nxf, nxf_ortho))
                                    continue;
                                float wp[3];
                                transform_point(*xf, p, wp);
                                sx += w * wp[0];
                                sy += w * wp[1];
                                sz += w * wp[2];
                                if (want_nrm) {
                                    float wn[3];
                                    transform_vector(*nxf, nrm_local, wn);
                                    snx += w * wn[0];
                                    sny += w * wn[1];
                                    snz += w * wn[2];
                                }
                            }
                            p[0] = sx;
                            p[1] = sy;
                            p[2] = sz;
                            nrm_local[0] = snx;
                            nrm_local[1] = sny;
                            nrm_local[2] = snz;
                        }
                    }
                    fv.x = p[0];
                    fv.y = p[1];
                    fv.z = p[2];
                    if (want_nrm && !nrm_already_unit)
                        normalize_vec3(nrm_local);
                }

                shade_vertex(fv, vn, apply_color);
                if (out_nrm && vn) {
                    out_nrm[0] = vn[0];
                    out_nrm[1] = vn[1];
                    out_nrm[2] = vn[2];
                }
            };

            bool ok = false;
#if defined(SL_PLATFORM_DREAMCAST)
            // Tight unmorphed term-skinned fast path (Dragon boss, HUcaseal, enemies): avoids morph branches,
            // skips 1/127 normal rescaling (cancelled by normalize_vec3 or vec_i8), and keeps the inner loop small
            // for SH-4's 8 KiB direct-mapped I-cache.
            if (!do_morph && m.has_terms && need_skin && fast_cpu_lit && !need_cpu_uv && !want_chunk_nrm &&
                m.index_format == SL_INDEX_U16) {
                const uint16_t* const idx_ptr = m.indices_u16.data() + first;
                bool valid = true;
                for (uint32_t i = 0; i < count; ++i) {
                    if (idx_ptr[i] >= m.vertex_count) {
                        valid = false;
                        break;
                    }
                }
                if (valid) {
                    auto eval_terms_fast = [&](uint32_t vi, gpu::FixedVertex& fv, float*) {
                        fv = src_packed[vi];
                        const uint32_t ts = vi < tstarts_sz ? tstarts[vi] : 0u;
                        const uint32_t te = vi + 1 < tstarts_sz ? tstarts[vi + 1] : ts;
                        const uint32_t base_c = cpu_lit_no_color_mat ? 0xFFFFFFFFu : apply_channel_override(fv.color);
                        if (te == ts + 1u && ts < term_count) {
                            const MeshTermEntry& term = terms[ts];
                            const sl_mat34* xf = nullptr;
                            const sl_mat34* nxf = nullptr;
                            bool nxf_ortho = false;
                            if (term.weight != 0.0f && get_joint(term.joint, xf, nxf, nxf_ortho)) {
                                const float px0 = term.position[0], py0 = term.position[1], pz0 = term.position[2];
                                const float wx =
                                    xf->m[0][0] * px0 + xf->m[0][1] * py0 + xf->m[0][2] * pz0 + xf->m[0][3];
                                const float wy =
                                    xf->m[1][0] * px0 + xf->m[1][1] * py0 + xf->m[1][2] * pz0 + xf->m[1][3];
                                const float wz =
                                    xf->m[2][0] * px0 + xf->m[2][1] * py0 + xf->m[2][2] * pz0 + xf->m[2][3];
                                const float nx0 = static_cast<float>(term.normal[0]);
                                const float ny0 = static_cast<float>(term.normal[1]);
                                const float nz0 = static_cast<float>(term.normal[2]);
                                float nx = nxf->m[0][0] * nx0 + nxf->m[0][1] * ny0 + nxf->m[0][2] * nz0;
                                float ny = nxf->m[1][0] * nx0 + nxf->m[1][1] * ny0 + nxf->m[1][2] * nz0;
                                float nz = nxf->m[2][0] * nx0 + nxf->m[2][1] * ny0 + nxf->m[2][2] * nz0;
                                if (term.weight == 1.0f) {
                                    fv.x = wx;
                                    fv.y = wy;
                                    fv.z = wz;
                                    if (nxf_ortho) {
                                        fv.color = cpu_light.eval_fast_dir_ortho_i8_f(nx, ny, nz, base_c);
                                        return;
                                    }
                                } else {
                                    fv.x = term.weight * wx;
                                    fv.y = term.weight * wy;
                                    fv.z = term.weight * wz;
                                    nx *= term.weight;
                                    ny *= term.weight;
                                    nz *= term.weight;
                                }
                                float nrm[3] = {nx, ny, nz};
                                normalize_vec3(nrm);
                                fv.color = cpu_light.eval_fast_dir_ortho(nrm, base_c);
                            } else {
                                fv.x = fv.y = fv.z = 0.0f;
                                fv.color = cpu_light.eval_fast_dir_ortho(nullptr, base_c);
                            }
                        } else {
                            float px = 0.0f, py = 0.0f, pz = 0.0f;
                            float nx = 0.0f, ny = 0.0f, nz = 0.0f;
                            for (uint32_t ti = ts; ti < te && ti < term_count; ++ti) {
                                const MeshTermEntry& term = terms[ti];
                                const float w = term.weight;
                                const sl_mat34* xf = nullptr;
                                const sl_mat34* nxf = nullptr;
                                bool nxf_ortho = false;
                                if (w == 0.0f || !get_joint(term.joint, xf, nxf, nxf_ortho))
                                    continue;
                                const float tp0 = term.position[0], tp1 = term.position[1], tp2 = term.position[2];
                                px += w * (xf->m[0][0] * tp0 + xf->m[0][1] * tp1 + xf->m[0][2] * tp2 + xf->m[0][3]);
                                py += w * (xf->m[1][0] * tp0 + xf->m[1][1] * tp1 + xf->m[1][2] * tp2 + xf->m[1][3]);
                                pz += w * (xf->m[2][0] * tp0 + xf->m[2][1] * tp1 + xf->m[2][2] * tp2 + xf->m[2][3]);
                                const float tn0 = static_cast<float>(term.normal[0]);
                                const float tn1 = static_cast<float>(term.normal[1]);
                                const float tn2 = static_cast<float>(term.normal[2]);
                                nx += w * (nxf->m[0][0] * tn0 + nxf->m[0][1] * tn1 + nxf->m[0][2] * tn2);
                                ny += w * (nxf->m[1][0] * tn0 + nxf->m[1][1] * tn1 + nxf->m[1][2] * tn2);
                                nz += w * (nxf->m[2][0] * tn0 + nxf->m[2][1] * tn1 + nxf->m[2][2] * tn2);
                            }
                            fv.x = px;
                            fv.y = py;
                            fv.z = pz;
                            float nrm[3] = {nx, ny, nz};
                            normalize_vec3(nrm);
                            fv.color = cpu_light.eval_fast_dir_ortho(nrm, base_c);
                        }
                    };
                    ok = emit_chunked_indexed(
                        false, [&](uint32_t i) -> uint32_t { return idx_ptr[i]; }, eval_terms_fast);
                }
            } else
#endif
                if (m.index_format == SL_INDEX_NONE) {
                ok = emit_chunked_arrays(want_chunk_nrm, eval_dyn_vert);
            } else if (m.index_format == SL_INDEX_U16) {
                const uint16_t* const idx_ptr = m.indices_u16.data() + first;
                bool valid = true;
                for (uint32_t i = 0; i < count; ++i) {
                    if (idx_ptr[i] >= m.vertex_count) {
                        valid = false;
                        break;
                    }
                }
                if (valid)
                    ok = emit_chunked_indexed(
                        want_chunk_nrm, [&](uint32_t i) -> uint32_t { return idx_ptr[i]; }, eval_dyn_vert);
            } else {
                const uint32_t* const idx_ptr = m.indices_u32.data() + first;
                bool valid = true;
                for (uint32_t i = 0; i < count; ++i) {
                    if (idx_ptr[i] >= m.vertex_count) {
                        valid = false;
                        break;
                    }
                }
                if (valid)
                    ok = emit_chunked_indexed(
                        want_chunk_nrm, [&](uint32_t i) -> uint32_t { return idx_ptr[i]; }, eval_dyn_vert);
            }
            return ok;
        };

        if (is_frame_mesh) {
            const MeshNormalScalar* const fn = frame_mesh_tmp_.has_normals ? frame_nrm_scratch_.data() : nullptr;
#if defined(SL_PLATFORM_DREAMCAST)
            normals = nullptr;
#else
            normals = fn;
#endif
            if (!cpu_lit && replace_all_vtx_color && !need_cpu_uv && driver_->supports_constant_color()) {
                driver_->set_constant_color(true, const_replace_color);
                driver_->set_vertex_tint(0xFFFFFFFFu);
            } else {
                driver_->set_constant_color(false, 0xFFFFFFFFu);
                driver_->set_vertex_tint(0xFFFFFFFFu);
                if (cpu_lit) {
                    for (uint32_t i = 0; i < frame_vert_scratch_.size(); ++i) {
                        gpu::FixedVertex& fv = frame_vert_scratch_[i];
                        float ntmp[3];
                        const float* vn = nullptr;
                        if (fn) {
                            unpack_mesh_normal(fn + size_t{i} * 3u, ntmp);
                            vn = ntmp;
                        }
                        const uint32_t base_c = cpu_lit_no_color_mat ? 0xFFFFFFFFu : apply_channel_override(fv.color);
                        fv.color =
                            fast_cpu_lit ? cpu_light.eval_fast_dir_ortho(vn, base_c) : cpu_light.eval(fv, vn, base_c);
                    }
                } else if (replace_all_vtx_color || need_channel_mix || eff_tint != 0xFFFFFFFFu) {
                    for (gpu::FixedVertex& fv : frame_vert_scratch_)
                        fv.color = apply_channel_override(fv.color);
                }
                if (need_cpu_uv) {
                    for (uint32_t i = 0; i < frame_vert_scratch_.size(); ++i) {
                        float ntmp[3];
                        const float* vn = nullptr;
                        if (fn) {
                            unpack_mesh_normal(fn + size_t{i} * 3u, ntmp);
                            vn = ntmp;
                        }
                        apply_cpu_uv(frame_vert_scratch_[i], vn);
                    }
                }
            }
            verts = frame_vert_scratch_.data();
        } else {
            const bool need_tint = eff_tint != 0xFFFFFFFFu;
            const bool can_const = driver_->supports_constant_color();
            const bool use_const_color = !cpu_lit && can_const && !need_channel_mix &&
                                         (replace_all_vtx_color || (need_tint && mesh->all_white_colors));
            const bool use_vtx_tint = !cpu_lit && !use_const_color && !need_channel_mix && !replace_all_vtx_color &&
                                      need_tint && driver_->supports_vertex_tint();
            const bool need_per_vtx_color = cpu_lit || (!use_const_color && !use_vtx_tint &&
                                                        (replace_all_vtx_color || need_channel_mix || need_tint));

            if (!need_morph && !need_skin) {
                const gpu::FixedVertex* base_v = mesh->packed.data();
                const MeshNormalScalar* base_n = mesh->has_normals ? mesh->normals.data() : nullptr;
                if (!need_cpu_uv && !need_per_vtx_color) {
                    driver_->set_constant_color(use_const_color,
                                                replace_all_vtx_color ? const_replace_color : eff_tint);
                    driver_->set_vertex_tint(use_vtx_tint ? eff_tint : 0xFFFFFFFFu);
                    verts = base_v;
#if defined(SL_PLATFORM_DREAMCAST)
                    normals = nullptr;
#else
                    normals = base_n;
#endif
                } else {
                    driver_->set_constant_color(use_const_color && !need_per_vtx_color,
                                                replace_all_vtx_color ? const_replace_color : eff_tint);
                    driver_->set_vertex_tint(use_vtx_tint && !need_per_vtx_color ? eff_tint : 0xFFFFFFFFu);
                    if (!stage_and_draw(base_v, base_n, 0, mesh->vertex_count, need_per_vtx_color))
                        return;
                }
            } else {
                // Decide whether to cache a dense vertex span in vert_scratch_ (for multi-section unskinned morphs or
                // small dense skinned sections) or run fused single-pass sparse/chunked skinning (which touches ONLY
                // referenced vertices in <= 32 KiB scratch and avoids double-buffering on low-RAM consoles).
                uint32_t dyn_v_start = 0u;
                uint32_t dyn_v_count = mesh->vertex_count;
                bool prefer_fused = false;
                if (need_skin) {
                    if (mesh->index_format == SL_INDEX_U16) {
                        const uint16_t* idx_ptr = mesh->indices_u16.data() + first;
                        uint32_t min_v = mesh->vertex_count;
                        uint32_t max_v = 0u;
                        for (uint32_t i = 0; i < count; ++i) {
                            const uint32_t vi = idx_ptr[i];
                            if (vi < min_v)
                                min_v = vi;
                            if (vi > max_v)
                                max_v = vi;
                        }
                        if (min_v <= max_v && max_v < mesh->vertex_count) {
                            dyn_v_start = min_v;
                            dyn_v_count = max_v - min_v + 1u;
                            if (dyn_v_count > kMaxStageVerts || dyn_v_count > count * 2u ||
                                (driver_->caps().compact_scratch && (need_per_vtx_color || need_cpu_uv)))
                                prefer_fused = true;
                        } else {
                            return;
                        }
                    } else if (mesh->index_format == SL_INDEX_U32) {
                        prefer_fused = true;
                    } else {
                        dyn_v_start = first;
                        dyn_v_count = count;
                        if (dyn_v_count > kMaxStageVerts ||
                            (driver_->caps().compact_scratch && (need_per_vtx_color || need_cpu_uv)))
                            prefer_fused = true;
                    }
                } else if (driver_->caps().compact_scratch && dyn_v_count > kMaxStageVerts) {
                    prefer_fused = true;
                }

                driver_->set_constant_color(use_const_color && !need_per_vtx_color,
                                            replace_all_vtx_color ? const_replace_color : eff_tint);
                driver_->set_vertex_tint(use_vtx_tint && !need_per_vtx_color ? eff_tint : 0xFFFFFFFFu);

                if (prefer_fused || !build_dynamic_vertices(*mesh, frame, dd, 0xFFFFFFFFu, need_skin, need_normals,
                                                            dyn_v_start, dyn_v_count, verts, normals)) {
                    if (!draw_dynamic_fused(need_per_vtx_color))
                        return;
                } else if (!need_cpu_uv && !need_per_vtx_color) {
                    if (dyn_v_start > 0 || dyn_v_count < mesh->vertex_count) {
                        draw_vert_count = dyn_v_count;
                        if (mesh->index_format == SL_INDEX_U16) {
                            if (!idx_rebase_scratch_.resize_uninitialized(count))
                                return;
                            const uint16_t* idx_ptr = mesh->indices_u16.data() + first;
                            uint16_t* ridx = idx_rebase_scratch_.data();
                            for (uint32_t i = 0; i < count; ++i)
                                ridx[i] = static_cast<uint16_t>(idx_ptr[i] - dyn_v_start);
                            use_rebased_u16 = true;
                        } else if (mesh->index_format == SL_INDEX_NONE) {
                            draw_first = first - dyn_v_start;
                        }
                    }
                } else {
                    if (!stage_and_draw(verts, normals, dyn_v_start, dyn_v_count, need_per_vtx_color))
                        return;
                }
            }
        }

        if (!already_drawn) {
            const float* const draw_normals = gl_lit ? normals : nullptr;
            if (mesh->index_format == SL_INDEX_NONE) {
                if (draw_first + count > draw_vert_count)
                    return;
                driver_->draw_arrays(prim, verts + draw_first,
                                     draw_normals ? draw_normals + size_t{draw_first} * 3u : nullptr, count);
            } else if (mesh->index_format == SL_INDEX_U16) {
                if (use_rebased_u16) {
                    driver_->draw_indexed_u16(prim, verts, draw_normals, draw_vert_count, idx_rebase_scratch_.data(),
                                              count);
                } else {
                    const uint16_t* idx_ptr =
                        is_frame_mesh ? static_cast<const uint16_t*>(frame.frame_meshes[dd.mesh.id - 1].indices)
                                      : mesh->indices_u16.data();
                    if (!idx_ptr || first + count > mesh->index_count)
                        return;
                    driver_->draw_indexed_u16(prim, verts, draw_normals, mesh->vertex_count, idx_ptr + first, count);
                }
            } else {
                const uint32_t* idx_ptr = is_frame_mesh
                                              ? static_cast<const uint32_t*>(frame.frame_meshes[dd.mesh.id - 1].indices)
                                              : mesh->indices_u32.data();
                if (!idx_ptr || first + count > mesh->index_count)
                    return;
                driver_->draw_indexed_u32(prim, verts, draw_normals, mesh->vertex_count, idx_ptr + first, count);
            }
            emitted_draw_calls = 1u;
        }

        stat_draws_.fetch_add(1, std::memory_order_relaxed);
        stat_draw_calls_.fetch_add(emitted_draw_calls, std::memory_order_relaxed);
    }

    void draw_particles(const sl_resolved_frame& frame, const sl_view_desc& vd, bool is_layer, const sl_draw_desc& dd,
                        const sl_mesh_desc& fmd, const LoweredMaterial& mat) {
        const auto* particles = static_cast<const sl_particle*>(fmd.vertices);
        const uint32_t pcount = dd.range.count
                                    ? dd.range.count
                                    : (dd.range.first < fmd.vertex_count ? fmd.vertex_count - dd.range.first : 0u);
        if (!particles || !pcount || dd.range.first + pcount > fmd.vertex_count)
            return;
        driver_->set_constant_color(false, 0xFFFFFFFFu);
        driver_->set_vertex_tint(0xFFFFFFFFu);
        if (!section_vert_scratch_.resize_uninitialized(size_t{pcount} * 4u) ||
            !particle_idx_scratch_.resize_uninitialized(size_t{pcount} * 6u))
            return;

        // Camera right and up vectors in world space from view matrix rows 0 and 1.
        const float rx = vd.camera.view.m[0][0], ry = vd.camera.view.m[0][1], rz = vd.camera.view.m[0][2];
        const float ux = vd.camera.view.m[1][0], uy = vd.camera.view.m[1][1], uz = vd.camera.view.m[1][2];

        const bool has_xform = dd.xform_count > 0 && dd.xforms && sl_frame_number(dd.xforms[0].id) > 0 &&
                               sl_frame_number(dd.xforms[0].id) <= frame.xform_count;
        const sl_mat34* xm = has_xform ? &frame.xforms[sl_frame_number(dd.xforms[0].id) - 1] : nullptr;
        const uint32_t draw_tint =
            (dd.color.x == 1.0f && dd.color.y == 1.0f && dd.color.z == 1.0f && dd.color.w == 1.0f)
                ? 0xFFFFFFFFu
                : pack_rgba_f(dd.color.x, dd.color.y, dd.color.z, dd.color.w);

        for (uint32_t i = 0; i < pcount; ++i) {
            const sl_particle& pt = particles[dd.range.first + i];
            const float local_pos[3] = {pt.position.x, pt.position.y, pt.position.z};
            float center[3] = {local_pos[0], local_pos[1], local_pos[2]};
            if (xm)
                transform_point(*xm, local_pos, center);
            float s, c;
            fast_sin_cos(pt.rotation, s, c);
            const float hw = pt.size.x * 0.5f, hh = pt.size.y * 0.5f;
            const float ax = (c * rx + s * ux) * hw, ay = (c * ry + s * uy) * hw, az = (c * rz + s * uz) * hw;
            const float bx = (-s * rx + c * ux) * hh, by = (-s * ry + c * uy) * hh, bz = (-s * rz + c * uz) * hh;
            const uint32_t col = modulate_rgba8(pack_rgba_f(pt.color.x, pt.color.y, pt.color.z, pt.color.w), draw_tint);
            const size_t vb = size_t{i} * 4u;
            const auto make_v = [&](float x, float y, float z, float u, float v) {
                gpu::FixedVertex fv{};
                fv.x = x;
                fv.y = y;
                fv.z = z;
                fv.u = u;
                fv.v = v;
                fv.color = col;
                return fv;
            };
            section_vert_scratch_[vb + 0] =
                make_v(center[0] - ax - bx, center[1] - ay - by, center[2] - az - bz, 0.0f, 1.0f);
            section_vert_scratch_[vb + 1] =
                make_v(center[0] + ax - bx, center[1] + ay - by, center[2] + az - bz, 1.0f, 1.0f);
            section_vert_scratch_[vb + 2] =
                make_v(center[0] + ax + bx, center[1] + ay + by, center[2] + az + bz, 1.0f, 0.0f);
            section_vert_scratch_[vb + 3] =
                make_v(center[0] - ax + bx, center[1] - ay + by, center[2] - az + bz, 0.0f, 0.0f);
            const size_t ib = size_t{i} * 6u;
            const uint32_t v0 = static_cast<uint32_t>(vb);
            particle_idx_scratch_[ib + 0] = v0 + 0;
            particle_idx_scratch_[ib + 1] = v0 + 1;
            particle_idx_scratch_[ib + 2] = v0 + 2;
            particle_idx_scratch_[ib + 3] = v0 + 0;
            particle_idx_scratch_[ib + 4] = v0 + 2;
            particle_idx_scratch_[ib + 5] = v0 + 3;
        }

        gpu::FixedRasterState rs = mat.raster;
        rs.cull = gpu::CullMode::none;
        if (is_layer) {
            rs.depth_test = false;
            rs.depth_write = false;
        }
        driver_->set_raster_state(rs);

        float mv[16];
        mat34_to_gl(vd.camera.view, mv);
        driver_->set_modelview(mv);
        configure_draw_fog(mat, vd, dd);
        if (!tex_mtx_identity_) {
            static constexpr float ident[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            driver_->set_texture_matrix(ident);
            tex_mtx_identity_ = true;
        }
        if (lighting_active_) {
            gpu::FixedLightingState no_light{};
            driver_->set_lighting(no_light);
            lighting_active_ = false;
        }

        uint32_t tex0 = 0;
        gpu::FixedSamplerState samp0{};
        if (dd.texture_count > 0 && dd.textures && dd.textures[0].texture.id) {
            const uint32_t tidx = handle_index(dd.textures[0].texture.id);
            if (tidx < textures_.size() && textures_[tidx].handle) {
                tex0 = textures_[tidx].handle;
                samp0.wrap_u = to_gpu_wrap(dd.textures[0].sampler.wrap_u);
                samp0.wrap_v = to_gpu_wrap(dd.textures[0].sampler.wrap_v);
                samp0.min_filter = to_gpu_filter(dd.textures[0].sampler.min_filter);
                samp0.mag_filter = to_gpu_filter(dd.textures[0].sampler.mag_filter);
            }
        }
        driver_->bind_texture(0, tex0, tex0 ? &samp0 : nullptr, mat.tex_env);
        driver_->draw_indexed_u32(gpu::Primitive::triangle_list, section_vert_scratch_.data(), nullptr, pcount * 4u,
                                  particle_idx_scratch_.data(), pcount * 6u);
        stat_draws_.fetch_add(1, std::memory_order_relaxed);
        stat_draw_calls_.fetch_add(1, std::memory_order_relaxed);
    }

    NullSink checker_;
    [[maybe_unused]] bool hash_ = false;
    gpu::FixedDriver* driver_ = nullptr;
#if defined(SONAR_WITH_UI)
    FixedUiRenderer* ui_renderer_ = nullptr;
#endif
    bool attached_ws_ = false;
    bool window_attached_ = false;
    bool fog_active_ = true;
    bool fog_cache_valid_ = false;
    const sl_combiner_params* last_fog_cp_ = nullptr;
    uint8_t last_fog_fn_ = 0;
    bool last_fog_ortho_ = false;
    float last_fog_p23_ = 0.0f;
    float last_fog_p22_ = 0.0f;
    float last_fog_p33_ = 0.0f;
    bool view_is_ortho_ = true;
    bool lighting_active_ = true;
    bool tex_mtx_identity_ = true;
    bool proj_offset_active_ = false;
    bool view_frustum_valid_ = false;
    float view_frustum_[6][4] = {};
    float view_base_proj_[16] = {};
    uint32_t logical_width_ = 640;
    uint32_t logical_height_ = 480;
    uint32_t samples_ = 1;

    Vector<MeshEntry*> meshes_;
    Vector<LoweredMaterial> materials_;
    Vector<TextureSlot> textures_;

    std::mutex tex_mutex_;
    std::thread::id main_thread_id_{};
    size_t pending_tex_bytes_ = 0;
    Vector<PendingTex> pending_tex_;
    Vector<uint8_t> dyn_update_pool_;
    Vector<uint8_t> tex_rgba_scratch_;
    Vector<uint16_t> tex_16_scratch_;
    Vector<uint8_t> copy_rgba_scratch_;
    Vector<uint8_t> copy_out_scratch_;

    struct BucketItem {
        uint16_t view;
        uint16_t draw;
        uint8_t promote;
        uint8_t is_layer;
    };
    Vector<BucketItem> buckets_[3];
    Vector<gpu::FixedVertex> vert_scratch_;
    Vector<gpu::FixedVertex> section_vert_scratch_;
    Vector<float> section_nrm_scratch_;
    Vector<float> nrm_scratch_;
    Vector<uint16_t> idx_rebase_scratch_;
    Vector<gpu::FixedVertex> frame_vert_scratch_;
    Vector<MeshNormalScalar> frame_nrm_scratch_;
    Vector<uint32_t> particle_idx_scratch_;
    Vector<uint8_t> xform_ortho_cache_;
    static constexpr uint32_t kRemapSize = 1024u;
    uint32_t remap_src_[kRemapSize] = {};
    uint16_t remap_dst_[kRemapSize] = {};
    uint16_t remap_gen_[kRemapSize] = {};
    uint16_t remap_cur_gen_ = 1u;
    static constexpr uint32_t kDynCacheSlots = 32u;
    struct DynCacheEntry {
        uint64_t key = 0;
        uint32_t mesh_id = 0;
        uint32_t tint = 0;
        uint32_t xform_count = 0;
        uint32_t morph_count = 0;
        uint32_t vert_start = 0;
        uint32_t vert_count = 0;
        uint32_t vert_off = 0;
        size_t nrm_off = 0;
        bool has_nrm = false;
    };
    MeshEntry frame_mesh_tmp_{};
    gpu::FixedLightingState cpu_ls_{};
    DynCacheEntry dyn_cache_[kDynCacheSlots] = {};
    uint32_t dyn_cache_count_ = 0;
    uint32_t dyn_arena_verts_ = 0;
    size_t dyn_arena_nrms_ = 0;
    uint64_t last_presented_serial_ = 0;
    float last_presented_alpha_ = -1.0f;
    bool frame_drawn_since_swap_ = false;
    bool last_present_swapped_ = false;

    std::atomic<uint64_t> stat_draws_{0};
    std::atomic<uint64_t> stat_draw_calls_{0};
    std::atomic<uint64_t> stat_tex_binds_{0};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace

gpu::FixedTexFormat pack_rgba8_smart_16bit(const uint8_t* rgba, uint32_t width, uint32_t height,
                                           Vector<uint16_t>& out_pixels) {
    const size_t count = size_t{width} * height;
    if (!rgba || !count || !out_pixels.resize(count))
        return gpu::FixedTexFormat::rgba4444;
    const sl_texture_format fmt = pack_rgba8_smart_16bit_impl(rgba, width, height, width, height, out_pixels.data());
    if (fmt == SL_TEXTURE_RGB565)
        return gpu::FixedTexFormat::rgb565;
    if (fmt == SL_TEXTURE_RGB5A1)
        return gpu::FixedTexFormat::rgb5a1;
    return gpu::FixedTexFormat::rgba4444;
}

sl_result create_fixed_sink_with_driver(const sl_render_desc& desc, uint32_t max_meshes, uint32_t max_materials,
                                        uint32_t max_textures, bool hash, gpu::FixedDriver* driver, RenderSink** out) {
    if (!out || !driver)
        return SL_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    const uint32_t w = desc.width ? desc.width : 640;
    const uint32_t h = desc.height ? desc.height : 480;
    FixedSink* sink = mem_new<FixedSink>(hash, w, h, driver);
    if (!sink)
        return SL_ERROR_OUT_OF_MEMORY;
    const sl_result res = sink->init(max_meshes, max_materials, max_textures, desc.samples);
    if (res != SL_OK) {
        sink->release_driver_ownership();
        mem_delete(sink);
        return res;
    }
    *out = sink;
    return SL_OK;
}

sl_result create_fixed_sink(const sl_render_desc& desc, uint32_t max_meshes, uint32_t max_materials,
                            uint32_t max_textures, bool hash, RenderSink** out) {
    if (!out)
        return SL_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    gpu::FixedDriverDesc ddesc{};
    ddesc.width = desc.width ? desc.width : 640;
    ddesc.height = desc.height ? desc.height : 480;
    ddesc.samples = desc.samples > 1 ? desc.samples : 1;
    if (WindowSystem* ws = window_system())
        ddesc.native_window = ws->primary_native_window();
    gpu::FixedDriver* driver = nullptr;
    const sl_result dres =
        gpu::has_pvr_driver() ? gpu::create_pvr_driver(ddesc, &driver) : gpu::create_gl1_driver(ddesc, &driver);
    if (dres != SL_OK)
        return dres;
    const sl_result sres =
        create_fixed_sink_with_driver(desc, max_meshes, max_materials, max_textures, hash, driver, out);
    if (sres != SL_OK) {
        driver->destroy();
        SL_ERROR(log_module, "failed to initialize fixed-function sink (%s)", sl_result_string(sres));
        return sres;
    }
    SL_INFO(log_module, "fixed-function console sink active: %s (%ux%u, %ux AA)", driver->caps().device_name,
            static_cast<unsigned>(driver->caps().width), static_cast<unsigned>(driver->caps().height),
            static_cast<unsigned>(driver->active_samples()));
    return SL_OK;
}

} // namespace sonar::render

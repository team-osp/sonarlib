// SPDX-License-Identifier: GPL-3.0-or-later
// Backup OpenGL 3.3 / GLES 3.0 GPU backend test: device creation and caps, buffer upload/copy/readback,
// texture clear/upload/copy/blit/mipmaps/readback, MSAA resolve, transformed triangle with built-in GLSL shaders
// (verifying top-left origin match with Vulkan/SDL_GPU), textured quad, indirect draw and fences.
#include <gpu/device.hpp>
#include <sonar/shaders/builtin_shaders.hpp>

#include "sl_test.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace gpu = sonar::gpu;

namespace {

gpu::Device* open_gl() {
    gpu::DeviceDesc desc{};
    desc.backend = gpu::Backend::gl;
    gpu::Device* device = nullptr;
    REQUIRE_EQ(gpu::create_device(desc, &device), SL_OK);
    REQUIRE(device != nullptr);
    return device;
}

void close_gl(gpu::Device* device) {
    CHECK_EQ(device->live_objects(), 0u);
    device->destroy();
}

void finish(gpu::Device& device, gpu::CommandBuffer* cmd) {
    gpu::Fence* fence = device.submit_with_fence(cmd);
    REQUIRE(fence != nullptr);
    CHECK(device.wait(fence));
    CHECK(device.signaled(fence));
    device.release(fence);
}

gpu::TransferBuffer* staged(gpu::Device& device, const void* data, uint32_t size) {
    gpu::TransferBuffer* transfer = device.create_transfer_buffer({gpu::TransferUsage::upload, size, "gl staging"});
    REQUIRE(transfer != nullptr);
    void* mapped = device.map(transfer, false);
    REQUIRE(mapped != nullptr);
    std::memcpy(mapped, data, size);
    device.unmap(transfer);
    return transfer;
}

gpu::Texture* make_tex(gpu::Device& device, uint32_t usage, uint32_t w, uint32_t h, uint32_t mips = 1,
                       uint32_t samples = 1) {
    gpu::TextureDesc desc{};
    desc.format = gpu::Format::rgba8_unorm;
    desc.usage = usage;
    desc.width = w;
    desc.height = h;
    desc.mip_levels = mips;
    desc.samples = samples;
    gpu::Texture* tex = device.create_texture(desc);
    REQUIRE(tex != nullptr);
    return tex;
}

float edge(const float* a, const float* b, float px, float py) {
    return (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
}

} // namespace

TEST_CASE("gl: device and caps") {
    gpu::Device* device = open_gl();
    const gpu::Caps& caps = device->caps();
    CHECK_EQ(caps.backend, gpu::Backend::gl);
    CHECK(caps.driver[0] != '\0');
    CHECK((caps.shader_formats & (gpu::shader_glsl | gpu::shader_essl)) != 0);
    CHECK(!caps.ray_queries);
    CHECK(caps.vertex_index_counts_base);
    CHECK(device->supports_format(gpu::Format::rgba8_unorm, gpu::TextureType::tex2d,
                                  gpu::texture_sampler | gpu::texture_color_target));
    close_gl(device);
}

TEST_CASE("gl: buffer upload, copy and readback") {
    gpu::Device* device = open_gl();
    uint32_t src_data[16];
    for (uint32_t i = 0; i < 16; ++i)
        src_data[i] = 0x10203000u + i;
    gpu::TransferBuffer* xfer = staged(*device, src_data, sizeof src_data);
    gpu::Buffer* a = device->create_buffer({gpu::buffer_vertex, sizeof src_data, "a"});
    gpu::Buffer* b = device->create_buffer({gpu::buffer_vertex, sizeof src_data, "b"});
    REQUIRE(a != nullptr);
    REQUIRE(b != nullptr);

    gpu::CommandBuffer* cmd = device->acquire_command_buffer();
    gpu::CopyPass* copy = device->begin_copy_pass(cmd);
    CHECK(device->upload(copy, xfer, 0, {a, 0, sizeof src_data}, false));
    CHECK(device->copy(copy, {a, 16, 32}, b, 8, false));
    device->end_copy_pass(copy);
    finish(*device, cmd);

    uint32_t out[8] = {};
    REQUIRE_EQ(gpu::read_buffer(*device, {b, 8, 32}, out), SL_OK);
    for (uint32_t i = 0; i < 8; ++i)
        CHECK_EQ(out[i], src_data[4 + i]);

    device->release(b);
    device->release(a);
    device->release(xfer);
    close_gl(device);
}

TEST_CASE("gl: texture clear, upload, copy, blit, mipmaps and MSAA resolve") {
    gpu::Device* device = open_gl();
    constexpr uint32_t w = 8, h = 4;
    gpu::Texture* target = make_tex(*device, gpu::texture_color_target | gpu::texture_sampler, w, h, 3);
    gpu::Texture* copy_dst = make_tex(*device, gpu::texture_sampler | gpu::texture_color_target, w, h);

    uint8_t texels[w * h * 4];
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t p = (y * w + x) * 4;
            texels[p + 0] = static_cast<uint8_t>(x * 30);
            texels[p + 1] = static_cast<uint8_t>(y * 60);
            texels[p + 2] = 0x55;
            texels[p + 3] = 0xFF;
        }
    gpu::TransferBuffer* xfer = staged(*device, texels, sizeof texels);

    gpu::CommandBuffer* cmd = device->acquire_command_buffer();
    gpu::RenderPassDesc rp{};
    rp.color_count = 1;
    rp.color[0] = {target,  0,     0,    gpu::LoadOp::clear, gpu::StoreOp::store, {1.0f, 0.0f, 1.0f, 1.0f},
                   nullptr, false, false};
    gpu::RenderPass* pass = device->begin_render_pass(cmd, rp);
    REQUIRE(pass != nullptr);
    device->end_render_pass(pass);

    gpu::CopyPass* copy = device->begin_copy_pass(cmd);
    CHECK(device->upload(copy, {xfer, 0, 0, 0}, {target, 0, 0, 0, 0, 0, w, h, 1}, false));
    CHECK(device->copy(copy, {target, 0, 0, 1, 1, 0, 3, 2, 1}, {copy_dst, 0, 0, 2, 1, 0}, false));
    device->end_copy_pass(copy);
    CHECK(device->generate_mipmaps(cmd, target));
    finish(*device, cmd);

    uint8_t readback[3 * 2 * 4] = {};
    REQUIRE_EQ(gpu::read_texture(*device, {copy_dst, 0, 0, 2, 1, 0, 3, 2, 1}, readback, 0), SL_OK);
    for (uint32_t y = 0; y < 2; ++y)
        for (uint32_t x = 0; x < 3; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                CHECK_EQ(readback[(y * 3 + x) * 4 + c], texels[((y + 1) * w + (x + 1)) * 4 + c]);

    // Check mip 2 (2x1) got averaged from level 0.
    uint8_t mip2[2 * 1 * 4] = {};
    REQUIRE_EQ(gpu::read_texture(*device, {target, 2, 0, 0, 0, 0, 2, 1, 1}, mip2, 0), SL_OK);
    CHECK_EQ(mip2[2], 0x55);
    CHECK_EQ(mip2[3], 0xFF);

    // MSAA 4x clear & resolve.
    if (device->supports_samples(gpu::Format::rgba8_unorm, 4)) {
        gpu::Texture* ms = make_tex(*device, gpu::texture_color_target, w, h, 1, 4);
        gpu::Texture* res = make_tex(*device, gpu::texture_color_target | gpu::texture_sampler, w, h);
        gpu::CommandBuffer* mcmd = device->acquire_command_buffer();
        gpu::RenderPassDesc mrp{};
        mrp.color_count = 1;
        mrp.color[0] = {ms,  0,     0,    gpu::LoadOp::clear, gpu::StoreOp::resolve, {0.0f, 1.0f, 0.0f, 1.0f},
                        res, false, false};
        gpu::RenderPass* mp = device->begin_render_pass(mcmd, mrp);
        REQUIRE(mp != nullptr);
        device->end_render_pass(mp);
        finish(*device, mcmd);

        uint8_t out[w * h * 4] = {};
        REQUIRE_EQ(gpu::read_texture(*device, {res, 0, 0, 0, 0, 0, w, h, 1}, out, 0), SL_OK);
        for (uint32_t i = 0; i < w * h; ++i) {
            CHECK_EQ(out[i * 4 + 0], 0);
            CHECK_EQ(out[i * 4 + 1], 255);
            CHECK_EQ(out[i * 4 + 3], 255);
        }
        device->release(res);
        device->release(ms);
    }

    device->release(xfer);
    device->release(copy_dst);
    device->release(target);
    close_gl(device);
}

TEST_CASE("gl: draw transformed triangle and textured quad with built-in GLSL shaders") {
    gpu::Device* device = open_gl();
    constexpr uint32_t size = 32;
    gpu::Texture* target = make_tex(*device, gpu::texture_color_target | gpu::texture_sampler, size, size);

    const sl_shader_blob_set* vs_set = sl_shader_blob_library_find(&sonar::builtin_shaders, "transform.vert");
    const sl_shader_blob_set* fs_set = sl_shader_blob_library_find(&sonar::builtin_shaders, "vertex_color.frag");
    REQUIRE(vs_set != nullptr);
    REQUIRE(fs_set != nullptr);
    gpu::Shader* vs = gpu::create_shader(*device, *vs_set);
    gpu::Shader* fs = gpu::create_shader(*device, *fs_set);
    REQUIRE(vs != nullptr);
    REQUIRE(fs != nullptr);

    struct Vertex {
        float pos[3];
        float col[4];
    };
    gpu::GraphicsPipelineDesc pdesc{};
    pdesc.vertex = vs;
    pdesc.fragment = fs;
    pdesc.vertex_layout.buffers[0] = {sizeof(Vertex), false};
    pdesc.vertex_layout.buffer_count = 1;
    pdesc.vertex_layout.attributes[0] = {0, 0, gpu::VertexFormat::float3, 0};
    pdesc.vertex_layout.attributes[1] = {1, 0, gpu::VertexFormat::float4, sizeof(float) * 3};
    pdesc.vertex_layout.attribute_count = 2;
    pdesc.color_targets[0].format = gpu::Format::rgba8_unorm;
    pdesc.color_target_count = 1;
    gpu::GraphicsPipeline* pipe = device->create_pipeline(pdesc);
    REQUIRE(pipe != nullptr);

    const Vertex verts[3] = {
        {{-1.0f, -1.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{1.0f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{-1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 1.0f}},
    };
    constexpr float scale = 0.75f, move_x = 0.125f, move_y = -0.0625f;
    const float mat[16] = {scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, 1, 0, move_x, move_y, 0, 1};
    gpu::Buffer* vb = device->create_buffer({gpu::buffer_vertex, sizeof verts, "tri"});
    gpu::TransferBuffer* xfer = staged(*device, verts, sizeof verts);

    const gpu::IndirectDraw ind = {3, 1, 0, 0};
    gpu::Buffer* ib = device->create_buffer({gpu::buffer_indirect, sizeof ind, "ind"});
    gpu::TransferBuffer* ixfer = staged(*device, &ind, sizeof ind);

    gpu::CommandBuffer* cmd = device->acquire_command_buffer();
    gpu::CopyPass* copy = device->begin_copy_pass(cmd);
    CHECK(device->upload(copy, xfer, 0, {vb, 0, sizeof verts}, false));
    CHECK(device->upload(copy, ixfer, 0, {ib, 0, sizeof ind}, false));
    device->end_copy_pass(copy);

    gpu::RenderPassDesc rp{};
    rp.color_count = 1;
    rp.color[0] = {target, 0, 0, gpu::LoadOp::clear, gpu::StoreOp::store, {0, 0, 0, 1}, nullptr, false, false};
    gpu::RenderPass* pass = device->begin_render_pass(cmd, rp);
    device->bind_pipeline(pass, pipe);
    const gpu::BufferBinding bind = {vb, 0};
    device->bind_vertex_buffers(pass, 0, &bind, 1);
    device->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, mat, sizeof mat);
    device->draw_indirect(pass, ib, 0, 1);
    device->end_render_pass(pass);
    finish(*device, cmd);

    uint8_t out[size * size * 4] = {};
    REQUIRE_EQ(gpu::read_texture(*device, {target, 0, 0, 0, 0, 0, size, size, 1}, out, 0), SL_OK);

    // Exact top-left row-0 barycentric check matching tests/gpu/device_test.cpp!
    float corners[3][2];
    for (int i = 0; i < 3; ++i) {
        corners[i][0] = verts[i].pos[0] * scale + move_x;
        corners[i][1] = verts[i].pos[1] * scale + move_y;
    }
    const float area = edge(corners[0], corners[1], corners[2][0], corners[2][1]);
    constexpr float pixel = 2.0f / size;
    uint32_t inside = 0, wrong = 0;
    for (uint32_t y = 0; y < size; ++y)
        for (uint32_t x = 0; x < size; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) * pixel - 1.0f;
            const float py = 1.0f - (static_cast<float>(y) + 0.5f) * pixel;
            const float w[3] = {edge(corners[1], corners[2], px, py) / area,
                                edge(corners[2], corners[0], px, py) / area,
                                edge(corners[0], corners[1], px, py) / area};
            bool near_edge = false, in = true;
            for (int i = 0; i < 3; ++i) {
                const float* a = corners[(i + 1) % 3];
                const float* b = corners[(i + 2) % 3];
                const float height_over = std::fabs(area) / std::hypot(b[0] - a[0], b[1] - a[1]);
                near_edge = near_edge || std::fabs(w[i]) * height_over < 0.02f * pixel;
                in = in && w[i] > 0.0f;
            }
            if (near_edge)
                continue;
            const uint8_t* p = out + (y * size + x) * 4;
            if (!in) {
                if (p[0] != 0 || p[1] != 0 || p[2] != 0 || p[3] != 255)
                    ++wrong;
            } else {
                ++inside;
                for (int c = 0; c < 3; ++c) {
                    const int expect = static_cast<int>(std::lround(w[c] * 255.0f));
                    if (std::abs(static_cast<int>(p[c]) - expect) > 2)
                        ++wrong;
                }
            }
        }
    CHECK(inside > 100u);
    CHECK_EQ(wrong, 0u);

    device->release(ixfer);
    device->release(ib);
    device->release(xfer);
    device->release(vb);
    device->release(pipe);
    device->release(fs);
    device->release(vs);
    device->release(target);
    close_gl(device);
}

TEST_CASE("gl: textured quad with sampler") {
    gpu::Device* device = open_gl();
    // 2x2 source texture: top-left red, top-right green, bottom-left blue, bottom-right white.
    const uint8_t src_px[4 * 4] = {
        255, 0, 0,   255, 0,   255, 0,   255, // row 0 (top)
        0,   0, 255, 255, 255, 255, 255, 255, // row 1 (bottom)
    };
    gpu::Texture* src = make_tex(*device, gpu::texture_sampler, 2, 2);
    gpu::Texture* dst = make_tex(*device, gpu::texture_color_target | gpu::texture_sampler, 4, 4);
    gpu::SamplerDesc sdesc{};
    sdesc.min_filter = gpu::Filter::nearest;
    sdesc.mag_filter = gpu::Filter::nearest;
    gpu::Sampler* smp = device->create_sampler(sdesc);
    REQUIRE(smp != nullptr);

    const sl_shader_blob_set* vs_set = sl_shader_blob_library_find(&sonar::builtin_shaders, "ui.vert");
    const sl_shader_blob_set* fs_set = sl_shader_blob_library_find(&sonar::builtin_shaders, "textured.frag");
    REQUIRE(vs_set != nullptr);
    REQUIRE(fs_set != nullptr);
    gpu::Shader* vs = gpu::create_shader(*device, *vs_set);
    gpu::Shader* fs = gpu::create_shader(*device, *fs_set);
    REQUIRE(vs != nullptr);
    REQUIRE(fs != nullptr);

    struct UiVert {
        float pos[2];
        float uv[2];
        float col[4];
    };
    // ui.vert maps pos * scale_offset.xy + scale_offset.zw to clip; use identity clip with scale=(1,1), offset=(0,0).
    const UiVert quad[6] = {
        {{-1, 1}, {0, 0}, {1, 1, 1, 1}},  {{1, 1}, {1, 0}, {1, 1, 1, 1}}, {{-1, -1}, {0, 1}, {1, 1, 1, 1}},
        {{-1, -1}, {0, 1}, {1, 1, 1, 1}}, {{1, 1}, {1, 0}, {1, 1, 1, 1}}, {{1, -1}, {1, 1}, {1, 1, 1, 1}},
    };
    const float scale_offset[4] = {1.0f, 1.0f, 0.0f, 0.0f};
    gpu::GraphicsPipelineDesc pdesc{};
    pdesc.vertex = vs;
    pdesc.fragment = fs;
    pdesc.vertex_layout.buffers[0] = {sizeof(UiVert), false};
    pdesc.vertex_layout.buffer_count = 1;
    pdesc.vertex_layout.attributes[0] = {0, 0, gpu::VertexFormat::float2, 0};
    pdesc.vertex_layout.attributes[1] = {1, 0, gpu::VertexFormat::float2, sizeof(float) * 2};
    pdesc.vertex_layout.attributes[2] = {2, 0, gpu::VertexFormat::float4, sizeof(float) * 4};
    pdesc.vertex_layout.attribute_count = 3;
    pdesc.color_targets[0].format = gpu::Format::rgba8_unorm;
    pdesc.color_target_count = 1;
    gpu::GraphicsPipeline* pipe = device->create_pipeline(pdesc);
    REQUIRE(pipe != nullptr);

    gpu::Buffer* vb = device->create_buffer({gpu::buffer_vertex, sizeof quad, "quad"});
    gpu::TransferBuffer* vxfer = staged(*device, quad, sizeof quad);
    gpu::TransferBuffer* txfer = staged(*device, src_px, sizeof src_px);

    gpu::CommandBuffer* cmd = device->acquire_command_buffer();
    gpu::CopyPass* copy = device->begin_copy_pass(cmd);
    CHECK(device->upload(copy, vxfer, 0, {vb, 0, sizeof quad}, false));
    CHECK(device->upload(copy, {txfer, 0, 0, 0}, {src, 0, 0, 0, 0, 0, 2, 2, 1}, false));
    device->end_copy_pass(copy);

    gpu::RenderPassDesc rp{};
    rp.color_count = 1;
    rp.color[0] = {dst, 0, 0, gpu::LoadOp::clear, gpu::StoreOp::store, {0, 0, 0, 0}, nullptr, false, false};
    gpu::RenderPass* pass = device->begin_render_pass(cmd, rp);
    device->bind_pipeline(pass, pipe);
    const gpu::BufferBinding vbind = {vb, 0};
    device->bind_vertex_buffers(pass, 0, &vbind, 1);
    const gpu::TextureSamplerBinding sbind = {src, smp};
    device->bind_samplers(pass, gpu::ShaderStage::fragment, 0, &sbind, 1);
    device->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, scale_offset, sizeof scale_offset);
    device->draw(pass, 6, 1, 0, 0);
    device->end_render_pass(pass);
    finish(*device, cmd);

    uint8_t out[4 * 4 * 4] = {};
    REQUIRE_EQ(gpu::read_texture(*device, {dst, 0, 0, 0, 0, 0, 4, 4, 1}, out, 0), SL_OK);
    // Check all four quadrants match the 2x2 source orientation (top-left red, top-right green, bottom-left blue,
    // bottom-right white).
    CHECK_EQ(out[(0 * 4 + 0) * 4 + 0], 255);
    CHECK_EQ(out[(0 * 4 + 0) * 4 + 1], 0);
    CHECK_EQ(out[(0 * 4 + 3) * 4 + 1], 255);
    CHECK_EQ(out[(3 * 4 + 0) * 4 + 2], 255);
    CHECK_EQ(out[(3 * 4 + 3) * 4 + 0], 255);
    CHECK_EQ(out[(3 * 4 + 3) * 4 + 1], 255);
    CHECK_EQ(out[(3 * 4 + 3) * 4 + 2], 255);

    device->release(txfer);
    device->release(vxfer);
    device->release(vb);
    device->release(pipe);
    device->release(fs);
    device->release(vs);
    device->release(smp);
    device->release(dst);
    device->release(src);
    close_gl(device);
}

TEST_CASE("gl: compute pipeline dispatch and hardware GPU timer queries") {
    gpu::Device* device = open_gl();
    const gpu::Caps& caps = device->caps();
    if (caps.compute && (caps.shader_formats & gpu::shader_glsl)) {
        static const char compute_src[] =
            "#version 430 core\n"
            "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n"
            "layout(std430, binding = 0) readonly buffer InBuf { uint v[]; } sl_cs_ssbo0;\n"
            "layout(std430, binding = 4) buffer OutBuf { uint v[]; } sl_cs_rwssbo0;\n"
            "void main() {\n"
            "    uint i = gl_GlobalInvocationID.x;\n"
            "    sl_cs_rwssbo0.v[i] = sl_cs_ssbo0.v[i] * 3u + 7u;\n"
            "}\n";
        gpu::ComputePipelineDesc cdesc{};
        cdesc.format = gpu::shader_glsl;
        cdesc.code = compute_src;
        cdesc.code_size = sizeof(compute_src) - 1;
        cdesc.entry = "main";
        cdesc.storage_buffers = 1;
        cdesc.write_storage_buffers = 1;
        cdesc.threads_x = 1;
        cdesc.threads_y = 1;
        cdesc.threads_z = 1;
        cdesc.debug_name = "gl_compute_test";
        gpu::ComputePipeline* cpipe = device->create_compute_pipeline(cdesc);
        REQUIRE(cpipe != nullptr);

        uint32_t in_vals[16];
        for (uint32_t i = 0; i < 16; ++i)
            in_vals[i] = i + 10u;
        gpu::Buffer* in_buf = device->create_buffer({gpu::buffer_compute_read, sizeof in_vals, "cs_in"});
        gpu::Buffer* out_buf = device->create_buffer({gpu::buffer_compute_write, sizeof in_vals, "cs_out"});
        gpu::TransferBuffer* xfer = staged(*device, in_vals, sizeof in_vals);
        REQUIRE(in_buf != nullptr);
        REQUIRE(out_buf != nullptr);

        gpu::CommandBuffer* cmd = device->acquire_command_buffer();
        gpu::CopyPass* copy = device->begin_copy_pass(cmd);
        CHECK(device->upload(copy, xfer, 0, {in_buf, 0, sizeof in_vals}, true));
        device->end_copy_pass(copy);

        const gpu::WriteBufferBinding out_bind{out_buf, false};
        gpu::ComputePass* cp = device->begin_compute_pass(cmd, &out_bind, 1);
        REQUIRE(cp != nullptr);
        device->bind_pipeline(cp, cpipe);
        device->bind_storage_buffers(cp, 0, &in_buf, 1);
        device->dispatch(cp, 16, 1, 1);
        device->end_compute_pass(cp);
        finish(*device, cmd);

        uint32_t out_vals[16] = {};
        REQUIRE_EQ(gpu::read_buffer(*device, {out_buf, 0, sizeof out_vals}, out_vals), SL_OK);
        for (uint32_t i = 0; i < 16; ++i)
            CHECK_EQ(out_vals[i], in_vals[i] * 3u + 7u);

        device->release(xfer);
        device->release(out_buf);
        device->release(in_buf);
        device->release(cpipe);
    }

    if (caps.timestamp_queries) {
        gpu::Texture* target = make_tex(*device, gpu::texture_color_target, 32, 32);
        uint64_t seq = 0;
        uint64_t measured_ns = 0;
        for (int i = 0; i < 6 && measured_ns == 0; ++i) {
            gpu::CommandBuffer* cmd = device->acquire_command_buffer();
            gpu::RenderPassDesc rp{};
            rp.color_count = 1;
            rp.color[0] = {target,  0,     0,    gpu::LoadOp::clear, gpu::StoreOp::store, {0.2f, 0.4f, 0.6f, 1.0f},
                           nullptr, false, false};
            gpu::RenderPass* pass = device->begin_render_pass(cmd, rp);
            REQUIRE(pass != nullptr);
            device->end_render_pass(pass);
            finish(*device, cmd);
            measured_ns = device->take_gpu_time_ns(&seq);
        }
        CHECK(seq > 0);
        CHECK(measured_ns > 0);
        device->release(target);
    }

    close_gl(device);
}

TEST_CASE("gl: FBO cache restores draw and read buffers after depth-only and blit reuse") {
    gpu::Device* device = open_gl();
    constexpr uint32_t layers = 136;
    gpu::TextureDesc depth_desc{};
    depth_desc.type = gpu::TextureType::tex2d_array;
    depth_desc.format = gpu::Format::d32_float;
    depth_desc.usage = gpu::texture_depth_target;
    depth_desc.width = 4;
    depth_desc.height = 4;
    depth_desc.depth_or_layers = layers;
    depth_desc.mip_levels = 1;
    depth_desc.samples = 1;
    gpu::Texture* depth_arr = device->create_texture(depth_desc);
    REQUIRE(depth_arr != nullptr);

    gpu::Texture* target = make_tex(*device, gpu::texture_color_target | gpu::texture_sampler, 4, 4);
    gpu::Texture* red = make_tex(*device, gpu::texture_color_target | gpu::texture_sampler, 4, 4);
    gpu::Texture* sink = make_tex(*device, gpu::texture_color_target | gpu::texture_sampler, 4, 4);

    const auto clear_tex = [&](gpu::CommandBuffer* cmd, gpu::Texture* tex, gpu::Color c) {
        gpu::RenderPassDesc rp{};
        rp.color_count = 1;
        rp.color[0] = {tex, 0, 0, gpu::LoadOp::clear, gpu::StoreOp::store, c, nullptr, false, false};
        gpu::RenderPass* pass = device->begin_render_pass(cmd, rp);
        REQUIRE(pass != nullptr);
        device->end_render_pass(pass);
    };
    const auto fill_cache_with_depth_only = [&](gpu::CommandBuffer* cmd) {
        for (uint32_t l = 0; l < layers; ++l) {
            gpu::RenderPassDesc rp{};
            rp.color_count = 0;
            rp.depth = {depth_arr,
                        gpu::LoadOp::clear,
                        gpu::StoreOp::store,
                        gpu::LoadOp::dont_care,
                        gpu::StoreOp::dont_care,
                        1.0f,
                        0,
                        false,
                        l};
            gpu::RenderPass* pass = device->begin_render_pass(cmd, rp);
            REQUIRE(pass != nullptr);
            device->end_render_pass(pass);
        }
    };
    const auto blit_full = [&](gpu::CommandBuffer* cmd, gpu::Texture* src, gpu::Texture* dst) {
        gpu::BlitDesc b{};
        b.source = {src, 0, 0, 0, 0, 0, 4, 4, 1};
        b.destination = {dst, 0, 0, 0, 0, 0, 4, 4, 1};
        b.filter = gpu::Filter::nearest;
        b.load = gpu::LoadOp::dont_care;
        CHECK(device->blit(cmd, b));
    };

    // Case 1: target is read via GL_READ_FRAMEBUFFER by evicting a depth-only (GL_DRAW_BUFFER0=GL_NONE) FBO,
    // then written via GL_DRAW_FRAMEBUFFER blit. target must receive red instead of keeping stale green.
    {
        gpu::CommandBuffer* cmd = device->acquire_command_buffer();
        clear_tex(cmd, target, {0.0f, 1.0f, 0.0f, 1.0f});
        clear_tex(cmd, red, {1.0f, 0.0f, 0.0f, 1.0f});
        fill_cache_with_depth_only(cmd);
        blit_full(cmd, target, sink);
        blit_full(cmd, red, target);
        finish(*device, cmd);

        uint8_t px[4 * 4 * 4] = {};
        REQUIRE_EQ(gpu::read_texture(*device, {target, 0, 0, 0, 0, 0, 4, 4, 1}, px, 0), SL_OK);
        CHECK_EQ(px[0], 255);
        CHECK_EQ(px[1], 0);
        CHECK_EQ(px[2], 0);
        CHECK_EQ(px[3], 255);
    }

    // Case 2: same eviction path followed by a color render pass clear (bind_cached_fbo cache hit).
    {
        gpu::CommandBuffer* cmd = device->acquire_command_buffer();
        fill_cache_with_depth_only(cmd);
        blit_full(cmd, target, sink);
        clear_tex(cmd, target, {0.0f, 0.0f, 1.0f, 1.0f});
        finish(*device, cmd);

        uint8_t px[4 * 4 * 4] = {};
        REQUIRE_EQ(gpu::read_texture(*device, {target, 0, 0, 0, 0, 0, 4, 4, 1}, px, 0), SL_OK);
        CHECK_EQ(px[0], 0);
        CHECK_EQ(px[1], 0);
        CHECK_EQ(px[2], 255);
        CHECK_EQ(px[3], 255);
    }

    // Case 3: target is cached via GL_DRAW_FRAMEBUFFER first after depth-only eviction, then read via
    // GL_READ_FRAMEBUFFER blit. sink must receive red instead of keeping stale green.
    {
        gpu::CommandBuffer* cmd = device->acquire_command_buffer();
        clear_tex(cmd, sink, {0.0f, 1.0f, 0.0f, 1.0f});
        fill_cache_with_depth_only(cmd);
        blit_full(cmd, red, target);
        blit_full(cmd, target, sink);
        finish(*device, cmd);

        uint8_t px[4 * 4 * 4] = {};
        REQUIRE_EQ(gpu::read_texture(*device, {sink, 0, 0, 0, 0, 0, 4, 4, 1}, px, 0), SL_OK);
        CHECK_EQ(px[0], 255);
        CHECK_EQ(px[1], 0);
        CHECK_EQ(px[2], 0);
        CHECK_EQ(px[3], 255);
    }

    device->release(sink);
    device->release(red);
    device->release(target);
    device->release(depth_arr);
    close_gl(device);
}

TEST_CASE("gl: Backend::any falls back to OpenGL when the primary driver is unavailable") {
    gpu::DeviceDesc desc{};
    desc.backend = gpu::Backend::any;
    desc.driver = "nonexistent_driver";
    gpu::Device* device = nullptr;
    REQUIRE_EQ(gpu::create_device(desc, &device), SL_OK);
    REQUIRE(device != nullptr);
    CHECK_EQ(device->caps().backend, gpu::Backend::gl);
    close_gl(device);
}

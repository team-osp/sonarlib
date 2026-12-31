// SPDX-License-Identifier: GPL-3.0-or-later
// The overlay's GPU renderer drawing into an offscreen target, as it draws over a swapchain image: the viewport
// scaled to the target, vertex colors, premultiplied alpha blending as RmlUi's colors are, clip rectangles, whole and
// partial texture updates, textures resized under their id, unknown and destroyed textures, and every object released;
// and RmlUi's effects, streams made by hand: clip masks, transforms, layers composited with filters, gradients, the
// canvas a stream reading the base gets, baked spans, and the effects' textures made only when used.
// Needs a GPU the sdlgpu backend can use; without one every case fails rather than skips.
#include <gpu/device.hpp>

#include "render/ui_renderer.hpp"

#include "sl_test.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace gpu = sonar::gpu;
namespace ui = sonar::ui;
using sonar::render::UiRenderer;

namespace {

gpu::Device* open() {
    gpu::DeviceDesc desc{};
    desc.backend = gpu::Backend::sdlgpu;
    desc.debug = true;
    gpu::Device* device = nullptr;
    REQUIRE_EQ(gpu::create_device(desc, &device), SL_OK);
    REQUIRE(device != nullptr);
    return device;
}

// The target is twice the overlay's viewport, which sits at (10, 20) in the draw data's coordinates.
constexpr uint32_t target_w = 64, target_h = 32;
constexpr float origin_x = 10, origin_y = 20, view_w = 32, view_h = 16;

// Colors as the draw data holds them, ABGR in memory order RGBA, premultiplied: half green is green 128 at alpha 128.
constexpr uint32_t white = 0xffffffff, red = 0xff0000ff, half_green = 0x80008000, half_blue = 0x80800000;

struct Rgba {
    uint8_t r, g, b, a;
};

// Geometry for one frame: quads, each its own command.
struct Frame {
    ui::UiVertex vertices[64];
    uint16_t indices[96];
    ui::UiCommand commands[16];
    uint32_t vertex_count = 0, index_count = 0, command_count = 0;

    // A quad over viewport units (x0, y0)-(x1, y1) with uv 0 to 1, clipped to clip (relative to the viewport).
    void quad(float x0, float y0, float x1, float y1, uint32_t color, uint64_t texture,
              const float (&clip)[4] = {0, 0, view_w, view_h}) {
        const uint32_t base = vertex_count;
        const float ax = origin_x + x0, ay = origin_y + y0, bx = origin_x + x1, by = origin_y + y1;
        vertices[vertex_count++] = {ax, ay, 0, 0, color};
        vertices[vertex_count++] = {bx, ay, 1, 0, color};
        vertices[vertex_count++] = {bx, by, 1, 1, color};
        vertices[vertex_count++] = {ax, by, 0, 1, color};
        ui::UiCommand& c = commands[command_count++];
        c = {{clip[0], clip[1], clip[2], clip[3]}, texture, index_count, 6, base, 4};
        for (uint16_t i : {uint16_t{0}, uint16_t{1}, uint16_t{2}, uint16_t{0}, uint16_t{2}, uint16_t{3}})
            indices[index_count++] = i; // vertex_offset adds the quad's base
    }

    ui::UiDrawData data() const {
        ui::UiDrawData d{};
        d.vertices = vertices;
        d.vertex_count = vertex_count;
        d.indices = indices;
        d.index_count = index_count;
        d.commands = commands;
        d.command_count = command_count;
        d.display_pos[0] = origin_x;
        d.display_pos[1] = origin_y;
        d.display_size[0] = view_w;
        d.display_size[1] = view_h;
        return d;
    }
};

// Clears the target to opaque black, draws the renderer's last geometry over it and reads it back.
void draw_and_read(gpu::Device& device, UiRenderer& renderer, gpu::Texture* target, Rgba (&out)[target_h][target_w]) {
    gpu::CommandBuffer* cmd = device.acquire_command_buffer();
    REQUIRE(cmd != nullptr);
    gpu::RenderPassDesc clear{};
    clear.color[0] = {target, 0, 0, gpu::LoadOp::clear, gpu::StoreOp::store, {0, 0, 0, 1}, nullptr, false, false};
    clear.color_count = 1;
    gpu::RenderPass* pass = device.begin_render_pass(cmd, clear);
    REQUIRE(pass != nullptr);
    device.end_render_pass(pass);
    renderer.draw_over(cmd, target, target_w, target_h);
    gpu::Fence* fence = device.submit_with_fence(cmd);
    REQUIRE(fence != nullptr);
    CHECK(device.wait(fence));
    device.release(fence);
    gpu::TextureRegion region{};
    region.texture = target;
    region.width = target_w;
    region.height = target_h;
    REQUIRE_EQ(gpu::read_texture(device, region, out, 0), SL_OK);
}

void check_pixel(const Rgba (&image)[target_h][target_w], uint32_t x, uint32_t y, Rgba want, int tolerance = 2) {
    const Rgba got = image[y][x];
    const auto near = [&](uint8_t a, uint8_t b) { return std::abs(int{a} - int{b}) <= tolerance; };
    if (!near(got.r, want.r) || !near(got.g, want.g) || !near(got.b, want.b) || !near(got.a, want.a)) {
        CHECK_EQ(got.r, want.r);
        CHECK_EQ(got.g, want.g);
        CHECK_EQ(got.b, want.b);
        CHECK_EQ(got.a, want.a);
    }
}

ui::UiTexture whole(uint64_t id, uint32_t width, uint32_t height, const uint32_t* pixels) {
    return {id, 1, width, height, reinterpret_cast<const uint8_t*>(pixels), 0, 0, width, height};
}

} // namespace

TEST_CASE("gpu: the overlay's renderer draws its geometry over a target") {
    gpu::Device* device = open();
    {
        UiRenderer renderer(*device);
        REQUIRE(renderer.init());
        gpu::TextureDesc desc{};
        desc.format = gpu::Format::rgba8_unorm;
        desc.usage = gpu::texture_color_target;
        desc.width = target_w;
        desc.height = target_h;
        gpu::Texture* target = device->create_texture(desc);
        REQUIRE(target != nullptr);
        static Rgba image[target_h][target_w];

        const uint32_t white4[16] = {white, white, white, white, white, white, white, white,
                                     white, white, white, white, white, white, white, white};
        renderer.texture_update(whole(1, 4, 4, white4));
        // Texels red, green; blue, white, sampled at their centers by a quad of 2x2 pixels.
        const uint32_t quad2[4] = {0xff0000ff, 0xff00ff00, 0xffff0000, white};
        renderer.texture_update(whole(2, 2, 2, quad2));
        CHECK_EQ(renderer.texture_count(), 2u);

        Frame frame;
        frame.quad(0, 0, 16, 8, red, 1);                                  // the top left quarter, opaque
        frame.quad(8, 0, 12, 4, half_blue, 1);                            // half blue over the red, pixels 16-24
        frame.quad(0, 0, view_w, view_h, half_green, 1, {16, 8, 32, 16}); // everything, clipped to the bottom right
        frame.quad(24, 0, 25, 1, white, 2);                               // texture 2 at pixels (48, 0)-(50, 2)
        frame.quad(0, 0, view_w, view_h, white, 99);                      // no such texture: skipped
        frame.quad(0, 0, view_w, view_h, white, 1, {4, 4, 4, 12});        // empty clip: skipped
        renderer.draw(frame.data());
        CHECK_EQ(renderer.command_count(), 6u);
        draw_and_read(*device, renderer, target, image);
        check_pixel(image, 5, 5, {255, 0, 0, 255});
        check_pixel(image, 20, 4, {127, 0, 128, 255}); // blue 128 + red 255 x (1 - 128/255)
        check_pixel(image, 24, 4, {255, 0, 0, 255});
        check_pixel(image, 31, 15, {255, 0, 0, 255});
        check_pixel(image, 32, 15, {0, 0, 0, 255});   // outside the red quad, above the clip
        check_pixel(image, 31, 16, {0, 0, 0, 255});   // left of the clip
        check_pixel(image, 40, 20, {0, 128, 0, 255}); // half green over black; alpha stays covered
        check_pixel(image, 63, 31, {0, 128, 0, 255});
        check_pixel(image, 48, 0, {255, 0, 0, 255});
        check_pixel(image, 49, 0, {0, 255, 0, 255});
        check_pixel(image, 48, 1, {0, 0, 255, 255});
        check_pixel(image, 49, 1, {255, 255, 255, 255});
        check_pixel(image, 50, 0, {0, 0, 0, 255});

        // A partial update rewrites its rectangle alone, whatever else the overlay's pixels now hold.
        const uint32_t yellow = 0xff00ffff, magenta = 0xffff00ff;
        const uint32_t changed[4] = {yellow, yellow, yellow, magenta};
        renderer.texture_update({2, 2, 2, 2, reinterpret_cast<const uint8_t*>(changed), 1, 1, 1, 1});
        draw_and_read(*device, renderer, target, image);
        check_pixel(image, 48, 0, {255, 0, 0, 255});
        check_pixel(image, 49, 0, {0, 255, 0, 255});
        check_pixel(image, 48, 1, {0, 0, 255, 255});
        check_pixel(image, 49, 1, {255, 0, 255, 255});

        // An update outside the texture is ignored; a new size under the same id makes the texture anew, whole.
        renderer.texture_update({2, 3, 2, 2, reinterpret_cast<const uint8_t*>(changed), 1, 1, 2, 1});
        CHECK_EQ(renderer.texture_count(), 2u);
        const uint32_t yellow4[16] = {yellow, yellow, yellow, yellow, yellow, yellow, yellow, yellow,
                                      yellow, yellow, yellow, yellow, yellow, yellow, yellow, yellow};
        renderer.texture_update({2, 4, 4, 4, reinterpret_cast<const uint8_t*>(yellow4), 3, 3, 1, 1});
        CHECK_EQ(renderer.texture_count(), 2u);
        draw_and_read(*device, renderer, target, image);
        check_pixel(image, 48, 0, {255, 255, 0, 255});
        check_pixel(image, 49, 1, {255, 255, 0, 255});

        // A destroyed texture's commands are skipped; the rest still draw.
        renderer.texture_destroy(1);
        renderer.texture_destroy(1);
        CHECK_EQ(renderer.texture_count(), 1u);
        draw_and_read(*device, renderer, target, image);
        check_pixel(image, 5, 5, {0, 0, 0, 255});
        check_pixel(image, 40, 20, {0, 0, 0, 255});
        check_pixel(image, 48, 0, {255, 255, 0, 255});

        // A hidden overlay hands over no geometry: nothing is drawn.
        renderer.draw(ui::UiDrawData{});
        CHECK_EQ(renderer.command_count(), 0u);
        draw_and_read(*device, renderer, target, image);
        check_pixel(image, 48, 0, {0, 0, 0, 255});

        device->release(target);
    }
    CHECK_EQ(device->live_objects(), 0u);
    device->destroy();
}

TEST_CASE("gpu: the overlay's renderer grows its buffers for larger frames") {
    gpu::Device* device = open();
    {
        UiRenderer renderer(*device);
        REQUIRE(renderer.init());
        const uint32_t pixel = white;
        renderer.texture_update(whole(1, 1, 1, &pixel));
        gpu::TextureDesc desc{};
        desc.format = gpu::Format::rgba8_unorm;
        desc.usage = gpu::texture_color_target;
        desc.width = target_w;
        desc.height = target_h;
        gpu::Texture* target = device->create_texture(desc);
        REQUIRE(target != nullptr);
        static Rgba image[target_h][target_w];

        // 8192 quads: more vertices and indices than the first buffers hold. The last quad is the one checked.
        constexpr uint32_t quads = 8192;
        static ui::UiVertex vertices[quads * 4];
        static uint16_t indices[quads * 6];
        for (uint32_t q = 0; q < quads; ++q) {
            const bool last = q == quads - 1;
            const float x0 = origin_x + (last ? 16.0f : 0.0f), x1 = x0 + 1.0f;
            const uint32_t color = last ? red : 0;
            vertices[q * 4 + 0] = {x0, origin_y, 0, 0, color};
            vertices[q * 4 + 1] = {x1, origin_y, 1, 0, color};
            vertices[q * 4 + 2] = {x1, origin_y + 1, 1, 1, color};
            vertices[q * 4 + 3] = {x0, origin_y + 1, 0, 1, color};
        }
        // Commands of 8192 vertices each, their indices 16-bit from each command's vertex offset.
        static ui::UiCommand commands[quads * 4 / 8192];
        constexpr uint32_t corners[6] = {0, 1, 2, 0, 2, 3};
        for (uint32_t c = 0; c < quads * 4 / 8192; ++c) {
            for (uint32_t i = 0; i < 2048; ++i)
                for (uint32_t k = 0; k < 6; ++k)
                    indices[(c * 2048 + i) * 6 + k] = static_cast<uint16_t>(i * 4 + corners[k]);
            commands[c] = {{0, 0, view_w, view_h}, 1, c * 2048 * 6, 2048 * 6, c * 8192, 8192};
        }
        ui::UiDrawData data{};
        data.vertices = vertices;
        data.vertex_count = quads * 4;
        data.indices = indices;
        data.index_count = quads * 6;
        data.commands = commands;
        data.command_count = quads * 4 / 8192;
        data.display_pos[0] = origin_x;
        data.display_pos[1] = origin_y;
        data.display_size[0] = view_w;
        data.display_size[1] = view_h;
        // The first command alone, then all four: the buffers grow once and once more.
        ui::UiDrawData first = data;
        first.vertex_count = 8192;
        first.index_count = 2048 * 6;
        first.command_count = 1;
        renderer.draw(first);
        CHECK_EQ(renderer.command_count(), 1u);
        renderer.draw(data);
        CHECK_EQ(renderer.command_count(), 4u);
        draw_and_read(*device, renderer, target, image);
        check_pixel(image, 32, 0, {255, 0, 0, 255});
        check_pixel(image, 33, 1, {255, 0, 0, 255});
        check_pixel(image, 34, 0, {0, 0, 0, 255});
        device->release(target);
    }
    CHECK_EQ(device->live_objects(), 0u);
    device->destroy();
}

// ---- Effects -------------------------------------------------------------------------------------------------------

namespace {

constexpr float full_clip[4] = {0, 0, view_w, view_h};

// One frame's stream of operations, made by hand as the overlay's render interface makes them. Positions are
// viewport units from the viewport's top left corner; the target has 2 pixels a unit.
struct Stream {
    ui::UiVertex vertices[64];
    uint16_t indices[96];
    ui::UiCommand commands[32];
    ui::UiTransform transforms[4];
    ui::UiFilter filters[8];
    ui::UiGradient gradients[4];
    uint32_t vertex_count = 0, index_count = 0, command_count = 0, transform_count = 0, filter_count = 0,
             gradient_count = 0;

    ui::UiCommand& op(ui::UiOp o, const float (&clip)[4] = full_clip) {
        ui::UiCommand& c = commands[command_count++];
        c = ui::UiCommand{};
        std::memcpy(c.clip, clip, sizeof c.clip);
        c.op = o;
        return c;
    }
    // A quad drawn with texture, its uv (u0, v0)-(u1, v1).
    ui::UiCommand& quad(float x0, float y0, float x1, float y1, uint32_t color, uint64_t texture, float u0 = 0,
                        float v0 = 0, float u1 = 1, float v1 = 1) {
        const uint32_t base = vertex_count;
        const float ax = origin_x + x0, ay = origin_y + y0, bx = origin_x + x1, by = origin_y + y1;
        vertices[vertex_count++] = {ax, ay, u0, v0, color};
        vertices[vertex_count++] = {bx, ay, u1, v0, color};
        vertices[vertex_count++] = {bx, by, u1, v1, color};
        vertices[vertex_count++] = {ax, by, u0, v1, color};
        ui::UiCommand& c = op(ui::UiOp::draw);
        c.texture = texture;
        c.first_index = index_count;
        c.index_count = 6;
        c.vertex_offset = base;
        c.vertex_count = 4;
        for (uint16_t i : {uint16_t{0}, uint16_t{1}, uint16_t{2}, uint16_t{0}, uint16_t{2}, uint16_t{3}})
            indices[index_count++] = i;
        return c;
    }
    ui::UiCommand& mask(ui::UiMaskOp mask_op, float x0, float y0, float x1, float y1) {
        ui::UiCommand& c = quad(x0, y0, x1, y1, white, 0);
        c.op = ui::UiOp::clip_mask;
        c.mask_op = mask_op;
        return c;
    }
    ui::UiCommand& composite(uint32_t source, uint32_t destination, ui::UiBlend blend,
                             std::initializer_list<ui::UiFilter> list, const float (&clip)[4] = full_clip) {
        ui::UiCommand& c = op(ui::UiOp::composite, clip);
        c.source = source;
        c.destination = destination;
        c.blend = blend;
        c.first_filter = filter_count;
        c.filter_count = static_cast<uint32_t>(list.size());
        for (const ui::UiFilter& f : list)
            filters[filter_count++] = f;
        return c;
    }
    uint32_t transform(const float (&m)[16]) {
        std::memcpy(transforms[transform_count].m, m, sizeof m);
        return ++transform_count;
    }
    uint32_t gradient(const ui::UiGradient& g) {
        gradients[gradient_count] = g;
        return ++gradient_count;
    }

    ui::UiStream stream() const {
        ui::UiStream st{};
        st.vertices = vertices;
        st.vertex_count = vertex_count;
        st.indices = indices;
        st.index_count = index_count;
        st.commands = commands;
        st.command_count = command_count;
        st.transforms = transforms;
        st.transform_count = transform_count;
        st.filters = filters;
        st.filter_count = filter_count;
        st.gradients = gradients;
        st.gradient_count = gradient_count;
        return st;
    }
    ui::UiDrawData data() const {
        ui::UiDrawData d{};
        static_cast<ui::UiStream&>(d) = stream();
        for (uint32_t i = 0; i < command_count; ++i)
            d.reads_base = d.reads_base || (commands[i].op == ui::UiOp::composite && commands[i].source == 0);
        d.display_pos[0] = origin_x;
        d.display_pos[1] = origin_y;
        d.display_size[0] = view_w;
        d.display_size[1] = view_h;
        return d;
    }
};

ui::UiFilter opacity(float value) {
    ui::UiFilter f;
    f.kind = ui::UiFilterKind::opacity;
    f.value = value;
    return f;
}

ui::UiFilter blur(float sigma) {
    ui::UiFilter f;
    f.kind = ui::UiFilterKind::blur;
    f.sigma = sigma;
    return f;
}

gpu::Texture* make_target(gpu::Device& device, uint32_t usage = gpu::texture_color_target) {
    gpu::TextureDesc desc{};
    desc.format = gpu::Format::rgba8_unorm;
    desc.usage = usage;
    desc.width = target_w;
    desc.height = target_h;
    gpu::Texture* target = device.create_texture(desc);
    REQUIRE(target != nullptr);
    return target;
}

// A picture of the target's size, to stand for the window's image.
gpu::Texture* picture(gpu::Device& device, const uint32_t (&pixels)[target_h][target_w]) {
    gpu::Texture* texture = make_target(device, gpu::texture_sampler | gpu::texture_color_target);
    gpu::TransferBuffer* transfer = device.create_transfer_buffer({gpu::TransferUsage::upload, sizeof pixels, "test"});
    REQUIRE(transfer != nullptr);
    void* out = device.map(transfer, false);
    REQUIRE(out != nullptr);
    std::memcpy(out, pixels, sizeof pixels);
    device.unmap(transfer);
    gpu::CommandBuffer* cmd = device.acquire_command_buffer();
    REQUIRE(cmd != nullptr);
    gpu::CopyPass* pass = device.begin_copy_pass(cmd);
    REQUIRE(pass != nullptr);
    gpu::TextureRegion region{};
    region.texture = texture;
    region.width = target_w;
    region.height = target_h;
    region.depth = 1;
    CHECK(device.upload(pass, {transfer, 0, 0, 0}, region, false));
    device.end_copy_pass(pass);
    gpu::Fence* fence = device.submit_with_fence(cmd);
    REQUIRE(fence != nullptr);
    CHECK(device.wait(fence));
    device.release(fence);
    device.release(transfer);
    return texture;
}

// A window's present: image (or opaque black) into the target, or into the renderer's canvas when it gives one, then
// the overlay over it; the target read back. Returns whether there was a canvas.
bool present(gpu::Device& device, UiRenderer& renderer, gpu::Texture* target, gpu::Texture* image,
             Rgba (&out)[target_h][target_w], bool read = true) {
    gpu::CommandBuffer* cmd = device.acquire_command_buffer();
    REQUIRE(cmd != nullptr);
    gpu::Texture* canvas = renderer.canvas(target, target_w, target_h);
    gpu::Texture* into = canvas ? canvas : target;
    if (image) {
        gpu::BlitDesc blit{};
        blit.source = {image, 0, 0, 0, 0, 0, target_w, target_h, 1};
        blit.destination = {into, 0, 0, 0, 0, 0, target_w, target_h, 1};
        blit.filter = gpu::Filter::nearest;
        blit.load = gpu::LoadOp::dont_care;
        CHECK(device.blit(cmd, blit));
    } else {
        gpu::RenderPassDesc clear{};
        clear.color[0] = {into, 0, 0, gpu::LoadOp::clear, gpu::StoreOp::store, {0, 0, 0, 1}, nullptr, false, false};
        clear.color_count = 1;
        gpu::RenderPass* pass = device.begin_render_pass(cmd, clear);
        REQUIRE(pass != nullptr);
        device.end_render_pass(pass);
    }
    renderer.draw_over(cmd, target, target_w, target_h);
    gpu::Fence* fence = device.submit_with_fence(cmd);
    REQUIRE(fence != nullptr);
    CHECK(device.wait(fence));
    device.release(fence);
    if (read) {
        gpu::TextureRegion region{};
        region.texture = target;
        region.width = target_w;
        region.height = target_h;
        REQUIRE_EQ(gpu::read_texture(device, region, out, 0), SL_OK);
    }
    return canvas != nullptr;
}

constexpr uint32_t green = 0xff00ff00, white_texture = 1;

struct Fixture {
    gpu::Device* device = open();
    UiRenderer* renderer = nullptr;
    gpu::Texture* target = nullptr;
    Fixture() {
        renderer = new UiRenderer(*device);
        REQUIRE(renderer->init());
        const uint32_t pixel = white;
        renderer->texture_update(whole(white_texture, 1, 1, &pixel));
        target = make_target(*device);
    }
    ~Fixture() {
        device->release(target);
        delete renderer;
        CHECK_EQ(device->live_objects(), 0u);
        device->destroy();
    }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
};

} // namespace

TEST_CASE("gpu: the overlay's renderer draws only where the clip mask is") {
    Fixture f;
    static Rgba image[target_h][target_w];
    {
        // Set: units (0, 0)-(16, 8), pixels (0, 0)-(32, 16).
        Stream s;
        s.mask(ui::UiMaskOp::set, 0, 0, 16, 8);
        s.quad(0, 0, view_w, view_h, red, white_texture).masked = true;
        f.renderer->draw(s.data());
        CHECK(!present(*f.device, *f.renderer, f.target, nullptr, image));
        check_pixel(image, 10, 5, {255, 0, 0, 255});
        check_pixel(image, 31, 15, {255, 0, 0, 255});
        check_pixel(image, 32, 5, {0, 0, 0, 255});
        check_pixel(image, 10, 16, {0, 0, 0, 255});
        CHECK(f.renderer->effect_texture_count() > 0u);
    }
    {
        // SetInverse: all but it; and a draw that isn't masked covers everything.
        Stream s;
        s.mask(ui::UiMaskOp::set_inverse, 0, 0, 16, 8);
        s.quad(0, 0, view_w, view_h, red, white_texture).masked = true;
        s.quad(30, 14, 32, 16, green, white_texture);
        f.renderer->draw(s.data());
        present(*f.device, *f.renderer, f.target, nullptr, image);
        check_pixel(image, 10, 5, {0, 0, 0, 255});
        check_pixel(image, 40, 5, {255, 0, 0, 255});
        check_pixel(image, 10, 20, {255, 0, 0, 255});
        check_pixel(image, 62, 30, {0, 255, 0, 255});
    }
    {
        // Set, then Intersect with units (8, 4)-(24, 12): pixels (16, 8)-(32, 16) alone.
        Stream s;
        s.mask(ui::UiMaskOp::set, 0, 0, 16, 8);
        s.mask(ui::UiMaskOp::intersect, 8, 4, 24, 12);
        s.quad(0, 0, view_w, view_h, red, white_texture).masked = true;
        f.renderer->draw(s.data());
        present(*f.device, *f.renderer, f.target, nullptr, image);
        check_pixel(image, 20, 10, {255, 0, 0, 255});
        check_pixel(image, 31, 15, {255, 0, 0, 255});
        check_pixel(image, 10, 5, {0, 0, 0, 255});  // the first alone
        check_pixel(image, 40, 20, {0, 0, 0, 255}); // the second alone
        check_pixel(image, 20, 5, {0, 0, 0, 255});
    }
    {
        // A Set clears what the masks before it wrote, though it clears only where they did: a draw masked by the
        // second Set, units (20, 10)-(28, 14), leaves the first's pixels as the first draw left them.
        Stream s;
        s.mask(ui::UiMaskOp::set, 0, 0, 16, 8);
        s.mask(ui::UiMaskOp::intersect, 8, 4, 24, 12);
        s.quad(0, 0, view_w, view_h, red, white_texture).masked = true;
        s.mask(ui::UiMaskOp::set, 20, 10, 28, 14);
        s.quad(0, 0, view_w, view_h, green, white_texture).masked = true;
        f.renderer->draw(s.data());
        present(*f.device, *f.renderer, f.target, nullptr, image);
        check_pixel(image, 20, 10, {255, 0, 0, 255}); // the intersection, red alone
        check_pixel(image, 10, 5, {0, 0, 0, 255});
        check_pixel(image, 45, 25, {0, 255, 0, 255});
        check_pixel(image, 40, 20, {0, 255, 0, 255});
        check_pixel(image, 55, 27, {0, 255, 0, 255});
        check_pixel(image, 56, 25, {0, 0, 0, 255});
        check_pixel(image, 45, 28, {0, 0, 0, 255});
    }
    {
        // After a SetInverse, a Set clears the whole layer's mask: nothing outside the second is drawn.
        Stream s;
        s.mask(ui::UiMaskOp::set_inverse, 0, 0, 16, 8);
        s.mask(ui::UiMaskOp::set, 20, 10, 28, 14);
        s.quad(0, 0, view_w, view_h, red, white_texture).masked = true;
        f.renderer->draw(s.data());
        present(*f.device, *f.renderer, f.target, nullptr, image);
        check_pixel(image, 45, 25, {255, 0, 0, 255});
        check_pixel(image, 10, 5, {0, 0, 0, 255});
        check_pixel(image, 40, 5, {0, 0, 0, 255});
        check_pixel(image, 10, 30, {0, 0, 0, 255});
        check_pixel(image, 60, 30, {0, 0, 0, 255});
    }
}

TEST_CASE("gpu: the overlay's renderer moves and rotates a draw by its transform") {
    Fixture f;
    static Rgba image[target_h][target_w];
    Stream s;
    // Units (0, 0)-(4, 4) moved by (8, 4): pixels (16, 8)-(24, 16).
    const float move[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 4, 0, 1};
    s.quad(0, 0, 4, 4, red, white_texture).transform = s.transform(move);
    // Units (2, 6)-(10, 8) turned a quarter about its center (6, 7): (5, 3)-(7, 11), pixels (10, 6)-(14, 22).
    const float cx = origin_x + 6, cy = origin_y + 7;
    const float turn[16] = {0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, cx + cy, cy - cx, 0, 1};
    s.quad(2, 6, 10, 8, green, white_texture).transform = s.transform(turn);
    f.renderer->draw(s.data());
    present(*f.device, *f.renderer, f.target, nullptr, image);
    check_pixel(image, 17, 9, {255, 0, 0, 255});
    check_pixel(image, 23, 15, {255, 0, 0, 255});
    check_pixel(image, 4, 4, {0, 0, 0, 255});
    check_pixel(image, 24, 12, {0, 0, 0, 255});
    check_pixel(image, 11, 7, {0, 255, 0, 255});
    check_pixel(image, 13, 21, {0, 255, 0, 255});
    check_pixel(image, 6, 13, {0, 0, 0, 255}); // where the quad was before it turned
    check_pixel(image, 15, 13, {0, 0, 0, 255});
}

TEST_CASE("gpu: the overlay's renderer composites layers through filters") {
    Fixture f;
    static Rgba image[target_h][target_w];
    {
        // Opacity halves the layer.
        Stream s;
        s.op(ui::UiOp::push_layer);
        s.quad(0, 0, 16, 8, red, white_texture);
        s.composite(1, 0, ui::UiBlend::blend, {opacity(0.5f)});
        s.op(ui::UiOp::pop_layer);
        f.renderer->draw(s.data());
        CHECK(!present(*f.device, *f.renderer, f.target, nullptr, image));
        check_pixel(image, 10, 5, {128, 0, 0, 255});
        check_pixel(image, 40, 5, {0, 0, 0, 255});
    }
    {
        // Replace gives the destination the layer's pixels, transparent ones too, within the clip alone.
        Stream s;
        s.quad(0, 0, view_w, view_h, green, white_texture);
        s.op(ui::UiOp::push_layer);
        s.quad(16, 0, 32, 8, half_blue, white_texture);
        const float right[4] = {16, 0, 32, 16};
        s.composite(1, 0, ui::UiBlend::replace, {}, right);
        s.op(ui::UiOp::pop_layer);
        f.renderer->draw(s.data());
        present(*f.device, *f.renderer, f.target, nullptr, image);
        check_pixel(image, 40, 5, {0, 0, 128, 128});
        check_pixel(image, 40, 20, {0, 0, 0, 0});
        check_pixel(image, 10, 5, {0, 255, 0, 255});
    }
    {
        // Grayscale, the luminance's weights.
        ui::UiFilter gray;
        gray.kind = ui::UiFilterKind::color_matrix;
        const float rows[16] = {0.2126f, 0.7152f, 0.0722f, 0, 0.2126f, 0.7152f, 0.0722f, 0,
                                0.2126f, 0.7152f, 0.0722f, 0, 0,       0,       0,       1};
        std::memcpy(gray.matrix, rows, sizeof rows);
        Stream s;
        s.op(ui::UiOp::push_layer);
        s.quad(0, 0, view_w, view_h, red, white_texture);
        s.composite(1, 0, ui::UiBlend::blend, {gray});
        s.op(ui::UiOp::pop_layer);
        f.renderer->draw(s.data());
        present(*f.device, *f.renderer, f.target, nullptr, image);
        check_pixel(image, 10, 5, {54, 54, 54, 255});
        check_pixel(image, 60, 30, {54, 54, 54, 255});
    }
    {
        // A drop shadow, red and sharp, offset by (4, 2) units under a white quad at pixels (8, 8)-(16, 16).
        ui::UiFilter shadow;
        shadow.kind = ui::UiFilterKind::drop_shadow;
        shadow.offset[0] = 4;
        shadow.offset[1] = 2;
        shadow.color[0] = shadow.color[3] = 1;
        Stream s;
        s.op(ui::UiOp::push_layer);
        s.quad(4, 4, 8, 8, white, white_texture);
        s.composite(1, 0, ui::UiBlend::blend, {shadow});
        s.op(ui::UiOp::pop_layer);
        f.renderer->draw(s.data());
        present(*f.device, *f.renderer, f.target, nullptr, image);
        check_pixel(image, 12, 12, {255, 255, 255, 255});
        check_pixel(image, 15, 15, {255, 255, 255, 255});
        check_pixel(image, 17, 13, {255, 0, 0, 255});
        check_pixel(image, 23, 19, {255, 0, 0, 255});
        check_pixel(image, 22, 10, {0, 0, 0, 255});
        check_pixel(image, 12, 18, {0, 0, 0, 255});
        check_pixel(image, 24, 20, {0, 0, 0, 255});
    }
}

TEST_CASE("gpu: the overlay's renderer blurs the window's image through its canvas") {
    Fixture f;
    static Rgba image[target_h][target_w];
    // The window's picture: white left of pixel 32, black right of it.
    static uint32_t pixels[target_h][target_w];
    for (uint32_t y = 0; y < target_h; ++y)
        for (uint32_t x = 0; x < target_w; ++x)
            pixels[y][x] = x < 32 ? white : 0xff000000;
    gpu::Texture* window_image = picture(*f.device, pixels);

    // A draw alone gets no canvas, and its stream holds no texture for effects.
    {
        Stream s;
        s.quad(0, 0, 1, 1, red, white_texture);
        f.renderer->draw(s.data());
        CHECK(!present(*f.device, *f.renderer, f.target, window_image, image));
        CHECK_EQ(f.renderer->effect_texture_count(), 0u);
        check_pixel(image, 2, 10, {255, 255, 255, 255});
        check_pixel(image, 0, 0, {255, 0, 0, 255});
    }
    // backdrop-filter as RmlUi makes it: the base into a new layer through the blur, and that layer over the base,
    // within units (4, 2)-(28, 14), pixels (8, 4)-(56, 28). Sigma 2 units is 4 pixels, which halves it once.
    Stream s;
    const float region[4] = {4, 2, 28, 14};
    s.op(ui::UiOp::push_layer);
    s.composite(0, 1, ui::UiBlend::replace, {blur(2)}, region);
    s.op(ui::UiOp::pop_layer);
    s.composite(1, 0, ui::UiBlend::blend, {}, region);
    f.renderer->draw(s.data());
    CHECK(present(*f.device, *f.renderer, f.target, window_image, image)); // the target got the canvas
    // Outside the region the picture is sharp.
    check_pixel(image, 31, 1, {255, 255, 255, 255});
    check_pixel(image, 32, 1, {0, 0, 0, 255});
    check_pixel(image, 2, 16, {255, 255, 255, 255});
    check_pixel(image, 60, 16, {0, 0, 0, 255});
    check_pixel(image, 31, 30, {255, 255, 255, 255});
    // Inside it the edge is a ramp, symmetric about it, whose sum is the picture's.
    for (uint32_t y : {8u, 16u, 24u}) {
        int sum = 0;
        for (uint32_t x = 8; x < 56; ++x) {
            sum += image[y][x].r;
            CHECK_EQ(int{image[y][x].a}, 255);
            if (x > 8)
                CHECK(image[y][x].r <= image[y][x - 1].r + 1);
        }
        CHECK(std::abs(sum - 24 * 255) <= 24 * 255 / 50);
        for (uint32_t i = 0; i < 16; ++i)
            CHECK(std::abs(int{image[y][31 - i].r} + int{image[y][32 + i].r} - 255) <= 8);
        CHECK(image[y][31].r < 235);
        CHECK(image[y][31].r > 128);
        CHECK(image[y][10].r > 250);
        CHECK(image[y][53].r < 5);
    }
    f.device->release(window_image);
}

TEST_CASE("gpu: the overlay's renderer draws linear, radial and conic gradients") {
    Fixture f;
    static Rgba image[target_h][target_w];
    const auto smooth = [](float t) {
        t = std::fmin(std::fmax(t, 0.0f), 1.0f);
        return t * t * (3 - 2 * t);
    };
    // Red to blue, the stops' smoothstep between them, as RmlUi's GL3 shader has it.
    const auto want = [&](float t) {
        const float k = smooth(t);
        return Rgba{static_cast<uint8_t>(std::lround(255 * (1 - k))), 0, static_cast<uint8_t>(std::lround(255 * k)),
                    255};
    };
    ui::UiGradient g;
    g.stop_count = 2;
    g.positions[0] = 0;
    g.positions[1] = 1;
    g.colors[0][0] = g.colors[0][3] = 1;
    g.colors[1][2] = g.colors[1][3] = 1;
    // The whole target, uv in its pixels.
    const auto frame = [&](const ui::UiGradient& gradient) {
        Stream s;
        ui::UiCommand& c = s.quad(0, 0, view_w, view_h, white, 0, 0, 0, target_w, target_h);
        c.texture = 0;
        c.gradient = s.gradient(gradient);
        f.renderer->draw(s.data());
        present(*f.device, *f.renderer, f.target, nullptr, image);
    };
    g.kind = ui::UiGradientKind::linear;
    g.v[0] = target_w;
    frame(g);
    for (uint32_t x : {0u, 16u, 32u, 48u, 63u})
        check_pixel(image, x, 10, want((static_cast<float>(x) + 0.5f) / target_w), 3);

    g.kind = ui::UiGradientKind::radial;
    g.p[0] = 32;
    g.p[1] = 16;
    g.v[0] = g.v[1] = 1.0f / 16;
    frame(g);
    check_pixel(image, 32, 16, want(std::sqrt(0.5f) / 16), 3);
    check_pixel(image, 40, 16, want(std::hypot(8.5f, 0.5f) / 16), 3);
    check_pixel(image, 56, 16, {0, 0, 255, 255});
    check_pixel(image, 4, 16, {0, 0, 255, 255});

    g.kind = ui::UiGradientKind::conic;
    g.v[0] = 1;
    g.v[1] = 0;
    frame(g);
    // Below the center a half turn, right of it a quarter, left of it three quarters.
    const auto conic = [&](float x, float y) {
        const float dx = x + 0.5f - 32, dy = y + 0.5f - 16;
        return want(0.5f + std::atan2(-dx, dy) / (2 * 3.14159265f));
    };
    check_pixel(image, 32, 28, conic(32, 28), 4);
    check_pixel(image, 50, 16, conic(50, 16), 4);
    check_pixel(image, 12, 16, conic(12, 16), 4);
}

TEST_CASE("gpu: the overlay's renderer bakes a span once and draws its texture after") {
    Fixture f;
    static Rgba image[target_h][target_w];
    // The span: a layer pushed, a red quad over units (4, 4)-(12, 12), into a 16 x 16 texture at 2 pixels a unit.
    Stream span;
    span.op(ui::UiOp::push_layer);
    span.quad(4, 4, 8, 12, red, white_texture);
    span.quad(8, 4, 12, 12, half_green, white_texture);
    ui::UiBake bake{};
    bake.texture = 500;
    bake.width = bake.height = 16;
    bake.origin[0] = origin_x + 4;
    bake.origin[1] = origin_y + 4;
    bake.scale = 2;
    bake.stream = span.stream();

    Stream s;
    s.quad(4, 4, 12, 12, white, 500);
    ui::UiDrawData data = s.data();
    data.bakes = &bake;
    data.bake_count = 1;
    f.renderer->draw(data);
    CHECK_EQ(f.renderer->texture_count(), 2u);
    present(*f.device, *f.renderer, f.target, nullptr, image);
    check_pixel(image, 9, 9, {255, 0, 0, 255});
    check_pixel(image, 15, 23, {255, 0, 0, 255});
    check_pixel(image, 20, 12, {0, 128, 0, 255});
    check_pixel(image, 7, 12, {0, 0, 0, 255});
    check_pixel(image, 24, 12, {0, 0, 0, 255});
    // The next frame draws the texture without its span.
    f.renderer->draw(s.data());
    present(*f.device, *f.renderer, f.target, nullptr, image);
    check_pixel(image, 9, 9, {255, 0, 0, 255});
    check_pixel(image, 20, 12, {0, 128, 0, 255});
    CHECK_EQ(f.renderer->effect_texture_count(), 0u);
    // RmlUi releasing it destroys it.
    f.renderer->texture_destroy(500);
    CHECK_EQ(f.renderer->texture_count(), 1u);
}

TEST_CASE("gpu: the overlay's renderer holds the effects' textures only while frames use them") {
    Fixture f;
    static Rgba image[target_h][target_w];
    Stream plain;
    plain.quad(0, 0, 4, 4, red, white_texture);
    Stream layered;
    layered.op(ui::UiOp::push_layer);
    layered.mask(ui::UiMaskOp::set, 0, 0, 8, 8);
    layered.quad(0, 0, 8, 8, red, white_texture).masked = true;
    layered.composite(1, 0, ui::UiBlend::blend, {opacity(0.5f)});
    layered.op(ui::UiOp::pop_layer);

    f.renderer->draw(plain.data());
    present(*f.device, *f.renderer, f.target, nullptr, image);
    CHECK_EQ(f.renderer->effect_texture_count(), 0u);
    f.renderer->draw(layered.data());
    present(*f.device, *f.renderer, f.target, nullptr, image);
    check_pixel(image, 4, 4, {128, 0, 0, 255});
    const uint32_t held = f.renderer->effect_texture_count();
    CHECK(held >= 2u); // a layer and the stencil
    // Kept for 119 frames without effects, released at the 120th.
    for (int i = 0; i < 119; ++i) {
        f.renderer->draw(plain.data());
        present(*f.device, *f.renderer, f.target, nullptr, image, false);
    }
    CHECK_EQ(f.renderer->effect_texture_count(), held);
    f.renderer->draw(plain.data());
    present(*f.device, *f.renderer, f.target, nullptr, image);
    CHECK_EQ(f.renderer->effect_texture_count(), 0u);
    check_pixel(image, 4, 4, {255, 0, 0, 255});
    // Hiding the overlay releases them at once.
    f.renderer->draw(layered.data());
    present(*f.device, *f.renderer, f.target, nullptr, image);
    CHECK(f.renderer->effect_texture_count() > 0u);
    f.renderer->draw(ui::UiDrawData{});
    CHECK_EQ(f.renderer->effect_texture_count(), 0u);
}

TEST_CASE("gpu: the overlay's renderer draws a kept stream again to the same pixels") {
    // The HUD between its changes: the overlay hands the renderer the stream it drew last, its bakes done, and the
    // window's image under it changes or not. The HUD's shape: the base blurred within its box, a panel over it, and a
    // baked span's texture drawn in it.
    Fixture f;
    static Rgba first[target_h][target_w], again[target_h][target_w];
    static uint32_t pixels[target_h][target_w];
    for (uint32_t y = 0; y < target_h; ++y)
        for (uint32_t x = 0; x < target_w; ++x)
            pixels[y][x] = x < 32 ? white : 0xff000000;
    gpu::Texture* window_image = picture(*f.device, pixels);

    Stream span;
    span.op(ui::UiOp::push_layer);
    span.quad(20, 4, 28, 12, red, white_texture);
    ui::UiBake bake{};
    bake.texture = 600;
    bake.width = bake.height = 16;
    bake.origin[0] = origin_x + 20;
    bake.origin[1] = origin_y + 4;
    bake.scale = 2;
    bake.stream = span.stream();

    Stream s;
    const float region[4] = {4, 2, 28, 14};
    s.op(ui::UiOp::push_layer);
    s.composite(0, 1, ui::UiBlend::replace, {blur(2)}, region);
    s.op(ui::UiOp::pop_layer);
    s.composite(1, 0, ui::UiBlend::blend, {}, region);
    s.quad(4, 2, 28, 14, half_blue, white_texture);
    s.quad(20, 4, 28, 12, white, 600);
    ui::UiDrawData data = s.data();
    data.bakes = &bake;
    data.bake_count = 1;
    f.renderer->draw(data);
    CHECK(present(*f.device, *f.renderer, f.target, window_image, first));
    // Kept: the same stream, its bake done, sent once more and then marked the same, which sends nothing.
    data.bake_count = 0;
    for (int i = 0; i < 3; ++i) {
        data.same = i > 0;
        f.renderer->draw(data);
        CHECK(present(*f.device, *f.renderer, f.target, window_image, again));
        CHECK_EQ(std::memcmp(first, again, sizeof first), 0);
    }
    check_pixel(again, 50, 16, {255, 0, 0, 255});     // the span's texture
    check_pixel(again, 31, 30, {255, 255, 255, 255}); // outside, the image
    CHECK_EQ(f.renderer->texture_count(), 2u);
    f.renderer->texture_destroy(600);
    f.device->release(window_image);
}

TEST_CASE("gpu: OpenGL overlay routes masked streams through canvas and clips by stencil") {
    gpu::DeviceDesc desc{};
    desc.backend = gpu::Backend::gl;
    gpu::Device* device = nullptr;
    if (gpu::create_device(desc, &device) != SL_OK || !device)
        return;
    {
        UiRenderer renderer(*device);
        REQUIRE(renderer.init());
        const uint32_t texel = white;
        renderer.texture_update(whole(white_texture, 1, 1, &texel));
        gpu::TextureDesc tdesc{};
        tdesc.format = gpu::Format::rgba8_unorm;
        tdesc.usage = gpu::texture_color_target;
        tdesc.width = target_w;
        tdesc.height = target_h;
        gpu::Texture* target = device->create_texture(tdesc);
        REQUIRE(target != nullptr);
        static Rgba image[target_h][target_w];

        // Unmasked draws on OpenGL need no offscreen canvas.
        {
            Stream plain;
            plain.quad(0, 0, 8, 8, red, white_texture);
            renderer.draw(plain.data());
            CHECK(!present(*device, renderer, target, nullptr, image));
            check_pixel(image, 4, 4, {255, 0, 0, 255});
        }

        // Masked draws on OpenGL request the offscreen canvas so stencil clipping runs in an FBO rather than
        // default framebuffer 0, clipping overflowing quads cleanly to the mask bounds.
        {
            Stream masked;
            masked.mask(ui::UiMaskOp::set, 4, 2, 20, 10);
            masked.quad(4, 2, 20, 16, red, white_texture).masked = true;
            renderer.draw(masked.data());
            CHECK(present(*device, renderer, target, nullptr, image));
            check_pixel(image, 24, 12, {255, 0, 0, 255}); // inside mask (pixels 8..40, 4..20)
            check_pixel(image, 24, 24, {0, 0, 0, 255});   // below mask bounding box: clipped out
            check_pixel(image, 4, 12, {0, 0, 0, 255});    // left of mask bounding box: clipped out
        }

        device->release(target);
    }
    CHECK_EQ(device->live_objects(), 0u);
    device->destroy();
}

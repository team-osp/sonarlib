// SPDX-License-Identifier: GPL-3.0-or-later
#include "runtime/swapchain_target.hpp"

#include <gpu/device.hpp>

#include <sonar/log.h>

#include <algorithm>
#include <utility>

namespace sonar {
namespace {

constexpr const char* log_module = "window";

uint32_t to_swap(uint32_t present_modes) {
    uint32_t swap = 0;
    if (present_modes & gpu::present_vsync)
        swap |= Pacer::swap_fifo;
    if (present_modes & gpu::present_mailbox)
        swap |= Pacer::swap_mailbox;
    if (present_modes & gpu::present_immediate)
        swap |= Pacer::swap_immediate;
    return swap;
}

uint32_t to_present(uint32_t swap) {
    switch (swap) {
    case Pacer::swap_fifo: return gpu::present_vsync;
    case Pacer::swap_mailbox: return gpu::present_mailbox;
    case Pacer::swap_immediate: return gpu::present_immediate;
    default: return 0;
    }
}

} // namespace

Letterbox letterbox(uint32_t src_width, uint32_t src_height, uint32_t dst_width, uint32_t dst_height) {
    if (!src_width || !src_height || !dst_width || !dst_height)
        return {0, 0, 0, 0};
    // Fit the side that binds, in 64 bits: dst_width / dst_height against src_width / src_height.
    const uint64_t wide = uint64_t{dst_width} * src_height, tall = uint64_t{dst_height} * src_width;
    uint32_t width = dst_width, height = dst_height;
    if (wide > tall) // the window is wider: bars left and right
        width = static_cast<uint32_t>((tall + src_height / 2) / src_height);
    else if (tall > wide) // taller: bars above and below
        height = static_cast<uint32_t>((wide + src_width / 2) / src_width);
    width = width ? width : 1;
    height = height ? height : 1;
    return {(dst_width - width) / 2, (dst_height - height) / 2, width, height};
}

sl_result SwapchainTarget::attach(gpu::Device& device, void* native_window) {
    detach();
    if (!native_window)
        return SL_ERROR_INVALID_ARGUMENT;
    const sl_result result = device.claim_window(native_window);
    if (result != SL_OK)
        return result;
    device_ = &device;
    window_ = native_window;
    modes_ = to_swap(device.present_modes(native_window));
    return SL_OK;
}

gpu::Texture* SwapchainTarget::create_offscreen(gpu::Device& device, uint32_t width, uint32_t height) {
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.usage = gpu::texture_color_target | gpu::texture_sampler;
    // SDL 3 makes a swapchain B8G8R8A8 for standard dynamic range wherever it can.
    desc.format = device.supports_format(gpu::Format::bgra8_unorm, desc.type, desc.usage) ? gpu::Format::bgra8_unorm
                                                                                          : gpu::Format::rgba8_unorm;
    desc.width = width;
    desc.height = height;
    desc.debug_name = "virtual display";
    return device.create_texture(desc);
}

sl_result SwapchainTarget::attach_offscreen(gpu::Device& device, uint32_t width, uint32_t height) {
    detach();
    offscreen_ = create_offscreen(device, width, height);
    if (!offscreen_)
        return SL_ERROR_OUT_OF_MEMORY;
    device_ = &device;
    modes_ = Pacer::swap_immediate;
    return SL_OK;
}

sl_result SwapchainTarget::resize_offscreen(uint32_t width, uint32_t height) {
    if (!offscreen_)
        return SL_ERROR_INVALID_ARGUMENT;
    gpu::Texture* made = create_offscreen(*device_, width, height);
    if (!made)
        return SL_ERROR_OUT_OF_MEMORY;
    device_->release(offscreen_);
    offscreen_ = made;
    drawn_ = false;
    return SL_OK;
}

void SwapchainTarget::detach() {
    if (!device_)
        return;
    if (window_)
        device_->release_window(window_);
    device_->release(offscreen_);
    device_ = nullptr;
    window_ = nullptr;
    offscreen_ = nullptr;
    drawn_ = false;
    image_ = nullptr;
    overlay_ = nullptr;
    follows_ = false;
    modes_ = 0;
    shown_ = false;
    failures_ = 0;
}

bool SwapchainTarget::set_swap(uint32_t swap) {
    if (offscreen_)
        return swap == Pacer::swap_immediate;
    const uint32_t mode = to_present(swap);
    return device_ && mode && device_->set_present_mode(window_, mode);
}

gpu::Format SwapchainTarget::format() const {
    if (!device_)
        return gpu::Format::invalid;
    return offscreen_ ? device_->texture_desc(offscreen_).format : device_->swapchain_format(window_);
}

bool SwapchainTarget::supports_hdr() const { return device_ && window_ && device_->supports_hdr(window_); }

bool SwapchainTarget::set_hdr(bool on) {
    if (!device_ || !window_)
        return !on;
    return device_->set_hdr(window_, on);
}

gpu::HdrMode SwapchainTarget::hdr_mode() const {
    return device_ && window_ ? device_->hdr_mode(window_) : gpu::HdrMode::none;
}

bool SwapchainTarget::hdr_params(float* paper_white, float* peak_nits) const {
    return device_ && window_ && device_->hdr_params(window_, paper_white, peak_nits);
}

bool SwapchainTarget::present() {
    shown_ = false;
    if (!device_)
        return false;
    // Failing in a row: the frames between tries touch neither the swapchain nor the driver.
    if (failures_ >= retry_every && failures_ % retry_every != 0) {
        ++failures_;
        return false;
    }
    if (present_now()) {
        if (failures_ >= retry_every)
            SL_INFO(log_module, "presents work again, after %llu failed", static_cast<unsigned long long>(failures_));
        failures_ = 0;
        return true;
    }
    if (++failures_ == retry_every)
        SL_ERROR(log_module,
                 "the last %u presents failed (the GPU device may be lost): nothing is shown, and presents are tried "
                 "once in %u frames",
                 retry_every, retry_every);
    return false;
}

bool SwapchainTarget::present_now() {
    // Waits for a free image before the overlay's lock, which a frame drawn unpresented on the game thread also
    // takes, so the acquire below finds one at once.
    if (window_ && !device_->wait_for_swapchain(window_))
        return false;
    if (overlay_)
        overlay_->begin_draw(); // submitted() follows
    gpu::CommandBuffer* held = overlay_ ? overlay_->held() : nullptr;
    gpu::CommandBuffer* cmd = held ? held : device_->acquire_command_buffer();
    gpu::Texture* target = offscreen_;
    uint32_t width = 0, height = 0;
    bool ok = cmd != nullptr;
    if (ok && offscreen_) {
        const gpu::TextureDesc& desc = device_->texture_desc(offscreen_);
        width = desc.width;
        height = desc.height;
    } else if (ok && !device_->acquire_swapchain_texture(cmd, window_, false, &target, &width, &height)) {
        target = nullptr;
        ok = false;
    }
    if (target)
        draw(cmd, target, width, height);
    // A held buffer is submitted even when the present failed: it carries the overlay's own work.
    const bool submitted = held ? overlay_->submit_held(cmd) : ok && device_->submit(cmd);
    if (cmd && !held && !ok)
        device_->cancel(cmd);
    ok = ok && submitted;
    if (overlay_)
        overlay_->submitted(ok, target != nullptr);
    if (ok && offscreen_)
        drawn_ = true;
    shown_ = ok && target != nullptr;
    return ok;
}

bool SwapchainTarget::read_pixels(void* out, uint32_t row_bytes) {
    if (!offscreen_ || !drawn_)
        return false;
    const gpu::TextureDesc& desc = device_->texture_desc(offscreen_);
    gpu::TextureRegion region{};
    region.texture = offscreen_;
    region.width = desc.width;
    region.height = desc.height;
    if (gpu::read_texture(*device_, region, out, row_bytes) != SL_OK)
        return false;
    if (desc.format == gpu::Format::bgra8_unorm) { // as RGBA
        const size_t stride = row_bytes ? row_bytes : size_t{desc.width} * 4;
        for (uint32_t y = 0; y < desc.height; ++y) {
            uint8_t* row = static_cast<uint8_t*>(out) + y * stride;
            for (uint32_t x = 0; x < desc.width; ++x)
                std::swap(row[x * 4], row[x * 4 + 2]);
        }
    }
    return true;
}

void SwapchainTarget::draw(gpu::CommandBuffer* cmd, gpu::Texture* target, uint32_t width, uint32_t height) {
    const gpu::HdrMode hdr = hdr_mode();
    if (overlay_) {
        overlay_->set_hdr_mode(hdr);
        if (hdr != gpu::HdrMode::none) {
            float ui_pw = 220.0f, disp_pk = 800.0f;
            (void)hdr_params(&ui_pw, &disp_pk);
            const float game_pw = hdr_tuned_ ? hdr_paper_white_ : ui_pw;
            const float game_pk = hdr_tuned_ ? std::max(hdr_peak_nits_, game_pw) : disp_pk;
            overlay_->set_hdr_params(game_pw, game_pk, ui_pw, hdr_contrast_, hdr_saturation_);
        }
    }
    // In HDR mode skip the swapchain-format canvas so game HDR expansion runs directly on target and the 2D HUD +
    // Sonarlib UI render in SDR rgba8_unorm and composite cleanly at exact paper white with zero HDR boost.
    gpu::Texture* canvas = (overlay_ && hdr == gpu::HdrMode::none) ? overlay_->canvas(target, width, height) : nullptr;
    gpu::Texture* into = canvas ? canvas : target;
    if (image_ && overlay_ && overlay_->draw_image(cmd, image_, into, width, height, follows_, hdr)) {
        // drawn through the overlay
    } else if (image_) {
        const gpu::TextureDesc& source = device_->texture_desc(image_);
        const Letterbox box = letterbox(source.width, source.height, width, height);
        gpu::BlitDesc blit{};
        blit.source = {image_, 0, 0, 0, 0, 0, source.width, source.height, 1};
        blit.destination = {into, 0, 0, box.x, box.y, 0, box.width, box.height, 1};
        blit.filter = gpu::Filter::linear;
        blit.load = gpu::LoadOp::clear; // the bars
        blit.clear = {0.0f, 0.0f, 0.0f, 1.0f};
        if (!box.width || !device_->blit(cmd, blit))
            SL_WARN(log_module, "cannot draw the image into the swapchain");
    } else {
        gpu::RenderPassDesc pass{};
        pass.color_count = 1;
        pass.color[0].texture = into;
        pass.color[0].load = gpu::LoadOp::clear;
        pass.color[0].store = gpu::StoreOp::store;
        pass.color[0].clear = {0.0f, 0.0f, 0.0f, 1.0f};
        if (gpu::RenderPass* rp = device_->begin_render_pass(cmd, pass))
            device_->end_render_pass(rp);
        else
            SL_WARN(log_module, "cannot clear the swapchain image");
    }
    if (overlay_)
        overlay_->draw_over(cmd, target, width, height);
}

} // namespace sonar

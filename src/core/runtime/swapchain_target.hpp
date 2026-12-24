// SPDX-License-Identifier: GPL-3.0-or-later
// A window's GPU swapchain as a present target (runtime/pacer.hpp): what a window presents through once a GPU
// device takes it (WindowSystem::set_gpu_device). Each present shows an image, the GPU sink's main target, scaled
// to fit the window with black bars, or black while it has none; then an overlay, the in-game UI, drawn over the
// whole window at its own resolution. The overlay may draw the image itself, through the GPU sink's post chain.
//
// A virtual window (SL_WINDOW_VIRTUAL) has no platform window to claim: attach_offscreen gives it an image of its
// own on the device instead, which each present draws the same way and read_pixels reads back. It presents
// immediately: nothing waits for a display. Its image takes the format a swapchain takes on the device where it can,
// B8G8R8A8, so a virtual window draws what a platform window draws.
//
// Swap modes are the device's present modes: Pacer::swap_fifo is present_vsync, swap_mailbox is present_mailbox and
// swap_immediate is present_immediate.
//
// Presents that keep failing, as they do once the GPU device is lost, are reported once and then tried only every
// retry_every-th frame, which shows nothing, until one succeeds. Main thread.
#pragma once

#include "runtime/letterbox.hpp"
#include "runtime/pacer.hpp"

#include <sonar/sonar.h>

#include <cstdint>

namespace sonar::gpu {
class Device;
struct CommandBuffer;
struct Texture;
enum class Format : uint8_t;  // gpu/types.hpp
enum class HdrMode : uint8_t; // gpu/types.hpp
} // namespace sonar::gpu

namespace sonar {

// What a swapchain draws over its image each present, and may draw the image with. Main thread.
class SwapchainOverlay {
  public:
    // A present begins, once the swapchain has a free image: held follows, then draw_image, when the target has an
    // image, and draw_over when there is a swapchain image to draw into, then submitted always.
    virtual void begin_draw() {}
    // A command buffer the overlay holds, with work of its own recorded in it and more to record, which the present
    // records into in place of one of its own and submits through submit_held. Null when it holds none.
    virtual gpu::CommandBuffer* held() { return nullptr; }
    // Submits held()'s command buffer, recording first what the overlay still had to: the present ends here when
    // it found no swapchain image to draw into. False on failure.
    virtual bool submit_held(gpu::CommandBuffer* cmd) {
        (void)cmd;
        return false;
    }
    // Records drawing image letterboxed into target, a swapchain image of width x height pixels, with the bars
    // black, in cmd, which presents it. follows: the window's size is what image follows (window.h, Following).
    // hdr: active HDR output encoding for the swapchain (HdrMode::none for SDR).
    // False to leave it to the swapchain, which blits it with linear filtering.
    virtual bool draw_image(gpu::CommandBuffer* cmd, gpu::Texture* image, gpu::Texture* target, uint32_t width,
                            uint32_t height, bool follows, gpu::HdrMode hdr) {
        (void)cmd;
        (void)image;
        (void)target;
        (void)width;
        (void)height;
        (void)follows;
        (void)hdr;
        return false;
    }
    // Updates the active display HDR mode, paper white, and peak luminance (in nits) before canvas()/draw_image().
    virtual void set_hdr_mode(gpu::HdrMode hdr) { (void)hdr; }
    virtual void set_hdr_params(float paper_white, float peak_nits, float ui_paper_white = 0.0f, float contrast = 0.35f,
                                float saturation = 0.25f) {
        (void)paper_white;
        (void)peak_nits;
        (void)ui_paper_white;
        (void)contrast;
        (void)saturation;
    }
    // A texture of target's size and format to draw the letterboxed image into in place of target, a swapchain
    // image of width x height pixels, when the overlay reads what is under it this present; draw_over then gets
    // target and copies the texture into it. Null, as by default, to draw into target.
    virtual gpu::Texture* canvas(gpu::Texture* target, uint32_t width, uint32_t height) {
        (void)target;
        (void)width;
        (void)height;
        return nullptr;
    }
    // Records drawing into target, a swapchain image of width x height pixels that holds the letterboxed image,
    // in cmd, which presents it. Draws nothing to leave the image as it is.
    virtual void draw_over(gpu::CommandBuffer* cmd, gpu::Texture* target, uint32_t width, uint32_t height) = 0;
    // The present's command buffer was submitted, or not, and whether draw_over drew into a swapchain image in it.
    // Follows each begin_draw.
    virtual void submitted(bool ok, bool drawn) {
        (void)ok;
        (void)drawn;
    }

  protected:
    ~SwapchainOverlay() = default;
};

class SwapchainTarget final : public PresentTarget {
  public:
    SwapchainTarget() = default;
    SwapchainTarget(const SwapchainTarget&) = delete;
    SwapchainTarget& operator=(const SwapchainTarget&) = delete;
    ~SwapchainTarget() override { detach(); }

    // Claims the platform's native window for a swapchain on the device, which must outlive the attachment. The
    // device's errors: SL_ERROR_UNSUPPORTED when it cannot present to the window.
    sl_result attach(gpu::Device& device, void* native_window);
    // Makes an image of width x height pixels on the device to present into, for a virtual window.
    // SL_ERROR_OUT_OF_MEMORY when the device cannot make it.
    sl_result attach_offscreen(gpu::Device& device, uint32_t width, uint32_t height);
    // Makes the offscreen image again at width x height pixels: nothing is presented into it yet, as after
    // attach_offscreen, and what set_image set stays. SL_ERROR_OUT_OF_MEMORY, the old image kept as it was, when
    // the device cannot make it; SL_ERROR_INVALID_ARGUMENT with no offscreen image.
    sl_result resize_offscreen(uint32_t width, uint32_t height);
    // Releases the swapchain. Before the window or the device is destroyed.
    void detach();
    bool attached() const { return device_ != nullptr; }
    gpu::Device* device() const { return device_; }
    // The image each present shows: a texture of the attached device with sampler usage, which must outlive its
    // use here. Null: black. The overlay, when not null, draws over it and must outlive its use too. Detaching
    // clears both.
    void set_image(gpu::Texture* image, SwapchainOverlay* overlay = nullptr) {
        image_ = image;
        overlay_ = overlay;
    }
    // Whether the image's size follows this window's (window.h, Following), for the overlay's draw_image. The window
    // system's, before each present.
    void set_follows(bool follows) { follows_ = follows; }
    // The format the window's images have: its swapchain's, or the offscreen image's. Invalid when not attached.
    gpu::Format format() const;
    // Whether the attached window's swapchain supports HDR output.
    bool supports_hdr() const;
    // Switches the attached window's swapchain between HDR and SDR. False when unsupported or not attached.
    bool set_hdr(bool on);
    // The active HDR output encoding (HdrMode::none for SDR or offscreen).
    gpu::HdrMode hdr_mode() const;
    // Queries the display's SDR white level and peak luminance in nits when available.
    bool hdr_params(float* paper_white, float* peak_nits) const;
    void set_hdr_tuning(float paper_white, float peak_nits, float contrast, float saturation) {
        hdr_paper_white_ = paper_white;
        hdr_peak_nits_ = peak_nits;
        hdr_contrast_ = contrast;
        hdr_saturation_ = saturation;
        hdr_tuned_ = true;
    }

    uint32_t swap_modes() const override { return modes_; }
    bool set_swap(uint32_t swap) override;
    // Waits for a free swapchain image, then draws the image into it, letterboxed, then the overlay, and presents
    // it, in the overlay's held command buffer when it holds one. With no swapchain image to draw (a minimized
    // window) it presents nothing and succeeds.
    bool present() override;
    bool shown() const override { return shown_; }
    // After this many presents failed in a row, presents are tried once in this many.
    static constexpr uint32_t retry_every = 64;
    // The offscreen image into out as RGBA, 4 bytes a pixel, with rows row_bytes apart (0: packed): false when there
    // is no offscreen image or nothing was presented into it since it was made, or the read fails.
    bool read_pixels(void* out, uint32_t row_bytes);

  private:
    // An offscreen image of width x height pixels on the device; null when it cannot make one.
    static gpu::Texture* create_offscreen(gpu::Device& device, uint32_t width, uint32_t height);
    // present() once tried: waits, acquires, draws and submits.
    bool present_now();
    // Draws the image letterboxed into target, of width x height, then the overlay.
    void draw(gpu::CommandBuffer* cmd, gpu::Texture* target, uint32_t width, uint32_t height);

    gpu::Device* device_ = nullptr;
    void* window_ = nullptr;            // null for an offscreen image
    gpu::Texture* offscreen_ = nullptr; // attach_offscreen's
    bool drawn_ = false;                // a present drew into offscreen_
    gpu::Texture* image_ = nullptr;
    SwapchainOverlay* overlay_ = nullptr;
    bool follows_ = false;
    uint32_t modes_ = 0;
    bool shown_ = false;    // the last present showed an image
    uint64_t failures_ = 0; // presents failed in a row
    bool hdr_tuned_ = false;
    float hdr_paper_white_ = 220.0f;
    float hdr_peak_nits_ = 800.0f;
    float hdr_contrast_ = 0.35f;
    float hdr_saturation_ = 0.25f;
};

} // namespace sonar

// SPDX-License-Identifier: GPL-3.0-or-later
// The GPU layer's device: resources, command buffers, render, copy and compute passes, fences and window swapchains,
// over one backend.
//
// Shape. The calls follow SDL_GPU one for one, so the sdlgpu backend is thin and the gl backend has one model to
// emulate. Work is recorded into a command buffer as passes: a render pass draws into up to four color targets
// and a depth target; a copy pass moves data between transfer buffers, buffers and textures; a compute pass runs
// compute pipelines that write storage buffers (Caps::compute). Submitting the
// command buffer sends it to the GPU; a fence tells when it finished. Data reaches the GPU only through upload
// transfer buffers and comes back only through download transfer buffers.
//
// Validation. The creation calls, the copies and the passes' attachments are checked here, once for every backend:
// a bad descriptor or region is logged and fails (null or false), and never reaches the backend. Draw-time calls
// are not checked; the backend's debug mode covers them.
//
// Memory. Creating an object allocates its record; recording, submitting and presenting allocate nothing on
// sonarlib's side, so a frame that creates no objects allocates nothing.
//
// Threads. Objects may be created, used and released on any thread. A command buffer is recorded by one thread at a
// time, and its passes by the same thread. Windows, swapchains and the device's creation and destruction belong to
// the main thread.
#pragma once

#include "gpu/types.hpp"

#include <sonar/base/byte_buffer.hpp>
#include <sonar/base/shader_blob.h>
#include <sonar/result.h>

#include <atomic>
#include <cstdint>

namespace sonar::gpu {

class Device {
  public:
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    // Waits for the GPU, releases the windows still claimed and frees the device. Every object it created must
    // be released first; those still alive are logged.
    virtual void destroy() = 0;

    const Caps& caps() const { return caps_; }
    // Whether textures of the format, type and usage bits can be created.
    virtual bool supports_format(Format format, TextureType type, uint32_t usage) const = 0;
    // Whether 2D textures of the format can have this many samples: 1 always; 2, 4 or 8 where the GPU can.
    virtual bool supports_samples(Format format, uint32_t samples) const = 0;
    // Objects created and not yet released: buffers, transfer buffers, textures, samplers, shaders, pipelines,
    // fences, acceleration structures.
    uint32_t live_objects() const { return live_.load(std::memory_order_relaxed); }
    // Graphics and compute pipelines created so far, those released since included: a caller saves the pipeline
    // cache's data when the count has moved.
    uint32_t pipelines_created() const { return pipelines_.load(std::memory_order_relaxed); }

    // ---- Resources --------------------------------------------------------------------------------------------------

    Buffer* create_buffer(const BufferDesc& desc);
    TransferBuffer* create_transfer_buffer(const TransferBufferDesc& desc);
    Texture* create_texture(const TextureDesc& desc);
    Sampler* create_sampler(const SamplerDesc& desc);
    // From bytecode in a format the device takes (Caps::shader_formats).
    Shader* create_shader(const ShaderDesc& desc);
    GraphicsPipeline* create_pipeline(const GraphicsPipelineDesc& desc);
    // When Caps::compute is set.
    ComputePipeline* create_compute_pipeline(const ComputePipelineDesc& desc);

    // Releases an object. The GPU may still be using it: the backend frees it once the work it is in finishes.
    // Null is ignored.
    void release(Buffer* buffer);
    void release(TransferBuffer* transfer);
    void release(Texture* texture);
    void release(Sampler* sampler);
    void release(Shader* shader);
    void release(GraphicsPipeline* pipeline);
    void release(ComputePipeline* pipeline);

    // The descriptor an object was created with, debug name cleared. A swapchain texture reports its image.
    virtual const TextureDesc& texture_desc(const Texture* texture) const = 0;
    virtual const BufferDesc& buffer_desc(const Buffer* buffer) const = 0;
    virtual const TransferBufferDesc& transfer_desc(const TransferBuffer* transfer) const = 0;

    // Maps a transfer buffer for the CPU. cycle: when the GPU still uses the buffer, map fresh memory instead of
    // waiting (SDL_GPU cycling). Null on failure. Unmap before a copy pass uses it.
    virtual void* map(TransferBuffer* transfer, bool cycle) = 0;
    virtual void unmap(TransferBuffer* transfer) = 0;

    // ---- Command buffers and fences ---------------------------------------------------------------------------------

    // Null on failure. Submit or cancel every command buffer acquired.
    virtual CommandBuffer* acquire_command_buffer() = 0;
    // Uniform data for the stage's slot, used by the draws (or, for compute, the dispatches) that follow in this
    // command buffer.
    virtual void push_uniforms(CommandBuffer* cmd, ShaderStage stage, uint32_t slot, const void* data,
                               uint32_t size) = 0;
    // Named GPU debug group range for profilers (Nsight, RenderDoc, PIX); no-op when the backend lacks debug utils.
    virtual void push_debug_group(CommandBuffer*, const char*) {}
    virtual void pop_debug_group(CommandBuffer*) {}
    // Sends the work to the GPU and presents any swapchain image it acquired. False on failure.
    virtual bool submit(CommandBuffer* cmd) = 0;
    // submit(), with a fence that signals when the GPU finished the work. Null on failure; release the fence.
    virtual Fence* submit_with_fence(CommandBuffer* cmd) = 0;
    // Drops the recorded work. Not after a swapchain image was acquired into it.
    virtual void cancel(CommandBuffer* cmd) = 0;
    // Waits until all fences (or any, when all is false) signal. False on failure.
    virtual bool wait(Fence* const* fences, uint32_t count, bool all) = 0;
    bool wait(Fence* fence) { return wait(&fence, 1, true); }
    virtual bool signaled(Fence* fence) = 0;
    void release(Fence* fence);
    // Waits until the GPU finished everything submitted.
    virtual bool wait_idle() = 0;
    // Hardware GPU timing (Caps::timestamp_queries): returns the latest completed GPU frame time in nanoseconds when a
    // new sample has arrived since *seq (updating *seq); returns 0 when unsupported or no new sample is ready yet.
    virtual uint64_t take_gpu_time_ns(uint64_t* seq) const {
        if (seq)
            *seq = 0;
        return 0;
    }

    // ---- Render passes ----------------------------------------------------------------------------------------------

    // Null when the descriptor is invalid. End the pass before beginning another in the same command buffer.
    RenderPass* begin_render_pass(CommandBuffer* cmd, const RenderPassDesc& desc);
    virtual void bind_pipeline(RenderPass* pass, GraphicsPipeline* pipeline) = 0;
    virtual void set_viewport(RenderPass* pass, const Viewport& viewport) = 0;
    virtual void set_scissor(RenderPass* pass, const Rect& scissor) = 0;
    virtual void set_blend_constants(RenderPass* pass, Color color) = 0;
    virtual void set_stencil_reference(RenderPass* pass, uint8_t reference) = 0;
    virtual void bind_vertex_buffers(RenderPass* pass, uint32_t first_slot, const BufferBinding* bindings,
                                     uint32_t count) = 0;
    virtual void bind_index_buffer(RenderPass* pass, const BufferBinding& binding, IndexSize size) = 0;
    virtual void bind_samplers(RenderPass* pass, ShaderStage stage, uint32_t first_slot,
                               const TextureSamplerBinding* bindings, uint32_t count) = 0;
    virtual void bind_storage_buffers(RenderPass* pass, ShaderStage stage, uint32_t first_slot, Buffer* const* buffers,
                                      uint32_t count) = 0;
    virtual void draw(RenderPass* pass, uint32_t vertices, uint32_t instances, uint32_t first_vertex,
                      uint32_t first_instance) = 0;
    virtual void draw_indexed(RenderPass* pass, uint32_t indices, uint32_t instances, uint32_t first_index,
                              int32_t vertex_offset, uint32_t first_instance) = 0;
    // count draws whose arguments are in buffer, made with buffer_indirect, one after another from offset, a
    // multiple of 4: an IndirectDraw or an IndexedIndirectDraw each, drawn in that order.
    virtual void draw_indirect(RenderPass* pass, Buffer* buffer, uint32_t offset, uint32_t count) = 0;
    virtual void draw_indexed_indirect(RenderPass* pass, Buffer* buffer, uint32_t offset, uint32_t count) = 0;
    virtual void end_render_pass(RenderPass* pass) = 0;

    // Copies a region between textures, scaling and converting formats, outside any pass. The source needs sampler
    // usage and a color format, a block-compressed one only where caps().blit_compressed; the destination color
    // target usage. False when invalid.
    bool blit(CommandBuffer* cmd, const BlitDesc& desc);
    // Makes each level of a 2D texture past the first from the one above, by a linear blit, each side halved down
    // to 1, outside any pass. The texture needs more than one level, sampler and color target usage and an
    // uncompressed color format. False, recording nothing, when invalid. One blit a level, not SDL_GPU's own
    // generation, whose Vulkan backend gives a side 0 past a narrow texture's last level (SDL 3.4.18).
    bool generate_mipmaps(CommandBuffer* cmd, Texture* texture);

    // ---- Copy passes ------------------------------------------------------------------------------------------------

    virtual CopyPass* begin_copy_pass(CommandBuffer* cmd) = 0;
    // Each copy is false, and records nothing, when a region falls outside its object or the usages are wrong.
    // cycle: when the GPU still uses the destination, write fresh memory instead of waiting.
    bool upload(CopyPass* pass, const TextureTransfer& source, const TextureRegion& destination, bool cycle);
    bool upload(CopyPass* pass, TransferBuffer* source, uint32_t source_offset, const BufferRegion& destination,
                bool cycle);
    // A region to the same size at a location in another texture of a format with the same texel size.
    bool copy(CopyPass* pass, const TextureRegion& source, const TextureLocation& destination, bool cycle);
    bool copy(CopyPass* pass, const BufferRegion& source, Buffer* destination, uint32_t destination_offset, bool cycle);
    bool download(CopyPass* pass, const TextureRegion& source, const TextureTransfer& destination);
    bool download(CopyPass* pass, const BufferRegion& source, TransferBuffer* destination, uint32_t destination_offset);
    virtual void end_copy_pass(CopyPass* pass) = 0;

    // ---- Compute passes ---------------------------------------------------------------------------------------------

    // A pass whose pipelines write the given buffers, made with buffer_compute_write, in the shaders' write slots in
    // order. Null when invalid. Not while a render or copy pass is open in the command buffer.
    ComputePass* begin_compute_pass(CommandBuffer* cmd, const WriteBufferBinding* buffers, uint32_t count);
    virtual void bind_pipeline(ComputePass* pass, ComputePipeline* pipeline) = 0;
    // Buffers the shaders read, made with buffer_compute_read.
    virtual void bind_storage_buffers(ComputePass* pass, uint32_t first_slot, Buffer* const* buffers,
                                      uint32_t count) = 0;
    // Uniforms for compute come through push_uniforms(ShaderStage::compute), before the dispatch they are for.
    virtual void dispatch(ComputePass* pass, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) = 0;
    virtual void end_compute_pass(ComputePass* pass) = 0;

    // ---- Acceleration structures (Caps::ray_queries) ----------------------------------------------------------------
    //
    // Without ray queries, creating one fails, a build fails and binding does nothing.

    // Sized for the largest build the descriptor describes. Null when invalid or the device has no ray queries.
    AccelerationStructure* create_acceleration_structure(const AccelerationStructureDesc& desc);
    // Freed once the work that uses it finishes. A bottom level outlives the top levels traced with it.
    void release(AccelerationStructure* structure);
    // Builds and refits, outside any pass: every bottom level before any top level, and all readable by the shaders
    // of the passes recorded after. False, logged, when invalid.
    bool build_acceleration_structures(CommandBuffer* cmd, const AccelerationBuild* builds, uint32_t count);
    // Top levels for the slots of a compute pass's pipelines, or of a render pass's fragment shaders. Every slot a
    // shader reads is bound before its dispatch or draw; bindings last until the pass ends.
    virtual void bind_acceleration_structures(ComputePass*, uint32_t, AccelerationStructure* const*, uint32_t) {}
    virtual void bind_acceleration_structures(RenderPass*, uint32_t, AccelerationStructure* const*, uint32_t) {}

    // ---- Pipeline cache (Caps::pipeline_cache) ----------------------------------------------------------------------
    //
    // Without a cache, both calls return false. Any thread, also while others create pipelines.

    // The identity data saved from this device carries (DeviceDesc::pipeline_cache_id on a later run), and whether
    // the device took the data it was made with (DeviceDesc::pipeline_cache_data).
    virtual bool pipeline_cache_id(PipelineCacheId& out, bool& data_used) const {
        out = {};
        data_used = false;
        return false;
    }
    // Copies the cache's data into out: every pipeline the device made, and those of the data it was made with.
    // False, out cleared, on failure; nothing is logged.
    virtual bool pipeline_cache_data(ByteBuffer& out) {
        out.clear();
        return false;
    }

    // ---- Windows ----------------------------------------------------------------------------------------------------
    //
    // A window is the platform's native window (platform::native_window). Main thread.

    // Gives the window a swapchain on this device: SL_ERROR_UNSUPPORTED when the device cannot present to it,
    // SL_ERROR_BUSY when max_windows are claimed. Its present mode starts at present_vsync.
    virtual sl_result claim_window(void* window) = 0;
    // Waits for the window's images and drops its swapchain. Before the window is destroyed.
    virtual void release_window(void* window) = 0;
    // The present_* bits the window's swapchain supports; 0 for a window not claimed.
    virtual uint32_t present_modes(void* window) const = 0;
    // One present_* bit of present_modes(). False when refused.
    virtual bool set_present_mode(void* window, uint32_t mode) = 0;
    // Whether the window's swapchain supports HDR output (scRGB extended linear or HDR10 ST.2084).
    virtual bool supports_hdr(void* window) const {
        (void)window;
        return false;
    }
    // Switches the window's swapchain between HDR and SDR, keeping its present mode. False when unsupported or
    // refused.
    virtual bool set_hdr(void* window, bool on) {
        (void)window;
        return !on;
    }
    // The HDR output encoding currently active on the window's swapchain (HdrMode::none for SDR).
    virtual HdrMode hdr_mode(void* window) const {
        (void)window;
        return HdrMode::none;
    }
    // Queries the window's active display SDR white level (paper white) and peak luminance, both in nits.
    // Returns false when the platform or driver does not expose HDR luminance metadata.
    virtual bool hdr_params(void* window, float* paper_white, float* peak_nits) const {
        (void)window;
        (void)paper_white;
        (void)peak_nits;
        return false;
    }
    virtual Format swapchain_format(void* window) const = 0;
    // Blocks while the window's swapchain has no free image (frames in flight), so a later acquire without wait
    // finds one. False on failure, or for a window not claimed.
    virtual bool wait_for_swapchain(void* window) = 0;
    // The window's next image, valid until cmd is submitted, which presents it. wait: block while the swapchain
    // has no free image (frames in flight), else return no image. *out is null, with true, when there is no image
    // to draw: the window is minimized, or wait was false and none is free. False on failure.
    virtual bool acquire_swapchain_texture(CommandBuffer* cmd, void* window, bool wait, Texture** out, uint32_t* width,
                                           uint32_t* height) = 0;
    // Images the CPU may queue ahead of the GPU, 1 to 3; 2 by default.
    virtual bool set_frames_in_flight(uint32_t frames) = 0;

  protected:
    Device() = default;
    virtual ~Device() = default;

    // The backend's creation and release, called with descriptors already checked.
    virtual Buffer* do_create_buffer(const BufferDesc& desc) = 0;
    virtual TransferBuffer* do_create_transfer_buffer(const TransferBufferDesc& desc) = 0;
    virtual Texture* do_create_texture(const TextureDesc& desc) = 0;
    virtual Sampler* do_create_sampler(const SamplerDesc& desc) = 0;
    virtual Shader* do_create_shader(const ShaderDesc& desc) = 0;
    virtual ShaderStage shader_stage(const Shader* shader) const = 0;
    virtual GraphicsPipeline* do_create_pipeline(const GraphicsPipelineDesc& desc) = 0;
    virtual ComputePipeline* do_create_compute_pipeline(const ComputePipelineDesc& desc) = 0;
    virtual void do_release(Buffer* buffer) = 0;
    virtual void do_release(TransferBuffer* transfer) = 0;
    virtual void do_release(Texture* texture) = 0;
    virtual void do_release(Sampler* sampler) = 0;
    virtual void do_release(Shader* shader) = 0;
    virtual void do_release(GraphicsPipeline* pipeline) = 0;
    virtual void do_release(ComputePipeline* pipeline) = 0;
    virtual void do_release(Fence* fence) = 0;
    // Ray queries: a backend without them keeps these.
    virtual AccelerationStructure* do_create_acceleration_structure(const AccelerationStructureDesc&) {
        return nullptr;
    }
    virtual void do_release(AccelerationStructure*) {}
    virtual bool do_build_acceleration_structures(CommandBuffer*, const AccelerationBuild*, uint32_t) { return false; }
    // A swapchain image belongs to its window: it is never released.
    virtual bool is_swapchain(const Texture* texture) const = 0;

    // The checked operations, with every region resolved: no zero sizes or rows remain.
    virtual RenderPass* do_begin_render_pass(CommandBuffer* cmd, const RenderPassDesc& desc) = 0;
    virtual ComputePass* do_begin_compute_pass(CommandBuffer* cmd, const WriteBufferBinding* buffers,
                                               uint32_t count) = 0;
    virtual void do_blit(CommandBuffer* cmd, const BlitDesc& desc) = 0;
    virtual void do_upload(CopyPass* pass, const TextureTransfer& source, const TextureRegion& destination,
                           bool cycle) = 0;
    virtual void do_upload(CopyPass* pass, TransferBuffer* source, uint32_t source_offset,
                           const BufferRegion& destination, bool cycle) = 0;
    virtual void do_copy(CopyPass* pass, const TextureRegion& source, const TextureLocation& destination,
                         bool cycle) = 0;
    virtual void do_copy(CopyPass* pass, const BufferRegion& source, Buffer* destination, uint32_t destination_offset,
                         bool cycle) = 0;
    virtual void do_download(CopyPass* pass, const TextureRegion& source, const TextureTransfer& destination) = 0;
    virtual void do_download(CopyPass* pass, const BufferRegion& source, TransferBuffer* destination,
                             uint32_t destination_offset) = 0;

    // For backends: counts fences their submits create.
    void count_created() { live_.fetch_add(1, std::memory_order_relaxed); }

    Caps caps_{};

  private:
    template <class T>
    T* counted(T* object) {
        if (object)
            count_created();
        return object;
    }
    void count_released() { live_.fetch_sub(1, std::memory_order_relaxed); }
    template <class T>
    T* counted_pipeline(T* pipeline) {
        if (pipeline)
            pipelines_.fetch_add(1, std::memory_order_relaxed);
        return counted(pipeline);
    }

    std::atomic<uint32_t> live_{0};
    std::atomic<uint32_t> pipelines_{0};
};

// Creates a device on the chosen backend. SL_ERROR_UNSUPPORTED when the backend is not built or no GPU it can use
// is present; SL_ERROR_INVALID_ARGUMENT for a bad descriptor. Main thread.
sl_result create_device(const DeviceDesc& desc, Device** out);
// Whether the OpenGL / GLES backend was built into this binary.
bool has_gl_backend();

// A shader from a compiled shader's set (<sonar/base/shader_blob.h>): the set's stage, its resource counts and its blob
// in the first format the device takes, named after the set. Null, logged, when the set has no blob the device takes.
// Release it like any shader.
Shader* create_shader(Device& device, const sl_shader_blob_set& set);
// A compute pipeline from a compiled compute shader's set, the same way.
ComputePipeline* create_compute_pipeline(Device& device, const sl_shader_blob_set& set);

// Reads a texture region back to CPU memory, row by row at out_row_bytes apart (0: tightly packed), waiting for
// the GPU with a fence. Stalls: for tests and Exact-tier synchronous reads.
sl_result read_texture(Device& device, const TextureRegion& region, void* out, uint32_t out_row_bytes);
// The bytes such a read of width by height pixels, pixel_bytes each, writes at row_bytes apart (0: tightly packed):
// each row but the last at row_bytes, and the last row's pixels.
inline size_t read_bytes(uint32_t width, uint32_t height, uint32_t pixel_bytes, uint32_t row_bytes) {
    const size_t pixels = size_t{width} * pixel_bytes;
    return height ? (size_t{height} - 1) * (row_bytes ? row_bytes : pixels) + pixels : 0;
}
// Reads a buffer region back to CPU memory the same way.
sl_result read_buffer(Device& device, const BufferRegion& region, void* out);

// Scoped GPU debug group for profiler ranges (Nsight, RenderDoc, PIX).
struct DebugGroup {
    Device* device = nullptr;
    CommandBuffer* cmd = nullptr;
    DebugGroup(Device& d, CommandBuffer* c, const char* name) : device(&d), cmd(c) {
        if (cmd && name)
            device->push_debug_group(cmd, name);
    }
    ~DebugGroup() {
        if (device && cmd)
            device->pop_debug_group(cmd);
    }
    DebugGroup(const DebugGroup&) = delete;
    DebugGroup& operator=(const DebugGroup&) = delete;
};

} // namespace sonar::gpu

// SPDX-License-Identifier: GPL-3.0-or-later
// The GPU backend on SDL_GPU (SDL 3.4): Vulkan, Direct3D 12 or Metal, as SDL chooses.
//
// Objects. Samplers, pipelines, command buffers, passes and fences are SDL's own pointers, cast. Buffers, transfer
// buffers, textures and shaders are small records holding SDL's pointer and their descriptor, allocated when they
// are created, so validation can read them and nothing allocates while recording.
//
// Video. SDL_GPU needs SDL's video subsystem even without a window: Vulkan is loaded through it. A device created
// while the window system runs shares its video driver. One created before starts video on the offscreen driver,
// which needs no display; windows created while that device lives get the offscreen driver too, so create the
// window system first.
//
// Errors. Calls made every frame log the first few failures of a streak, then that the rest go unlogged until one
// succeeds: a lost device, or a window that cannot present, fails each frame and would flood the log.
#include "backend.hpp"

#include <sonar/hash.h>
#include <sonar/log.h>
#include <sonar/base/memory.hpp>

#include <SDL3/SDL.h>
#if SONAR_SDL3_RAYS
#include <SDL3/SDL_gpu_rays.h>
#endif
#if SONAR_SDL3_PIPELINE_CACHE
#include <SDL3/SDL_gpu_pipeline_cache.h>
#endif
#if SONAR_SDL3_SHADERCROSS
#include <SDL3_shadercross/SDL_shadercross.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <iterator>

namespace sonar::gpu {
namespace {

constexpr const char* log_module = "gpu";

// A failure streak's failures that are logged.
constexpr uint32_t logged_failures = 4;

// Logs a failure of call, with SDL's error, while streak, the failures in a row before it, is short.
void log_failure(uint32_t streak, const char* call) {
    if (streak < logged_failures)
        SL_ERROR(log_module, "%s: %s%s", call, SDL_GetError(),
                 streak + 1 == logged_failures ? " (more failures in a row go unlogged)" : "");
}

// Ends a streak of failures, logging that it ended when it was long enough to go unlogged.
void log_streak_end(uint32_t streak) {
    if (streak >= logged_failures)
        SL_INFO(log_module, "calls succeed again, after %u failed in a row", streak);
}

// Fences one wait() takes, and storage buffers one bind takes.
constexpr uint32_t max_wait_fences = 16;
constexpr uint32_t max_storage_bindings = 8;

struct SdlBuffer {
    SDL_GPUBuffer* buffer;
    BufferDesc desc;
};

struct SdlTransfer {
    SDL_GPUTransferBuffer* buffer;
    TransferBufferDesc desc;
};

struct SdlTexture {
    SDL_GPUTexture* texture;
    TextureDesc desc;
    bool swapchain;
};

struct SdlShader {
    SDL_GPUShader* shader;
    ShaderStage stage;
};

// ---- Conversions ----------------------------------------------------------------------------------------------------

constexpr SDL_GPUTextureFormat texture_formats[] = {
    SDL_GPU_TEXTUREFORMAT_INVALID,
    SDL_GPU_TEXTUREFORMAT_R8_UNORM,
    SDL_GPU_TEXTUREFORMAT_R8G8_UNORM,
    SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM,
    SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB,
    SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM,
    SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB,
    SDL_GPU_TEXTUREFORMAT_B5G6R5_UNORM,
    SDL_GPU_TEXTUREFORMAT_R10G10B10A2_UNORM,
    SDL_GPU_TEXTUREFORMAT_R16_UNORM,
    SDL_GPU_TEXTUREFORMAT_R16_FLOAT,
    SDL_GPU_TEXTUREFORMAT_R32_FLOAT,
    SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT,
    SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT,
    SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT,
    SDL_GPU_TEXTUREFORMAT_R32_UINT,
    SDL_GPU_TEXTUREFORMAT_BC1_RGBA_UNORM,
    SDL_GPU_TEXTUREFORMAT_BC2_RGBA_UNORM,
    SDL_GPU_TEXTUREFORMAT_BC3_RGBA_UNORM,
    SDL_GPU_TEXTUREFORMAT_D16_UNORM,
    SDL_GPU_TEXTUREFORMAT_D24_UNORM,
    SDL_GPU_TEXTUREFORMAT_D32_FLOAT,
    SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT,
    SDL_GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT,
    SDL_GPU_TEXTUREFORMAT_BC7_RGBA_UNORM,
    SDL_GPU_TEXTUREFORMAT_R32G32_FLOAT,
};
static_assert(sizeof(texture_formats) / sizeof(texture_formats[0]) == static_cast<size_t>(Format::count));

SDL_GPUTextureFormat to_sdl(Format format) { return texture_formats[static_cast<size_t>(format)]; }

Format from_sdl(SDL_GPUTextureFormat format) {
    for (size_t i = 1; i < static_cast<size_t>(Format::count); ++i)
        if (texture_formats[i] == format)
            return static_cast<Format>(i);
    return Format::invalid;
}

SDL_GPUTextureType to_sdl(TextureType type) {
    switch (type) {
    case TextureType::tex2d_array: return SDL_GPU_TEXTURETYPE_2D_ARRAY;
    case TextureType::cube: return SDL_GPU_TEXTURETYPE_CUBE;
    case TextureType::tex3d: return SDL_GPU_TEXTURETYPE_3D;
    case TextureType::tex2d: break;
    }
    return SDL_GPU_TEXTURETYPE_2D;
}

SDL_GPUTextureUsageFlags texture_usage(uint32_t usage) {
    SDL_GPUTextureUsageFlags flags = 0;
    if (usage & texture_sampler)
        flags |= SDL_GPU_TEXTUREUSAGE_SAMPLER;
    if (usage & texture_color_target)
        flags |= SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
    if (usage & texture_depth_target)
        flags |= SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
    return flags;
}

SDL_GPUSampleCount sample_count(uint32_t samples) {
    switch (samples) {
    case 2: return SDL_GPU_SAMPLECOUNT_2;
    case 4: return SDL_GPU_SAMPLECOUNT_4;
    case 8: return SDL_GPU_SAMPLECOUNT_8;
    default: return SDL_GPU_SAMPLECOUNT_1;
    }
}

SDL_GPUVertexElementFormat to_sdl(VertexFormat format) {
    switch (format) {
    case VertexFormat::float1: return SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
    case VertexFormat::float2: return SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;
    case VertexFormat::float3: return SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3;
    case VertexFormat::float4: return SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4;
    case VertexFormat::ubyte4_norm: return SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM;
    case VertexFormat::byte4_norm: return SDL_GPU_VERTEXELEMENTFORMAT_BYTE4_NORM;
    case VertexFormat::ushort2_norm: return SDL_GPU_VERTEXELEMENTFORMAT_USHORT2_NORM;
    case VertexFormat::short2_norm: return SDL_GPU_VERTEXELEMENTFORMAT_SHORT2_NORM;
    case VertexFormat::short4_norm: return SDL_GPU_VERTEXELEMENTFORMAT_SHORT4_NORM;
    case VertexFormat::half2: return SDL_GPU_VERTEXELEMENTFORMAT_HALF2;
    case VertexFormat::half4: return SDL_GPU_VERTEXELEMENTFORMAT_HALF4;
    case VertexFormat::uint1: return SDL_GPU_VERTEXELEMENTFORMAT_UINT;
    case VertexFormat::uint2: return SDL_GPU_VERTEXELEMENTFORMAT_UINT2;
    case VertexFormat::ubyte4: return SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4;
    case VertexFormat::invalid: break;
    }
    return SDL_GPU_VERTEXELEMENTFORMAT_INVALID;
}

// The enums SDL numbers in the same order, after an INVALID where SDL has one.
template <class To, class From>
To same_order(From value, int offset = 0) {
    return static_cast<To>(static_cast<int>(value) + offset);
}
static_assert(SDL_GPU_COMPAREOP_ALWAYS == static_cast<int>(CompareOp::always) + 1);
static_assert(SDL_GPU_STENCILOP_DECREMENT_AND_WRAP == static_cast<int>(StencilOp::decrement_wrap) + 1);
static_assert(SDL_GPU_BLENDOP_MAX == static_cast<int>(BlendOp::max) + 1);
static_assert(SDL_GPU_BLENDFACTOR_SRC_ALPHA_SATURATE == static_cast<int>(BlendFactor::src_alpha_saturate) + 1);
static_assert(SDL_GPU_PRIMITIVETYPE_POINTLIST == static_cast<int>(Primitive::point_list));
static_assert(SDL_GPU_LOADOP_DONT_CARE == static_cast<int>(LoadOp::dont_care));
static_assert(SDL_GPU_STOREOP_RESOLVE_AND_STORE == static_cast<int>(StoreOp::resolve_and_store));
static_assert(SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE == static_cast<int>(AddressMode::clamp_to_edge));
static_assert(SDL_GPU_FILTER_LINEAR == static_cast<int>(Filter::linear));
static_assert(SDL_GPU_SAMPLERMIPMAPMODE_LINEAR == static_cast<int>(MipmapMode::linear));
static_assert(SDL_GPU_CULLMODE_BACK == static_cast<int>(CullMode::back));
static_assert(SDL_GPU_FILLMODE_LINE == static_cast<int>(FillMode::line));
static_assert(SDL_GPU_FRONTFACE_CLOCKWISE == static_cast<int>(FrontFace::clockwise));
static_assert(SDL_GPU_SHADERSTAGE_FRAGMENT == static_cast<int>(ShaderStage::fragment));
static_assert(SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD == static_cast<int>(TransferUsage::download));
static_assert(SDL_GPU_INDEXELEMENTSIZE_32BIT == static_cast<int>(IndexSize::u32));

// The indirect commands, which types.hpp lays out as SDL_GPU does.
static_assert(sizeof(IndirectDraw) == sizeof(SDL_GPUIndirectDrawCommand));
static_assert(sizeof(IndexedIndirectDraw) == sizeof(SDL_GPUIndexedIndirectDrawCommand));

SDL_GPUCompareOp to_sdl(CompareOp op) { return same_order<SDL_GPUCompareOp>(op, 1); }
SDL_GPUStencilOp to_sdl(StencilOp op) { return same_order<SDL_GPUStencilOp>(op, 1); }
SDL_GPUBlendOp to_sdl(BlendOp op) { return same_order<SDL_GPUBlendOp>(op, 1); }
SDL_GPUBlendFactor to_sdl(BlendFactor factor) { return same_order<SDL_GPUBlendFactor>(factor, 1); }
SDL_GPULoadOp to_sdl(LoadOp op) { return same_order<SDL_GPULoadOp>(op); }
SDL_GPUStoreOp to_sdl(StoreOp op) { return same_order<SDL_GPUStoreOp>(op); }
SDL_GPUFilter to_sdl(Filter filter) { return same_order<SDL_GPUFilter>(filter); }

SDL_GPUStencilOpState to_sdl(const StencilFace& face) {
    return {to_sdl(face.fail), to_sdl(face.pass), to_sdl(face.depth_fail), to_sdl(face.compare)};
}

SDL_FColor to_sdl(Color c) { return {c.r, c.g, c.b, c.a}; }

SDL_GPUShaderFormat shader_formats_to_sdl(uint32_t formats) {
    SDL_GPUShaderFormat flags = SDL_GPU_SHADERFORMAT_INVALID;
    if (formats & shader_spirv)
        flags |= SDL_GPU_SHADERFORMAT_SPIRV;
    if (formats & shader_dxil)
        flags |= SDL_GPU_SHADERFORMAT_DXIL;
    if (formats & shader_msl)
        flags |= SDL_GPU_SHADERFORMAT_MSL;
    return flags;
}

uint32_t shader_formats_from_sdl(SDL_GPUShaderFormat flags) {
    uint32_t formats = 0;
    if (flags & SDL_GPU_SHADERFORMAT_SPIRV)
        formats |= shader_spirv;
    if (flags & SDL_GPU_SHADERFORMAT_DXIL)
        formats |= shader_dxil;
    if (flags & SDL_GPU_SHADERFORMAT_MSL)
        formats |= shader_msl;
    return formats;
}

SDL_GPUTextureRegion to_sdl(const TextureRegion& r) {
    return {reinterpret_cast<SdlTexture*>(r.texture)->texture,
            r.mip_level,
            r.layer,
            r.x,
            r.y,
            r.z,
            r.width,
            r.height,
            r.depth};
}

SDL_GPUBufferRegion to_sdl(const BufferRegion& r) {
    return {reinterpret_cast<SdlBuffer*>(r.buffer)->buffer, r.offset, r.size};
}

SDL_GPUTextureTransferInfo to_sdl(const TextureTransfer& t) {
    return {reinterpret_cast<SdlTransfer*>(t.transfer)->buffer, t.offset, t.row_texels, t.layer_rows};
}

SDL_GPUBlitRegion blit_region(const TextureRegion& r) {
    const SdlTexture* t = reinterpret_cast<SdlTexture*>(r.texture);
    return {t->texture, r.mip_level, t->desc.type == TextureType::tex3d ? r.z : r.layer, r.x, r.y, r.width, r.height};
}

// Properties naming an object for debuggers; 0 without a name. The caller destroys them.
SDL_PropertiesID name_props(const char* key, const char* name) {
    if (!name || !*name)
        return 0;
    const SDL_PropertiesID props = SDL_CreateProperties();
    if (props)
        SDL_SetStringProperty(props, key, name);
    return props;
}

#if SONAR_SDL3_RAYS
// ---- Ray queries (sonarlib's own SDL_GPU patch, third_party/sdl3/patches)
// --------------------------------------------

// An AccelerationStructure* is SDL's own pointer, and instances go to SDL as they are.
static_assert(sizeof(AccelerationInstance) == sizeof(SDL_SonarGPUAccelerationStructureInstance));
static_assert(offsetof(AccelerationInstance, transform) ==
              offsetof(SDL_SonarGPUAccelerationStructureInstance, transform));
static_assert(offsetof(AccelerationInstance, id) == offsetof(SDL_SonarGPUAccelerationStructureInstance, instance_id));
static_assert(offsetof(AccelerationInstance, mask) == offsetof(SDL_SonarGPUAccelerationStructureInstance, mask));
static_assert(offsetof(AccelerationInstance, flags) == offsetof(SDL_SonarGPUAccelerationStructureInstance, flags));
static_assert(offsetof(AccelerationInstance, bottom) ==
              offsetof(SDL_SonarGPUAccelerationStructureInstance, bottom_level));
static_assert(instance_cull_disable == SDL_SONAR_GPU_INSTANCE_CULL_DISABLE &&
              instance_flip_facing == SDL_SONAR_GPU_INSTANCE_FLIP_FACING &&
              instance_force_opaque == SDL_SONAR_GPU_INSTANCE_FORCE_OPAQUE &&
              instance_force_no_opaque == SDL_SONAR_GPU_INSTANCE_FORCE_NO_OPAQUE);
static_assert(max_acceleration_bindings == SDL_SONAR_GPU_MAX_ACCELERATION_STRUCTURES);

SDL_SonarGPUAccelerationStructure* to_sdl(AccelerationStructure* structure) {
    return reinterpret_cast<SDL_SonarGPUAccelerationStructure*>(structure);
}

SDL_SonarGPUTriangleGeometry to_sdl(const TriangleGeometry& g) {
    SDL_SonarGPUTriangleGeometry out = {};
    out.vertex_buffer = g.vertices ? reinterpret_cast<const SdlBuffer*>(g.vertices)->buffer : nullptr;
    out.vertex_offset = g.vertex_offset;
    out.vertex_stride = g.vertex_stride;
    out.vertex_count = g.vertex_count;
    out.index_buffer = g.indices ? reinterpret_cast<const SdlBuffer*>(g.indices)->buffer : nullptr;
    out.index_offset = g.index_offset;
    out.index_size = g.index_size == IndexSize::u16 ? SDL_GPU_INDEXELEMENTSIZE_16BIT : SDL_GPU_INDEXELEMENTSIZE_32BIT;
    out.triangle_count = g.triangle_count;
    out.opaque = g.opaque;
    return out;
}

// Sets one count property, creating the properties when there are none yet. The caller destroys them.
SDL_PropertiesID with_count(SDL_PropertiesID props, const char* key, uint32_t count) {
    if (count == 0)
        return props;
    if (!props)
        props = SDL_CreateProperties();
    if (props)
        SDL_SetNumberProperty(props, key, count);
    return props;
}
#endif

// ---- Video ----------------------------------------------------------------------------------------------------------

bool acquire_video() {
    if (SDL_WasInit(SDL_INIT_VIDEO))
        return SDL_InitSubSystem(SDL_INIT_VIDEO);
    // No window system: the offscreen driver, which loads Vulkan without a display. Then whatever the environment
    // names, for a platform whose offscreen driver has no GPU support.
    SDL_SetHintWithPriority(SDL_HINT_VIDEO_DRIVER, "offscreen", SDL_HINT_OVERRIDE);
    bool started = SDL_InitSubSystem(SDL_INIT_VIDEO);
    SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
    if (!started)
        started = SDL_InitSubSystem(SDL_INIT_VIDEO);
    if (!started)
        SL_ERROR(log_module, "cannot start SDL video: %s", SDL_GetError());
    return started;
}

void release_video() {
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    if (SDL_WasInit(0) == 0)
        SDL_Quit();
}

// ---- NVIDIA's compiler setup ---------------------------------------------------------------------------------------

// NVIDIA's Vulkan driver (seen on Linux, 615.78.08) sets its shader compiler up for a device the first time the
// device compiles a pipeline, and that setup is unsafe from two threads: its "begun" byte is read and set without a
// lock, and its "done" byte is set only after it drops its lock. A second thread's first compile can then clear the
// compiler's entry table while the first thread calls through it, and the process dies at address 0x8 inside
// libnvidia-glcore. A pipeline the driver finds in a cache compiles nothing, so that first compile can come at any
// time, on any thread. So a device on that driver compiles one tiny compute pipeline alone as it is made, one that no
// cache holds, and every pipeline after it is made in parallel as before.
//
// The primer, by `glslc -O --target-env=vulkan1.0`:
//     #version 450
//     layout(local_size_x = 1) in;
//     layout(std430, set = 1, binding = 0) writeonly buffer Out { uint value; } result;
//     void main() { result.value = 0x5eed5eedu; }
// Its constant, word primer_constant, is replaced by one new to each device, so the driver must compile it.
constexpr uint32_t primer_spirv[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001,
    0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
    0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
    0x00030047, 0x00000007, 0x00000003, 0x00040048, 0x00000007, 0x00000000, 0x00000019, 0x00050048, 0x00000007,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000009, 0x00000019, 0x00040047, 0x00000009, 0x00000021,
    0x00000000, 0x00040047, 0x00000009, 0x00000022, 0x00000001, 0x00040047, 0x00000011, 0x0000000b, 0x00000019,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x0003001e, 0x00000007, 0x00000006, 0x00040020, 0x00000008, 0x00000002, 0x00000007, 0x0004003b, 0x00000008,
    0x00000009, 0x00000002, 0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000b,
    0x00000000, 0x0004002b, 0x00000006, 0x0000000c, 0x5eed5eed, 0x00040020, 0x0000000d, 0x00000002, 0x00000006,
    0x00040017, 0x0000000f, 0x00000006, 0x00000003, 0x0004002b, 0x00000006, 0x00000010, 0x00000001, 0x0006002c,
    0x0000000f, 0x00000011, 0x00000010, 0x00000010, 0x00000010, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000d, 0x0000000e, 0x00000009, 0x0000000b, 0x0003003e,
    0x0000000e, 0x0000000c, 0x000100fd, 0x00010038,
};
constexpr size_t primer_constant = 85;
static_assert(primer_spirv[primer_constant] == 0x5eed5eedu, "the primer's constant moved");

// Whether a device's driver needs the primer: NVIDIA's, on Vulkan.
bool needs_primer(SDL_GPUDevice* gpu) {
    const char* backend = SDL_GetGPUDeviceDriver(gpu);
    if (!backend || std::strcmp(backend, "vulkan") != 0 || !(SDL_GetGPUShaderFormats(gpu) & SDL_GPU_SHADERFORMAT_SPIRV))
        return false;
#if SDL_VERSION_ATLEAST(3, 4, 0)
    const char* driver =
        SDL_GetStringProperty(SDL_GetGPUDeviceProperties(gpu), SDL_PROP_GPU_DEVICE_DRIVER_NAME_STRING, nullptr);
    return driver && std::strcmp(driver, "NVIDIA") == 0;
#else
    return true;
#endif
}

// Compiles the primer on a new device, before any other thread can make a pipeline on it.
void prime_compiler(SDL_GPUDevice* gpu) {
    if (!needs_primer(gpu))
        return;
    // A constant no earlier device had: the clock, a count and the device's address, hashed. Two devices that drew
    // the same would only leave the second unprimed.
    static std::atomic<uint64_t> primed{0};
    const uint64_t seed[3] = {SDL_GetTicksNS() ^ SDL_GetPerformanceCounter(),
                              primed.fetch_add(1, std::memory_order_relaxed),
                              static_cast<uint64_t>(reinterpret_cast<uintptr_t>(gpu))};
    uint32_t code[std::size(primer_spirv)];
    std::memcpy(code, primer_spirv, sizeof(code));
    code[primer_constant] = static_cast<uint32_t>(sl_hash_xxh3(seed, sizeof(seed), 0));
    SDL_GPUComputePipelineCreateInfo info = {};
    info.code_size = sizeof(code);
    info.code = reinterpret_cast<const Uint8*>(code);
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.num_readwrite_storage_buffers = 1;
    info.threadcount_x = 1;
    info.threadcount_y = 1;
    info.threadcount_z = 1;
#if SONAR_SDL3_PIPELINE_CACHE
    // Kept out of the device's pipeline cache, which would find it there on no later run and only grow.
    info.props = SDL_CreateProperties();
    if (info.props)
        SDL_SetBooleanProperty(info.props, SDL_PROP_GPU_COMPUTEPIPELINE_CREATE_SONAR_UNCACHED_BOOLEAN, true);
#endif
    SDL_GPUComputePipeline* pipeline = SDL_CreateGPUComputePipeline(gpu, &info);
    SDL_DestroyProperties(info.props);
    if (!pipeline) {
        SL_WARN(log_module, "NVIDIA's compiler was not set up alone (%s): pipelines made at once may crash it",
                SDL_GetError());
        return;
    }
    SDL_ReleaseGPUComputePipeline(gpu, pipeline);
}

// ---- The device -----------------------------------------------------------------------------------------------------

class SdlDevice final : public Device {
  public:
    explicit SdlDevice(SDL_GPUDevice* gpu) : gpu_(gpu) {}
    ~SdlDevice() override = default;

    void init_caps(uint32_t requested_formats) {
        caps_.backend = Backend::sdlgpu;
        const char* driver = SDL_GetGPUDeviceDriver(gpu_);
        SDL_strlcpy(caps_.driver, driver ? driver : "", sizeof(caps_.driver));
#if SDL_VERSION_ATLEAST(3, 4, 0)
        const char* name =
            SDL_GetStringProperty(SDL_GetGPUDeviceProperties(gpu_), SDL_PROP_GPU_DEVICE_NAME_STRING, nullptr);
#else
        const char* name = nullptr;
#endif
        SDL_strlcpy(caps_.device_name, name ? name : "", sizeof(caps_.device_name));
        caps_.shader_formats = shader_formats_from_sdl(SDL_GetGPUShaderFormats(gpu_)) & requested_formats;
        // SDL_GPU has no logic ops, geometry shaders or timestamp queries, and cannot sample multisampled depth. Metal
        // has no sampler LOD bias. Depth clamping is required at creation.
        caps_.logic_ops = false;
        caps_.geometry_shaders = false;
        caps_.timestamp_queries = false;
        caps_.sample_msaa_depth = false;
        caps_.sampler_lod_bias = std::strcmp(caps_.driver, "metal") != 0;
        caps_.depth_clamp = true;
        caps_.texture_bc = supports_format(Format::bc1_unorm, TextureType::tex2d, texture_sampler) &&
                           supports_format(Format::bc2_unorm, TextureType::tex2d, texture_sampler) &&
                           supports_format(Format::bc3_unorm, TextureType::tex2d, texture_sampler);
        caps_.texture_bc7 = supports_format(Format::bc7_unorm, TextureType::tex2d, texture_sampler);
        caps_.texture_b5g6r5 = supports_format(Format::b5g6r5_unorm, TextureType::tex2d, texture_sampler);
        // SDL_GPU's blit reads any texture with sampler usage (SDL 3.4.18): Vulkan's blits the image, and NVIDIA's
        // driver and lavapipe list every BC format as a blit's source; Direct3D 12's and Metal's draw it sampled,
        // not tested.
        caps_.blit_compressed = caps_.texture_bc || caps_.texture_bc7;
        caps_.depth24_stencil8 = supports_format(Format::d24_unorm_s8_uint, TextureType::tex2d, texture_depth_target);
        caps_.compute = true;
        // SDL 3.4 queries a fence without a lock on each backend: vkGetFenceStatus, the Direct3D 12 fence's
        // completed value, the Metal command buffer's status. Its waits do lock: Direct3D 12's while it waits,
        // Vulkan's once the fence signals.
        // D3D12's SV_VertexID leaves out an indexed draw's BaseVertexLocation; Vulkan's and Metal's include it.
        // Untested on D3D12 and Metal.
        caps_.vertex_index_counts_base = std::strcmp(caps_.driver, "direct3d12") != 0;
        caps_.query_beside_submit = std::strcmp(caps_.driver, "vulkan") == 0 ||
                                    std::strcmp(caps_.driver, "direct3d12") == 0 ||
                                    std::strcmp(caps_.driver, "metal") == 0;
        // Every feature the renderer has was written on this backend; only its Vulkan driver is tested.
        caps_.render_features = feature_native_materials | feature_added_lights | feature_shadows | feature_msaa |
                                feature_post | feature_bloom | feature_ambient_occlusion | feature_dynamic_resolution |
                                feature_morph | feature_rays;
#if SONAR_SDL3_RAYS
        caps_.ray_queries = SDL_SonarGPUSupportsRays(gpu_);
        caps_.ray_queries_built = true;
#else
        caps_.ray_queries = false;
        caps_.ray_queries_built = false;
#endif
#if SONAR_SDL3_PIPELINE_CACHE
        caps_.pipeline_cache = SDL_SonarGPUSupportsPipelineCache(gpu_);
#else
        caps_.pipeline_cache = false;
#endif
#if SONAR_SDL3_SHADERCROSS
        shader_cross_inited_ = SDL_ShaderCross_Init();
        caps_.shader_cross = shader_cross_inited_ && (shader_formats_from_sdl(SDL_ShaderCross_GetSPIRVShaderFormats()) &
                                                      caps_.shader_formats) != 0;
#else
        caps_.shader_cross = false;
#endif
    }

    void destroy() override {
        SDL_WaitForGPUIdle(gpu_);
        for (Window& w : windows_)
            if (w.window) {
                SL_WARN(log_module, "destroy: a window is still claimed");
                SDL_ReleaseWindowFromGPUDevice(gpu_, w.window);
                w = {};
            }
        if (live_objects())
            SL_WARN(log_module, "destroy: %u objects were never released", live_objects());
#if SONAR_SDL3_SHADERCROSS
        if (shader_cross_inited_)
            SDL_ShaderCross_Quit();
#endif
        SDL_DestroyGPUDevice(gpu_);
        release_video();
        mem_delete(this);
    }

    bool supports_format(Format format, TextureType type, uint32_t usage) const override {
        if (format == Format::invalid || static_cast<size_t>(format) >= static_cast<size_t>(Format::count))
            return false;
        return SDL_GPUTextureSupportsFormat(gpu_, to_sdl(format), to_sdl(type), texture_usage(usage));
    }

    bool supports_samples(Format format, uint32_t samples) const override {
        if (samples <= 1)
            return true;
        if (format == Format::invalid || static_cast<size_t>(format) >= static_cast<size_t>(Format::count) ||
            (samples != 2 && samples != 4 && samples != 8))
            return false;
        return SDL_GPUTextureSupportsSampleCount(gpu_, to_sdl(format), sample_count(samples));
    }

    const TextureDesc& texture_desc(const Texture* texture) const override {
        return reinterpret_cast<const SdlTexture*>(texture)->desc;
    }
    const BufferDesc& buffer_desc(const Buffer* buffer) const override {
        return reinterpret_cast<const SdlBuffer*>(buffer)->desc;
    }
    const TransferBufferDesc& transfer_desc(const TransferBuffer* transfer) const override {
        return reinterpret_cast<const SdlTransfer*>(transfer)->desc;
    }

    void* map(TransferBuffer* transfer, bool cycle) override {
        if (!transfer)
            return nullptr;
        void* data = SDL_MapGPUTransferBuffer(gpu_, reinterpret_cast<SdlTransfer*>(transfer)->buffer, cycle);
        if (!data)
            device_failed("map");
        return data;
    }
    void unmap(TransferBuffer* transfer) override {
        if (transfer)
            SDL_UnmapGPUTransferBuffer(gpu_, reinterpret_cast<SdlTransfer*>(transfer)->buffer);
    }

    // ---- Command buffers and fences ----

    CommandBuffer* acquire_command_buffer() override {
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu_);
        if (!cmd)
            device_failed("acquire_command_buffer");
        return reinterpret_cast<CommandBuffer*>(cmd);
    }
    void push_uniforms(CommandBuffer* cmd, ShaderStage stage, uint32_t slot, const void* data, uint32_t size) override {
        if (stage == ShaderStage::vertex)
            SDL_PushGPUVertexUniformData(sdl(cmd), slot, data, size);
        else if (stage == ShaderStage::fragment)
            SDL_PushGPUFragmentUniformData(sdl(cmd), slot, data, size);
        else
            SDL_PushGPUComputeUniformData(sdl(cmd), slot, data, size);
    }
    bool submit(CommandBuffer* cmd) override {
        if (SDL_SubmitGPUCommandBuffer(sdl(cmd))) {
            device_succeeded();
            return true;
        }
        device_failed("submit");
        return false;
    }
    Fence* submit_with_fence(CommandBuffer* cmd) override {
        SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(sdl(cmd));
        if (!fence) {
            device_failed("submit_with_fence");
            return nullptr;
        }
        device_succeeded();
        count_created();
        return reinterpret_cast<Fence*>(fence);
    }
    void cancel(CommandBuffer* cmd) override {
        if (!SDL_CancelGPUCommandBuffer(sdl(cmd)))
            device_failed("cancel");
    }
    bool wait(Fence* const* fences, uint32_t count, bool all) override {
        if (count == 0 || count > max_wait_fences) {
            SL_ERROR(log_module, "wait: 1 to %u fences", max_wait_fences);
            return false;
        }
        SDL_GPUFence* sdl_fences[max_wait_fences];
        for (uint32_t i = 0; i < count; ++i)
            sdl_fences[i] = reinterpret_cast<SDL_GPUFence*>(fences[i]);
        if (SDL_WaitForGPUFences(gpu_, all, sdl_fences, count))
            return true;
        device_failed("wait");
        return false;
    }
    bool signaled(Fence* fence) override { return SDL_QueryGPUFence(gpu_, reinterpret_cast<SDL_GPUFence*>(fence)); }
    bool wait_idle() override { return SDL_WaitForGPUIdle(gpu_); }
    void push_debug_group(CommandBuffer* cmd, const char* name) override {
        if (cmd && name)
            SDL_PushGPUDebugGroup(sdl(cmd), name);
    }
    void pop_debug_group(CommandBuffer* cmd) override {
        if (cmd)
            SDL_PopGPUDebugGroup(sdl(cmd));
    }

    // ---- Render passes ----

    void bind_pipeline(RenderPass* pass, GraphicsPipeline* pipeline) override {
        SDL_BindGPUGraphicsPipeline(sdl(pass), reinterpret_cast<SDL_GPUGraphicsPipeline*>(pipeline));
    }
    void set_viewport(RenderPass* pass, const Viewport& v) override {
        const SDL_GPUViewport viewport = {v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
        SDL_SetGPUViewport(sdl(pass), &viewport);
    }
    void set_scissor(RenderPass* pass, const Rect& r) override {
        const SDL_Rect rect = {r.x, r.y, r.width, r.height};
        SDL_SetGPUScissor(sdl(pass), &rect);
    }
    void set_blend_constants(RenderPass* pass, Color color) override {
        SDL_SetGPUBlendConstants(sdl(pass), to_sdl(color));
    }
    void set_stencil_reference(RenderPass* pass, uint8_t reference) override {
        SDL_SetGPUStencilReference(sdl(pass), reference);
    }
    void bind_vertex_buffers(RenderPass* pass, uint32_t first_slot, const BufferBinding* bindings,
                             uint32_t count) override {
        SDL_GPUBufferBinding sdl_bindings[max_vertex_buffers];
        count = std::min(count, max_vertex_buffers);
        for (uint32_t i = 0; i < count; ++i)
            sdl_bindings[i] = {reinterpret_cast<SdlBuffer*>(bindings[i].buffer)->buffer, bindings[i].offset};
        SDL_BindGPUVertexBuffers(sdl(pass), first_slot, sdl_bindings, count);
    }
    void bind_index_buffer(RenderPass* pass, const BufferBinding& binding, IndexSize size) override {
        const SDL_GPUBufferBinding sdl_binding = {reinterpret_cast<SdlBuffer*>(binding.buffer)->buffer, binding.offset};
        SDL_BindGPUIndexBuffer(sdl(pass), &sdl_binding, same_order<SDL_GPUIndexElementSize>(size));
    }
    void bind_samplers(RenderPass* pass, ShaderStage stage, uint32_t first_slot, const TextureSamplerBinding* bindings,
                       uint32_t count) override {
        SDL_GPUTextureSamplerBinding sdl_bindings[max_sampler_bindings];
        count = std::min(count, max_sampler_bindings);
        for (uint32_t i = 0; i < count; ++i)
            sdl_bindings[i] = {reinterpret_cast<SdlTexture*>(bindings[i].texture)->texture,
                               reinterpret_cast<SDL_GPUSampler*>(bindings[i].sampler)};
        if (stage == ShaderStage::vertex)
            SDL_BindGPUVertexSamplers(sdl(pass), first_slot, sdl_bindings, count);
        else
            SDL_BindGPUFragmentSamplers(sdl(pass), first_slot, sdl_bindings, count);
    }
    void bind_storage_buffers(RenderPass* pass, ShaderStage stage, uint32_t first_slot, Buffer* const* buffers,
                              uint32_t count) override {
        SDL_GPUBuffer* sdl_buffers[max_storage_bindings];
        count = std::min(count, max_storage_bindings);
        for (uint32_t i = 0; i < count; ++i)
            sdl_buffers[i] = reinterpret_cast<SdlBuffer*>(buffers[i])->buffer;
        if (stage == ShaderStage::vertex)
            SDL_BindGPUVertexStorageBuffers(sdl(pass), first_slot, sdl_buffers, count);
        else
            SDL_BindGPUFragmentStorageBuffers(sdl(pass), first_slot, sdl_buffers, count);
    }
    void draw(RenderPass* pass, uint32_t vertices, uint32_t instances, uint32_t first_vertex,
              uint32_t first_instance) override {
        SDL_DrawGPUPrimitives(sdl(pass), vertices, instances, first_vertex, first_instance);
    }
    void draw_indexed(RenderPass* pass, uint32_t indices, uint32_t instances, uint32_t first_index,
                      int32_t vertex_offset, uint32_t first_instance) override {
        SDL_DrawGPUIndexedPrimitives(sdl(pass), indices, instances, first_index, vertex_offset, first_instance);
    }
    void draw_indirect(RenderPass* pass, Buffer* buffer, uint32_t offset, uint32_t count) override {
        SDL_DrawGPUPrimitivesIndirect(sdl(pass), reinterpret_cast<SdlBuffer*>(buffer)->buffer, offset, count);
    }
    void draw_indexed_indirect(RenderPass* pass, Buffer* buffer, uint32_t offset, uint32_t count) override {
        SDL_DrawGPUIndexedPrimitivesIndirect(sdl(pass), reinterpret_cast<SdlBuffer*>(buffer)->buffer, offset, count);
    }
    void end_render_pass(RenderPass* pass) override { SDL_EndGPURenderPass(sdl(pass)); }

    // ---- Copy passes ----

    CopyPass* begin_copy_pass(CommandBuffer* cmd) override {
        SDL_GPUCopyPass* pass = SDL_BeginGPUCopyPass(sdl(cmd));
        if (!pass)
            SL_ERROR(log_module, "begin_copy_pass: %s", SDL_GetError());
        return reinterpret_cast<CopyPass*>(pass);
    }
    void end_copy_pass(CopyPass* pass) override { SDL_EndGPUCopyPass(sdl(pass)); }

    // ---- Compute passes ----

    void bind_pipeline(ComputePass* pass, ComputePipeline* pipeline) override {
        SDL_BindGPUComputePipeline(sdl(pass), reinterpret_cast<SDL_GPUComputePipeline*>(pipeline));
    }
    void bind_storage_buffers(ComputePass* pass, uint32_t first_slot, Buffer* const* buffers, uint32_t count) override {
        SDL_GPUBuffer* sdl_buffers[max_storage_bindings];
        count = std::min(count, max_storage_bindings);
        for (uint32_t i = 0; i < count; ++i)
            sdl_buffers[i] = reinterpret_cast<SdlBuffer*>(buffers[i])->buffer;
        SDL_BindGPUComputeStorageBuffers(sdl(pass), first_slot, sdl_buffers, count);
    }
    void dispatch(ComputePass* pass, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) override {
        SDL_DispatchGPUCompute(sdl(pass), groups_x, groups_y, groups_z);
    }
    void end_compute_pass(ComputePass* pass) override { SDL_EndGPUComputePass(sdl(pass)); }

#if SONAR_SDL3_RAYS
    void bind_acceleration_structures(ComputePass* pass, uint32_t first_slot, AccelerationStructure* const* structures,
                                      uint32_t count) override {
        SDL_SonarBindGPUComputeAccelerationStructures(
            sdl(pass), first_slot, reinterpret_cast<SDL_SonarGPUAccelerationStructure* const*>(structures), count);
    }
    void bind_acceleration_structures(RenderPass* pass, uint32_t first_slot, AccelerationStructure* const* structures,
                                      uint32_t count) override {
        SDL_SonarBindGPUFragmentAccelerationStructures(
            sdl(pass), first_slot, reinterpret_cast<SDL_SonarGPUAccelerationStructure* const*>(structures), count);
    }
#endif

#if SONAR_SDL3_PIPELINE_CACHE
    // ---- Pipeline cache ----

    bool pipeline_cache_id(PipelineCacheId& out, bool& data_used) const override {
        out = {};
        data_used = false;
        SDL_SonarGPUPipelineCacheInfo info;
        if (!caps_.pipeline_cache || !SDL_SonarGetGPUPipelineCacheInfo(gpu_, &info))
            return false;
        // Only SDL's Vulkan backend has a cache (sonarlib's patch).
        out.format = std::strcmp(caps_.driver, "vulkan") == 0 ? pipeline_cache_vulkan : pipeline_cache_none;
        out.vendor = info.vendor_id;
        out.device = info.device_id;
        out.driver_version = info.driver_version;
        static_assert(sizeof out.cache_uuid == sizeof info.cache_id);
        std::memcpy(out.cache_uuid, info.cache_id, sizeof out.cache_uuid);
        data_used = info.data_used;
        return out.format != pipeline_cache_none;
    }
    bool pipeline_cache_data(ByteBuffer& out) override {
        out.clear();
        if (!caps_.pipeline_cache)
            return false;
        size_t size = 0;
        void* data = SDL_SonarGetGPUPipelineCacheData(gpu_, &size);
        if (!data)
            return false;
        const bool copied = out.assign(data, size);
        SDL_free(data);
        if (!copied)
            out.clear();
        return copied;
    }
#endif

    // ---- Windows ----

    sl_result claim_window(void* native) override {
        auto* window = static_cast<SDL_Window*>(native);
        if (!window)
            return SL_ERROR_INVALID_ARGUMENT;
        if (find(window)) {
            SL_ERROR(log_module, "claim_window: already claimed");
            return SL_ERROR_INVALID_ARGUMENT;
        }
        Window* slot = find(nullptr);
        if (!slot) {
            SL_ERROR(log_module, "claim_window: %u windows are claimed", max_windows);
            return SL_ERROR_BUSY;
        }
        if (!SDL_ClaimWindowForGPUDevice(gpu_, window)) {
            SL_ERROR(log_module, "claim_window: %s", SDL_GetError());
            return SL_ERROR_UNSUPPORTED;
        }
        *slot = {};
        slot->window = window;
        slot->modes = present_vsync;
        if (SDL_WindowSupportsGPUPresentMode(gpu_, window, SDL_GPU_PRESENTMODE_MAILBOX))
            slot->modes |= present_mailbox;
        if (SDL_WindowSupportsGPUPresentMode(gpu_, window, SDL_GPU_PRESENTMODE_IMMEDIATE))
            slot->modes |= present_immediate;
        slot->supports_hdr_ext =
            SDL_WindowSupportsGPUSwapchainComposition(gpu_, window, SDL_GPU_SWAPCHAINCOMPOSITION_HDR_EXTENDED_LINEAR);
        slot->supports_hdr10 =
            SDL_WindowSupportsGPUSwapchainComposition(gpu_, window, SDL_GPU_SWAPCHAINCOMPOSITION_HDR10_ST2084);
        slot->composition = SDL_GPU_SWAPCHAINCOMPOSITION_SDR;
        slot->present = SDL_GPU_PRESENTMODE_VSYNC;
        slot->hdr = HdrMode::none;
        slot->image.swapchain = true;
        slot->image.desc.type = TextureType::tex2d;
        slot->image.desc.format = from_sdl(SDL_GetGPUSwapchainTextureFormat(gpu_, window));
        slot->image.desc.usage = texture_color_target;
        slot->image.desc.depth_or_layers = 1;
        slot->image.desc.mip_levels = 1;
        slot->image.desc.samples = 1;
        return SL_OK;
    }
    void release_window(void* native) override {
        if (Window* w = find(static_cast<SDL_Window*>(native))) {
            SDL_ReleaseWindowFromGPUDevice(gpu_, w->window);
            *w = {};
        }
    }
    uint32_t present_modes(void* native) const override {
        const Window* w = find(static_cast<SDL_Window*>(native));
        return w ? w->modes : 0;
    }
    bool set_present_mode(void* native, uint32_t mode) override {
        Window* w = find(static_cast<SDL_Window*>(native));
        if (!w || !(mode & w->modes) || (mode & (mode - 1)))
            return false;
        const SDL_GPUPresentMode present = mode == present_mailbox     ? SDL_GPU_PRESENTMODE_MAILBOX
                                           : mode == present_immediate ? SDL_GPU_PRESENTMODE_IMMEDIATE
                                                                       : SDL_GPU_PRESENTMODE_VSYNC;
        if (SDL_SetGPUSwapchainParameters(gpu_, w->window, w->composition, present)) {
            w->present = present;
            w->image.desc.format = from_sdl(SDL_GetGPUSwapchainTextureFormat(gpu_, w->window));
            return true;
        }
        SL_ERROR(log_module, "set_present_mode: %s", SDL_GetError());
        return false;
    }
    bool supports_hdr(void* native) const override {
        const Window* w = find(static_cast<SDL_Window*>(native));
        if (!w || (!w->supports_hdr_ext && !w->supports_hdr10))
            return false;
        const SDL_PropertiesID props = SDL_GetWindowProperties(w->window);
        if (props && SDL_HasProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN))
            return SDL_GetBooleanProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false);
        return true;
    }
    bool set_hdr(void* native, bool on) override {
        Window* w = find(static_cast<SDL_Window*>(native));
        if (!w)
            return false;
        SDL_GPUSwapchainComposition comp = SDL_GPU_SWAPCHAINCOMPOSITION_SDR;
        HdrMode mode = HdrMode::none;
        if (on) {
            if (w->supports_hdr_ext) {
                comp = SDL_GPU_SWAPCHAINCOMPOSITION_HDR_EXTENDED_LINEAR;
                mode = HdrMode::extended_linear;
            } else if (w->supports_hdr10) {
                comp = SDL_GPU_SWAPCHAINCOMPOSITION_HDR10_ST2084;
                mode = HdrMode::hdr10_st2084;
            } else {
                return false;
            }
        }
        if (w->composition == comp && w->hdr == mode)
            return true;
        if (SDL_SetGPUSwapchainParameters(gpu_, w->window, comp, w->present)) {
            w->composition = comp;
            w->hdr = mode;
            w->image.desc.format = from_sdl(SDL_GetGPUSwapchainTextureFormat(gpu_, w->window));
            return true;
        }
        SL_ERROR(log_module, "set_hdr: %s", SDL_GetError());
        return false;
    }
    HdrMode hdr_mode(void* native) const override {
        const Window* w = find(static_cast<SDL_Window*>(native));
        return w ? w->hdr : HdrMode::none;
    }
    bool hdr_params(void* native, float* paper_white, float* peak_nits) const override {
        const Window* w = find(static_cast<SDL_Window*>(native));
        if (!w)
            return false;
        const SDL_PropertiesID props = SDL_GetWindowProperties(w->window);
        if (!props)
            return false;
        const float white_scale = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0f);
        const float headroom = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 1.0f);
#if defined(_WIN32)
        if (!(white_scale > 0.0f))
            return false;
        // On Windows/scRGB SDL reports SDR white relative to 80 nits (e.g. 6.0 for 480 nits) and headroom as
        // peak_nits / sdr_white_nits.
        const float pw = std::clamp(white_scale * 80.0f, 80.0f, 1000.0f);
#else
        (void)white_scale;
        const float pw = 220.0f;
#endif
        const float pk = headroom >= 1.0f ? std::max(pw * headroom, pw) : std::max(800.0f, pw);
        static bool logged = false;
        if (!logged) {
            SL_INFO(log_module, "hdr_params: white_scale=%.3f headroom=%.3f paper_white=%.1f peak_nits=%.1f",
                    white_scale, headroom, pw, pk);
            logged = true;
        }
        if (paper_white)
            *paper_white = pw;
        if (peak_nits)
            *peak_nits = pk;
        return true;
    }
    Format swapchain_format(void* native) const override {
        const Window* w = find(static_cast<SDL_Window*>(native));
        return w ? w->image.desc.format : Format::invalid;
    }
    bool wait_for_swapchain(void* native) override {
        Window* w = find(static_cast<SDL_Window*>(native));
        if (!w)
            return false;
        if (SDL_WaitForGPUSwapchain(gpu_, w->window))
            return true;
        log_failure(w->failures++, "wait_for_swapchain");
        return false;
    }
    bool acquire_swapchain_texture(CommandBuffer* cmd, void* native, bool wait, Texture** out, uint32_t* width,
                                   uint32_t* height) override {
        *out = nullptr;
        Window* w = find(static_cast<SDL_Window*>(native));
        if (!w || !cmd)
            return false;
        SDL_GPUTexture* texture = nullptr;
        Uint32 w_px = 0, h_px = 0;
        const bool acquired = wait ? SDL_WaitAndAcquireGPUSwapchainTexture(sdl(cmd), w->window, &texture, &w_px, &h_px)
                                   : SDL_AcquireGPUSwapchainTexture(sdl(cmd), w->window, &texture, &w_px, &h_px);
        if (!acquired) {
            log_failure(w->failures++, "acquire_swapchain_texture");
            return false;
        }
        if (w->failures) {
            log_streak_end(w->failures);
            w->failures = 0;
        }
        if (width)
            *width = texture ? w_px : 0;
        if (height)
            *height = texture ? h_px : 0;
        if (texture) {
            w->image.texture = texture;
            w->image.desc.width = w_px;
            w->image.desc.height = h_px;
            *out = reinterpret_cast<Texture*>(&w->image);
#if defined(__linux__)
            SDL_SetBooleanProperty(SDL_GetWindowProperties(w->window), "sonar.wl_has_parent_buffer", true);
#endif
        }
        return true;
    }
    bool set_frames_in_flight(uint32_t frames) override {
        if (frames < 1 || frames > 3)
            return false;
        return SDL_SetGPUAllowedFramesInFlight(gpu_, frames);
    }

  protected:
    // ---- Creation and release ----

    Buffer* do_create_buffer(const BufferDesc& desc) override {
        SDL_GPUBufferUsageFlags usage = 0;
        if (desc.usage & buffer_vertex)
            usage |= SDL_GPU_BUFFERUSAGE_VERTEX;
        if (desc.usage & buffer_index)
            usage |= SDL_GPU_BUFFERUSAGE_INDEX;
        if (desc.usage & buffer_indirect)
            usage |= SDL_GPU_BUFFERUSAGE_INDIRECT;
        if (desc.usage & buffer_graphics_storage)
            usage |= SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ;
        if (desc.usage & buffer_compute_read)
            usage |= SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ;
        if (desc.usage & buffer_compute_write)
            usage |= SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE;
        auto* record = mem_new<SdlBuffer>();
        if (!record)
            return nullptr;
        SDL_PropertiesID props = name_props(SDL_PROP_GPU_BUFFER_CREATE_NAME_STRING, desc.debug_name);
#if SONAR_SDL3_RAYS
        if (desc.usage & buffer_ray_input) {
            if (!props)
                props = SDL_CreateProperties();
            SDL_SetBooleanProperty(props, SDL_PROP_GPU_BUFFER_CREATE_SONAR_RAY_INPUT_BOOLEAN, true);
        }
#endif
        const SDL_GPUBufferCreateInfo info = {usage, desc.size, props};
        record->buffer = SDL_CreateGPUBuffer(gpu_, &info);
        SDL_DestroyProperties(props);
        if (!record->buffer)
            return failed(record, "create_buffer", desc.debug_name);
        record->desc = desc;
        record->desc.debug_name = nullptr;
        return reinterpret_cast<Buffer*>(record);
    }

    TransferBuffer* do_create_transfer_buffer(const TransferBufferDesc& desc) override {
        auto* record = mem_new<SdlTransfer>();
        if (!record)
            return nullptr;
        const SDL_PropertiesID props = name_props(SDL_PROP_GPU_TRANSFERBUFFER_CREATE_NAME_STRING, desc.debug_name);
        const SDL_GPUTransferBufferCreateInfo info = {same_order<SDL_GPUTransferBufferUsage>(desc.usage), desc.size,
                                                      props};
        record->buffer = SDL_CreateGPUTransferBuffer(gpu_, &info);
        SDL_DestroyProperties(props);
        if (!record->buffer)
            return failed(record, "create_transfer_buffer", desc.debug_name);
        record->desc = desc;
        record->desc.debug_name = nullptr;
        return reinterpret_cast<TransferBuffer*>(record);
    }

    Texture* do_create_texture(const TextureDesc& desc) override {
        const SDL_GPUSampleCount samples = sample_count(desc.samples);
        if (desc.samples > 1 && !SDL_GPUTextureSupportsSampleCount(gpu_, to_sdl(desc.format), samples)) {
            SL_ERROR(log_module, "create_texture: %u samples are not supported for the format", desc.samples);
            return nullptr;
        }
        auto* record = mem_new<SdlTexture>();
        if (!record)
            return nullptr;
        const SDL_PropertiesID props = name_props(SDL_PROP_GPU_TEXTURE_CREATE_NAME_STRING, desc.debug_name);
        const SDL_GPUTextureCreateInfo info = {to_sdl(desc.type),
                                               to_sdl(desc.format),
                                               texture_usage(desc.usage),
                                               desc.width,
                                               desc.height,
                                               desc.depth_or_layers,
                                               desc.mip_levels,
                                               samples,
                                               props};
        record->texture = SDL_CreateGPUTexture(gpu_, &info);
        SDL_DestroyProperties(props);
        if (!record->texture)
            return failed(record, "create_texture", desc.debug_name);
        record->desc = desc;
        record->desc.debug_name = nullptr;
        record->swapchain = false;
        return reinterpret_cast<Texture*>(record);
    }

    Sampler* do_create_sampler(const SamplerDesc& desc) override {
        SDL_GPUSamplerCreateInfo info = {};
        info.min_filter = to_sdl(desc.min_filter);
        info.mag_filter = to_sdl(desc.mag_filter);
        info.mipmap_mode = same_order<SDL_GPUSamplerMipmapMode>(desc.mipmap_mode);
        info.address_mode_u = same_order<SDL_GPUSamplerAddressMode>(desc.address_u);
        info.address_mode_v = same_order<SDL_GPUSamplerAddressMode>(desc.address_v);
        info.address_mode_w = same_order<SDL_GPUSamplerAddressMode>(desc.address_w);
        info.mip_lod_bias = caps_.sampler_lod_bias ? desc.lod_bias : 0.0f;
        info.enable_anisotropy = desc.max_anisotropy > 1;
        info.max_anisotropy = info.enable_anisotropy ? desc.max_anisotropy : 1.0f;
        info.enable_compare = desc.compare;
        info.compare_op = to_sdl(desc.compare_op);
        info.min_lod = desc.min_lod;
        info.max_lod = desc.max_lod != 0 ? desc.max_lod : 1000.0f;
        info.props = name_props(SDL_PROP_GPU_SAMPLER_CREATE_NAME_STRING, desc.debug_name);
        SDL_GPUSampler* sampler = SDL_CreateGPUSampler(gpu_, &info);
        SDL_DestroyProperties(info.props);
        if (!sampler)
            SL_ERROR(log_module, "create_sampler%s%s: %s", desc.debug_name ? " " : "",
                     desc.debug_name ? desc.debug_name : "", SDL_GetError());
        return reinterpret_cast<Sampler*>(sampler);
    }

    Shader* do_create_shader(const ShaderDesc& desc) override {
        auto* record = mem_new<SdlShader>();
        if (!record)
            return nullptr;
        SDL_PropertiesID props = name_props(SDL_PROP_GPU_SHADER_CREATE_NAME_STRING, desc.debug_name);
#if SONAR_SDL3_SHADERCROSS
        if ((desc.format & caps_.shader_formats) == 0 && caps_.shader_cross && desc.format == shader_spirv) {
            SDL_ShaderCross_SPIRV_Info spirv_info = {};
            spirv_info.bytecode = static_cast<const Uint8*>(desc.code);
            spirv_info.bytecode_size = desc.code_size;
            spirv_info.entrypoint = desc.entry ? desc.entry : "main";
            spirv_info.shader_stage = desc.stage == ShaderStage::vertex ? SDL_SHADERCROSS_SHADERSTAGE_VERTEX
                                                                        : SDL_SHADERCROSS_SHADERSTAGE_FRAGMENT;
            spirv_info.props = props;
            SDL_ShaderCross_GraphicsShaderResourceInfo resources = {};
            resources.num_samplers = desc.samplers;
            resources.num_storage_textures = desc.storage_textures;
            resources.num_storage_buffers = desc.storage_buffers;
            resources.num_uniform_buffers = desc.uniform_buffers;
            record->shader = SDL_ShaderCross_CompileGraphicsShaderFromSPIRV(gpu_, &spirv_info, &resources, props);
            SDL_DestroyProperties(props);
            if (!record->shader)
                return failed(record, "create_shader", desc.debug_name);
            record->stage = desc.stage;
            return reinterpret_cast<Shader*>(record);
        }
#endif
        SDL_GPUShaderCreateInfo info = {};
        info.code_size = desc.code_size;
        info.code = static_cast<const Uint8*>(desc.code);
        info.entrypoint = desc.entry ? desc.entry : "main";
        info.format = shader_formats_to_sdl(desc.format);
        info.stage = same_order<SDL_GPUShaderStage>(desc.stage);
        info.num_samplers = desc.samplers;
        info.num_storage_textures = desc.storage_textures;
        info.num_storage_buffers = desc.storage_buffers;
        info.num_uniform_buffers = desc.uniform_buffers;
        info.props = props;
#if SONAR_SDL3_RAYS
        info.props = with_count(info.props, SDL_PROP_GPU_SHADER_CREATE_SONAR_NUM_ACCELERATION_STRUCTURES_NUMBER,
                                desc.acceleration_structures);
#endif
        record->shader = SDL_CreateGPUShader(gpu_, &info);
        SDL_DestroyProperties(info.props);
        if (!record->shader)
            return failed(record, "create_shader", desc.debug_name);
        record->stage = desc.stage;
        return reinterpret_cast<Shader*>(record);
    }

    ShaderStage shader_stage(const Shader* shader) const override {
        return reinterpret_cast<const SdlShader*>(shader)->stage;
    }

    ComputePipeline* do_create_compute_pipeline(const ComputePipelineDesc& desc) override {
        SDL_PropertiesID props = name_props(SDL_PROP_GPU_COMPUTEPIPELINE_CREATE_NAME_STRING, desc.debug_name);
#if SONAR_SDL3_SHADERCROSS
        if ((desc.format & caps_.shader_formats) == 0 && caps_.shader_cross && desc.format == shader_spirv) {
            SDL_ShaderCross_SPIRV_Info spirv_info = {};
            spirv_info.bytecode = static_cast<const Uint8*>(desc.code);
            spirv_info.bytecode_size = desc.code_size;
            spirv_info.entrypoint = desc.entry ? desc.entry : "main";
            spirv_info.shader_stage = SDL_SHADERCROSS_SHADERSTAGE_COMPUTE;
            spirv_info.props = props;
            SDL_ShaderCross_ComputePipelineMetadata meta = {};
            meta.num_samplers = desc.samplers;
            meta.num_readonly_storage_textures = desc.storage_textures;
            meta.num_readonly_storage_buffers = desc.storage_buffers;
            meta.num_readwrite_storage_textures = desc.write_storage_textures;
            meta.num_readwrite_storage_buffers = desc.write_storage_buffers;
            meta.num_uniform_buffers = desc.uniform_buffers;
            meta.threadcount_x = desc.threads_x;
            meta.threadcount_y = desc.threads_y;
            meta.threadcount_z = desc.threads_z;
            SDL_GPUComputePipeline* pipeline =
                SDL_ShaderCross_CompileComputePipelineFromSPIRV(gpu_, &spirv_info, &meta, props);
            SDL_DestroyProperties(props);
            if (!pipeline)
                SL_ERROR(log_module, "create_compute_pipeline%s%s: %s", desc.debug_name ? " " : "",
                         desc.debug_name ? desc.debug_name : "", SDL_GetError());
            return reinterpret_cast<ComputePipeline*>(pipeline);
        }
#endif
        SDL_GPUComputePipelineCreateInfo info = {};
        info.code_size = desc.code_size;
        info.code = static_cast<const Uint8*>(desc.code);
        info.entrypoint = desc.entry ? desc.entry : "main";
        info.format = shader_formats_to_sdl(desc.format);
        info.num_samplers = desc.samplers;
        info.num_readonly_storage_textures = desc.storage_textures;
        info.num_readonly_storage_buffers = desc.storage_buffers;
        info.num_readwrite_storage_textures = desc.write_storage_textures;
        info.num_readwrite_storage_buffers = desc.write_storage_buffers;
        info.num_uniform_buffers = desc.uniform_buffers;
        info.threadcount_x = desc.threads_x;
        info.threadcount_y = desc.threads_y;
        info.threadcount_z = desc.threads_z;
        info.props = props;
#if SONAR_SDL3_RAYS
        info.props =
            with_count(info.props, SDL_PROP_GPU_COMPUTEPIPELINE_CREATE_SONAR_NUM_ACCELERATION_STRUCTURES_NUMBER,
                       desc.acceleration_structures);
#endif
        SDL_GPUComputePipeline* pipeline = SDL_CreateGPUComputePipeline(gpu_, &info);
        SDL_DestroyProperties(info.props);
        if (!pipeline)
            SL_ERROR(log_module, "create_compute_pipeline%s%s: %s", desc.debug_name ? " " : "",
                     desc.debug_name ? desc.debug_name : "", SDL_GetError());
        return reinterpret_cast<ComputePipeline*>(pipeline);
    }

    GraphicsPipeline* do_create_pipeline(const GraphicsPipelineDesc& desc) override {
        SDL_GPUVertexBufferDescription buffers[max_vertex_buffers] = {};
        SDL_GPUVertexAttribute attributes[max_vertex_attributes] = {};
        SDL_GPUColorTargetDescription targets[max_color_targets] = {};
        const VertexLayout& layout = desc.vertex_layout;
        for (uint32_t i = 0; i < layout.buffer_count; ++i)
            buffers[i] = {
                i, layout.buffers[i].stride,
                layout.buffers[i].per_instance ? SDL_GPU_VERTEXINPUTRATE_INSTANCE : SDL_GPU_VERTEXINPUTRATE_VERTEX, 0};
        for (uint32_t i = 0; i < layout.attribute_count; ++i) {
            const VertexAttribute& a = layout.attributes[i];
            attributes[i] = {a.location, a.buffer, to_sdl(a.format), a.offset};
        }
        for (uint32_t i = 0; i < desc.color_target_count; ++i) {
            const ColorTarget& t = desc.color_targets[i];
            SDL_GPUColorTargetBlendState& b = targets[i].blend_state;
            targets[i].format = to_sdl(t.format);
            b.src_color_blendfactor = to_sdl(t.src_color);
            b.dst_color_blendfactor = to_sdl(t.dst_color);
            b.color_blend_op = to_sdl(t.color_op);
            b.src_alpha_blendfactor = to_sdl(t.src_alpha);
            b.dst_alpha_blendfactor = to_sdl(t.dst_alpha);
            b.alpha_blend_op = to_sdl(t.alpha_op);
            b.enable_blend = t.blend;
            b.enable_color_write_mask = t.write_mask != 0;
            SDL_GPUColorComponentFlags mask = 0;
            if (t.write_mask & write_r)
                mask |= SDL_GPU_COLORCOMPONENT_R;
            if (t.write_mask & write_g)
                mask |= SDL_GPU_COLORCOMPONENT_G;
            if (t.write_mask & write_b)
                mask |= SDL_GPU_COLORCOMPONENT_B;
            if (t.write_mask & write_a)
                mask |= SDL_GPU_COLORCOMPONENT_A;
            b.color_write_mask = mask;
        }
        SDL_GPUGraphicsPipelineCreateInfo info = {};
        info.vertex_shader = reinterpret_cast<SdlShader*>(desc.vertex)->shader;
        info.fragment_shader = reinterpret_cast<SdlShader*>(desc.fragment)->shader;
        info.vertex_input_state = {buffers, layout.buffer_count, attributes, layout.attribute_count};
        info.primitive_type = same_order<SDL_GPUPrimitiveType>(desc.primitive);
        const RasterizerState& r = desc.rasterizer;
        info.rasterizer_state.fill_mode = same_order<SDL_GPUFillMode>(r.fill);
        info.rasterizer_state.cull_mode = same_order<SDL_GPUCullMode>(r.cull);
        info.rasterizer_state.front_face = same_order<SDL_GPUFrontFace>(r.front_face);
        info.rasterizer_state.enable_depth_bias = r.depth_bias;
        info.rasterizer_state.depth_bias_constant_factor = r.depth_bias_constant;
        info.rasterizer_state.depth_bias_clamp = r.depth_bias_clamp;
        info.rasterizer_state.depth_bias_slope_factor = r.depth_bias_slope;
        info.rasterizer_state.enable_depth_clip = !r.depth_clamp;
        info.multisample_state.sample_count = sample_count(desc.samples);
        const DepthStencilState& ds = desc.depth_stencil;
        info.depth_stencil_state.enable_depth_test = ds.depth_test;
        info.depth_stencil_state.enable_depth_write = ds.depth_write;
        info.depth_stencil_state.compare_op = to_sdl(ds.depth_compare);
        info.depth_stencil_state.enable_stencil_test = ds.stencil_test;
        info.depth_stencil_state.front_stencil_state = to_sdl(ds.front);
        info.depth_stencil_state.back_stencil_state = to_sdl(ds.back);
        info.depth_stencil_state.compare_mask = ds.stencil_read_mask;
        info.depth_stencil_state.write_mask = ds.stencil_write_mask;
        info.target_info.color_target_descriptions = targets;
        info.target_info.num_color_targets = desc.color_target_count;
        info.target_info.has_depth_stencil_target = desc.depth_format != Format::invalid;
        info.target_info.depth_stencil_format = to_sdl(desc.depth_format);
        info.props = name_props(SDL_PROP_GPU_GRAPHICSPIPELINE_CREATE_NAME_STRING, desc.debug_name);
        SDL_GPUGraphicsPipeline* pipeline = SDL_CreateGPUGraphicsPipeline(gpu_, &info);
        SDL_DestroyProperties(info.props);
        if (!pipeline)
            SL_ERROR(log_module, "create_pipeline%s%s: %s", desc.debug_name ? " " : "",
                     desc.debug_name ? desc.debug_name : "", SDL_GetError());
        return reinterpret_cast<GraphicsPipeline*>(pipeline);
    }

    void do_release(Buffer* buffer) override {
        auto* record = reinterpret_cast<SdlBuffer*>(buffer);
        SDL_ReleaseGPUBuffer(gpu_, record->buffer);
        mem_delete(record);
    }
    void do_release(TransferBuffer* transfer) override {
        auto* record = reinterpret_cast<SdlTransfer*>(transfer);
        SDL_ReleaseGPUTransferBuffer(gpu_, record->buffer);
        mem_delete(record);
    }
    void do_release(Texture* texture) override {
        auto* record = reinterpret_cast<SdlTexture*>(texture);
        SDL_ReleaseGPUTexture(gpu_, record->texture);
        mem_delete(record);
    }
    void do_release(Sampler* sampler) override {
        SDL_ReleaseGPUSampler(gpu_, reinterpret_cast<SDL_GPUSampler*>(sampler));
    }
    void do_release(Shader* shader) override {
        auto* record = reinterpret_cast<SdlShader*>(shader);
        SDL_ReleaseGPUShader(gpu_, record->shader);
        mem_delete(record);
    }
    void do_release(GraphicsPipeline* pipeline) override {
        SDL_ReleaseGPUGraphicsPipeline(gpu_, reinterpret_cast<SDL_GPUGraphicsPipeline*>(pipeline));
    }
    void do_release(ComputePipeline* pipeline) override {
        SDL_ReleaseGPUComputePipeline(gpu_, reinterpret_cast<SDL_GPUComputePipeline*>(pipeline));
    }
    void do_release(Fence* fence) override { SDL_ReleaseGPUFence(gpu_, reinterpret_cast<SDL_GPUFence*>(fence)); }

#if SONAR_SDL3_RAYS
    AccelerationStructure* do_create_acceleration_structure(const AccelerationStructureDesc& desc) override {
        SDL_SonarGPUTriangleGeometry geometries[max_acceleration_geometries];
        const uint32_t geometry_count = std::min(desc.geometry_count, max_acceleration_geometries);
        for (uint32_t i = 0; i < geometry_count; ++i)
            geometries[i] = to_sdl(desc.geometries[i]);
        SDL_SonarGPUAccelerationStructureCreateInfo info = {};
        info.type = desc.level == AccelerationLevel::bottom ? SDL_SONAR_GPU_ACCELERATION_STRUCTURE_BOTTOM_LEVEL
                                                            : SDL_SONAR_GPU_ACCELERATION_STRUCTURE_TOP_LEVEL;
        if (desc.flags & accel_allow_refit)
            info.flags |= SDL_SONAR_GPU_ACCELERATION_STRUCTURE_ALLOW_REFIT;
        if (desc.flags & accel_fast_build)
            info.flags |= SDL_SONAR_GPU_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD;
        info.geometries = desc.level == AccelerationLevel::bottom ? geometries : nullptr;
        info.num_geometries = desc.level == AccelerationLevel::bottom ? geometry_count : 0;
        info.max_instances = desc.max_instances;
        SDL_SonarGPUAccelerationStructure* structure = SDL_SonarCreateGPUAccelerationStructure(gpu_, &info);
        if (!structure)
            SL_ERROR(log_module, "create_acceleration_structure%s%s: %s", desc.debug_name ? " " : "",
                     desc.debug_name ? desc.debug_name : "", SDL_GetError());
        return reinterpret_cast<AccelerationStructure*>(structure);
    }

    void do_release(AccelerationStructure* structure) override {
        SDL_SonarReleaseGPUAccelerationStructure(gpu_, to_sdl(structure));
    }

    // Converts the builds in chunks on the stack. Each call of SDL's builds its bottom levels before its top levels,
    // so the builds go in two rounds: every bottom level, then every top level.
    bool do_build_acceleration_structures(CommandBuffer* cmd, const AccelerationBuild* builds,
                                          uint32_t count) override {
        constexpr uint32_t chunk_builds = 32;
        constexpr uint32_t chunk_geometries = 128;
        SDL_SonarGPUAccelerationStructureBuildInfo infos[chunk_builds];
        SDL_SonarGPUTriangleGeometry geometries[chunk_geometries];
        for (const bool tops : {false, true}) {
            uint32_t n = 0;
            uint32_t g = 0;
            auto flush = [&] {
                const bool ok = n == 0 || SDL_SonarBuildGPUAccelerationStructures(sdl(cmd), infos, n);
                if (!ok)
                    SL_ERROR(log_module, "build_acceleration_structures: %s", SDL_GetError());
                n = 0;
                g = 0;
                return ok;
            };
            for (uint32_t b = 0; b < count; ++b) {
                const AccelerationBuild& build = builds[b];
                if ((build.instance_count > 0 || build.geometry_count == 0) != tops)
                    continue;
                if (n == chunk_builds || g + build.geometry_count > chunk_geometries)
                    if (!flush())
                        return false;
                SDL_SonarGPUAccelerationStructureBuildInfo& info = infos[n++];
                info = {};
                info.structure = to_sdl(build.structure);
                info.refit = build.refit;
                info.geometries = geometries + g;
                info.num_geometries = build.geometry_count;
                for (uint32_t i = 0; i < build.geometry_count; ++i)
                    geometries[g++] = to_sdl(build.geometries[i]);
                info.instances = reinterpret_cast<const SDL_SonarGPUAccelerationStructureInstance*>(build.instances);
                info.num_instances = build.instance_count;
            }
            if (!flush())
                return false;
        }
        return true;
    }
#endif
    bool is_swapchain(const Texture* texture) const override {
        return reinterpret_cast<const SdlTexture*>(texture)->swapchain;
    }

    // ---- Checked operations ----

    RenderPass* do_begin_render_pass(CommandBuffer* cmd, const RenderPassDesc& desc) override {
        SDL_GPUColorTargetInfo colors[max_color_targets] = {};
        for (uint32_t i = 0; i < desc.color_count; ++i) {
            const ColorAttachment& a = desc.color[i];
            colors[i].texture = reinterpret_cast<SdlTexture*>(a.texture)->texture;
            colors[i].mip_level = a.mip_level;
            colors[i].layer_or_depth_plane = a.layer;
            colors[i].clear_color = to_sdl(a.clear);
            colors[i].load_op = to_sdl(a.load);
            colors[i].store_op = to_sdl(a.store);
            colors[i].resolve_texture = a.resolve ? reinterpret_cast<SdlTexture*>(a.resolve)->texture : nullptr;
            colors[i].cycle = a.cycle;
            colors[i].cycle_resolve_texture = a.cycle_resolve;
        }
        SDL_GPUDepthStencilTargetInfo depth = {};
        const DepthAttachment& d = desc.depth;
        if (d.texture) {
            depth.texture = reinterpret_cast<SdlTexture*>(d.texture)->texture;
            depth.clear_depth = d.clear_depth;
            depth.load_op = to_sdl(d.load);
            depth.store_op = to_sdl(d.store);
            depth.stencil_load_op = to_sdl(d.stencil_load);
            depth.stencil_store_op = to_sdl(d.stencil_store);
            depth.cycle = d.cycle;
            depth.clear_stencil = d.clear_stencil;
            depth.layer = static_cast<Uint8>(d.layer);
        }
        SDL_GPURenderPass* pass =
            SDL_BeginGPURenderPass(sdl(cmd), colors, desc.color_count, d.texture ? &depth : nullptr);
        if (!pass)
            SL_ERROR(log_module, "begin_render_pass: %s", SDL_GetError());
        return reinterpret_cast<RenderPass*>(pass);
    }

    ComputePass* do_begin_compute_pass(CommandBuffer* cmd, const WriteBufferBinding* buffers, uint32_t count) override {
        SDL_GPUStorageBufferReadWriteBinding bindings[max_compute_write_buffers] = {};
        for (uint32_t i = 0; i < count; ++i) {
            bindings[i].buffer = reinterpret_cast<SdlBuffer*>(buffers[i].buffer)->buffer;
            bindings[i].cycle = buffers[i].cycle;
        }
        SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(sdl(cmd), nullptr, 0, bindings, count);
        if (!pass)
            SL_ERROR(log_module, "begin_compute_pass: %s", SDL_GetError());
        return reinterpret_cast<ComputePass*>(pass);
    }

    void do_blit(CommandBuffer* cmd, const BlitDesc& desc) override {
        SDL_GPUBlitInfo info = {};
        info.source = blit_region(desc.source);
        info.destination = blit_region(desc.destination);
        info.load_op = to_sdl(desc.load);
        info.clear_color = to_sdl(desc.clear);
        info.flip_mode = SDL_FLIP_NONE;
        info.filter = to_sdl(desc.filter);
        info.cycle = desc.cycle;
        SDL_BlitGPUTexture(sdl(cmd), &info);
    }

    void do_upload(CopyPass* pass, const TextureTransfer& source, const TextureRegion& destination,
                   bool cycle) override {
        const SDL_GPUTextureTransferInfo from = to_sdl(source);
        const SDL_GPUTextureRegion to = to_sdl(destination);
        SDL_UploadToGPUTexture(sdl(pass), &from, &to, cycle);
    }
    void do_upload(CopyPass* pass, TransferBuffer* source, uint32_t source_offset, const BufferRegion& destination,
                   bool cycle) override {
        const SDL_GPUTransferBufferLocation from = {reinterpret_cast<SdlTransfer*>(source)->buffer, source_offset};
        const SDL_GPUBufferRegion to = to_sdl(destination);
        SDL_UploadToGPUBuffer(sdl(pass), &from, &to, cycle);
    }
    void do_copy(CopyPass* pass, const TextureRegion& source, const TextureLocation& destination, bool cycle) override {
        const SDL_GPUTextureLocation from = {reinterpret_cast<SdlTexture*>(source.texture)->texture,
                                             source.mip_level,
                                             source.layer,
                                             source.x,
                                             source.y,
                                             source.z};
        const SDL_GPUTextureLocation to = {reinterpret_cast<SdlTexture*>(destination.texture)->texture,
                                           destination.mip_level,
                                           destination.layer,
                                           destination.x,
                                           destination.y,
                                           destination.z};
        SDL_CopyGPUTextureToTexture(sdl(pass), &from, &to, source.width, source.height, source.depth, cycle);
    }
    void do_copy(CopyPass* pass, const BufferRegion& source, Buffer* destination, uint32_t destination_offset,
                 bool cycle) override {
        const SDL_GPUBufferLocation from = {reinterpret_cast<SdlBuffer*>(source.buffer)->buffer, source.offset};
        const SDL_GPUBufferLocation to = {reinterpret_cast<SdlBuffer*>(destination)->buffer, destination_offset};
        SDL_CopyGPUBufferToBuffer(sdl(pass), &from, &to, source.size, cycle);
    }
    void do_download(CopyPass* pass, const TextureRegion& source, const TextureTransfer& destination) override {
        const SDL_GPUTextureRegion from = to_sdl(source);
        const SDL_GPUTextureTransferInfo to = to_sdl(destination);
        SDL_DownloadFromGPUTexture(sdl(pass), &from, &to);
    }
    void do_download(CopyPass* pass, const BufferRegion& source, TransferBuffer* destination,
                     uint32_t destination_offset) override {
        const SDL_GPUBufferRegion from = to_sdl(source);
        const SDL_GPUTransferBufferLocation to = {reinterpret_cast<SdlTransfer*>(destination)->buffer,
                                                  destination_offset};
        SDL_DownloadFromGPUBuffer(sdl(pass), &from, &to);
    }

  private:
    struct Window {
        SDL_Window* window = nullptr; // null: a free slot
        uint32_t modes = 0;
        SDL_GPUSwapchainComposition composition = SDL_GPU_SWAPCHAINCOMPOSITION_SDR;
        SDL_GPUPresentMode present = SDL_GPU_PRESENTMODE_VSYNC;
        HdrMode hdr = HdrMode::none;
        bool supports_hdr_ext = false;
        bool supports_hdr10 = false;
        SdlTexture image = {}; // the image acquired last
        uint32_t failures = 0; // swapchain calls failed in a row, ended by an acquire
    };

    static SDL_GPUCommandBuffer* sdl(CommandBuffer* cmd) { return reinterpret_cast<SDL_GPUCommandBuffer*>(cmd); }
    static SDL_GPURenderPass* sdl(RenderPass* pass) { return reinterpret_cast<SDL_GPURenderPass*>(pass); }
    static SDL_GPUCopyPass* sdl(CopyPass* pass) { return reinterpret_cast<SDL_GPUCopyPass*>(pass); }
    static SDL_GPUComputePass* sdl(ComputePass* pass) { return reinterpret_cast<SDL_GPUComputePass*>(pass); }

    Window* find(const SDL_Window* window) {
        for (Window& w : windows_)
            if (w.window == window)
                return &w;
        return nullptr;
    }
    const Window* find(const SDL_Window* window) const { return const_cast<SdlDevice*>(this)->find(window); }

    // Frees the record of an object SDL refused to create.
    template <class T>
    static std::nullptr_t failed(T* record, const char* call, const char* debug_name) {
        SL_ERROR(log_module, "%s%s%s: %s", call, debug_name ? " " : "", debug_name ? debug_name : "", SDL_GetError());
        mem_delete(record);
        return nullptr;
    }

    // Calls of any thread failed in a row, ended by a submit.
    void device_failed(const char* call) {
        log_failure(device_failures_.fetch_add(1, std::memory_order_relaxed), call);
    }
    void device_succeeded() {
        if (device_failures_.load(std::memory_order_relaxed))
            log_streak_end(device_failures_.exchange(0, std::memory_order_relaxed));
    }

    SDL_GPUDevice* gpu_;
    Window windows_[max_windows];
    std::atomic<uint32_t> device_failures_{0};
#if SONAR_SDL3_SHADERCROSS
    bool shader_cross_inited_ = false;
#endif
};

} // namespace

sl_result create_sdlgpu_device(const DeviceDesc& desc, Device** out) {
    *out = nullptr;
    const uint32_t formats = desc.shader_formats ? desc.shader_formats : shader_all;
    if (!acquire_video())
        return SL_ERROR_UNSUPPORTED;
    const SDL_PropertiesID props = SDL_CreateProperties();
    if (!props) {
        release_video();
        return SL_ERROR_OUT_OF_MEMORY;
    }
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SHADERS_SPIRV_BOOLEAN, formats & shader_spirv);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SHADERS_DXIL_BOOLEAN, formats & shader_dxil);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SHADERS_MSL_BOOLEAN, formats & shader_msl);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_DEBUGMODE_BOOLEAN, desc.debug);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_PREFERLOWPOWER_BOOLEAN, desc.prefer_low_power);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_VERBOSE_BOOLEAN, false);
    if (desc.driver && *desc.driver)
        SDL_SetStringProperty(props, SDL_PROP_GPU_DEVICE_CREATE_NAME_STRING, desc.driver);
#if SONAR_SDL3_RAYS
    // Only when asked: a device without rays is SDL's own, untouched.
    if (desc.rays)
        SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SONAR_RAYS_BOOLEAN, true);
#endif
#if SONAR_SDL3_PIPELINE_CACHE
    // Only when asked, as the rays. The data is read while the device is made, and checked against it by SDL.
    if (desc.pipeline_cache) {
        SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SONAR_PIPELINE_CACHE_BOOLEAN, true);
        if (desc.pipeline_cache_data && desc.pipeline_cache_size) {
            SDL_SetPointerProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SONAR_PIPELINE_CACHE_DATA_POINTER,
                                   const_cast<void*>(desc.pipeline_cache_data));
            SDL_SetNumberProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SONAR_PIPELINE_CACHE_SIZE_NUMBER,
                                  static_cast<Sint64>(desc.pipeline_cache_size));
            if (desc.pipeline_cache_id)
                SDL_SetNumberProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SONAR_PIPELINE_CACHE_DRIVER_VERSION_NUMBER,
                                      desc.pipeline_cache_id->driver_version);
        }
    }
#endif
    SDL_GPUDevice* gpu = SDL_CreateGPUDeviceWithProperties(props);
    SDL_DestroyProperties(props);
    if (!gpu) {
        SL_ERROR(log_module, "no SDL_GPU device: %s", SDL_GetError());
        release_video();
        return SL_ERROR_UNSUPPORTED;
    }
    auto* device = mem_new<SdlDevice>(gpu);
    if (!device) {
        SDL_DestroyGPUDevice(gpu);
        release_video();
        return SL_ERROR_OUT_OF_MEMORY;
    }
    device->init_caps(formats);
    prime_compiler(gpu);
    SL_INFO(log_module, "SDL_GPU on %s: %s", device->caps().driver, device->caps().device_name);
    *out = device;
    return SL_OK;
}

} // namespace sonar::gpu

// SPDX-License-Identifier: GPL-3.0-or-later
// Backup GPU backend on OpenGL 3.3 Core / OpenGL ES 3.0 over SDL3.
//
// Purpose. Gives sonarlib a portable fallback renderer for systems without Vulkan, Direct3D 12 or Metal (and makes
// targeting older consoles/drivers straightforward). Implements sonar::gpu::Device with zero external GL loader
// dependencies by resolving every GL 3.3 / GLES 3.0 entry point dynamically through SDL_GL_GetProcAddress.
//
// Coordinate convention. Built-in GLSL 330 / ESSL 300 vertex shaders already remap clip Z from [0, w] to GL's [-w, w].
// To match Vulkan/Metal/D3D12's top-left texture & FBO origin without extensions, vertex shaders are wrapped with a
// `sl_y_flip` uniform (-1.0 for offscreen FBO targets, +1.0 for default window framebuffer 0) and winding is inverted
// when rendering to an FBO. That keeps row 0 at the top for uploads, renders, sampling, gl_FragCoord and readbacks.
#include "backend.hpp"

#include <sonar/log.h>
#include <sonar/base/memory.hpp>
#include <sonar/base/vector.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <SDL3/SDL.h>
#ifdef GL_GLEXT_PROTOTYPES
#undef GL_GLEXT_PROTOTYPES
#endif
#include <SDL3/SDL_opengl.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace sonar::gpu {
namespace {

constexpr const char* log_module = "gpu";
constexpr uint32_t max_gl_storage_buffers = 8;

#ifndef GL_COMPRESSED_RGBA_S3TC_DXT1_EXT
#define GL_COMPRESSED_RGBA_S3TC_DXT1_EXT 0x83F1
#define GL_COMPRESSED_RGBA_S3TC_DXT3_EXT 0x83F2
#define GL_COMPRESSED_RGBA_S3TC_DXT5_EXT 0x83F3
#endif
#ifndef GL_COMPRESSED_RGBA_BPTC_UNORM
#define GL_COMPRESSED_RGBA_BPTC_UNORM 0x8E8C
#endif
#ifndef GL_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
#define GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT 0x84FF
#endif
#ifndef GL_SRGB8_ALPHA8
#define GL_SRGB8_ALPHA8 0x8C43
#endif
#ifndef GL_SHADER_STORAGE_BUFFER
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#endif
#ifndef GL_PROGRAM_POINT_SIZE
#define GL_PROGRAM_POINT_SIZE 0x8642
#endif
#ifndef GL_DRAW_INDIRECT_BUFFER
#define GL_DRAW_INDIRECT_BUFFER 0x8F3F
#endif
#ifndef GL_COMPUTE_SHADER
#define GL_COMPUTE_SHADER 0x91B9
#endif
#ifndef GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT
#define GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT 0x00000001
#define GL_ELEMENT_ARRAY_BARRIER_BIT 0x00000002
#define GL_COMMAND_BARRIER_BIT 0x00000040
#define GL_BUFFER_UPDATE_BARRIER_BIT 0x00000200
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000
#endif
#ifndef GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT
#define GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT 0x8A34
#endif
#ifndef GL_TIME_ELAPSED
#define GL_TIME_ELAPSED 0x88BF
#endif
#ifndef GL_QUERY_RESULT
#define GL_QUERY_RESULT 0x8866
#define GL_QUERY_RESULT_AVAILABLE 0x8867
#endif
#ifndef GL_MAJOR_VERSION
#define GL_MAJOR_VERSION 0x821B
#define GL_MINOR_VERSION 0x821C
#endif

constexpr uint32_t max_gl_compute_read_buffers = 4;
constexpr uint32_t max_gl_compute_write_buffers = 4;
constexpr uint32_t gl_fbo_cache_size = 128;
constexpr uint32_t gl_timer_ring_size = 8;

// ---- Dynamic GL 3.3 / GLES 3.0 procedure table ----------------------------------------------------------------------

struct GlProcs {
    using PfnGetError = GLenum(APIENTRY*)();
    using PfnGetString = const GLubyte*(APIENTRY*)(GLenum);
    using PfnGetStringi = const GLubyte*(APIENTRY*)(GLenum, GLuint);
    using PfnGetIntegerv = void(APIENTRY*)(GLenum, GLint*);
    using PfnGetFloatv = void(APIENTRY*)(GLenum, GLfloat*);
    using PfnEnable = void(APIENTRY*)(GLenum);
    using PfnDisable = void(APIENTRY*)(GLenum);
    using PfnViewport = void(APIENTRY*)(GLint, GLint, GLsizei, GLsizei);
    using PfnViewportIndexedf = void(APIENTRY*)(GLuint, GLfloat, GLfloat, GLfloat, GLfloat);
    using PfnDepthRange = void(APIENTRY*)(GLdouble, GLdouble);
    using PfnDepthRangef = void(APIENTRY*)(GLfloat, GLfloat);
    using PfnScissor = void(APIENTRY*)(GLint, GLint, GLsizei, GLsizei);
    using PfnCullFace = void(APIENTRY*)(GLenum);
    using PfnFrontFace = void(APIENTRY*)(GLenum);
    using PfnPolygonMode = void(APIENTRY*)(GLenum, GLenum);
    using PfnPolygonOffset = void(APIENTRY*)(GLfloat, GLfloat);
    using PfnDepthMask = void(APIENTRY*)(GLboolean);
    using PfnDepthFunc = void(APIENTRY*)(GLenum);
    using PfnStencilFuncSeparate = void(APIENTRY*)(GLenum, GLenum, GLint, GLuint);
    using PfnStencilOpSeparate = void(APIENTRY*)(GLenum, GLenum, GLenum, GLenum);
    using PfnStencilMaskSeparate = void(APIENTRY*)(GLenum, GLuint);
    using PfnColorMaski = void(APIENTRY*)(GLuint, GLboolean, GLboolean, GLboolean, GLboolean);
    using PfnColorMask = void(APIENTRY*)(GLboolean, GLboolean, GLboolean, GLboolean);
    using PfnEnablei = void(APIENTRY*)(GLenum, GLuint);
    using PfnDisablei = void(APIENTRY*)(GLenum, GLuint);
    using PfnBlendFuncSeparate = void(APIENTRY*)(GLenum, GLenum, GLenum, GLenum);
    using PfnBlendFuncSeparatei = void(APIENTRY*)(GLuint, GLenum, GLenum, GLenum, GLenum);
    using PfnBlendEquationSeparate = void(APIENTRY*)(GLenum, GLenum);
    using PfnBlendEquationSeparatei = void(APIENTRY*)(GLuint, GLenum, GLenum);
    using PfnBlendColor = void(APIENTRY*)(GLfloat, GLfloat, GLfloat, GLfloat);
    using PfnClearBufferfv = void(APIENTRY*)(GLenum, GLint, const GLfloat*);
    using PfnClearBufferfi = void(APIENTRY*)(GLenum, GLint, GLfloat, GLint);
    using PfnClearColor = void(APIENTRY*)(GLfloat, GLfloat, GLfloat, GLfloat);
    using PfnClearDepthf = void(APIENTRY*)(GLfloat);
    using PfnClearDepth = void(APIENTRY*)(GLdouble);
    using PfnClearStencil = void(APIENTRY*)(GLint);
    using PfnClear = void(APIENTRY*)(GLbitfield);
    using PfnFlush = void(APIENTRY*)();
    using PfnFinish = void(APIENTRY*)();
    using PfnPixelStorei = void(APIENTRY*)(GLenum, GLint);
    using PfnReadBuffer = void(APIENTRY*)(GLenum);
    using PfnReadPixels = void(APIENTRY*)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*);
    using PfnDrawBuffers = void(APIENTRY*)(GLsizei, const GLenum*);

    // Buffers & VAOs.
    using PfnGenBuffers = void(APIENTRY*)(GLsizei, GLuint*);
    using PfnDeleteBuffers = void(APIENTRY*)(GLsizei, const GLuint*);
    using PfnBindBuffer = void(APIENTRY*)(GLenum, GLuint);
    using PfnBindBufferBase = void(APIENTRY*)(GLenum, GLuint, GLuint);
    using PfnBindBufferRange = void(APIENTRY*)(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr);
    using PfnBufferData = void(APIENTRY*)(GLenum, GLsizeiptr, const void*, GLenum);
    using PfnBufferSubData = void(APIENTRY*)(GLenum, GLintptr, GLsizeiptr, const void*);
    using PfnCopyBufferSubData = void(APIENTRY*)(GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr);
    using PfnMapBufferRange = void*(APIENTRY*)(GLenum, GLintptr, GLsizeiptr, GLbitfield);
    using PfnUnmapBuffer = GLboolean(APIENTRY*)(GLenum);
    using PfnGenVertexArrays = void(APIENTRY*)(GLsizei, GLuint*);
    using PfnDeleteVertexArrays = void(APIENTRY*)(GLsizei, const GLuint*);
    using PfnBindVertexArray = void(APIENTRY*)(GLuint);
    using PfnEnableVertexAttribArray = void(APIENTRY*)(GLuint);
    using PfnDisableVertexAttribArray = void(APIENTRY*)(GLuint);
    using PfnVertexAttribPointer = void(APIENTRY*)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void*);
    using PfnVertexAttribIPointer = void(APIENTRY*)(GLuint, GLint, GLenum, GLsizei, const void*);
    using PfnVertexAttribDivisor = void(APIENTRY*)(GLuint, GLuint);

    // Textures, renderbuffers, FBOs, samplers.
    using PfnGenTextures = void(APIENTRY*)(GLsizei, GLuint*);
    using PfnDeleteTextures = void(APIENTRY*)(GLsizei, const GLuint*);
    using PfnActiveTexture = void(APIENTRY*)(GLenum);
    using PfnBindTexture = void(APIENTRY*)(GLenum, GLuint);
    using PfnTexImage2D = void(APIENTRY*)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*);
    using PfnTexSubImage2D = void(APIENTRY*)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum,
                                             const void*);
    using PfnTexImage3D = void(APIENTRY*)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum,
                                          const void*);
    using PfnTexSubImage3D = void(APIENTRY*)(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum,
                                             GLenum, const void*);
    using PfnCompressedTexImage2D = void(APIENTRY*)(GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei,
                                                    const void*);
    using PfnCompressedTexSubImage2D = void(APIENTRY*)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei,
                                                       const void*);
    using PfnTexImage2DMultisample = void(APIENTRY*)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
    using PfnTexParameteri = void(APIENTRY*)(GLenum, GLenum, GLint);
    using PfnGenRenderbuffers = void(APIENTRY*)(GLsizei, GLuint*);
    using PfnDeleteRenderbuffers = void(APIENTRY*)(GLsizei, const GLuint*);
    using PfnBindRenderbuffer = void(APIENTRY*)(GLenum, GLuint);
    using PfnRenderbufferStorageMultisample = void(APIENTRY*)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
    using PfnGenFramebuffers = void(APIENTRY*)(GLsizei, GLuint*);
    using PfnDeleteFramebuffers = void(APIENTRY*)(GLsizei, const GLuint*);
    using PfnBindFramebuffer = void(APIENTRY*)(GLenum, GLuint);
    using PfnFramebufferTexture2D = void(APIENTRY*)(GLenum, GLenum, GLenum, GLuint, GLint);
    using PfnFramebufferTextureLayer = void(APIENTRY*)(GLenum, GLenum, GLuint, GLint, GLint);
    using PfnFramebufferRenderbuffer = void(APIENTRY*)(GLenum, GLenum, GLenum, GLuint);
    using PfnCheckFramebufferStatus = GLenum(APIENTRY*)(GLenum);
    using PfnBlitFramebuffer = void(APIENTRY*)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield,
                                               GLenum);
    using PfnGenSamplers = void(APIENTRY*)(GLsizei, GLuint*);
    using PfnDeleteSamplers = void(APIENTRY*)(GLsizei, const GLuint*);
    using PfnBindSampler = void(APIENTRY*)(GLuint, GLuint);
    using PfnSamplerParameteri = void(APIENTRY*)(GLuint, GLenum, GLint);
    using PfnSamplerParameterf = void(APIENTRY*)(GLuint, GLenum, GLfloat);

    // Shaders, programs, drawing, sync.
    using PfnCreateShader = GLuint(APIENTRY*)(GLenum);
    using PfnDeleteShader = void(APIENTRY*)(GLuint);
    using PfnShaderSource = void(APIENTRY*)(GLuint, GLsizei, const GLchar* const*, const GLint*);
    using PfnCompileShader = void(APIENTRY*)(GLuint);
    using PfnGetShaderiv = void(APIENTRY*)(GLuint, GLenum, GLint*);
    using PfnGetShaderInfoLog = void(APIENTRY*)(GLuint, GLsizei, GLsizei*, GLchar*);
    using PfnCreateProgram = GLuint(APIENTRY*)();
    using PfnDeleteProgram = void(APIENTRY*)(GLuint);
    using PfnAttachShader = void(APIENTRY*)(GLuint, GLuint);
    using PfnLinkProgram = void(APIENTRY*)(GLuint);
    using PfnGetProgramiv = void(APIENTRY*)(GLuint, GLenum, GLint*);
    using PfnGetProgramInfoLog = void(APIENTRY*)(GLuint, GLsizei, GLsizei*, GLchar*);
    using PfnUseProgram = void(APIENTRY*)(GLuint);
    using PfnGetUniformLocation = GLint(APIENTRY*)(GLuint, const GLchar*);
    using PfnUniform1i = void(APIENTRY*)(GLint, GLint);
    using PfnUniform1f = void(APIENTRY*)(GLint, GLfloat);
    using PfnGetUniformBlockIndex = GLuint(APIENTRY*)(GLuint, const GLchar*);
    using PfnUniformBlockBinding = void(APIENTRY*)(GLuint, GLuint, GLuint);
    using PfnDrawArraysInstanced = void(APIENTRY*)(GLenum, GLint, GLsizei, GLsizei);
    using PfnDrawArraysInstancedBaseInstance = void(APIENTRY*)(GLenum, GLint, GLsizei, GLsizei, GLuint);
    using PfnDrawElementsInstanced = void(APIENTRY*)(GLenum, GLsizei, GLenum, const void*, GLsizei);
    using PfnDrawElementsInstancedBaseVertex = void(APIENTRY*)(GLenum, GLsizei, GLenum, const void*, GLsizei, GLint);
    using PfnDrawElementsInstancedBaseVertexBaseInstance = void(APIENTRY*)(GLenum, GLsizei, GLenum, const void*,
                                                                           GLsizei, GLint, GLuint);
    using PfnDrawArraysIndirect = void(APIENTRY*)(GLenum, const void*);
    using PfnDrawElementsIndirect = void(APIENTRY*)(GLenum, GLenum, const void*);
    using PfnMultiDrawArraysIndirect = void(APIENTRY*)(GLenum, const void*, GLsizei, GLsizei);
    using PfnMultiDrawElementsIndirect = void(APIENTRY*)(GLenum, GLenum, const void*, GLsizei, GLsizei);
    using PfnDispatchCompute = void(APIENTRY*)(GLuint, GLuint, GLuint);
    using PfnMemoryBarrier = void(APIENTRY*)(GLbitfield);
    using PfnGenQueries = void(APIENTRY*)(GLsizei, GLuint*);
    using PfnDeleteQueries = void(APIENTRY*)(GLsizei, const GLuint*);
    using PfnBeginQuery = void(APIENTRY*)(GLenum, GLuint);
    using PfnEndQuery = void(APIENTRY*)(GLenum);
    using PfnGetQueryObjectiv = void(APIENTRY*)(GLuint, GLenum, GLint*);
    using PfnGetQueryObjectui64v = void(APIENTRY*)(GLuint, GLenum, GLuint64*);
    using PfnFenceSync = GLsync(APIENTRY*)(GLenum, GLbitfield);
    using PfnDeleteSync = void(APIENTRY*)(GLsync);
    using PfnClientWaitSync = GLenum(APIENTRY*)(GLsync, GLbitfield, GLuint64);
    using PfnWaitSync = void(APIENTRY*)(GLsync, GLbitfield, GLuint64);
    using PfnGetSynciv = void(APIENTRY*)(GLsync, GLenum, GLsizei, GLsizei*, GLint*);
    using PfnCopyImageSubData = void(APIENTRY*)(GLuint, GLenum, GLint, GLint, GLint, GLint, GLuint, GLenum, GLint,
                                                GLint, GLint, GLint, GLsizei, GLsizei, GLsizei);
    using PfnBindTextureUnit = void(APIENTRY*)(GLuint, GLuint);
    using PfnBindVertexBuffer = void(APIENTRY*)(GLuint, GLuint, GLintptr, GLsizei);
    using PfnVertexAttribFormat = void(APIENTRY*)(GLuint, GLint, GLenum, GLboolean, GLuint);
    using PfnVertexAttribIFormat = void(APIENTRY*)(GLuint, GLint, GLenum, GLuint);
    using PfnVertexAttribBinding = void(APIENTRY*)(GLuint, GLuint);
    using PfnVertexBindingDivisor = void(APIENTRY*)(GLuint, GLuint);

    PfnGetError getError = nullptr;
    PfnGetString getString = nullptr;
    PfnGetStringi getStringi = nullptr;
    PfnGetIntegerv getIntegerv = nullptr;
    PfnGetFloatv getFloatv = nullptr;
    PfnEnable enable = nullptr;
    PfnDisable disable = nullptr;
    PfnViewport viewport = nullptr;
    PfnViewportIndexedf viewportIndexedf = nullptr;
    PfnDepthRange depthRange = nullptr;
    PfnDepthRangef depthRangef = nullptr;
    PfnScissor scissor = nullptr;
    PfnCullFace cullFace = nullptr;
    PfnFrontFace frontFace = nullptr;
    PfnPolygonMode polygonMode = nullptr;
    PfnPolygonOffset polygonOffset = nullptr;
    PfnDepthMask depthMask = nullptr;
    PfnDepthFunc depthFunc = nullptr;
    PfnStencilFuncSeparate stencilFuncSeparate = nullptr;
    PfnStencilOpSeparate stencilOpSeparate = nullptr;
    PfnStencilMaskSeparate stencilMaskSeparate = nullptr;
    PfnColorMaski colorMaski = nullptr;
    PfnColorMask colorMask = nullptr;
    PfnEnablei enablei = nullptr;
    PfnDisablei disablei = nullptr;
    PfnBlendFuncSeparate blendFuncSeparate = nullptr;
    PfnBlendFuncSeparatei blendFuncSeparatei = nullptr;
    PfnBlendEquationSeparate blendEquationSeparate = nullptr;
    PfnBlendEquationSeparatei blendEquationSeparatei = nullptr;
    PfnBlendColor blendColor = nullptr;
    PfnClearBufferfv clearBufferfv = nullptr;
    PfnClearBufferfi clearBufferfi = nullptr;
    PfnClearColor clearColor = nullptr;
    PfnClearDepthf clearDepthf = nullptr;
    PfnClearDepth clearDepth = nullptr;
    PfnClearStencil clearStencil = nullptr;
    PfnClear clear = nullptr;
    PfnFlush flush = nullptr;
    PfnFinish finish = nullptr;
    PfnPixelStorei pixelStorei = nullptr;
    PfnReadBuffer readBuffer = nullptr;
    PfnReadPixels readPixels = nullptr;
    PfnDrawBuffers drawBuffers = nullptr;

    PfnGenBuffers genBuffers = nullptr;
    PfnDeleteBuffers deleteBuffers = nullptr;
    PfnBindBuffer bindBuffer = nullptr;
    PfnBindBufferBase bindBufferBase = nullptr;
    PfnBindBufferRange bindBufferRange = nullptr;
    PfnBufferData bufferData = nullptr;
    PfnBufferSubData bufferSubData = nullptr;
    PfnCopyBufferSubData copyBufferSubData = nullptr;
    PfnMapBufferRange mapBufferRange = nullptr;
    PfnUnmapBuffer unmapBuffer = nullptr;
    PfnGenVertexArrays genVertexArrays = nullptr;
    PfnDeleteVertexArrays deleteVertexArrays = nullptr;
    PfnBindVertexArray bindVertexArray = nullptr;
    PfnEnableVertexAttribArray enableVertexAttribArray = nullptr;
    PfnDisableVertexAttribArray disableVertexAttribArray = nullptr;
    PfnVertexAttribPointer vertexAttribPointer = nullptr;
    PfnVertexAttribIPointer vertexAttribIPointer = nullptr;
    PfnVertexAttribDivisor vertexAttribDivisor = nullptr;

    PfnGenTextures genTextures = nullptr;
    PfnDeleteTextures deleteTextures = nullptr;
    PfnActiveTexture activeTexture = nullptr;
    PfnBindTexture bindTexture = nullptr;
    PfnTexImage2D texImage2D = nullptr;
    PfnTexSubImage2D texSubImage2D = nullptr;
    PfnTexImage3D texImage3D = nullptr;
    PfnTexSubImage3D texSubImage3D = nullptr;
    PfnCompressedTexImage2D compressedTexImage2D = nullptr;
    PfnCompressedTexSubImage2D compressedTexSubImage2D = nullptr;
    PfnTexImage2DMultisample texImage2DMultisample = nullptr;
    PfnTexParameteri texParameteri = nullptr;
    PfnGenRenderbuffers genRenderbuffers = nullptr;
    PfnDeleteRenderbuffers deleteRenderbuffers = nullptr;
    PfnBindRenderbuffer bindRenderbuffer = nullptr;
    PfnRenderbufferStorageMultisample renderbufferStorageMultisample = nullptr;
    PfnGenFramebuffers genFramebuffers = nullptr;
    PfnDeleteFramebuffers deleteFramebuffers = nullptr;
    PfnBindFramebuffer bindFramebuffer = nullptr;
    PfnFramebufferTexture2D framebufferTexture2D = nullptr;
    PfnFramebufferTextureLayer framebufferTextureLayer = nullptr;
    PfnFramebufferRenderbuffer framebufferRenderbuffer = nullptr;
    PfnCheckFramebufferStatus checkFramebufferStatus = nullptr;
    PfnBlitFramebuffer blitFramebuffer = nullptr;
    PfnGenSamplers genSamplers = nullptr;
    PfnDeleteSamplers deleteSamplers = nullptr;
    PfnBindSampler bindSampler = nullptr;
    PfnSamplerParameteri samplerParameteri = nullptr;
    PfnSamplerParameterf samplerParameterf = nullptr;

    PfnCreateShader createShader = nullptr;
    PfnDeleteShader deleteShader = nullptr;
    PfnShaderSource shaderSource = nullptr;
    PfnCompileShader compileShader = nullptr;
    PfnGetShaderiv getShaderiv = nullptr;
    PfnGetShaderInfoLog getShaderInfoLog = nullptr;
    PfnCreateProgram createProgram = nullptr;
    PfnDeleteProgram deleteProgram = nullptr;
    PfnAttachShader attachShader = nullptr;
    PfnLinkProgram linkProgram = nullptr;
    PfnGetProgramiv getProgramiv = nullptr;
    PfnGetProgramInfoLog getProgramInfoLog = nullptr;
    PfnUseProgram useProgram = nullptr;
    PfnGetUniformLocation getUniformLocation = nullptr;
    PfnUniform1i uniform1i = nullptr;
    PfnUniform1f uniform1f = nullptr;
    PfnGetUniformBlockIndex getUniformBlockIndex = nullptr;
    PfnUniformBlockBinding uniformBlockBinding = nullptr;
    PfnDrawArraysInstanced drawArraysInstanced = nullptr;
    PfnDrawArraysInstancedBaseInstance drawArraysInstancedBaseInstance = nullptr;
    PfnDrawElementsInstanced drawElementsInstanced = nullptr;
    PfnDrawElementsInstancedBaseVertex drawElementsInstancedBaseVertex = nullptr;
    PfnDrawElementsInstancedBaseVertexBaseInstance drawElementsInstancedBaseVertexBaseInstance = nullptr;
    PfnDrawArraysIndirect drawArraysIndirect = nullptr;
    PfnDrawElementsIndirect drawElementsIndirect = nullptr;
    PfnMultiDrawArraysIndirect multiDrawArraysIndirect = nullptr;
    PfnMultiDrawElementsIndirect multiDrawElementsIndirect = nullptr;
    PfnDispatchCompute dispatchCompute = nullptr;
    PfnMemoryBarrier memoryBarrier = nullptr;
    PfnGenQueries genQueries = nullptr;
    PfnDeleteQueries deleteQueries = nullptr;
    PfnBeginQuery beginQuery = nullptr;
    PfnEndQuery endQuery = nullptr;
    PfnGetQueryObjectiv getQueryObjectiv = nullptr;
    PfnGetQueryObjectui64v getQueryObjectui64v = nullptr;
    PfnFenceSync fenceSync = nullptr;
    PfnDeleteSync deleteSync = nullptr;
    PfnClientWaitSync clientWaitSync = nullptr;
    PfnWaitSync waitSync = nullptr;
    PfnGetSynciv getSynciv = nullptr;
    PfnCopyImageSubData copyImageSubData = nullptr;
    PfnBindTextureUnit bindTextureUnit = nullptr;
    PfnBindVertexBuffer bindVertexBuffer = nullptr;
    PfnVertexAttribFormat vertexAttribFormat = nullptr;
    PfnVertexAttribIFormat vertexAttribIFormat = nullptr;
    PfnVertexAttribBinding vertexAttribBinding = nullptr;
    PfnVertexBindingDivisor vertexBindingDivisor = nullptr;

    template <class Fn>
    static bool load_req(Fn& dst, const char* name) {
        dst = reinterpret_cast<Fn>(SDL_GL_GetProcAddress(name));
        if (!dst) {
            SL_ERROR(log_module, "gl: missing required entry point %s", name);
            return false;
        }
        return true;
    }

    template <class Fn>
    static void load_opt(Fn& dst, const char* name) {
        dst = reinterpret_cast<Fn>(SDL_GL_GetProcAddress(name));
    }

    bool load() {
        bool ok = true;
        ok = load_req(getError, "glGetError") && ok;
        ok = load_req(getString, "glGetString") && ok;
        ok = load_req(getStringi, "glGetStringi") && ok;
        ok = load_req(getIntegerv, "glGetIntegerv") && ok;
        ok = load_req(getFloatv, "glGetFloatv") && ok;
        ok = load_req(enable, "glEnable") && ok;
        ok = load_req(disable, "glDisable") && ok;
        ok = load_req(viewport, "glViewport") && ok;
        load_opt(viewportIndexedf, "glViewportIndexedf");
        load_opt(depthRange, "glDepthRange");
        load_opt(depthRangef, "glDepthRangef");
        ok = load_req(scissor, "glScissor") && ok;
        ok = load_req(cullFace, "glCullFace") && ok;
        ok = load_req(frontFace, "glFrontFace") && ok;
        load_opt(polygonMode, "glPolygonMode");
        ok = load_req(polygonOffset, "glPolygonOffset") && ok;
        ok = load_req(depthMask, "glDepthMask") && ok;
        ok = load_req(depthFunc, "glDepthFunc") && ok;
        ok = load_req(stencilFuncSeparate, "glStencilFuncSeparate") && ok;
        ok = load_req(stencilOpSeparate, "glStencilOpSeparate") && ok;
        ok = load_req(stencilMaskSeparate, "glStencilMaskSeparate") && ok;
        load_opt(colorMaski, "glColorMaski");
        ok = load_req(colorMask, "glColorMask") && ok;
        load_opt(enablei, "glEnablei");
        load_opt(disablei, "glDisablei");
        ok = load_req(blendFuncSeparate, "glBlendFuncSeparate") && ok;
        load_opt(blendFuncSeparatei, "glBlendFuncSeparatei");
        ok = load_req(blendEquationSeparate, "glBlendEquationSeparate") && ok;
        load_opt(blendEquationSeparatei, "glBlendEquationSeparatei");
        ok = load_req(blendColor, "glBlendColor") && ok;
        ok = load_req(clearBufferfv, "glClearBufferfv") && ok;
        ok = load_req(clearBufferfi, "glClearBufferfi") && ok;
        ok = load_req(clearColor, "glClearColor") && ok;
        load_opt(clearDepthf, "glClearDepthf");
        load_opt(clearDepth, "glClearDepth");
        ok = load_req(clearStencil, "glClearStencil") && ok;
        ok = load_req(clear, "glClear") && ok;
        ok = load_req(flush, "glFlush") && ok;
        ok = load_req(finish, "glFinish") && ok;
        ok = load_req(pixelStorei, "glPixelStorei") && ok;
        ok = load_req(readBuffer, "glReadBuffer") && ok;
        ok = load_req(readPixels, "glReadPixels") && ok;
        ok = load_req(drawBuffers, "glDrawBuffers") && ok;

        ok = load_req(genBuffers, "glGenBuffers") && ok;
        ok = load_req(deleteBuffers, "glDeleteBuffers") && ok;
        ok = load_req(bindBuffer, "glBindBuffer") && ok;
        ok = load_req(bindBufferBase, "glBindBufferBase") && ok;
        ok = load_req(bindBufferRange, "glBindBufferRange") && ok;
        ok = load_req(bufferData, "glBufferData") && ok;
        ok = load_req(bufferSubData, "glBufferSubData") && ok;
        ok = load_req(copyBufferSubData, "glCopyBufferSubData") && ok;
        ok = load_req(mapBufferRange, "glMapBufferRange") && ok;
        ok = load_req(unmapBuffer, "glUnmapBuffer") && ok;
        ok = load_req(genVertexArrays, "glGenVertexArrays") && ok;
        ok = load_req(deleteVertexArrays, "glDeleteVertexArrays") && ok;
        ok = load_req(bindVertexArray, "glBindVertexArray") && ok;
        ok = load_req(enableVertexAttribArray, "glEnableVertexAttribArray") && ok;
        ok = load_req(disableVertexAttribArray, "glDisableVertexAttribArray") && ok;
        ok = load_req(vertexAttribPointer, "glVertexAttribPointer") && ok;
        ok = load_req(vertexAttribIPointer, "glVertexAttribIPointer") && ok;
        ok = load_req(vertexAttribDivisor, "glVertexAttribDivisor") && ok;

        ok = load_req(genTextures, "glGenTextures") && ok;
        ok = load_req(deleteTextures, "glDeleteTextures") && ok;
        ok = load_req(activeTexture, "glActiveTexture") && ok;
        ok = load_req(bindTexture, "glBindTexture") && ok;
        ok = load_req(texImage2D, "glTexImage2D") && ok;
        ok = load_req(texSubImage2D, "glTexSubImage2D") && ok;
        ok = load_req(texImage3D, "glTexImage3D") && ok;
        ok = load_req(texSubImage3D, "glTexSubImage3D") && ok;
        ok = load_req(compressedTexImage2D, "glCompressedTexImage2D") && ok;
        ok = load_req(compressedTexSubImage2D, "glCompressedTexSubImage2D") && ok;
        load_opt(texImage2DMultisample, "glTexImage2DMultisample");
        ok = load_req(texParameteri, "glTexParameteri") && ok;
        ok = load_req(genRenderbuffers, "glGenRenderbuffers") && ok;
        ok = load_req(deleteRenderbuffers, "glDeleteRenderbuffers") && ok;
        ok = load_req(bindRenderbuffer, "glBindRenderbuffer") && ok;
        ok = load_req(renderbufferStorageMultisample, "glRenderbufferStorageMultisample") && ok;
        ok = load_req(genFramebuffers, "glGenFramebuffers") && ok;
        ok = load_req(deleteFramebuffers, "glDeleteFramebuffers") && ok;
        ok = load_req(bindFramebuffer, "glBindFramebuffer") && ok;
        ok = load_req(framebufferTexture2D, "glFramebufferTexture2D") && ok;
        ok = load_req(framebufferTextureLayer, "glFramebufferTextureLayer") && ok;
        ok = load_req(framebufferRenderbuffer, "glFramebufferRenderbuffer") && ok;
        ok = load_req(checkFramebufferStatus, "glCheckFramebufferStatus") && ok;
        ok = load_req(blitFramebuffer, "glBlitFramebuffer") && ok;
        ok = load_req(genSamplers, "glGenSamplers") && ok;
        ok = load_req(deleteSamplers, "glDeleteSamplers") && ok;
        ok = load_req(bindSampler, "glBindSampler") && ok;
        ok = load_req(samplerParameteri, "glSamplerParameteri") && ok;
        ok = load_req(samplerParameterf, "glSamplerParameterf") && ok;

        ok = load_req(createShader, "glCreateShader") && ok;
        ok = load_req(deleteShader, "glDeleteShader") && ok;
        ok = load_req(shaderSource, "glShaderSource") && ok;
        ok = load_req(compileShader, "glCompileShader") && ok;
        ok = load_req(getShaderiv, "glGetShaderiv") && ok;
        ok = load_req(getShaderInfoLog, "glGetShaderInfoLog") && ok;
        ok = load_req(createProgram, "glCreateProgram") && ok;
        ok = load_req(deleteProgram, "glDeleteProgram") && ok;
        ok = load_req(attachShader, "glAttachShader") && ok;
        ok = load_req(linkProgram, "glLinkProgram") && ok;
        ok = load_req(getProgramiv, "glGetProgramiv") && ok;
        ok = load_req(getProgramInfoLog, "glGetProgramInfoLog") && ok;
        ok = load_req(useProgram, "glUseProgram") && ok;
        ok = load_req(getUniformLocation, "glGetUniformLocation") && ok;
        ok = load_req(uniform1i, "glUniform1i") && ok;
        ok = load_req(uniform1f, "glUniform1f") && ok;
        ok = load_req(getUniformBlockIndex, "glGetUniformBlockIndex") && ok;
        ok = load_req(uniformBlockBinding, "glUniformBlockBinding") && ok;
        ok = load_req(drawArraysInstanced, "glDrawArraysInstanced") && ok;
        load_opt(drawArraysInstancedBaseInstance, "glDrawArraysInstancedBaseInstance");
        ok = load_req(drawElementsInstanced, "glDrawElementsInstanced") && ok;
        load_opt(drawElementsInstancedBaseVertex, "glDrawElementsInstancedBaseVertex");
        load_opt(drawElementsInstancedBaseVertexBaseInstance, "glDrawElementsInstancedBaseVertexBaseInstance");
        load_opt(drawArraysIndirect, "glDrawArraysIndirect");
        load_opt(drawElementsIndirect, "glDrawElementsIndirect");
        load_opt(multiDrawArraysIndirect, "glMultiDrawArraysIndirect");
        load_opt(multiDrawElementsIndirect, "glMultiDrawElementsIndirect");
        load_opt(dispatchCompute, "glDispatchCompute");
        load_opt(memoryBarrier, "glMemoryBarrier");
        load_opt(genQueries, "glGenQueries");
        load_opt(deleteQueries, "glDeleteQueries");
        load_opt(beginQuery, "glBeginQuery");
        load_opt(endQuery, "glEndQuery");
        load_opt(getQueryObjectiv, "glGetQueryObjectiv");
        load_opt(getQueryObjectui64v, "glGetQueryObjectui64v");
        ok = load_req(fenceSync, "glFenceSync") && ok;
        ok = load_req(deleteSync, "glDeleteSync") && ok;
        ok = load_req(clientWaitSync, "glClientWaitSync") && ok;
        ok = load_req(waitSync, "glWaitSync") && ok;
        ok = load_req(getSynciv, "glGetSynciv") && ok;
        load_opt(copyImageSubData, "glCopyImageSubData");
        load_opt(bindTextureUnit, "glBindTextureUnit");
        load_opt(bindVertexBuffer, "glBindVertexBuffer");
        load_opt(vertexAttribFormat, "glVertexAttribFormat");
        load_opt(vertexAttribIFormat, "glVertexAttribIFormat");
        load_opt(vertexAttribBinding, "glVertexAttribBinding");
        load_opt(vertexBindingDivisor, "glVertexBindingDivisor");
        return ok;
    }
};

// ---- Format and enum mapping ----------------------------------------------------------------------------------------

struct GlFormat {
    GLenum internal = 0;
    GLenum format = 0;
    GLenum type = 0;
    bool compressed = false;
    bool srgb = false;
};

GlFormat to_gl_format(Format f, bool es) {
    switch (f) {
    case Format::r8_unorm: return {GL_R8, GL_RED, GL_UNSIGNED_BYTE, false, false};
    case Format::rg8_unorm: return {GL_RG8, GL_RG, GL_UNSIGNED_BYTE, false, false};
    case Format::rgba8_unorm: return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, false, false};
    case Format::rgba8_srgb: return {GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE, false, true};
    case Format::bgra8_unorm: return {GL_RGBA8, es ? GLenum{GL_RGBA} : GLenum{GL_BGRA}, GL_UNSIGNED_BYTE, false, false};
    case Format::bgra8_srgb:
        return {GL_SRGB8_ALPHA8, es ? GLenum{GL_RGBA} : GLenum{GL_BGRA}, GL_UNSIGNED_BYTE, false, true};
    case Format::b5g6r5_unorm: return {GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, false, false};
    case Format::rgb10a2_unorm: return {GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, false, false};
    case Format::r16_unorm: return es ? GlFormat{} : GlFormat{GL_R16, GL_RED, GL_UNSIGNED_SHORT, false, false};
    case Format::r16_float: return {GL_R16F, GL_RED, GL_HALF_FLOAT, false, false};
    case Format::r32_float: return {GL_R32F, GL_RED, GL_FLOAT, false, false};
    case Format::rg16_float: return {GL_RG16F, GL_RG, GL_HALF_FLOAT, false, false};
    case Format::rgba16_float: return {GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, false, false};
    case Format::rgba32_float: return {GL_RGBA32F, GL_RGBA, GL_FLOAT, false, false};
    case Format::r32_uint: return {GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, false, false};
    case Format::rg32_float: return {GL_RG32F, GL_RG, GL_FLOAT, false, false};
    case Format::bc1_unorm: return {GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 0, 0, true, false};
    case Format::bc2_unorm: return {GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, 0, 0, true, false};
    case Format::bc3_unorm: return {GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 0, 0, true, false};
    case Format::bc7_unorm: return {GL_COMPRESSED_RGBA_BPTC_UNORM, 0, 0, true, false};
    case Format::d16_unorm: return {GL_DEPTH_COMPONENT16, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, false, false};
    case Format::d24_unorm: return {GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, false, false};
    case Format::d32_float: return {GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT, false, false};
    case Format::d24_unorm_s8_uint: return {GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, false, false};
    case Format::d32_float_s8_uint:
        return {GL_DEPTH32F_STENCIL8, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, false, false};
    case Format::invalid:
    case Format::count: break;
    }
    return {};
}

GLenum to_gl_target(TextureType t, uint32_t samples) {
    if (samples > 1)
        return GL_TEXTURE_2D_MULTISAMPLE;
    switch (t) {
    case TextureType::tex2d_array: return GL_TEXTURE_2D_ARRAY;
    case TextureType::cube: return GL_TEXTURE_CUBE_MAP;
    case TextureType::tex3d: return GL_TEXTURE_3D;
    case TextureType::tex2d: break;
    }
    return GL_TEXTURE_2D;
}

GLenum to_gl_compare(CompareOp op) {
    switch (op) {
    case CompareOp::never: return GL_NEVER;
    case CompareOp::less: return GL_LESS;
    case CompareOp::equal: return GL_EQUAL;
    case CompareOp::less_equal: return GL_LEQUAL;
    case CompareOp::greater: return GL_GREATER;
    case CompareOp::not_equal: return GL_NOTEQUAL;
    case CompareOp::greater_equal: return GL_GEQUAL;
    case CompareOp::always: return GL_ALWAYS;
    }
    return GL_ALWAYS;
}

GLenum to_gl_stencil_op(StencilOp op) {
    switch (op) {
    case StencilOp::keep: return GL_KEEP;
    case StencilOp::zero: return GL_ZERO;
    case StencilOp::replace: return GL_REPLACE;
    case StencilOp::increment_clamp: return GL_INCR;
    case StencilOp::decrement_clamp: return GL_DECR;
    case StencilOp::invert: return GL_INVERT;
    case StencilOp::increment_wrap: return GL_INCR_WRAP;
    case StencilOp::decrement_wrap: return GL_DECR_WRAP;
    }
    return GL_KEEP;
}

GLenum to_gl_blend_factor(BlendFactor f) {
    switch (f) {
    case BlendFactor::zero: return GL_ZERO;
    case BlendFactor::one: return GL_ONE;
    case BlendFactor::src_color: return GL_SRC_COLOR;
    case BlendFactor::one_minus_src_color: return GL_ONE_MINUS_SRC_COLOR;
    case BlendFactor::dst_color: return GL_DST_COLOR;
    case BlendFactor::one_minus_dst_color: return GL_ONE_MINUS_DST_COLOR;
    case BlendFactor::src_alpha: return GL_SRC_ALPHA;
    case BlendFactor::one_minus_src_alpha: return GL_ONE_MINUS_SRC_ALPHA;
    case BlendFactor::dst_alpha: return GL_DST_ALPHA;
    case BlendFactor::one_minus_dst_alpha: return GL_ONE_MINUS_DST_ALPHA;
    case BlendFactor::constant_color: return GL_CONSTANT_COLOR;
    case BlendFactor::one_minus_constant_color: return GL_ONE_MINUS_CONSTANT_COLOR;
    case BlendFactor::src_alpha_saturate: return GL_SRC_ALPHA_SATURATE;
    }
    return GL_ONE;
}

GLenum to_gl_blend_op(BlendOp op) {
    switch (op) {
    case BlendOp::add: return GL_FUNC_ADD;
    case BlendOp::subtract: return GL_FUNC_SUBTRACT;
    case BlendOp::reverse_subtract: return GL_FUNC_REVERSE_SUBTRACT;
    case BlendOp::min: return GL_MIN;
    case BlendOp::max: return GL_MAX;
    }
    return GL_FUNC_ADD;
}

GLenum to_gl_wrap(AddressMode m) {
    switch (m) {
    case AddressMode::repeat: return GL_REPEAT;
    case AddressMode::mirrored_repeat: return GL_MIRRORED_REPEAT;
    case AddressMode::clamp_to_edge: return GL_CLAMP_TO_EDGE;
    }
    return GL_CLAMP_TO_EDGE;
}

GLenum to_gl_primitive(Primitive p) {
    switch (p) {
    case Primitive::triangle_list: return GL_TRIANGLES;
    case Primitive::triangle_strip: return GL_TRIANGLE_STRIP;
    case Primitive::line_list: return GL_LINES;
    case Primitive::line_strip: return GL_LINE_STRIP;
    case Primitive::point_list: return GL_POINTS;
    }
    return GL_TRIANGLES;
}

struct GlVertexAttribFmt {
    GLint size;
    GLenum type;
    GLboolean normalized;
    bool integer;
};

GlVertexAttribFmt to_gl_vertex_format(VertexFormat f) {
    switch (f) {
    case VertexFormat::float1: return {1, GL_FLOAT, GL_FALSE, false};
    case VertexFormat::float2: return {2, GL_FLOAT, GL_FALSE, false};
    case VertexFormat::float3: return {3, GL_FLOAT, GL_FALSE, false};
    case VertexFormat::float4: return {4, GL_FLOAT, GL_FALSE, false};
    case VertexFormat::ubyte4_norm: return {4, GL_UNSIGNED_BYTE, GL_TRUE, false};
    case VertexFormat::byte4_norm: return {4, GL_BYTE, GL_TRUE, false};
    case VertexFormat::ushort2_norm: return {2, GL_UNSIGNED_SHORT, GL_TRUE, false};
    case VertexFormat::short2_norm: return {2, GL_SHORT, GL_TRUE, false};
    case VertexFormat::short4_norm: return {4, GL_SHORT, GL_TRUE, false};
    case VertexFormat::half2: return {2, GL_HALF_FLOAT, GL_FALSE, false};
    case VertexFormat::half4: return {4, GL_HALF_FLOAT, GL_FALSE, false};
    case VertexFormat::uint1: return {1, GL_UNSIGNED_INT, GL_FALSE, true};
    case VertexFormat::uint2: return {2, GL_UNSIGNED_INT, GL_FALSE, true};
    case VertexFormat::ubyte4: return {4, GL_UNSIGNED_BYTE, GL_FALSE, true};
    case VertexFormat::invalid: break;
    }
    return {4, GL_FLOAT, GL_FALSE, false};
}

// Wraps a GLSL / ESSL vertex shader's `void main()` so `gl_Position.y` is multiplied by `sl_y_flip` (-1 for offscreen
// FBO targets so row 0 is top, +1 for the window's default framebuffer 0).
std::string wrap_vertex_y_flip(const char* src, size_t len) {
    std::string s(src, len);
    const size_t pos = s.find("void main()");
    if (pos == std::string::npos)
        return s;
    s.replace(pos, 11, "uniform float sl_y_flip;\nvoid sl_orig_main()");
    s += "\nvoid main() { sl_orig_main(); gl_Position.y *= sl_y_flip; }\n";
    return s;
}

uint32_t mip_extent(uint32_t size, uint32_t level) { return level < 32 ? std::max(1u, size >> level) : 1u; }

// ---- Backend resource records ---------------------------------------------------------------------------------------

struct GlBuffer {
    GLuint id = 0;
    BufferDesc desc{};
    // CPU shadow copy kept only for buffer_indirect buffers, used if an indexed indirect draw has a nonzero index
    // buffer byte offset or on GL 3.3 / GLES 3.0 without indirect draw entry points.
    Vector<uint8_t> shadow;
};

struct GlTransfer {
    uint8_t* data = nullptr;
    TransferBufferDesc desc{};
};

struct GlTexture {
    GLuint id = 0;
    GLenum target = GL_TEXTURE_2D;
    bool renderbuffer = false;
    bool swapchain = false;
    SDL_Window* window = nullptr;
    TextureDesc desc{};
};

struct GlSampler {
    GLuint id = 0;
};

struct GlShader {
    GLuint id = 0;
    ShaderStage stage = ShaderStage::vertex;
};

struct GlPipeline {
    GLuint program = 0;
    GLint y_flip_loc = -1;
    mutable float last_y_flip = 0.0f;
    GraphicsPipelineDesc desc{};
};

struct GlComputePipeline {
    GLuint program = 0;
};

struct GlFence {
    GLsync sync = nullptr;
    bool signaled = false;
};

// ---- Recorded command buffer ----------------------------------------------------------------------------------------

enum class CmdKind : uint8_t {
    push_uniform,
    begin_render_pass,
    bind_pipeline,
    set_viewport,
    set_scissor,
    set_blend_constants,
    set_stencil_reference,
    bind_vertex_buffers,
    bind_index_buffer,
    bind_samplers,
    bind_storage_buffers,
    draw,
    draw_indexed,
    draw_indirect,
    draw_indexed_indirect,
    end_render_pass,
    begin_compute_pass,
    bind_compute_pipeline,
    bind_compute_storage,
    dispatch,
    end_compute_pass,
    blit,
    upload_buffer,
    upload_texture,
    copy_buffer,
    copy_texture,
    download_buffer,
    download_texture,
};

struct GlCmdUniform {
    ShaderStage stage;
    uint32_t slot;
    uint32_t offset;
    uint32_t size;
};
struct GlCmdVbufs {
    uint32_t first_slot;
    uint32_t count;
    BufferBinding bindings[max_vertex_buffers];
};
struct GlCmdIbuf {
    BufferBinding binding;
    IndexSize size;
};
struct GlCmdSamplers {
    ShaderStage stage;
    uint32_t first_slot;
    uint32_t count;
    TextureSamplerBinding bindings[max_sampler_bindings];
};
struct GlCmdStorage {
    ShaderStage stage;
    uint32_t first_slot;
    uint32_t count;
    Buffer* buffers[max_gl_storage_buffers];
};
struct GlCmdDraw {
    uint32_t count;
    uint32_t instances;
    uint32_t first;
    int32_t vertex_offset;
    uint32_t first_instance;
};
struct GlCmdIndirect {
    Buffer* buffer;
    uint32_t offset;
    uint32_t count;
};
struct GlCmdBufXfer {
    TransferBuffer* transfer;
    uint32_t offset;
    BufferRegion region;
    bool cycle;
    bool inlined;
    uint32_t inline_offset;
};
struct GlCmdComputePass {
    uint32_t count;
    WriteBufferBinding bindings[max_gl_compute_write_buffers];
};
struct GlCmdComputeStorage {
    uint32_t first_slot;
    uint32_t count;
    Buffer* buffers[max_gl_compute_read_buffers];
};
struct GlCmdDispatch {
    uint32_t gx, gy, gz;
};
struct GlCmdTexXfer {
    TextureTransfer transfer;
    TextureRegion region;
};
struct GlCmdCopyBuf {
    BufferRegion src;
    Buffer* dst;
    uint32_t dst_offset;
};
struct GlCmdCopyTex {
    TextureRegion src;
    TextureLocation dst;
};

struct GlCmd {
    CmdKind kind{};
    union {
        GlCmdUniform uniform;
        RenderPassDesc render_pass;
        GraphicsPipeline* pipeline;
        Viewport viewport;
        Rect scissor;
        Color color;
        uint8_t stencil_ref;
        GlCmdVbufs vbufs;
        GlCmdIbuf ibuf;
        GlCmdSamplers samplers;
        GlCmdStorage storage;
        GlCmdDraw draw;
        GlCmdIndirect indirect;
        GlCmdComputePass compute_pass;
        ComputePipeline* compute_pipeline;
        GlCmdComputeStorage compute_storage;
        GlCmdDispatch dispatch;
        BlitDesc blit;
        GlCmdBufXfer buf_xfer;
        GlCmdTexXfer tex_xfer;
        GlCmdCopyBuf copy_buf;
        GlCmdCopyTex copy_tex;
    };
};

struct GlCmdBuf {
    Vector<GlCmd> cmds;
    Vector<uint8_t> uniform_bytes;
    Vector<uint8_t> inline_bytes;
    SDL_Window* present_window = nullptr;
    bool in_render_pass = false;
    bool in_copy_pass = false;
    bool buffer_copy_only = true;
    bool oom = false;

    void reset() {
        cmds.clear();
        uniform_bytes.clear();
        inline_bytes.clear();
        present_window = nullptr;
        in_render_pass = false;
        in_copy_pass = false;
        buffer_copy_only = true;
        oom = false;
    }

    bool push(const GlCmd& c) {
        if (c.kind != CmdKind::upload_buffer && c.kind != CmdKind::copy_buffer)
            buffer_copy_only = false;
        if (!cmds.push_back(c)) {
            oom = true;
            return false;
        }
        return true;
    }
};

// ---- Video helper (shared semantics with sdlgpu_device.cpp) ---------------------------------------------------------

bool acquire_gl_video() {
    if (SDL_WasInit(SDL_INIT_VIDEO))
        return SDL_InitSubSystem(SDL_INIT_VIDEO);
    SDL_SetHintWithPriority(SDL_HINT_VIDEO_DRIVER, "offscreen", SDL_HINT_OVERRIDE);
    bool started = SDL_InitSubSystem(SDL_INIT_VIDEO);
    SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
    if (!started)
        started = SDL_InitSubSystem(SDL_INIT_VIDEO);
    if (!started)
        SL_ERROR(log_module, "gl: cannot start SDL video: %s", SDL_GetError());
    return started;
}

void release_gl_video() {
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    if (SDL_WasInit(0) == 0)
        SDL_Quit();
}

// ---- Embedded native child surface (Linux Wayland subsurface / X11 child window over EGL) ---------------------------
// Lets OpenGL present inside a standard SDL_Window created without SDL_WINDOW_OPENGL so live Vulkan <-> OpenGL
// switches never destroy, reopen, or move the top-level window and never attach EGL state to a Wayland parent
// wl_surface. All symbols are loaded dynamically via SDL_LoadObject so there are zero extra link dependencies.
#if defined(__linux__)
struct NativeEgl {
    using EglDisplay = void*;
    using EglContext = void*;
    using EglConfig = void*;
    using EglSurface = void*;
    using EglInt = int32_t;
    using EglBoolean = unsigned int;

    static constexpr EglInt egl_none = 0x3038;
    static constexpr EglInt egl_config_id = 0x3028;
    static constexpr EglInt egl_native_visual_id = 0x302E;

    struct WlInterface;
    struct WlMessage {
        const char* name;
        const char* signature;
        const WlInterface** types;
    };
    struct WlInterface {
        const char* name;
        int version;
        int method_count;
        const WlMessage* methods;
        int event_count;
        const WlMessage* events;
    };
    struct WlProxy;
    struct WlDisplay;
    struct WlEglWindow;

    struct XVisualInfoAbi {
        void* visual;
        unsigned long visualid;
        int screen;
        int depth;
        int c_class;
        unsigned long red_mask;
        unsigned long green_mask;
        unsigned long blue_mask;
        int colormap_size;
        int bits_per_rgb;
    };
    struct XSetWindowAttributesAbi {
        unsigned long background_pixmap;
        unsigned long background_pixel;
        unsigned long border_pixmap;
        unsigned long border_pixel;
        int bit_gravity;
        int win_gravity;
        int backing_store;
        unsigned long backing_planes;
        unsigned long backing_pixel;
        int save_under;
        long event_mask;
        long do_not_propagate_mask;
        int override_redirect;
        unsigned long colormap;
        unsigned long cursor;
    };

    using PfnEglGetCurrentDisplay = EglDisplay (*)();
    using PfnEglGetCurrentContext = EglContext (*)();
    using PfnEglQueryContext = EglBoolean (*)(EglDisplay, EglContext, EglInt, EglInt*);
    using PfnEglChooseConfig = EglBoolean (*)(EglDisplay, const EglInt*, EglConfig*, EglInt, EglInt*);
    using PfnEglGetConfigAttrib = EglBoolean (*)(EglDisplay, EglConfig, EglInt, EglInt*);
    using PfnEglCreateWindowSurface = EglSurface (*)(EglDisplay, EglConfig, uintptr_t, const EglInt*);
    using PfnEglDestroySurface = EglBoolean (*)(EglDisplay, EglSurface);
    using PfnEglMakeCurrent = EglBoolean (*)(EglDisplay, EglSurface, EglSurface, EglContext);
    using PfnEglSwapBuffers = EglBoolean (*)(EglDisplay, EglSurface);
    using PfnEglSwapInterval = EglBoolean (*)(EglDisplay, EglInt);

    using PfnWlProxyMarshalFlags = WlProxy* (*)(WlProxy*, uint32_t, const WlInterface*, uint32_t, uint32_t, ...);
    using PfnWlProxyAddListener = int (*)(WlProxy*, void (**)(void), void*);
    using PfnWlProxyDestroy = void (*)(WlProxy*);
    using PfnWlDisplayRoundtrip = int (*)(WlDisplay*);
    using PfnWlDisplayFlush = int (*)(WlDisplay*);
    using PfnWlEglWindowCreate = WlEglWindow* (*)(WlProxy*, int, int);
    using PfnWlEglWindowDestroy = void (*)(WlEglWindow*);
    using PfnWlEglWindowResize = void (*)(WlEglWindow*, int, int, int, int);

    using PfnXGetVisualInfo = XVisualInfoAbi* (*)(void*, long, XVisualInfoAbi*, int*);
    using PfnXFree = int (*)(void*);
    using PfnXCreateColormap = unsigned long (*)(void*, unsigned long, void*, int);
    using PfnXFreeColormap = int (*)(void*, unsigned long);
    using PfnXCreateWindow = unsigned long (*)(void*, unsigned long, int, int, unsigned int, unsigned int, unsigned int,
                                               int, unsigned int, void*, unsigned long, XSetWindowAttributesAbi*);
    using PfnXDestroyWindow = int (*)(void*, unsigned long);
    using PfnXMapWindow = int (*)(void*, unsigned long);
    using PfnXResizeWindow = int (*)(void*, unsigned long, unsigned int, unsigned int);
    using PfnXFlush = int (*)(void*);

    SDL_SharedObject* egl_so = nullptr;
    SDL_SharedObject* wl_client_so = nullptr;
    SDL_SharedObject* wl_egl_so = nullptr;
    SDL_SharedObject* x11_so = nullptr;

    PfnEglGetCurrentDisplay eglGetCurrentDisplay = nullptr;
    PfnEglGetCurrentContext eglGetCurrentContext = nullptr;
    PfnEglQueryContext eglQueryContext = nullptr;
    PfnEglChooseConfig eglChooseConfig = nullptr;
    PfnEglGetConfigAttrib eglGetConfigAttrib = nullptr;
    PfnEglCreateWindowSurface eglCreateWindowSurface = nullptr;
    PfnEglDestroySurface eglDestroySurface = nullptr;
    PfnEglMakeCurrent eglMakeCurrent = nullptr;
    PfnEglSwapBuffers eglSwapBuffers = nullptr;
    PfnEglSwapInterval eglSwapInterval = nullptr;

    PfnWlProxyMarshalFlags wl_proxy_marshal_flags = nullptr;
    PfnWlProxyAddListener wl_proxy_add_listener = nullptr;
    PfnWlProxyDestroy wl_proxy_destroy = nullptr;
    PfnWlDisplayRoundtrip wl_display_roundtrip = nullptr;
    PfnWlDisplayFlush wl_display_flush = nullptr;
    PfnWlEglWindowCreate wl_egl_window_create = nullptr;
    PfnWlEglWindowDestroy wl_egl_window_destroy = nullptr;
    PfnWlEglWindowResize wl_egl_window_resize = nullptr;

    const WlInterface* wl_registry_iface = nullptr;
    const WlInterface* wl_compositor_iface = nullptr;
    const WlInterface* wl_subcompositor_iface = nullptr;
    const WlInterface* wl_surface_iface = nullptr;
    const WlInterface* wl_subsurface_iface = nullptr;
    const WlInterface* wl_region_iface = nullptr;
    const WlInterface* wl_shm_iface = nullptr;
    const WlInterface* wl_shm_pool_iface = nullptr;
    const WlInterface* wl_buffer_iface = nullptr;

    PfnXGetVisualInfo XGetVisualInfo = nullptr;
    PfnXFree XFree = nullptr;
    PfnXCreateColormap XCreateColormap = nullptr;
    PfnXFreeColormap XFreeColormap = nullptr;
    PfnXCreateWindow XCreateWindow = nullptr;
    PfnXDestroyWindow XDestroyWindow = nullptr;
    PfnXMapWindow XMapWindow = nullptr;
    PfnXResizeWindow XResizeWindow = nullptr;
    PfnXFlush XFlush = nullptr;

    bool egl_ready = false;
    bool wl_ready = false;
    bool x11_ready = false;
    EglDisplay dpy = nullptr;
    EglContext ctx = nullptr;
    EglConfig cfg = nullptr;

    template <typename Fn>
    static bool load_sym(SDL_SharedObject* so, Fn& out, const char* name) {
        out = reinterpret_cast<Fn>(SDL_LoadFunction(so, name));
        return out != nullptr;
    }

    static const WlInterface* wp_viewport_iface() {
        static const WlMessage reqs[] = {
            {"destroy", "", nullptr},
            {"set_source", "ffff", nullptr},
            {"set_destination", "ii", nullptr},
        };
        static const WlInterface iface = {"wp_viewport", 1, 3, reqs, 0, nullptr};
        return &iface;
    }

    const WlInterface* wp_viewporter_iface() const {
        static const WlInterface* get_vp_types[2] = {};
        get_vp_types[0] = wp_viewport_iface();
        get_vp_types[1] = wl_surface_iface;
        static const WlMessage reqs[] = {
            {"destroy", "", nullptr},
            {"get_viewport", "no", get_vp_types},
        };
        static const WlInterface iface = {"wp_viewporter", 1, 2, reqs, 0, nullptr};
        return &iface;
    }

    bool init_egl_from_current() {
        if (egl_ready)
            return true;
        egl_so = SDL_LoadObject("libEGL.so.1");
        if (!egl_so)
            return false;
        bool ok = true;
        ok = load_sym(egl_so, eglGetCurrentDisplay, "eglGetCurrentDisplay") && ok;
        ok = load_sym(egl_so, eglGetCurrentContext, "eglGetCurrentContext") && ok;
        ok = load_sym(egl_so, eglQueryContext, "eglQueryContext") && ok;
        ok = load_sym(egl_so, eglChooseConfig, "eglChooseConfig") && ok;
        ok = load_sym(egl_so, eglGetConfigAttrib, "eglGetConfigAttrib") && ok;
        ok = load_sym(egl_so, eglCreateWindowSurface, "eglCreateWindowSurface") && ok;
        ok = load_sym(egl_so, eglDestroySurface, "eglDestroySurface") && ok;
        ok = load_sym(egl_so, eglMakeCurrent, "eglMakeCurrent") && ok;
        ok = load_sym(egl_so, eglSwapBuffers, "eglSwapBuffers") && ok;
        ok = load_sym(egl_so, eglSwapInterval, "eglSwapInterval") && ok;
        if (!ok)
            return false;
        dpy = eglGetCurrentDisplay();
        ctx = eglGetCurrentContext();
        if (!dpy || !ctx)
            return false;
        EglInt cfg_id = 0;
        if (!eglQueryContext(dpy, ctx, egl_config_id, &cfg_id))
            return false;
        const EglInt attrs[] = {egl_config_id, cfg_id, egl_none};
        EglInt n = 0;
        if (!eglChooseConfig(dpy, attrs, &cfg, 1, &n) || n < 1 || !cfg)
            return false;
        egl_ready = true;
        return true;
    }

    bool init_wayland() {
        if (wl_ready)
            return true;
        wl_client_so = SDL_LoadObject("libwayland-client.so.0");
        wl_egl_so = SDL_LoadObject("libwayland-egl.so.1");
        if (!wl_client_so || !wl_egl_so)
            return false;
        bool ok = true;
        ok = load_sym(wl_client_so, wl_proxy_marshal_flags, "wl_proxy_marshal_flags") && ok;
        ok = load_sym(wl_client_so, wl_proxy_add_listener, "wl_proxy_add_listener") && ok;
        ok = load_sym(wl_client_so, wl_proxy_destroy, "wl_proxy_destroy") && ok;
        ok = load_sym(wl_client_so, wl_display_roundtrip, "wl_display_roundtrip") && ok;
        ok = load_sym(wl_client_so, wl_display_flush, "wl_display_flush") && ok;
        ok = load_sym(wl_client_so, wl_registry_iface, "wl_registry_interface") && ok;
        ok = load_sym(wl_client_so, wl_compositor_iface, "wl_compositor_interface") && ok;
        ok = load_sym(wl_client_so, wl_subcompositor_iface, "wl_subcompositor_interface") && ok;
        ok = load_sym(wl_client_so, wl_surface_iface, "wl_surface_interface") && ok;
        ok = load_sym(wl_client_so, wl_subsurface_iface, "wl_subsurface_interface") && ok;
        ok = load_sym(wl_client_so, wl_region_iface, "wl_region_interface") && ok;
        ok = load_sym(wl_client_so, wl_shm_iface, "wl_shm_interface") && ok;
        ok = load_sym(wl_client_so, wl_shm_pool_iface, "wl_shm_pool_interface") && ok;
        ok = load_sym(wl_client_so, wl_buffer_iface, "wl_buffer_interface") && ok;
        ok = load_sym(wl_egl_so, wl_egl_window_create, "wl_egl_window_create") && ok;
        ok = load_sym(wl_egl_so, wl_egl_window_destroy, "wl_egl_window_destroy") && ok;
        ok = load_sym(wl_egl_so, wl_egl_window_resize, "wl_egl_window_resize") && ok;
        wl_ready = ok;
        return ok;
    }

    bool init_x11() {
        if (x11_ready)
            return true;
        x11_so = SDL_LoadObject("libX11.so.6");
        if (!x11_so)
            return false;
        bool ok = true;
        ok = load_sym(x11_so, XGetVisualInfo, "XGetVisualInfo") && ok;
        ok = load_sym(x11_so, XFree, "XFree") && ok;
        ok = load_sym(x11_so, XCreateColormap, "XCreateColormap") && ok;
        ok = load_sym(x11_so, XFreeColormap, "XFreeColormap") && ok;
        ok = load_sym(x11_so, XCreateWindow, "XCreateWindow") && ok;
        ok = load_sym(x11_so, XDestroyWindow, "XDestroyWindow") && ok;
        ok = load_sym(x11_so, XMapWindow, "XMapWindow") && ok;
        ok = load_sym(x11_so, XResizeWindow, "XResizeWindow") && ok;
        ok = load_sym(x11_so, XFlush, "XFlush") && ok;
        x11_ready = ok;
        return ok;
    }

    void shutdown() {
        if (x11_so) {
            SDL_UnloadObject(x11_so);
            x11_so = nullptr;
        }
        if (wl_egl_so) {
            SDL_UnloadObject(wl_egl_so);
            wl_egl_so = nullptr;
        }
        if (wl_client_so) {
            SDL_UnloadObject(wl_client_so);
            wl_client_so = nullptr;
        }
        if (egl_so) {
            SDL_UnloadObject(egl_so);
            egl_so = nullptr;
        }
        egl_ready = wl_ready = x11_ready = false;
    }
};

struct NativeWindowSurface {
    enum class Kind : uint8_t { none, wayland, x11 };
    Kind kind = Kind::none;
    NativeEgl::EglSurface egl_surface = nullptr;
    int pixel_w = 0;
    int pixel_h = 0;
    int logical_w = 0;
    int logical_h = 0;
    bool first_swap_done = false;

    // Wayland subsurface objects
    NativeEgl::WlDisplay* wl_dpy = nullptr;
    NativeEgl::WlProxy* wl_parent = nullptr;
    NativeEgl::WlProxy* wl_comp = nullptr;
    NativeEgl::WlProxy* wl_subcomp = nullptr;
    NativeEgl::WlProxy* wl_viewporter = nullptr;
    NativeEgl::WlProxy* wl_shm = nullptr;
    NativeEgl::WlProxy* wl_child = nullptr;
    NativeEgl::WlProxy* wl_subsurface = nullptr;
    NativeEgl::WlProxy* wl_viewport = nullptr;
    NativeEgl::WlProxy* wl_parent_shm_buf = nullptr;
    NativeEgl::WlEglWindow* wl_egl_win = nullptr;

    // X11 child window objects
    void* x_dpy = nullptr;
    unsigned long x_child = 0;
    unsigned long x_colormap = 0;

    bool active() const { return kind != Kind::none && egl_surface != nullptr; }
};

struct WlRegistryState {
    NativeEgl* egl;
    NativeWindowSurface* surf;
};

void wl_reg_global(void* data, NativeEgl::WlProxy* reg, uint32_t name, const char* iface, uint32_t ver) {
    auto* st = static_cast<WlRegistryState*>(data);
    NativeEgl& e = *st->egl;
    NativeWindowSurface& s = *st->surf;
    if (!s.wl_comp && std::strcmp(iface, "wl_compositor") == 0) {
        const uint32_t v = ver < 4 ? ver : 4;
        s.wl_comp = e.wl_proxy_marshal_flags(reg, 0, e.wl_compositor_iface, v, 0, name, iface, v, nullptr);
    } else if (!s.wl_subcomp && std::strcmp(iface, "wl_subcompositor") == 0) {
        s.wl_subcomp = e.wl_proxy_marshal_flags(reg, 0, e.wl_subcompositor_iface, 1, 0, name, iface, 1, nullptr);
    } else if (!s.wl_viewporter && std::strcmp(iface, "wp_viewporter") == 0) {
        s.wl_viewporter = e.wl_proxy_marshal_flags(reg, 0, e.wp_viewporter_iface(), 1, 0, name, iface, 1, nullptr);
    } else if (!s.wl_shm && std::strcmp(iface, "wl_shm") == 0) {
        s.wl_shm = e.wl_proxy_marshal_flags(reg, 0, e.wl_shm_iface, 1, 0, name, iface, 1, nullptr);
    }
}

void wl_reg_remove(void*, NativeEgl::WlProxy*, uint32_t) {}

void set_wayland_opaque_region(NativeEgl& egl, NativeWindowSurface& s, int lw, int lh) {
    if (!s.wl_comp || !s.wl_child)
        return;
    // wl_compositor::create_region = opcode 1; wl_region::add = opcode 1; wl_surface::set_opaque_region = opcode 4;
    // wl_region::destroy = opcode 0. Marks the EGL subsurface strictly opaque to the Wayland compositor (matching
    // Vulkan's VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) so translucent game fades never bleed the parent surface through.
    if (NativeEgl::WlProxy* opaque = egl.wl_proxy_marshal_flags(s.wl_comp, 1, egl.wl_region_iface, 1, 0, nullptr)) {
        (void)egl.wl_proxy_marshal_flags(opaque, 1, nullptr, 1, 0, 0, 0, lw, lh);
        (void)egl.wl_proxy_marshal_flags(s.wl_child, 4, nullptr, 4, 0, opaque);
        (void)egl.wl_proxy_marshal_flags(opaque, 0, nullptr, 1, 1);
    }
}

bool create_native_surface(NativeEgl& egl, SDL_Window* w, NativeWindowSurface& out) {
    out = {};
    const char* driver = SDL_GetCurrentVideoDriver();
    if (!driver || !egl.init_egl_from_current())
        return false;
    int lw = 0, lh = 0, pw = 0, ph = 0;
    SDL_GetWindowSize(w, &lw, &lh);
    SDL_GetWindowSizeInPixels(w, &pw, &ph);
    lw = std::max(lw, 1);
    lh = std::max(lh, 1);
    pw = std::max(pw, 1);
    ph = std::max(ph, 1);

    const SDL_PropertiesID props = SDL_GetWindowProperties(w);
    if (std::strcmp(driver, "wayland") == 0) {
        if (!egl.init_wayland())
            return false;
        out.wl_dpy = static_cast<NativeEgl::WlDisplay*>(
            SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr));
        out.wl_parent = static_cast<NativeEgl::WlProxy*>(
            SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr));
        if (!out.wl_dpy || !out.wl_parent)
            return false;
        auto* dpy_proxy = reinterpret_cast<NativeEgl::WlProxy*>(out.wl_dpy);
        // wl_display::get_registry = opcode 1
        NativeEgl::WlProxy* reg = egl.wl_proxy_marshal_flags(dpy_proxy, 1, egl.wl_registry_iface, 1, 0, nullptr);
        if (!reg)
            return false;
        WlRegistryState rstate{&egl, &out};
        void (*listener[2])(void) = {reinterpret_cast<void (*)()>(wl_reg_global),
                                     reinterpret_cast<void (*)()>(wl_reg_remove)};
        egl.wl_proxy_add_listener(reg, listener, &rstate);
        egl.wl_display_roundtrip(out.wl_dpy);
        egl.wl_proxy_destroy(reg);
        if (!out.wl_comp || !out.wl_subcomp)
            return false;

        // wl_compositor::create_surface = opcode 0
        out.wl_child = egl.wl_proxy_marshal_flags(out.wl_comp, 0, egl.wl_surface_iface, 4, 0, nullptr);
        // Empty input region so pointer/touch events pass straight through to the parent SDL_Window.
        // wl_compositor::create_region = opcode 1; wl_surface::set_input_region = opcode 5; wl_region::destroy = 0
        if (NativeEgl::WlProxy* empty =
                egl.wl_proxy_marshal_flags(out.wl_comp, 1, egl.wl_region_iface, 1, 0, nullptr)) {
            (void)egl.wl_proxy_marshal_flags(out.wl_child, 5, nullptr, 4, 0, empty);
            (void)egl.wl_proxy_marshal_flags(empty, 0, nullptr, 1, 1);
        }
        set_wayland_opaque_region(egl, out, lw, lh);
        // wl_subcompositor::get_subsurface = opcode 1
        out.wl_subsurface = egl.wl_proxy_marshal_flags(out.wl_subcomp, 1, egl.wl_subsurface_iface, 1, 0, nullptr,
                                                       out.wl_child, out.wl_parent);
        if (!out.wl_child || !out.wl_subsurface)
            return false;
        // wl_subsurface::set_position = opcode 1; set_desync = opcode 5
        (void)egl.wl_proxy_marshal_flags(out.wl_subsurface, 1, nullptr, 1, 0, 0, 0);
        (void)egl.wl_proxy_marshal_flags(out.wl_subsurface, 5, nullptr, 1, 0);

        if (out.wl_viewporter) {
            // wp_viewporter::get_viewport = opcode 1; wp_viewport::set_destination = opcode 2
            out.wl_viewport = egl.wl_proxy_marshal_flags(out.wl_viewporter, 1, NativeEgl::wp_viewport_iface(), 1, 0,
                                                         nullptr, out.wl_child);
            if (out.wl_viewport)
                (void)egl.wl_proxy_marshal_flags(out.wl_viewport, 2, nullptr, 1, 0, lw, lh);
        } else {
            const float density = SDL_GetWindowPixelDensity(w);
            const int32_t scale = density > 1.5f ? static_cast<int32_t>(density + 0.5f) : 1;
            // wl_surface::set_buffer_scale = opcode 8
            (void)egl.wl_proxy_marshal_flags(out.wl_child, 8, nullptr, 4, 0, scale);
        }

        out.wl_egl_win = egl.wl_egl_window_create(out.wl_child, pw, ph);
        if (!out.wl_egl_win)
            return false;
        out.egl_surface =
            egl.eglCreateWindowSurface(egl.dpy, egl.cfg, reinterpret_cast<uintptr_t>(out.wl_egl_win), nullptr);
        if (!out.egl_surface)
            return false;
        out.kind = NativeWindowSurface::Kind::wayland;
        out.pixel_w = pw;
        out.pixel_h = ph;
        out.logical_w = lw;
        out.logical_h = lh;
        // Do not commit the parent or child yet: when switching from Vulkan -> OpenGL, the frozen Vulkan frame stays
        // cleanly visible until OpenGL's very first eglSwapBuffers commits the rendered subsurface atomically.
        return true;
    }

    if (std::strcmp(driver, "x11") == 0) {
        if (!egl.init_x11())
            return false;
        out.x_dpy = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr);
        const auto parent_xwin =
            static_cast<unsigned long>(SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0));
        if (!out.x_dpy || !parent_xwin)
            return false;
        NativeEgl::EglInt vis_id = 0;
        if (!egl.eglGetConfigAttrib(egl.dpy, egl.cfg, NativeEgl::egl_native_visual_id, &vis_id) || !vis_id)
            return false;
        NativeEgl::XVisualInfoAbi tmpl{};
        tmpl.visualid = static_cast<unsigned long>(vis_id);
        int count = 0;
        NativeEgl::XVisualInfoAbi* vi = egl.XGetVisualInfo(out.x_dpy, 0x1 /*VisualIDMask*/, &tmpl, &count);
        if (!vi || count < 1) {
            if (vi)
                egl.XFree(vi);
            return false;
        }
        out.x_colormap = egl.XCreateColormap(out.x_dpy, parent_xwin, vi->visual, 0 /*AllocNone*/);
        NativeEgl::XSetWindowAttributesAbi swa{};
        swa.border_pixel = 0;
        swa.event_mask = 0; // Propagate all keyboard/mouse input to the parent SDL_Window.
        swa.colormap = out.x_colormap;
        constexpr unsigned long mask = (1UL << 3) | (1UL << 11) | (1UL << 13); // CWBorderPixel|CWEventMask|CWColormap
        out.x_child =
            egl.XCreateWindow(out.x_dpy, parent_xwin, 0, 0, static_cast<unsigned int>(pw),
                              static_cast<unsigned int>(ph), 0, vi->depth, 1 /*InputOutput*/, vi->visual, mask, &swa);
        egl.XFree(vi);
        if (!out.x_child)
            return false;
        out.egl_surface = egl.eglCreateWindowSurface(egl.dpy, egl.cfg, static_cast<uintptr_t>(out.x_child), nullptr);
        if (!out.egl_surface)
            return false;
        out.kind = NativeWindowSurface::Kind::x11;
        out.pixel_w = pw;
        out.pixel_h = ph;
        out.logical_w = lw;
        out.logical_h = lh;
        return true;
    }

    return false;
}

void resize_native_surface(NativeEgl& egl, SDL_Window* w, NativeWindowSurface& s, int pw, int ph) {
    int lw = 0, lh = 0;
    SDL_GetWindowSize(w, &lw, &lh);
    lw = std::max(lw, 1);
    lh = std::max(lh, 1);
    if (pw == s.pixel_w && ph == s.pixel_h && lw == s.logical_w && lh == s.logical_h)
        return;
    s.pixel_w = pw;
    s.pixel_h = ph;
    s.logical_w = lw;
    s.logical_h = lh;
    if (s.kind == NativeWindowSurface::Kind::wayland) {
        if (s.wl_egl_win)
            egl.wl_egl_window_resize(s.wl_egl_win, pw, ph, 0, 0);
        if (s.wl_viewport)
            (void)egl.wl_proxy_marshal_flags(s.wl_viewport, 2, nullptr, 1, 0, lw, lh);
        else if (s.wl_child) {
            const float density = SDL_GetWindowPixelDensity(w);
            const int32_t scale = density > 1.5f ? static_cast<int32_t>(density + 0.5f) : 1;
            (void)egl.wl_proxy_marshal_flags(s.wl_child, 8, nullptr, 4, 0, scale);
        }
        set_wayland_opaque_region(egl, s, lw, lh);
    } else if (s.kind == NativeWindowSurface::Kind::x11 && s.x_dpy && s.x_child) {
        egl.XResizeWindow(s.x_dpy, s.x_child, static_cast<unsigned int>(pw), static_cast<unsigned int>(ph));
        egl.XFlush(s.x_dpy);
    }
}

void swap_native_surface(NativeEgl& egl, SDL_Window* w, NativeWindowSurface& s) {
    if (!s.active())
        return;
    if (s.kind == NativeWindowSurface::Kind::x11 && !s.first_swap_done && s.x_dpy && s.x_child) {
        // Map the X11 child window right as the first GL frame is ready so it never flashes uninitialized contents.
        egl.XMapWindow(s.x_dpy, s.x_child);
        egl.XFlush(s.x_dpy);
    }
    egl.eglSwapBuffers(egl.dpy, s.egl_surface);
    if (s.kind == NativeWindowSurface::Kind::wayland && !s.first_swap_done) {
        const SDL_PropertiesID props = SDL_GetWindowProperties(w);
        const bool had_parent = SDL_GetBooleanProperty(props, "sonar.wl_has_parent_buffer", false);
        if (!had_parent && s.wl_shm && !s.wl_parent_shm_buf) {
            // If OpenGL was the first backend to draw to this window (before Vulkan ever attached a buffer to the
            // parent wl_surface), attach a 1x1 opaque black wl_shm buffer so Wayland maps the xdg_toplevel window
            // without touching EGL on the parent wl_surface.
            const int fd = memfd_create("sonar-wl-backing", MFD_CLOEXEC);
            if (fd >= 0) {
                const uint32_t black = 0xFF000000u;
                if (write(fd, &black, sizeof black) == sizeof black) {
                    // wl_shm::create_pool = opcode 0
                    NativeEgl::WlProxy* pool =
                        egl.wl_proxy_marshal_flags(s.wl_shm, 0, egl.wl_shm_pool_iface, 1, 0, nullptr, fd, 4);
                    if (pool) {
                        // wl_shm_pool::create_buffer = opcode 0 (WL_SHM_FORMAT_XRGB8888 = 1)
                        s.wl_parent_shm_buf =
                            egl.wl_proxy_marshal_flags(pool, 0, egl.wl_buffer_iface, 1, 0, nullptr, 0, 1, 1, 4, 1u);
                        // wl_shm_pool::destroy = opcode 1
                        (void)egl.wl_proxy_marshal_flags(pool, 1, nullptr, 1, 1);
                    }
                }
                close(fd);
            }
            if (s.wl_parent_shm_buf) {
                // wl_surface::attach = opcode 1; damage_buffer = opcode 9
                (void)egl.wl_proxy_marshal_flags(s.wl_parent, 1, nullptr, 4, 0, s.wl_parent_shm_buf, 0, 0);
                (void)egl.wl_proxy_marshal_flags(s.wl_parent, 9, nullptr, 4, 0, 0, 0, 1, 1);
                SDL_SetBooleanProperty(props, "sonar.wl_has_parent_buffer", true);
            }
        }
        // Commit the parent once so the newly attached subsurface becomes visible atomically over the parent.
        // wl_surface::commit = opcode 6
        (void)egl.wl_proxy_marshal_flags(s.wl_parent, 6, nullptr, 4, 0);
        egl.wl_display_flush(s.wl_dpy);
    }
    s.first_swap_done = true;
}

void destroy_native_surface(NativeEgl& egl, NativeWindowSurface& s) {
    if (s.egl_surface && egl.eglDestroySurface)
        egl.eglDestroySurface(egl.dpy, s.egl_surface);
    if (s.kind == NativeWindowSurface::Kind::wayland) {
        if (s.wl_egl_win && egl.wl_egl_window_destroy)
            egl.wl_egl_window_destroy(s.wl_egl_win);
        if (s.wl_viewport)
            (void)egl.wl_proxy_marshal_flags(s.wl_viewport, 0, nullptr, 1, 1);
        if (s.wl_subsurface)
            (void)egl.wl_proxy_marshal_flags(s.wl_subsurface, 0, nullptr, 1, 1);
        if (s.wl_child)
            (void)egl.wl_proxy_marshal_flags(s.wl_child, 0, nullptr, 4, 1);
        if (s.wl_parent_shm_buf)
            (void)egl.wl_proxy_marshal_flags(s.wl_parent_shm_buf, 0, nullptr, 1, 1);
        if (s.wl_viewporter)
            (void)egl.wl_proxy_marshal_flags(s.wl_viewporter, 0, nullptr, 1, 1);
        if (s.wl_shm)
            egl.wl_proxy_destroy(s.wl_shm);
        if (s.wl_subcomp)
            (void)egl.wl_proxy_marshal_flags(s.wl_subcomp, 0, nullptr, 1, 1);
        if (s.wl_comp)
            egl.wl_proxy_destroy(s.wl_comp);
        if (s.wl_dpy && egl.wl_display_roundtrip)
            egl.wl_display_roundtrip(s.wl_dpy);
        else if (s.wl_dpy && egl.wl_display_flush)
            egl.wl_display_flush(s.wl_dpy);
    } else if (s.kind == NativeWindowSurface::Kind::x11) {
        if (s.x_dpy && s.x_child)
            egl.XDestroyWindow(s.x_dpy, s.x_child);
        if (s.x_dpy && s.x_colormap)
            egl.XFreeColormap(s.x_dpy, s.x_colormap);
        if (s.x_dpy)
            egl.XFlush(s.x_dpy);
    }
    s = {};
}
#endif

// ---- GlDevice -------------------------------------------------------------------------------------------------------

class GlDevice final : public Device {
  public:
    GlDevice(SDL_Window* dummy, SDL_GLContext ctx, SDL_Window* share_dummy, SDL_GLContext share_ctx, bool es,
             const GlProcs& gl)
        : dummy_(dummy), ctx_(ctx), share_dummy_(share_dummy), share_ctx_(share_ctx), es_(es), gl_(gl),
          owner_thread_(std::this_thread::get_id()) {}

    bool init_objects_and_caps() {
        const std::lock_guard<std::mutex> lock(gl_lock_);
        if (!SDL_GL_MakeCurrent(dummy_, ctx_)) {
            SL_ERROR(log_module, "gl make_current: %s", SDL_GetError());
            return false;
        }
        current_win_ = dummy_;
        owner_bound_ = share_ctx_ != nullptr;

        GLint major = 0, minor = 0;
        gl_.getIntegerv(GL_MAJOR_VERSION, &major);
        gl_.getIntegerv(GL_MINOR_VERSION, &minor);
        gl_major_ = major;
        gl_minor_ = minor;

        GLint ubo_align = 256;
        gl_.getIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &ubo_align);
        ubo_align_ = static_cast<uint32_t>(std::max(ubo_align, 16));

        gl_.genVertexArrays(1, &main_state_.vao);
        gl_.genFramebuffers(1, &main_state_.draw_fbo);
        gl_.genFramebuffers(1, &main_state_.read_fbo);
        gl_.genBuffers(1, &main_state_.uniform_ubo);
        gl_.bindVertexArray(main_state_.vao);
        if (!es_)
            gl_.enable(GL_PROGRAM_POINT_SIZE);

        if (share_ctx_) {
            if (SDL_GL_MakeCurrent(share_dummy_, share_ctx_)) {
                gl_.genVertexArrays(1, &share_state_.vao);
                gl_.genFramebuffers(1, &share_state_.draw_fbo);
                gl_.genFramebuffers(1, &share_state_.read_fbo);
                gl_.genBuffers(1, &share_state_.uniform_ubo);
                gl_.bindVertexArray(share_state_.vao);
                if (!es_)
                    gl_.enable(GL_PROGRAM_POINT_SIZE);
                SDL_GL_MakeCurrent(share_dummy_, nullptr);
            }
            SDL_GL_MakeCurrent(dummy_, ctx_);
        }

        const bool has_ssbo =
            (!es_ && (major > 4 || (major == 4 && minor >= 3))) || (es_ && (major > 3 || (major == 3 && minor >= 1)));
        const bool has_compute = has_ssbo && gl_.dispatchCompute != nullptr && gl_.memoryBarrier != nullptr;
        const bool has_timers = !es_ && gl_.genQueries != nullptr && gl_.deleteQueries != nullptr &&
                                gl_.beginQuery != nullptr && gl_.endQuery != nullptr &&
                                gl_.getQueryObjectiv != nullptr && gl_.getQueryObjectui64v != nullptr;
        has_ssbo_ = has_ssbo;
        has_timers_ = has_timers;
        if (has_timers_)
            gl_.genQueries(static_cast<GLsizei>(gl_timer_ring_size), timer_queries_);

        caps_.backend = Backend::gl;
        std::snprintf(caps_.driver, sizeof caps_.driver, "%s", es_ ? "opengles" : "opengl");
        const char* renderer = reinterpret_cast<const char*>(gl_.getString(GL_RENDERER));
        std::snprintf(caps_.device_name, sizeof caps_.device_name, "%s", renderer ? renderer : "OpenGL");
        caps_.shader_formats = es_ ? shader_essl : shader_glsl;
        caps_.logic_ops = false;
        caps_.geometry_shaders = false;
        caps_.timestamp_queries = has_timers_;
        caps_.sampler_lod_bias = !es_;
        caps_.sample_msaa_depth = false;
        caps_.depth_clamp = !es_;
        caps_.depth24_stencil8 = true;
        caps_.compute = has_compute;
        caps_.query_beside_submit = false;
        caps_.vertex_index_counts_base = true;
        caps_.render_features = feature_msaa | feature_post | feature_bloom | feature_ambient_occlusion |
                                (has_ssbo ? (feature_native_materials | feature_added_lights | feature_shadows) : 0u) |
                                (has_compute ? feature_morph : 0u) | (has_timers_ ? feature_dynamic_resolution : 0u);
        caps_.ray_queries = false;
        caps_.ray_queries_built = false;
        caps_.pipeline_cache = false;
        caps_.shader_cross = false;

        GLint num_ext = 0;
        gl_.getIntegerv(GL_NUM_EXTENSIONS, &num_ext);
        for (GLint i = 0; i < num_ext; ++i) {
            const char* ext = reinterpret_cast<const char*>(gl_.getStringi(GL_EXTENSIONS, static_cast<GLuint>(i)));
            if (!ext)
                continue;
            if (std::strcmp(ext, "GL_EXT_texture_compression_s3tc") == 0)
                caps_.texture_bc = true;
            else if (std::strcmp(ext, "GL_ARB_texture_compression_bptc") == 0 ||
                     std::strcmp(ext, "GL_EXT_texture_compression_bptc") == 0)
                caps_.texture_bc7 = true;
            else if (std::strcmp(ext, "GL_EXT_texture_filter_anisotropic") == 0)
                has_anisotropy_ = true;
        }
        caps_.texture_b5g6r5 = true;
        caps_.blit_compressed = false;
        if (has_anisotropy_)
            gl_.getFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &max_anisotropy_);
        GLint max_samples = 1;
        gl_.getIntegerv(GL_MAX_SAMPLES, &max_samples);
        max_samples_ = static_cast<uint32_t>(std::max(1, max_samples));

        if (!owner_bound_)
            SDL_GL_MakeCurrent(dummy_, nullptr);
        return true;
    }

    void destroy() override {
        {
            const std::lock_guard<std::mutex> lock(gl_lock_);
            if (ensure_owner_current(dummy_)) {
                drain_pending_submits_locked(main_state_);
                drain_dead_syncs_locked();
                wait_share_syncs_locked();
            }
            flush_deferred_releases_locked();
            for (uint32_t i = 0; i < cmd_pool_count_; ++i)
                mem_delete(cmd_pool_[i]);
            cmd_pool_count_ = 0;
            for (Window& w : windows_)
                if (w.window) {
                    SL_WARN(log_module, "gl destroy: a window is still claimed");
                    release_window_staging_locked(w);
#if defined(__linux__)
                    if (w.native.active()) {
                        (void)SDL_GL_MakeCurrent(dummy_, ctx_);
                        destroy_native_surface(native_egl_, w.native);
                    }
#endif
                    w = {};
                }
            if (live_objects())
                SL_WARN(log_module, "gl destroy: %u objects were never released", live_objects());
            if (ensure_owner_current(dummy_)) {
                gl_.finish();
                if (has_timers_)
                    gl_.deleteQueries(static_cast<GLsizei>(gl_timer_ring_size), timer_queries_);
                for (FboEntry& e : main_state_.fbo_cache)
                    if (e.fbo)
                        gl_.deleteFramebuffers(1, &e.fbo);
                gl_.deleteBuffers(1, &main_state_.uniform_ubo);
                gl_.deleteFramebuffers(1, &main_state_.draw_fbo);
                gl_.deleteFramebuffers(1, &main_state_.read_fbo);
                gl_.deleteVertexArrays(1, &main_state_.vao);
                SDL_GL_MakeCurrent(dummy_, nullptr);
                owner_bound_ = false;
                current_win_ = nullptr;
            }
            if (share_ctx_) {
                if (SDL_GL_MakeCurrent(share_dummy_, share_ctx_)) {
                    gl_.finish();
                    for (FboEntry& e : share_state_.fbo_cache)
                        if (e.fbo)
                            gl_.deleteFramebuffers(1, &e.fbo);
                    gl_.deleteBuffers(1, &share_state_.uniform_ubo);
                    gl_.deleteFramebuffers(1, &share_state_.draw_fbo);
                    gl_.deleteFramebuffers(1, &share_state_.read_fbo);
                    gl_.deleteVertexArrays(1, &share_state_.vao);
                    SDL_GL_MakeCurrent(share_dummy_, nullptr);
                }
                SDL_GL_DestroyContext(share_ctx_);
                share_ctx_ = nullptr;
            }
            if (share_dummy_) {
                SDL_DestroyWindow(share_dummy_);
                share_dummy_ = nullptr;
            }
            SDL_GL_DestroyContext(ctx_);
            SDL_DestroyWindow(dummy_);
#if defined(__linux__)
            native_egl_.shutdown();
#endif
        }
        release_gl_video();
        mem_delete(this);
    }

    bool supports_format(Format format, TextureType type, uint32_t usage) const override {
        if (format == Format::invalid || static_cast<size_t>(format) >= static_cast<size_t>(Format::count))
            return false;
        const GlFormat f = to_gl_format(format, es_);
        if (f.internal == 0)
            return false;
        if (f.compressed) {
            if (type == TextureType::tex3d || (usage & (texture_color_target | texture_depth_target)))
                return false;
            if (format == Format::bc7_unorm)
                return caps_.texture_bc7;
            return caps_.texture_bc;
        }
        return true;
    }

    bool supports_samples(Format format, uint32_t samples) const override {
        if (samples <= 1)
            return true;
        if (samples != 2 && samples != 4 && samples != 8)
            return false;
        if (samples > max_samples_)
            return false;
        const FormatInfo info = format_info(format);
        return info.block_bytes != 0 && info.block_size == 1 && to_gl_format(format, es_).internal != 0;
    }

    const TextureDesc& texture_desc(const Texture* texture) const override {
        return reinterpret_cast<const GlTexture*>(texture)->desc;
    }
    const BufferDesc& buffer_desc(const Buffer* buffer) const override {
        return reinterpret_cast<const GlBuffer*>(buffer)->desc;
    }
    const TransferBufferDesc& transfer_desc(const TransferBuffer* transfer) const override {
        return reinterpret_cast<const GlTransfer*>(transfer)->desc;
    }

    void* map(TransferBuffer* transfer, bool) override {
        return transfer ? reinterpret_cast<GlTransfer*>(transfer)->data : nullptr;
    }
    void unmap(TransferBuffer*) override {}

    // ---- Command buffers and fences ----

    CommandBuffer* acquire_command_buffer() override {
        GlCmdBuf* cmd = nullptr;
        {
            const std::lock_guard<std::mutex> lock(deferred_lock_);
            if (cmd_pool_count_ > 0) {
                cmd = cmd_pool_[--cmd_pool_count_];
                cmd_pool_[cmd_pool_count_] = nullptr;
            }
            if (cmd)
                ++open_cmd_bufs_;
        }
        if (cmd) {
            cmd->reset();
            return reinterpret_cast<CommandBuffer*>(cmd);
        }
        cmd = mem_new<GlCmdBuf>();
        if (cmd) {
            const std::lock_guard<std::mutex> lock(deferred_lock_);
            ++open_cmd_bufs_;
        }
        return reinterpret_cast<CommandBuffer*>(cmd);
    }

    void recycle_cmd_buf(GlCmdBuf* cb) {
        if (!cb)
            return;
        // Retain pooled command buffers with modest capacities to avoid per-frame allocations without hoarding huge
        // one-off upload buffers.
        if (cb->cmds.capacity() <= 4096 && cb->uniform_bytes.capacity() <= 262144 &&
            cb->inline_bytes.capacity() <= 524288) {
            const std::lock_guard<std::mutex> lock(deferred_lock_);
            if (cmd_pool_count_ < cmd_pool_cap) {
                cmd_pool_[cmd_pool_count_++] = cb;
                return;
            }
        }
        mem_delete(cb);
    }

    void push_uniforms(CommandBuffer* cmd, ShaderStage stage, uint32_t slot, const void* data, uint32_t size) override {
        if (!cmd || !data || size == 0 || slot >= max_uniform_slots)
            return;
        auto* cb = reinterpret_cast<GlCmdBuf*>(cmd);
        const uint32_t cur = static_cast<uint32_t>(cb->uniform_bytes.size());
        const uint32_t offset = (cur + ubo_align_ - 1u) & ~(ubo_align_ - 1u);
        if (!cb->uniform_bytes.resize(offset + size)) {
            cb->oom = true;
            return;
        }
        std::memcpy(cb->uniform_bytes.data() + offset, data, size);
        GlCmd op;
        op.kind = CmdKind::push_uniform;
        op.uniform = {stage, slot, offset, size};
        cb->push(op);
    }

    bool submit(CommandBuffer* cmd) override {
        if (!cmd)
            return false;
        auto* cb = reinterpret_cast<GlCmdBuf*>(cmd);
        if (try_defer_submit(cb))
            return true;
        const bool ok = execute_cmd_buf(cb, nullptr);
        recycle_cmd_buf(cb);
        finish_cmd_buf();
        return ok;
    }

    Fence* submit_with_fence(CommandBuffer* cmd) override {
        if (!cmd)
            return nullptr;
        auto* cb = reinterpret_cast<GlCmdBuf*>(cmd);
        auto* fence = mem_new<GlFence>();
        if (!fence) {
            recycle_cmd_buf(cb);
            finish_cmd_buf();
            return nullptr;
        }
        const bool ok = execute_cmd_buf(cb, fence);
        recycle_cmd_buf(cb);
        finish_cmd_buf();
        if (!ok) {
            mem_delete(fence);
            return nullptr;
        }
        count_created();
        return reinterpret_cast<Fence*>(fence);
    }

    void cancel(CommandBuffer* cmd) override {
        if (cmd) {
            recycle_cmd_buf(reinterpret_cast<GlCmdBuf*>(cmd));
            finish_cmd_buf();
        }
    }

    bool wait(Fence* const* fences, uint32_t count, bool) override {
        if (!fences || count == 0)
            return false;
        ScopedCtx ctx(*this, nullptr, true, false);
        if (!ctx.ok())
            return false;
        if (!ctx.is_share())
            wait_share_syncs_locked();
        bool ok = true;
        for (uint32_t i = 0; i < count; ++i) {
            auto* f = reinterpret_cast<GlFence*>(fences[i]);
            if (!f || f->signaled || !f->sync)
                continue;
            const GLenum r = gl_.clientWaitSync(f->sync, GL_SYNC_FLUSH_COMMANDS_BIT, UINT64_C(5'000'000'000));
            if (r == GL_ALREADY_SIGNALED || r == GL_CONDITION_SATISFIED)
                f->signaled = true;
            else
                ok = false;
        }
        return ok;
    }

    bool signaled(Fence* fence) override {
        if (!fence)
            return false;
        auto* f = reinterpret_cast<GlFence*>(fence);
        if (f->signaled)
            return true;
        ScopedCtx ctx(*this, nullptr, true, false);
        if (!ctx.ok())
            return false;
        GLint status = GL_UNSIGNALED;
        if (f->sync)
            gl_.getSynciv(f->sync, GL_SYNC_STATUS, 1, nullptr, &status);
        if (status == GL_SIGNALED)
            f->signaled = true;
        return f->signaled;
    }

    bool wait_idle() override {
        ScopedCtx ctx(*this, nullptr, true, false);
        if (!ctx.ok())
            return false;
        drain_pending_submits_locked(ctx.is_share() ? share_state_ : main_state_);
        if (!ctx.is_share())
            wait_share_syncs_locked();
        gl_.finish();
        if (!ctx.is_share())
            drain_timer_queries_locked();
        return true;
    }

    uint64_t take_gpu_time_ns(uint64_t* seq) const override {
        if (!has_timers_) {
            if (seq)
                *seq = 0;
            return 0;
        }
        const uint64_t cur = gpu_time_seq_.load(std::memory_order_acquire);
        if (seq && *seq == cur)
            return 0;
        if (seq)
            *seq = cur;
        return last_gpu_ns_.load(std::memory_order_relaxed);
    }

    // ---- Render pass recording ----

    void bind_pipeline(RenderPass* pass, GraphicsPipeline* pipeline) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::bind_pipeline;
        op.pipeline = pipeline;
        cb->push(op);
    }
    void set_viewport(RenderPass* pass, const Viewport& v) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::set_viewport;
        op.viewport = v;
        cb->push(op);
    }
    void set_scissor(RenderPass* pass, const Rect& r) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::set_scissor;
        op.scissor = r;
        cb->push(op);
    }
    void set_blend_constants(RenderPass* pass, Color color) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::set_blend_constants;
        op.color = color;
        cb->push(op);
    }
    void set_stencil_reference(RenderPass* pass, uint8_t reference) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::set_stencil_reference;
        op.stencil_ref = reference;
        cb->push(op);
    }
    void bind_vertex_buffers(RenderPass* pass, uint32_t first_slot, const BufferBinding* bindings,
                             uint32_t count) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::bind_vertex_buffers;
        op.vbufs.first_slot = first_slot;
        op.vbufs.count = std::min(count, max_vertex_buffers);
        for (uint32_t i = 0; i < op.vbufs.count; ++i)
            op.vbufs.bindings[i] = bindings[i];
        cb->push(op);
    }
    void bind_index_buffer(RenderPass* pass, const BufferBinding& binding, IndexSize size) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::bind_index_buffer;
        op.ibuf = {binding, size};
        cb->push(op);
    }
    void bind_samplers(RenderPass* pass, ShaderStage stage, uint32_t first_slot, const TextureSamplerBinding* bindings,
                       uint32_t count) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::bind_samplers;
        op.samplers.stage = stage;
        op.samplers.first_slot = first_slot;
        op.samplers.count = std::min(count, max_sampler_bindings);
        for (uint32_t i = 0; i < op.samplers.count; ++i)
            op.samplers.bindings[i] = bindings[i];
        cb->push(op);
    }
    void bind_storage_buffers(RenderPass* pass, ShaderStage stage, uint32_t first_slot, Buffer* const* buffers,
                              uint32_t count) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::bind_storage_buffers;
        op.storage.stage = stage;
        op.storage.first_slot = first_slot;
        op.storage.count = std::min(count, max_gl_storage_buffers);
        for (uint32_t i = 0; i < op.storage.count; ++i)
            op.storage.buffers[i] = buffers[i];
        cb->push(op);
    }
    void draw(RenderPass* pass, uint32_t vertices, uint32_t instances, uint32_t first_vertex,
              uint32_t first_instance) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::draw;
        op.draw = {vertices, instances, first_vertex, 0, first_instance};
        cb->push(op);
    }
    void draw_indexed(RenderPass* pass, uint32_t indices, uint32_t instances, uint32_t first_index,
                      int32_t vertex_offset, uint32_t first_instance) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::draw_indexed;
        op.draw = {indices, instances, first_index, vertex_offset, first_instance};
        cb->push(op);
    }
    void draw_indirect(RenderPass* pass, Buffer* buffer, uint32_t offset, uint32_t count) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::draw_indirect;
        op.indirect = {buffer, offset, count};
        cb->push(op);
    }
    void draw_indexed_indirect(RenderPass* pass, Buffer* buffer, uint32_t offset, uint32_t count) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::draw_indexed_indirect;
        op.indirect = {buffer, offset, count};
        cb->push(op);
    }
    void end_render_pass(RenderPass* pass) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        cb->in_render_pass = false;
        GlCmd op;
        op.kind = CmdKind::end_render_pass;
        cb->push(op);
    }

    // ---- Copy passes ----

    CopyPass* begin_copy_pass(CommandBuffer* cmd) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(cmd);
        cb->in_copy_pass = true;
        return reinterpret_cast<CopyPass*>(cb);
    }
    void end_copy_pass(CopyPass* pass) override { reinterpret_cast<GlCmdBuf*>(pass)->in_copy_pass = false; }

    // ---- Compute passes (GL 4.3 Core / GLES 3.1) ----

    void bind_pipeline(ComputePass* pass, ComputePipeline* pipeline) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::bind_compute_pipeline;
        op.compute_pipeline = pipeline;
        cb->push(op);
    }
    void bind_storage_buffers(ComputePass* pass, uint32_t first_slot, Buffer* const* buffers, uint32_t count) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::bind_compute_storage;
        op.compute_storage.first_slot = first_slot;
        op.compute_storage.count = std::min(count, max_gl_compute_read_buffers);
        for (uint32_t i = 0; i < op.compute_storage.count; ++i)
            op.compute_storage.buffers[i] = buffers[i];
        cb->push(op);
    }
    void dispatch(ComputePass* pass, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::dispatch;
        op.dispatch = {groups_x, groups_y, groups_z};
        cb->push(op);
    }
    void end_compute_pass(ComputePass* pass) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::end_compute_pass;
        cb->push(op);
    }

    // ---- Windows ----

    sl_result claim_window(void* window) override {
        auto* w = static_cast<SDL_Window*>(window);
        if (!w)
            return SL_ERROR_INVALID_ARGUMENT;
        if (find_window(w))
            return SL_OK;
        Window* slot = nullptr;
        for (Window& entry : windows_)
            if (!entry.window) {
                slot = &entry;
                break;
            }
        if (!slot)
            return SL_ERROR_BUSY;
        slot->window = w;
#if defined(__linux__)
        if ((SDL_GetWindowFlags(w) & SDL_WINDOW_OPENGL) == 0) {
            const std::lock_guard<std::mutex> lock(gl_lock_);
            if (!ensure_owner_current(dummy_)) {
                *slot = {};
                return SL_ERROR_UNSUPPORTED;
            }
            if (!create_native_surface(native_egl_, w, slot->native)) {
                destroy_native_surface(native_egl_, slot->native);
                *slot = {};
                return SL_ERROR_UNSUPPORTED;
            }
            if (!native_egl_.eglMakeCurrent(native_egl_.dpy, slot->native.egl_surface, slot->native.egl_surface,
                                            native_egl_.ctx)) {
                SL_ERROR(log_module, "gl claim_window: eglMakeCurrent failed for embedded surface");
                (void)SDL_GL_MakeCurrent(dummy_, ctx_);
                destroy_native_surface(native_egl_, slot->native);
                *slot = {};
                return SL_ERROR_UNSUPPORTED;
            }
            current_win_ = w;
            native_egl_.eglSwapInterval(native_egl_.dpy, 1);
            if (!owner_bound_) {
                SDL_GL_MakeCurrent(dummy_, nullptr);
                current_win_ = nullptr;
            }
        } else
#endif
        {
            ScopedCtx ctx(*this, w, false);
            if (!ctx.ok()) {
                SL_ERROR(log_module, "gl claim_window: %s", SDL_GetError());
                *slot = {};
                return SL_ERROR_UNSUPPORTED;
            }
            SDL_GL_SetSwapInterval(1);
        }
        slot->image = {};
        slot->image.swapchain = true;
        slot->image.window = w;
        slot->image.desc.type = TextureType::tex2d;
        slot->image.desc.format = Format::rgba8_unorm;
        slot->image.desc.usage = texture_color_target;
        slot->image.desc.depth_or_layers = 1;
        slot->image.desc.mip_levels = 1;
        slot->image.desc.samples = 1;
        return SL_OK;
    }

    void release_window(void* window) override {
        auto* w = static_cast<SDL_Window*>(window);
        Window* slot = find_window(w);
        if (!slot)
            return;
        {
            const std::lock_guard<std::mutex> lock(gl_lock_);
            release_window_staging_locked(*slot);
            if (current_win_ == w) {
                if (owner_bound_)
                    (void)SDL_GL_MakeCurrent(dummy_, ctx_);
                else
                    (void)SDL_GL_MakeCurrent(dummy_, nullptr);
                current_win_ = owner_bound_ ? dummy_ : nullptr;
            }
#if defined(__linux__)
            if (slot->native.active())
                destroy_native_surface(native_egl_, slot->native);
#endif
        }
        *slot = {};
    }

    uint32_t present_modes(void* window) const override {
        return find_window(static_cast<SDL_Window*>(window)) ? (present_vsync | present_immediate) : 0u;
    }

    bool set_present_mode(void* window, uint32_t mode) override {
        auto* w = static_cast<SDL_Window*>(window);
        Window* slot = find_window(w);
        if (!slot || (mode != present_vsync && mode != present_immediate))
            return false;
        ScopedCtx ctx(*this, w, false);
        if (!ctx.ok())
            return false;
#if defined(__linux__)
        if (slot->native.active())
            return native_egl_.eglSwapInterval(native_egl_.dpy, mode == present_vsync ? 1 : 0) != 0;
#endif
        return SDL_GL_SetSwapInterval(mode == present_vsync ? 1 : 0);
    }

    Format swapchain_format(void* window) const override {
        return find_window(static_cast<SDL_Window*>(window)) ? Format::rgba8_unorm : Format::invalid;
    }

    bool wait_for_swapchain(void* window) override { return find_window(static_cast<SDL_Window*>(window)) != nullptr; }

    bool acquire_swapchain_texture(CommandBuffer* cmd, void* window, bool, Texture** out, uint32_t* width,
                                   uint32_t* height) override {
        if (!cmd || !out)
            return false;
        Window* slot = find_window(static_cast<SDL_Window*>(window));
        if (!slot)
            return false;
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(slot->window, &w, &h);
        if (w <= 0 || h <= 0) {
            *out = nullptr;
            if (width)
                *width = 0;
            if (height)
                *height = 0;
            return true;
        }
#if defined(__linux__)
        if (slot->native.active())
            resize_native_surface(native_egl_, slot->window, slot->native, w, h);
#endif
        slot->image.desc.width = static_cast<uint32_t>(w);
        slot->image.desc.height = static_cast<uint32_t>(h);
        reinterpret_cast<GlCmdBuf*>(cmd)->present_window = slot->window;
        *out = reinterpret_cast<Texture*>(&slot->image);
        if (width)
            *width = slot->image.desc.width;
        if (height)
            *height = slot->image.desc.height;
        return true;
    }

    bool set_frames_in_flight(uint32_t frames) override { return frames >= 1 && frames <= 3; }

  protected:
    Buffer* do_create_buffer(const BufferDesc& desc) override {
        auto* rec = mem_new<GlBuffer>();
        if (!rec)
            return nullptr;
        if ((desc.usage & buffer_indirect) != 0 && !rec->shadow.resize(desc.size)) {
            mem_delete(rec);
            return nullptr;
        }
        rec->desc = desc;
        rec->desc.debug_name = nullptr;
        // Defer GL buffer object creation when called from a worker thread (e.g. game/prepare thread) so we never
        // bind/unbind share_ctx_ just to call glGenBuffers; ensure_buffer() materializes it lazily on first use.
        if (!share_ctx_ || std::this_thread::get_id() == owner_thread_) {
            ScopedCtx ctx(*this, nullptr, false);
            if (!ctx.ok()) {
                mem_delete(rec);
                return nullptr;
            }
            gl_.genBuffers(1, &rec->id);
            gl_.bindBuffer(GL_COPY_WRITE_BUFFER, rec->id);
            gl_.bufferData(GL_COPY_WRITE_BUFFER, static_cast<GLsizeiptr>(desc.size), nullptr, GL_DYNAMIC_DRAW);
            gl_.bindBuffer(GL_COPY_WRITE_BUFFER, 0);
        }
        return reinterpret_cast<Buffer*>(rec);
    }

    TransferBuffer* do_create_transfer_buffer(const TransferBufferDesc& desc) override {
        auto* rec = mem_new<GlTransfer>();
        if (!rec)
            return nullptr;
        rec->data = mem_alloc_array<uint8_t>(desc.size);
        if (!rec->data) {
            mem_delete(rec);
            return nullptr;
        }
        rec->desc = desc;
        rec->desc.debug_name = nullptr;
        return reinterpret_cast<TransferBuffer*>(rec);
    }

    Texture* do_create_texture(const TextureDesc& desc) override {
        const GlFormat fmt = to_gl_format(desc.format, es_);
        if (fmt.internal == 0)
            return nullptr;
        auto* rec = mem_new<GlTexture>();
        if (!rec)
            return nullptr;
        rec->desc = desc;
        rec->desc.debug_name = nullptr;
        rec->target = to_gl_target(desc.type, desc.samples);

        {
            ScopedCtx ctx(*this, nullptr, true);
            if (!ctx.ok()) {
                mem_delete(rec);
                return nullptr;
            }
            if (desc.samples > 1 && !(desc.usage & texture_sampler)) {
                rec->renderbuffer = true;
                gl_.genRenderbuffers(1, &rec->id);
                gl_.bindRenderbuffer(GL_RENDERBUFFER, rec->id);
                gl_.renderbufferStorageMultisample(GL_RENDERBUFFER, static_cast<GLsizei>(desc.samples), fmt.internal,
                                                   static_cast<GLsizei>(desc.width), static_cast<GLsizei>(desc.height));
                gl_.bindRenderbuffer(GL_RENDERBUFFER, 0);
            } else if (desc.samples > 1) {
                if (!gl_.texImage2DMultisample) {
                    mem_delete(rec);
                    return nullptr;
                }
                gl_.genTextures(1, &rec->id);
                gl_.bindTexture(GL_TEXTURE_2D_MULTISAMPLE, rec->id);
                gl_.texImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, static_cast<GLsizei>(desc.samples), fmt.internal,
                                          static_cast<GLsizei>(desc.width), static_cast<GLsizei>(desc.height), GL_TRUE);
                gl_.bindTexture(GL_TEXTURE_2D_MULTISAMPLE, 0);
                invalidate_active_tex_unit(ctx.is_share() ? share_state_ : main_state_);
            } else {
                gl_.genTextures(1, &rec->id);
                gl_.bindTexture(rec->target, rec->id);
                gl_.texParameteri(rec->target, GL_TEXTURE_BASE_LEVEL, 0);
                gl_.texParameteri(rec->target, GL_TEXTURE_MAX_LEVEL, static_cast<GLint>(desc.mip_levels - 1));
                for (uint32_t level = 0; level < desc.mip_levels; ++level) {
                    const uint32_t lw = mip_extent(desc.width, level);
                    const uint32_t lh = mip_extent(desc.height, level);
                    const uint32_t ld = desc.type == TextureType::tex3d ? mip_extent(desc.depth_or_layers, level)
                                                                        : desc.depth_or_layers;
                    if (desc.type == TextureType::tex2d) {
                        if (fmt.compressed) {
                            const uint32_t bytes = format_bytes(desc.format, lw, lh);
                            gl_.compressedTexImage2D(GL_TEXTURE_2D, static_cast<GLint>(level), fmt.internal,
                                                     static_cast<GLsizei>(lw), static_cast<GLsizei>(lh), 0,
                                                     static_cast<GLsizei>(bytes), nullptr);
                        } else {
                            gl_.texImage2D(GL_TEXTURE_2D, static_cast<GLint>(level), static_cast<GLint>(fmt.internal),
                                           static_cast<GLsizei>(lw), static_cast<GLsizei>(lh), 0, fmt.format, fmt.type,
                                           nullptr);
                        }
                    } else if (desc.type == TextureType::cube) {
                        for (uint32_t face = 0; face < 6; ++face) {
                            if (fmt.compressed) {
                                const uint32_t bytes = format_bytes(desc.format, lw, lh);
                                gl_.compressedTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face,
                                                         static_cast<GLint>(level), fmt.internal,
                                                         static_cast<GLsizei>(lw), static_cast<GLsizei>(lh), 0,
                                                         static_cast<GLsizei>(bytes), nullptr);
                            } else {
                                gl_.texImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, static_cast<GLint>(level),
                                               static_cast<GLint>(fmt.internal), static_cast<GLsizei>(lw),
                                               static_cast<GLsizei>(lh), 0, fmt.format, fmt.type, nullptr);
                            }
                        }
                    } else {
                        gl_.texImage3D(rec->target, static_cast<GLint>(level), static_cast<GLint>(fmt.internal),
                                       static_cast<GLsizei>(lw), static_cast<GLsizei>(lh), static_cast<GLsizei>(ld), 0,
                                       fmt.format, fmt.type, nullptr);
                    }
                }
                gl_.bindTexture(rec->target, 0);
                invalidate_active_tex_unit(ctx.is_share() ? share_state_ : main_state_);
            }
        }
        return reinterpret_cast<Texture*>(rec);
    }

    Sampler* do_create_sampler(const SamplerDesc& desc) override {
        auto* rec = mem_new<GlSampler>();
        if (!rec)
            return nullptr;
        {
            ScopedCtx ctx(*this, nullptr, true);
            if (!ctx.ok()) {
                mem_delete(rec);
                return nullptr;
            }
            gl_.genSamplers(1, &rec->id);
            const GLint min_f =
                desc.min_filter == Filter::nearest
                    ? (desc.mipmap_mode == MipmapMode::nearest ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST_MIPMAP_LINEAR)
                    : (desc.mipmap_mode == MipmapMode::nearest ? GL_LINEAR_MIPMAP_NEAREST : GL_LINEAR_MIPMAP_LINEAR);
            gl_.samplerParameteri(rec->id, GL_TEXTURE_MIN_FILTER, min_f);
            gl_.samplerParameteri(rec->id, GL_TEXTURE_MAG_FILTER,
                                  desc.mag_filter == Filter::nearest ? GL_NEAREST : GL_LINEAR);
            gl_.samplerParameteri(rec->id, GL_TEXTURE_WRAP_S, static_cast<GLint>(to_gl_wrap(desc.address_u)));
            gl_.samplerParameteri(rec->id, GL_TEXTURE_WRAP_T, static_cast<GLint>(to_gl_wrap(desc.address_v)));
            gl_.samplerParameteri(rec->id, GL_TEXTURE_WRAP_R, static_cast<GLint>(to_gl_wrap(desc.address_w)));
            gl_.samplerParameterf(rec->id, GL_TEXTURE_MIN_LOD, desc.min_lod);
            gl_.samplerParameterf(rec->id, GL_TEXTURE_MAX_LOD, desc.max_lod != 0.0f ? desc.max_lod : 1000.0f);
            if (caps_.sampler_lod_bias)
                gl_.samplerParameterf(rec->id, GL_TEXTURE_LOD_BIAS, desc.lod_bias);
            if (has_anisotropy_ && desc.max_anisotropy > 1.0f)
                gl_.samplerParameterf(rec->id, GL_TEXTURE_MAX_ANISOTROPY_EXT,
                                      std::min(desc.max_anisotropy, max_anisotropy_));
            if (desc.compare) {
                gl_.samplerParameteri(rec->id, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
                gl_.samplerParameteri(rec->id, GL_TEXTURE_COMPARE_FUNC,
                                      static_cast<GLint>(to_gl_compare(desc.compare_op)));
            }
        }
        return reinterpret_cast<Sampler*>(rec);
    }

    Shader* do_create_shader(const ShaderDesc& desc) override {
        auto* rec = mem_new<GlShader>();
        if (!rec)
            return nullptr;
        std::string wrapped;
        const char* src = static_cast<const char*>(desc.code);
        GLint len = static_cast<GLint>(desc.code_size);
        if (desc.stage == ShaderStage::vertex) {
            wrapped = wrap_vertex_y_flip(src, desc.code_size);
            src = wrapped.c_str();
            len = static_cast<GLint>(wrapped.size());
        }
        GLuint sh = 0;
        {
            ScopedCtx ctx(*this, nullptr, true);
            if (!ctx.ok()) {
                mem_delete(rec);
                return nullptr;
            }
            sh = gl_.createShader(desc.stage == ShaderStage::vertex ? GL_VERTEX_SHADER : GL_FRAGMENT_SHADER);
            gl_.shaderSource(sh, 1, &src, &len);
            gl_.compileShader(sh);
            GLint ok = 0;
            gl_.getShaderiv(sh, GL_COMPILE_STATUS, &ok);
            if (!ok) {
                char log[1024] = {};
                gl_.getShaderInfoLog(sh, sizeof log, nullptr, log);
                SL_ERROR(log_module, "gl create_shader %s: %s", desc.debug_name ? desc.debug_name : "", log);
                gl_.deleteShader(sh);
                mem_delete(rec);
                return nullptr;
            }
        }
        rec->id = sh;
        rec->stage = desc.stage;
        return reinterpret_cast<Shader*>(rec);
    }

    ShaderStage shader_stage(const Shader* shader) const override {
        return reinterpret_cast<const GlShader*>(shader)->stage;
    }

    GraphicsPipeline* do_create_pipeline(const GraphicsPipelineDesc& desc) override {
        auto* rec = mem_new<GlPipeline>();
        if (!rec)
            return nullptr;
        GLuint prog = 0;
        {
            ScopedCtx ctx(*this, nullptr, true);
            if (!ctx.ok()) {
                mem_delete(rec);
                return nullptr;
            }
            prog = gl_.createProgram();
            gl_.attachShader(prog, reinterpret_cast<GlShader*>(desc.vertex)->id);
            gl_.attachShader(prog, reinterpret_cast<GlShader*>(desc.fragment)->id);
            gl_.linkProgram(prog);
            GLint ok = 0;
            gl_.getProgramiv(prog, GL_LINK_STATUS, &ok);
            if (!ok) {
                char log[1024] = {};
                gl_.getProgramInfoLog(prog, sizeof log, nullptr, log);
                SL_ERROR(log_module, "gl create_pipeline %s: %s", desc.debug_name ? desc.debug_name : "", log);
                gl_.deleteProgram(prog);
                mem_delete(rec);
                return nullptr;
            }
            gl_.useProgram(prog);
            // Bind fixed sl-shader-cross UBO and sampler names to deterministic slots.
            for (uint32_t s = 0; s < max_uniform_slots; ++s) {
                char name[32];
                std::snprintf(name, sizeof name, "sl_vs_ubo%u", s);
                const GLuint vs_blk = gl_.getUniformBlockIndex(prog, name);
                if (vs_blk != GL_INVALID_INDEX)
                    gl_.uniformBlockBinding(prog, vs_blk, s);
                std::snprintf(name, sizeof name, "sl_fs_ubo%u", s);
                const GLuint fs_blk = gl_.getUniformBlockIndex(prog, name);
                if (fs_blk != GL_INVALID_INDEX)
                    gl_.uniformBlockBinding(prog, fs_blk, max_uniform_slots + s);
            }
            for (uint32_t s = 0; s < max_sampler_bindings; ++s) {
                char name[32];
                std::snprintf(name, sizeof name, "sl_vs_tex%u", s);
                const GLint vs_loc = gl_.getUniformLocation(prog, name);
                if (vs_loc >= 0)
                    gl_.uniform1i(vs_loc, static_cast<GLint>(s));
                std::snprintf(name, sizeof name, "sl_fs_tex%u", s);
                const GLint fs_loc = gl_.getUniformLocation(prog, name);
                if (fs_loc >= 0)
                    gl_.uniform1i(fs_loc, static_cast<GLint>(max_sampler_bindings + s));
            }
            rec->y_flip_loc = gl_.getUniformLocation(prog, "sl_y_flip");
            gl_.useProgram(0);
            GlCtxState& st = ctx.is_share() ? share_state_ : main_state_;
            st.cur_program = 0;
            st.last_pipe = nullptr;
        }
        rec->program = prog;
        rec->desc = desc;
        rec->desc.debug_name = nullptr;
        return reinterpret_cast<GraphicsPipeline*>(rec);
    }

    ComputePipeline* do_create_compute_pipeline(const ComputePipelineDesc& desc) override {
        if (!caps_.compute)
            return nullptr;
        auto* rec = mem_new<GlComputePipeline>();
        if (!rec)
            return nullptr;
        const char* src = static_cast<const char*>(desc.code);
        const GLint len = static_cast<GLint>(desc.code_size);
        GLuint prog = 0;
        {
            ScopedCtx ctx(*this, nullptr, true);
            if (!ctx.ok()) {
                mem_delete(rec);
                return nullptr;
            }
            const GLuint sh = gl_.createShader(GL_COMPUTE_SHADER);
            gl_.shaderSource(sh, 1, &src, &len);
            gl_.compileShader(sh);
            GLint ok = 0;
            gl_.getShaderiv(sh, GL_COMPILE_STATUS, &ok);
            if (!ok) {
                char log[1024] = {};
                gl_.getShaderInfoLog(sh, sizeof log, nullptr, log);
                SL_ERROR(log_module, "gl create_compute_pipeline shader %s: %s", desc.debug_name ? desc.debug_name : "",
                         log);
                gl_.deleteShader(sh);
                mem_delete(rec);
                return nullptr;
            }
            prog = gl_.createProgram();
            gl_.attachShader(prog, sh);
            gl_.linkProgram(prog);
            gl_.deleteShader(sh);
            gl_.getProgramiv(prog, GL_LINK_STATUS, &ok);
            if (!ok) {
                char log[1024] = {};
                gl_.getProgramInfoLog(prog, sizeof log, nullptr, log);
                SL_ERROR(log_module, "gl create_compute_pipeline link %s: %s", desc.debug_name ? desc.debug_name : "",
                         log);
                gl_.deleteProgram(prog);
                mem_delete(rec);
                return nullptr;
            }
            gl_.useProgram(prog);
            for (uint32_t s = 0; s < max_uniform_slots; ++s) {
                char name[32];
                std::snprintf(name, sizeof name, "sl_cs_ubo%u", s);
                const GLuint blk = gl_.getUniformBlockIndex(prog, name);
                if (blk != GL_INVALID_INDEX)
                    gl_.uniformBlockBinding(prog, blk, max_uniform_slots * 2u + s);
            }
            gl_.useProgram(0);
            GlCtxState& st = ctx.is_share() ? share_state_ : main_state_;
            st.cur_program = 0;
            st.last_pipe = nullptr;
        }
        rec->program = prog;
        return reinterpret_cast<ComputePipeline*>(rec);
    }

    void do_release(Buffer* buffer) override { queue_or_destroy(DeferredKind::buffer, buffer); }
    void do_release(TransferBuffer* transfer) override { queue_or_destroy(DeferredKind::transfer, transfer); }
    void do_release(Texture* texture) override { queue_or_destroy(DeferredKind::texture, texture); }
    void do_release(Sampler* sampler) override { queue_or_destroy(DeferredKind::sampler, sampler); }
    void do_release(Shader* shader) override { queue_or_destroy(DeferredKind::shader, shader); }
    void do_release(GraphicsPipeline* pipeline) override { queue_or_destroy(DeferredKind::pipeline, pipeline); }
    void do_release(ComputePipeline* pipeline) override { queue_or_destroy(DeferredKind::compute_pipeline, pipeline); }
    void do_release(Fence* fence) override {
        auto* rec = reinterpret_cast<GlFence*>(fence);
        if (rec->sync) {
            const std::lock_guard<std::mutex> lock(sync_lock_);
            (void)dead_syncs_.push_back(rec->sync);
        }
        mem_delete(rec);
    }

    bool is_swapchain(const Texture* texture) const override {
        return reinterpret_cast<const GlTexture*>(texture)->swapchain;
    }

    // ---- Pass and copy recording ----

    RenderPass* do_begin_render_pass(CommandBuffer* cmd, const RenderPassDesc& desc) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(cmd);
        cb->in_render_pass = true;
        GlCmd op;
        op.kind = CmdKind::begin_render_pass;
        op.render_pass = desc;
        cb->push(op);
        return reinterpret_cast<RenderPass*>(cb);
    }

    ComputePass* do_begin_compute_pass(CommandBuffer* cmd, const WriteBufferBinding* buffers, uint32_t count) override {
        if (!caps_.compute)
            return nullptr;
        auto* cb = reinterpret_cast<GlCmdBuf*>(cmd);
        GlCmd op;
        op.kind = CmdKind::begin_compute_pass;
        op.compute_pass.count = std::min(count, max_gl_compute_write_buffers);
        for (uint32_t i = 0; i < op.compute_pass.count; ++i)
            op.compute_pass.bindings[i] = buffers[i];
        cb->push(op);
        return reinterpret_cast<ComputePass*>(cb);
    }

    void do_blit(CommandBuffer* cmd, const BlitDesc& desc) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(cmd);
        GlCmd op;
        op.kind = CmdKind::blit;
        op.blit = desc;
        cb->push(op);
    }

    void do_upload(CopyPass* pass, const TextureTransfer& source, const TextureRegion& destination, bool) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::upload_texture;
        op.tex_xfer = {source, destination};
        cb->push(op);
    }
    void do_upload(CopyPass* pass, TransferBuffer* source, uint32_t source_offset, const BufferRegion& destination,
                   bool cycle) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::upload_buffer;
        op.buf_xfer = {source, source_offset, destination, cycle, false, 0};
        cb->push(op);
    }
    void do_copy(CopyPass* pass, const TextureRegion& source, const TextureLocation& destination, bool) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::copy_texture;
        op.copy_tex = {source, destination};
        cb->push(op);
    }
    void do_copy(CopyPass* pass, const BufferRegion& source, Buffer* destination, uint32_t destination_offset,
                 bool) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::copy_buffer;
        op.copy_buf = {source, destination, destination_offset};
        cb->push(op);
    }
    void do_download(CopyPass* pass, const TextureRegion& source, const TextureTransfer& destination) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::download_texture;
        op.tex_xfer = {destination, source};
        cb->push(op);
    }
    void do_download(CopyPass* pass, const BufferRegion& source, TransferBuffer* destination,
                     uint32_t destination_offset) override {
        auto* cb = reinterpret_cast<GlCmdBuf*>(pass);
        GlCmd op;
        op.kind = CmdKind::download_buffer;
        op.buf_xfer = {destination, destination_offset, source, false, false, 0};
        cb->push(op);
    }

  private:
    class ScopedCtx {
      public:
        ScopedCtx(GlDevice& dev, SDL_Window* win, bool allow_share, bool emit_share_sync = true)
            : dev_(dev), emit_share_sync_(emit_share_sync) {
            if (allow_share && dev_.share_ctx_ && std::this_thread::get_id() != dev_.owner_thread_) {
                use_share_ = true;
                dev_.share_lock_.lock();
                ok_ = SDL_GL_MakeCurrent(dev_.share_dummy_, dev_.share_ctx_);
                if (!ok_)
                    SL_ERROR(log_module, "gl share make_current: %s", SDL_GetError());
            } else {
                dev_.gl_lock_.lock();
                SDL_Window* target = win ? win : (dev_.current_win_ ? dev_.current_win_ : dev_.dummy_);
                if (dev_.share_ctx_ && std::this_thread::get_id() == dev_.owner_thread_) {
                    keep_bound_ = true;
                    if (!dev_.owner_bound_ || dev_.current_win_ != target || SDL_GL_GetCurrentContext() != dev_.ctx_) {
                        ok_ = dev_.make_surface_current(target);
                        if (ok_) {
                            dev_.current_win_ = target;
                            dev_.owner_bound_ = true;
                        } else {
                            SL_ERROR(log_module, "gl make_current: %s", SDL_GetError());
                        }
                    } else {
                        ok_ = true;
                    }
                } else {
                    ok_ = dev_.make_surface_current(target);
                    if (!ok_)
                        SL_ERROR(log_module, "gl make_current: %s", SDL_GetError());
                }
            }
            if (ok_)
                dev_.drain_dead_syncs_locked();
        }
        ~ScopedCtx() {
            if (use_share_) {
                if (ok_) {
                    if (emit_share_sync_) {
                        dev_.gl_.finish();
                    }
                    SDL_GL_MakeCurrent(dev_.share_dummy_, nullptr);
                }
                dev_.share_lock_.unlock();
            } else {
                if (ok_ && !keep_bound_)
                    SDL_GL_MakeCurrent(dev_.dummy_, nullptr);
                dev_.gl_lock_.unlock();
            }
        }
        ScopedCtx(const ScopedCtx&) = delete;
        ScopedCtx& operator=(const ScopedCtx&) = delete;
        bool ok() const { return ok_; }
        bool is_share() const { return use_share_; }

      private:
        GlDevice& dev_;
        bool use_share_ = false;
        bool emit_share_sync_ = true;
        bool keep_bound_ = false;
        bool ok_ = false;
    };

    bool make_surface_current(SDL_Window* target) {
#if defined(__linux__)
        if (Window* slot = find_window(target); slot && slot->native.active()) {
            // Ensure SDL's TLS knows ctx_ is current on this thread, then switch the draw/read EGL surface to the
            // embedded child surface.
            if (SDL_GL_GetCurrentContext() != ctx_ && !SDL_GL_MakeCurrent(dummy_, ctx_))
                return false;
            return native_egl_.eglMakeCurrent(native_egl_.dpy, slot->native.egl_surface, slot->native.egl_surface,
                                              native_egl_.ctx) != 0;
        }
#endif
        return SDL_GL_MakeCurrent(target, ctx_);
    }

    bool ensure_owner_current(SDL_Window* win) {
        SDL_Window* target = win ? win : (current_win_ ? current_win_ : dummy_);
        if (owner_bound_ && current_win_ == target && SDL_GL_GetCurrentContext() == ctx_)
            return true;
        if (!make_surface_current(target)) {
            SL_ERROR(log_module, "gl make_current: %s", SDL_GetError());
            return false;
        }
        current_win_ = target;
        if (share_ctx_ && std::this_thread::get_id() == owner_thread_)
            owner_bound_ = true;
        return true;
    }

    enum class DeferredKind : uint8_t { buffer, transfer, texture, sampler, shader, pipeline, compute_pipeline, fence };
    struct DeferredRelease {
        DeferredKind kind;
        void* ptr;
    };

    void queue_or_destroy(DeferredKind kind, void* ptr) {
        const bool defer = [&]() {
            const std::lock_guard<std::mutex> lock(deferred_lock_);
            const bool need_owner =
                kind != DeferredKind::transfer && share_ctx_ && std::this_thread::get_id() != owner_thread_;
            if (open_cmd_bufs_ > 0 || need_owner) {
                (void)deferred_.push_back({kind, ptr});
                return true;
            }
            return false;
        }();
        if (defer)
            return;
        if (kind == DeferredKind::transfer) {
            destroy_transfer_locked(static_cast<GlTransfer*>(ptr));
            return;
        }
        ScopedCtx ctx(*this, nullptr, false);
        destroy_one_current(kind, ptr, ctx.ok());
    }

    void destroy_transfer_locked(GlTransfer* rec) {
        mem_free_array(rec->data, rec->desc.size);
        mem_delete(rec);
    }

    void destroy_one_current(DeferredKind kind, void* ptr, bool has_ctx) {
        switch (kind) {
        case DeferredKind::buffer: {
            auto* rec = static_cast<GlBuffer*>(ptr);
            if (rec->id) {
                invalidate_buffer_state(main_state_, rec);
                invalidate_buffer_state(share_state_, rec);
                if (has_ctx)
                    gl_.deleteBuffers(1, &rec->id);
            }
            mem_delete(rec);
            break;
        }
        case DeferredKind::transfer: destroy_transfer_locked(static_cast<GlTransfer*>(ptr)); break;
        case DeferredKind::texture: {
            auto* rec = static_cast<GlTexture*>(ptr);
            if (rec->id) {
                invalidate_texture_state(main_state_, rec->id);
                invalidate_texture_state(share_state_, rec->id);
                if (has_ctx) {
                    invalidate_fbo_cache_for(rec->id, rec->renderbuffer);
                    if (rec->renderbuffer)
                        gl_.deleteRenderbuffers(1, &rec->id);
                    else
                        gl_.deleteTextures(1, &rec->id);
                }
            }
            mem_delete(rec);
            break;
        }
        case DeferredKind::sampler: {
            auto* rec = static_cast<GlSampler*>(ptr);
            if (rec->id) {
                invalidate_sampler_state(main_state_, rec->id);
                invalidate_sampler_state(share_state_, rec->id);
                if (has_ctx)
                    gl_.deleteSamplers(1, &rec->id);
            }
            mem_delete(rec);
            break;
        }
        case DeferredKind::shader: {
            auto* rec = static_cast<GlShader*>(ptr);
            if (has_ctx && rec->id)
                gl_.deleteShader(rec->id);
            mem_delete(rec);
            break;
        }
        case DeferredKind::pipeline: {
            auto* rec = static_cast<GlPipeline*>(ptr);
            invalidate_pipeline_state(main_state_, rec);
            invalidate_pipeline_state(share_state_, rec);
            if (has_ctx && rec->program)
                gl_.deleteProgram(rec->program);
            mem_delete(rec);
            break;
        }
        case DeferredKind::compute_pipeline: {
            auto* rec = static_cast<GlComputePipeline*>(ptr);
            if (main_state_.cur_program == rec->program)
                main_state_.cur_program = 0;
            if (share_state_.cur_program == rec->program)
                share_state_.cur_program = 0;
            if (has_ctx && rec->program)
                gl_.deleteProgram(rec->program);
            mem_delete(rec);
            break;
        }
        case DeferredKind::fence: {
            auto* rec = static_cast<GlFence*>(ptr);
            if (has_ctx && rec->sync)
                gl_.deleteSync(rec->sync);
            mem_delete(rec);
            break;
        }
        }
    }

    // Must be called under gl_lock_ on owner_thread_ (or fallback single-context).
    void flush_deferred_releases_locked() {
        Vector<DeferredRelease> todo;
        {
            const std::lock_guard<std::mutex> lock(deferred_lock_);
            if (deferred_.empty())
                return;
            todo.swap(deferred_);
        }
        const bool ok = ensure_owner_current(nullptr);
        for (const DeferredRelease& r : todo)
            destroy_one_current(r.kind, r.ptr, ok);
        if (ok && !owner_bound_)
            SDL_GL_MakeCurrent(dummy_, nullptr);
    }

    void finish_cmd_buf() {
        bool should_flush = false;
        {
            const std::lock_guard<std::mutex> lock(deferred_lock_);
            if (open_cmd_bufs_ > 0)
                --open_cmd_bufs_;
            should_flush = open_cmd_bufs_ == 0 && !deferred_.empty() &&
                           (!share_ctx_ || std::this_thread::get_id() == owner_thread_);
        }
        if (should_flush) {
            const std::lock_guard<std::mutex> lock(gl_lock_);
            flush_deferred_releases_locked();
        }
    }

    struct FboKey {
        uint32_t color_count = 0;
        GLuint color_id[max_color_targets] = {};
        uint32_t color_mip[max_color_targets] = {};
        uint32_t color_layer[max_color_targets] = {};
        bool color_rb[max_color_targets] = {};
        GLuint depth_id = 0;
        uint32_t depth_layer = 0;
        bool depth_rb = false;
        bool depth_stencil = false;

        bool operator==(const FboKey& o) const {
            if (color_count != o.color_count || depth_id != o.depth_id || depth_layer != o.depth_layer ||
                depth_rb != o.depth_rb || depth_stencil != o.depth_stencil)
                return false;
            for (uint32_t i = 0; i < color_count; ++i)
                if (color_id[i] != o.color_id[i] || color_mip[i] != o.color_mip[i] ||
                    color_layer[i] != o.color_layer[i] || color_rb[i] != o.color_rb[i])
                    return false;
            return true;
        }
    };

    struct FboEntry {
        FboKey key{};
        GLuint fbo = 0;
        uint64_t used = 0;
        bool valid = false;
        bool draw_buf_ready = false;
        bool read_buf_ready = false;
    };

    struct GlCtxState {
        GLuint vao = 0;
        GLuint draw_fbo = 0;
        GLuint read_fbo = 0;
        GLuint uniform_ubo = 0;
        FboEntry fbo_cache[gl_fbo_cache_size];
        uint64_t fbo_use_counter = 0;
        uint32_t enabled_attribs = 0;
        uint32_t attrib_divisor_mask = 0;
        bool state_valid = false;
        GLuint cur_program = 0;
        const GlPipeline* last_pipe = nullptr;
        bool last_to_fbo = true;
        bool cull_enabled = false;
        GLenum cull_mode = 0;
        GLenum front_face = GL_CCW;
        GLenum fill_mode = GL_FILL;
        bool poly_offset_enabled = false;
        bool poly_offset_valid = false;
        float poly_slope = 0.0f;
        float poly_const = 0.0f;
        bool depth_clamp_enabled = false;
        bool depth_test_enabled = false;
        GLenum depth_func = 0;
        bool depth_write = true;
        bool stencil_test_enabled = false;
        bool scissor_enabled = false;
        bool scissor_known = false;
        bool srgb_enabled = false;
        bool srgb_known = false;
        uint8_t color_mask_valid = 0;
        uint8_t blend_enable_valid = 0;
        uint8_t blend_func_valid = 0;
        uint8_t blend_eq_valid = 0;
        uint8_t color_mask[max_color_targets] = {};
        bool blend_enabled[max_color_targets] = {};
        BlendFactor src_color[max_color_targets] = {};
        BlendFactor dst_color[max_color_targets] = {};
        BlendFactor src_alpha[max_color_targets] = {};
        BlendFactor dst_alpha[max_color_targets] = {};
        BlendOp color_op[max_color_targets] = {};
        BlendOp alpha_op[max_color_targets] = {};
        GLuint bound_ebo = 0;
        GLuint bound_vbo = 0;
        GLuint bound_indirect_buf = 0;
        bool vlayout_valid = false;
        VertexLayout vlayout_cur{};
        BufferBinding vlayout_vbufs[max_vertex_buffers] = {};
        uint32_t vlayout_base_inst = 0;
        GLuint bound_vbuf_id[max_vertex_buffers] = {};
        uintptr_t bound_vbuf_off[max_vertex_buffers] = {};
        uint32_t bound_vbuf_stride[max_vertex_buffers] = {};
        bool vp_known = false;
        float vp_x = 0.0f, vp_y = 0.0f, vp_w = 0.0f, vp_h = 0.0f;
        bool depth_range_known = false;
        float depth_min = 0.0f, depth_max = 1.0f;
        bool sc_rect_known = false;
        int32_t sc_x = 0, sc_y = 0, sc_w = 0, sc_h = 0;
        uint32_t active_tex_unit = 0;
        GLuint bound_tex_id[32] = {};
        GLenum bound_tex_target[32] = {};
        GLuint bound_sampler[32] = {};
        GLuint bound_ssbo[16] = {};
        GLuint bound_draw_fbo = 0;
        GLuint bound_read_fbo = 0;
        bool draw_fbo_known = false;
        bool read_fbo_known = false;
        bool vao_bound = false;
    };

    static void invalidate_active_tex_unit(GlCtxState& st) {
        if (st.active_tex_unit < 32) {
            st.bound_tex_id[st.active_tex_unit] = 0;
            st.bound_tex_target[st.active_tex_unit] = 0;
        }
    }
    static bool vertex_layout_equal(const VertexLayout& a, const VertexLayout& b) {
        if (a.buffer_count != b.buffer_count || a.attribute_count != b.attribute_count)
            return false;
        for (uint32_t i = 0; i < a.buffer_count; ++i)
            if (a.buffers[i].stride != b.buffers[i].stride || a.buffers[i].per_instance != b.buffers[i].per_instance)
                return false;
        for (uint32_t i = 0; i < a.attribute_count; ++i)
            if (a.attributes[i].location != b.attributes[i].location ||
                a.attributes[i].buffer != b.attributes[i].buffer || a.attributes[i].format != b.attributes[i].format ||
                a.attributes[i].offset != b.attributes[i].offset)
                return false;
        return true;
    }

    static void invalidate_buffer_state(GlCtxState& st, const GlBuffer* buf) {
        if (st.bound_ebo == buf->id)
            st.bound_ebo = 0;
        if (st.bound_vbo == buf->id)
            st.bound_vbo = 0;
        if (st.bound_indirect_buf == buf->id)
            st.bound_indirect_buf = 0;
        for (GLuint& s : st.bound_ssbo)
            if (s == buf->id)
                s = 0;
        for (uint32_t i = 0; i < max_vertex_buffers; ++i) {
            if (st.bound_vbuf_id[i] == buf->id) {
                st.bound_vbuf_id[i] = 0;
                st.bound_vbuf_off[i] = 0;
                st.bound_vbuf_stride[i] = 0;
            }
            if (st.vlayout_vbufs[i].buffer == reinterpret_cast<const Buffer*>(buf)) {
                st.vlayout_vbufs[i] = {};
                st.vlayout_valid = false;
            }
        }
    }
    static void invalidate_texture_state(GlCtxState& st, GLuint id) {
        for (uint32_t i = 0; i < 32; ++i)
            if (st.bound_tex_id[i] == id) {
                st.bound_tex_id[i] = 0;
                st.bound_tex_target[i] = 0;
            }
    }
    static void invalidate_sampler_state(GlCtxState& st, GLuint id) {
        for (GLuint& s : st.bound_sampler)
            if (s == id)
                s = 0;
    }
    static void invalidate_pipeline_state(GlCtxState& st, const GlPipeline* pipe) {
        if (st.last_pipe == pipe)
            st.last_pipe = nullptr;
        if (pipe->program && st.cur_program == pipe->program)
            st.cur_program = 0;
    }

    void invalidate_fbo_cache_in(GlCtxState& st, GLuint id, bool renderbuffer, bool delete_now) {
        for (FboEntry& e : st.fbo_cache) {
            if (!e.fbo || !e.valid)
                continue;
            bool match = e.key.depth_id == id && e.key.depth_rb == renderbuffer;
            for (uint32_t i = 0; !match && i < e.key.color_count; ++i)
                match = e.key.color_id[i] == id && e.key.color_rb[i] == renderbuffer;
            if (match) {
                if (st.bound_draw_fbo == e.fbo)
                    st.draw_fbo_known = false;
                if (st.bound_read_fbo == e.fbo)
                    st.read_fbo_known = false;
                if (delete_now) {
                    gl_.deleteFramebuffers(1, &e.fbo);
                    e = {};
                } else {
                    // Mark invalid; share_ctx_ will reuse the GLuint FBO handle on its next bind.
                    e.valid = false;
                    e.draw_buf_ready = false;
                    e.read_buf_ready = false;
                }
            }
        }
    }

    void invalidate_fbo_cache_for(GLuint id, bool renderbuffer) {
        invalidate_fbo_cache_in(main_state_, id, renderbuffer, true);
        invalidate_fbo_cache_in(share_state_, id, renderbuffer, false);
    }

    GLuint ensure_buffer(GlBuffer* buf) {
        if (buf && !buf->id) {
            gl_.genBuffers(1, &buf->id);
            gl_.bindBuffer(GL_COPY_WRITE_BUFFER, buf->id);
            gl_.bufferData(GL_COPY_WRITE_BUFFER, static_cast<GLsizeiptr>(buf->desc.size), nullptr, GL_DYNAMIC_DRAW);
            gl_.bindBuffer(GL_COPY_WRITE_BUFFER, 0);
        }
        return buf ? buf->id : 0;
    }

    void drain_dead_syncs_locked() {
        Vector<GLsync> todo;
        {
            const std::lock_guard<std::mutex> lock(sync_lock_);
            if (dead_syncs_.empty())
                return;
            todo.swap(dead_syncs_);
        }
        for (GLsync s : todo)
            gl_.deleteSync(s);
    }

    void push_share_sync(GLsync sync) {
        GLsync old = nullptr;
        {
            const std::lock_guard<std::mutex> lock(sync_lock_);
            old = pending_share_sync_;
            pending_share_sync_ = sync;
        }
        if (old)
            gl_.deleteSync(old);
    }

    void wait_share_syncs_locked() {
        GLsync sync = nullptr;
        {
            const std::lock_guard<std::mutex> lock(sync_lock_);
            sync = pending_share_sync_;
            pending_share_sync_ = nullptr;
        }
        if (sync) {
            gl_.waitSync(sync, 0, GL_TIMEOUT_IGNORED);
            gl_.deleteSync(sync);
        }
    }

    bool try_defer_submit(GlCmdBuf* cb) {
        if (!share_ctx_ || std::this_thread::get_id() == owner_thread_ || cb->oom || !cb->buffer_copy_only ||
            cb->present_window || cb->cmds.empty())
            return false;
        // Calculate total inline payload size for upload_buffer commands; cap to keep deferred memory bounded.
        size_t total_bytes = 0;
        for (const GlCmd& c : cb->cmds)
            if (c.kind == CmdKind::upload_buffer && !c.buf_xfer.inlined)
                total_bytes += c.buf_xfer.region.size;
        constexpr size_t max_defer_bytes = 4u * 1024u * 1024u;
        if (total_bytes > max_defer_bytes)
            return false;
        {
            const std::lock_guard<std::mutex> lock(pending_submit_lock_);
            if (pending_submits_.size() >= 16)
                return false;
        }
        if (total_bytes > 0) {
            if (!cb->inline_bytes.resize(total_bytes))
                return false;
            size_t off = 0;
            for (GlCmd& c : cb->cmds) {
                if (c.kind == CmdKind::upload_buffer && !c.buf_xfer.inlined) {
                    const auto* xfer = reinterpret_cast<const GlTransfer*>(c.buf_xfer.transfer);
                    std::memcpy(cb->inline_bytes.data() + off, xfer->data + c.buf_xfer.offset, c.buf_xfer.region.size);
                    c.buf_xfer.inlined = true;
                    c.buf_xfer.inline_offset = static_cast<uint32_t>(off);
                    c.buf_xfer.transfer = nullptr;
                    off += c.buf_xfer.region.size;
                }
            }
        }
        {
            const std::lock_guard<std::mutex> lock(pending_submit_lock_);
            if (pending_submits_.size() >= 16 || !pending_submits_.push_back(cb))
                return false;
        }
        return true;
    }

    void exec_buffer_copy_cmds(const GlCmdBuf& cb) {
        for (const GlCmd& c : cb.cmds) {
            if (c.kind == CmdKind::upload_buffer) {
                auto* buf = reinterpret_cast<GlBuffer*>(c.buf_xfer.region.buffer);
                const GLuint id = ensure_buffer(buf);
                const uint8_t* src_ptr =
                    c.buf_xfer.inlined
                        ? (cb.inline_bytes.data() + c.buf_xfer.inline_offset)
                        : (reinterpret_cast<const GlTransfer*>(c.buf_xfer.transfer)->data + c.buf_xfer.offset);
                if (!buf->shadow.empty() && c.buf_xfer.region.offset + c.buf_xfer.region.size <= buf->shadow.size())
                    std::memcpy(buf->shadow.data() + c.buf_xfer.region.offset, src_ptr, c.buf_xfer.region.size);
                gl_.bindBuffer(GL_COPY_WRITE_BUFFER, id);
                if (c.buf_xfer.cycle && c.buf_xfer.region.offset == 0 && c.buf_xfer.region.size == buf->desc.size) {
                    gl_.bufferData(GL_COPY_WRITE_BUFFER, static_cast<GLsizeiptr>(buf->desc.size), src_ptr,
                                   GL_STREAM_DRAW);
                    invalidate_buffer_state(main_state_, buf);
                    invalidate_buffer_state(share_state_, buf);
                } else {
                    if (c.buf_xfer.cycle) {
                        gl_.bufferData(GL_COPY_WRITE_BUFFER, static_cast<GLsizeiptr>(buf->desc.size), nullptr,
                                       GL_STREAM_DRAW);
                        invalidate_buffer_state(main_state_, buf);
                        invalidate_buffer_state(share_state_, buf);
                    }
                    gl_.bufferSubData(GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(c.buf_xfer.region.offset),
                                      static_cast<GLsizeiptr>(c.buf_xfer.region.size), src_ptr);
                }
                gl_.bindBuffer(GL_COPY_WRITE_BUFFER, 0);
            } else if (c.kind == CmdKind::copy_buffer) {
                auto* src = reinterpret_cast<GlBuffer*>(c.copy_buf.src.buffer);
                auto* dst = reinterpret_cast<GlBuffer*>(c.copy_buf.dst);
                const GLuint src_id = ensure_buffer(src);
                const GLuint dst_id = ensure_buffer(dst);
                if (!dst->shadow.empty() && !src->shadow.empty() &&
                    c.copy_buf.src.offset + c.copy_buf.src.size <= src->shadow.size() &&
                    c.copy_buf.dst_offset + c.copy_buf.src.size <= dst->shadow.size())
                    std::memcpy(dst->shadow.data() + c.copy_buf.dst_offset, src->shadow.data() + c.copy_buf.src.offset,
                                c.copy_buf.src.size);
                gl_.bindBuffer(GL_COPY_READ_BUFFER, src_id);
                gl_.bindBuffer(GL_COPY_WRITE_BUFFER, dst_id);
                gl_.copyBufferSubData(
                    GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(c.copy_buf.src.offset),
                    static_cast<GLintptr>(c.copy_buf.dst_offset), static_cast<GLsizeiptr>(c.copy_buf.src.size));
                gl_.bindBuffer(GL_COPY_READ_BUFFER, 0);
                gl_.bindBuffer(GL_COPY_WRITE_BUFFER, 0);
            }
        }
    }

    void drain_pending_submits_locked(GlCtxState&) {
        Vector<GlCmdBuf*> todo;
        {
            const std::lock_guard<std::mutex> lock(pending_submit_lock_);
            if (pending_submits_.empty())
                return;
            todo.swap(pending_submits_);
        }
        for (GlCmdBuf* cb : todo) {
            exec_buffer_copy_cmds(*cb);
            recycle_cmd_buf(cb);
            const std::lock_guard<std::mutex> lock(deferred_lock_);
            if (open_cmd_bufs_ > 0)
                --open_cmd_bufs_;
        }
    }

    void bind_fbo(GlCtxState& st, GLenum target, GLuint fbo) {
        if (target == GL_FRAMEBUFFER) {
            if (st.draw_fbo_known && st.read_fbo_known && st.bound_draw_fbo == fbo && st.bound_read_fbo == fbo)
                return;
            gl_.bindFramebuffer(GL_FRAMEBUFFER, fbo);
            st.bound_draw_fbo = fbo;
            st.bound_read_fbo = fbo;
            st.draw_fbo_known = true;
            st.read_fbo_known = true;
        } else if (target == GL_DRAW_FRAMEBUFFER) {
            if (st.draw_fbo_known && st.bound_draw_fbo == fbo)
                return;
            gl_.bindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
            st.bound_draw_fbo = fbo;
            st.draw_fbo_known = true;
        } else {
            if (st.read_fbo_known && st.bound_read_fbo == fbo)
                return;
            gl_.bindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            st.bound_read_fbo = fbo;
            st.read_fbo_known = true;
        }
    }

    void set_scissor_enabled(GlCtxState& st, bool on) {
        if (st.scissor_known && st.scissor_enabled == on)
            return;
        if (on)
            gl_.enable(GL_SCISSOR_TEST);
        else
            gl_.disable(GL_SCISSOR_TEST);
        st.scissor_enabled = on;
        st.scissor_known = true;
    }

    struct Window {
        SDL_Window* window = nullptr;
        GlTexture image{};
        GlTexture staging{};
#if defined(__linux__)
        NativeWindowSurface native{};
#endif
    };

    void release_window_staging_locked(Window& win) {
        if (!win.staging.id)
            return;
        if (ensure_owner_current(dummy_)) {
            invalidate_texture_state(main_state_, win.staging.id);
            invalidate_texture_state(share_state_, win.staging.id);
            invalidate_fbo_cache_for(win.staging.id, false);
            gl_.deleteTextures(1, &win.staging.id);
            if (!owner_bound_) {
                SDL_GL_MakeCurrent(dummy_, nullptr);
                current_win_ = nullptr;
            }
        }
        win.staging = {};
    }

    bool ensure_window_staging(GlCtxState& st, Window& win, uint32_t w, uint32_t h) {
        if (w == 0 || h == 0)
            return false;
        if (win.staging.id && win.staging.desc.width == w && win.staging.desc.height == h)
            return true;
        if (win.staging.id) {
            invalidate_texture_state(main_state_, win.staging.id);
            invalidate_texture_state(share_state_, win.staging.id);
            invalidate_fbo_cache_for(win.staging.id, false);
            gl_.deleteTextures(1, &win.staging.id);
            win.staging = {};
        }
        gl_.genTextures(1, &win.staging.id);
        if (!win.staging.id)
            return false;
        gl_.bindTexture(GL_TEXTURE_2D, win.staging.id);
        gl_.texParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
        gl_.texParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        gl_.texImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h), 0, GL_RGBA,
                       GL_UNSIGNED_BYTE, nullptr);
        gl_.bindTexture(GL_TEXTURE_2D, 0);
        invalidate_active_tex_unit(st);
        win.staging.target = GL_TEXTURE_2D;
        win.staging.desc = {
            TextureType::tex2d, Format::rgba8_unorm, texture_color_target | texture_sampler, w, h, 1, 1, 1, nullptr};
        return true;
    }

    Window* find_window(const SDL_Window* w) {
        for (Window& entry : windows_)
            if (entry.window == w)
                return &entry;
        return nullptr;
    }
    const Window* find_window(const SDL_Window* w) const { return const_cast<GlDevice*>(this)->find_window(w); }

    GLuint bind_cached_fbo(GlCtxState& st, const RenderPassDesc& pass) {
        FboKey key{};
        key.color_count = pass.color_count;
        for (uint32_t i = 0; i < pass.color_count; ++i) {
            const auto* t = reinterpret_cast<const GlTexture*>(pass.color[i].texture);
            key.color_id[i] = t->id;
            key.color_mip[i] = pass.color[i].mip_level;
            key.color_layer[i] = pass.color[i].layer;
            key.color_rb[i] = t->renderbuffer;
        }
        if (pass.depth.texture) {
            const auto* d = reinterpret_cast<const GlTexture*>(pass.depth.texture);
            key.depth_id = d->id;
            key.depth_layer = pass.depth.layer;
            key.depth_rb = d->renderbuffer;
            key.depth_stencil = format_info(d->desc.format).stencil;
        }
        ++st.fbo_use_counter;
        FboEntry* lru = &st.fbo_cache[0];
        for (FboEntry& e : st.fbo_cache) {
            if (e.valid && e.key == key) {
                e.used = st.fbo_use_counter;
                bind_fbo(st, GL_FRAMEBUFFER, e.fbo);
                if (!e.draw_buf_ready) {
                    if (pass.color_count > 0) {
                        GLenum bufs[max_color_targets] = {};
                        for (uint32_t i = 0; i < pass.color_count; ++i)
                            bufs[i] = GL_COLOR_ATTACHMENT0 + i;
                        gl_.drawBuffers(static_cast<GLsizei>(pass.color_count), bufs);
                    } else {
                        const GLenum none = GL_NONE;
                        gl_.drawBuffers(1, &none);
                    }
                    e.draw_buf_ready = true;
                }
                if (pass.color_count > 0 && !e.read_buf_ready) {
                    gl_.readBuffer(GL_COLOR_ATTACHMENT0);
                    e.read_buf_ready = true;
                }
                return e.fbo;
            }
            if (!e.valid || (lru->valid && e.used < lru->used))
                lru = &e;
        }
        if (!lru->fbo)
            gl_.genFramebuffers(1, &lru->fbo);
        bind_fbo(st, GL_FRAMEBUFFER, lru->fbo);
        reset_fbo(GL_FRAMEBUFFER);
        GLenum bufs[max_color_targets] = {};
        for (uint32_t i = 0; i < pass.color_count; ++i) {
            const ColorAttachment& a = pass.color[i];
            const auto* t = reinterpret_cast<const GlTexture*>(a.texture);
            attach_texture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, t, a.mip_level, a.layer);
            bufs[i] = GL_COLOR_ATTACHMENT0 + i;
        }
        if (pass.color_count > 0) {
            gl_.drawBuffers(static_cast<GLsizei>(pass.color_count), bufs);
            gl_.readBuffer(GL_COLOR_ATTACHMENT0);
        } else {
            const GLenum none = GL_NONE;
            gl_.drawBuffers(1, &none);
            gl_.readBuffer(GL_NONE);
        }
        if (pass.depth.texture) {
            const auto* d = reinterpret_cast<const GlTexture*>(pass.depth.texture);
            const GLenum att = key.depth_stencil ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
            attach_texture(GL_FRAMEBUFFER, att, d, 0, pass.depth.layer);
        }
        lru->key = key;
        lru->used = st.fbo_use_counter;
        lru->valid = true;
        lru->draw_buf_ready = true;
        lru->read_buf_ready = pass.color_count > 0;
        return lru->fbo;
    }

    GLuint bind_cached_single_color_fbo(GlCtxState& st, GLenum target, const GlTexture* tex, uint32_t mip,
                                        uint32_t layer, bool) {
        FboKey key{};
        key.color_count = 1;
        key.color_id[0] = tex->id;
        key.color_mip[0] = mip;
        key.color_layer[0] = layer;
        key.color_rb[0] = tex->renderbuffer;
        ++st.fbo_use_counter;
        FboEntry* lru = &st.fbo_cache[0];
        for (FboEntry& e : st.fbo_cache) {
            if (e.valid && e.key == key) {
                e.used = st.fbo_use_counter;
                bind_fbo(st, target, e.fbo);
                if ((target == GL_READ_FRAMEBUFFER || target == GL_FRAMEBUFFER) && !e.read_buf_ready) {
                    gl_.readBuffer(GL_COLOR_ATTACHMENT0);
                    e.read_buf_ready = true;
                }
                if ((target == GL_DRAW_FRAMEBUFFER || target == GL_FRAMEBUFFER) && !e.draw_buf_ready) {
                    const GLenum db = GL_COLOR_ATTACHMENT0;
                    gl_.drawBuffers(1, &db);
                    e.draw_buf_ready = true;
                }
                return e.fbo;
            }
            if (!e.valid || (lru->valid && e.used < lru->used))
                lru = &e;
        }
        if (!lru->fbo)
            gl_.genFramebuffers(1, &lru->fbo);
        bind_fbo(st, target, lru->fbo);
        reset_fbo(target);
        attach_texture(target, GL_COLOR_ATTACHMENT0, tex, mip, layer);
        lru->draw_buf_ready = false;
        lru->read_buf_ready = false;
        if (target == GL_READ_FRAMEBUFFER || target == GL_FRAMEBUFFER) {
            gl_.readBuffer(GL_COLOR_ATTACHMENT0);
            lru->read_buf_ready = true;
        }
        if (target == GL_DRAW_FRAMEBUFFER || target == GL_FRAMEBUFFER) {
            const GLenum db = GL_COLOR_ATTACHMENT0;
            gl_.drawBuffers(1, &db);
            lru->draw_buf_ready = true;
        }
        lru->key = key;
        lru->used = st.fbo_use_counter;
        lru->valid = true;
        return lru->fbo;
    }

    void drain_timer_queries_locked() {
        if (!has_timers_)
            return;
        while (timer_pending_ > 0) {
            const uint32_t slot = timer_tail_;
            GLint avail = 0;
            gl_.getQueryObjectiv(timer_queries_[slot], GL_QUERY_RESULT_AVAILABLE, &avail);
            if (!avail)
                break;
            GLuint64 elapsed = 0;
            gl_.getQueryObjectui64v(timer_queries_[slot], GL_QUERY_RESULT, &elapsed);
            accum_gpu_ns_ += static_cast<uint64_t>(elapsed);
            const bool ends_frame = timer_ends_frame_[slot];
            timer_tail_ = (timer_tail_ + 1u) % gl_timer_ring_size;
            --timer_pending_;
            if (ends_frame) {
                last_gpu_ns_.store(accum_gpu_ns_, std::memory_order_relaxed);
                gpu_time_seq_.fetch_add(1, std::memory_order_release);
                accum_gpu_ns_ = 0;
            }
        }
    }

    void attach_texture(GLenum fbo_target, GLenum attachment, const GlTexture* tex, uint32_t mip, uint32_t layer) {
        if (tex->renderbuffer) {
            gl_.framebufferRenderbuffer(fbo_target, attachment, GL_RENDERBUFFER, tex->id);
        } else if (tex->desc.type == TextureType::tex2d) {
            gl_.framebufferTexture2D(fbo_target, attachment, tex->target, tex->id, static_cast<GLint>(mip));
        } else if (tex->desc.type == TextureType::cube) {
            gl_.framebufferTexture2D(fbo_target, attachment, GL_TEXTURE_CUBE_MAP_POSITIVE_X + layer, tex->id,
                                     static_cast<GLint>(mip));
        } else {
            gl_.framebufferTextureLayer(fbo_target, attachment, tex->id, static_cast<GLint>(mip),
                                        static_cast<GLint>(layer));
        }
    }

    void reset_fbo(GLenum fbo_target) {
        for (uint32_t i = 0; i < max_color_targets; ++i)
            gl_.framebufferTexture2D(fbo_target, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, 0, 0);
        gl_.framebufferTexture2D(fbo_target, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
        gl_.framebufferTexture2D(fbo_target, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
    }

    void apply_vertex_layout(GlCtxState& st, const GlPipeline* pipe, const BufferBinding* vbufs,
                             uint32_t base_instance = 0) {
        const VertexLayout& layout = pipe->desc.vertex_layout;
        const bool same_layout = st.vlayout_valid && vertex_layout_equal(st.vlayout_cur, layout);
        const bool use_attrib_binding = gl_.bindVertexBuffer && gl_.vertexAttribFormat && gl_.vertexAttribIFormat &&
                                        gl_.vertexAttribBinding && gl_.vertexBindingDivisor;
        if (use_attrib_binding) {
            if (!same_layout) {
                uint32_t new_mask = 0;
                for (uint32_t i = 0; i < layout.attribute_count; ++i) {
                    const VertexAttribute& a = layout.attributes[i];
                    const GlVertexAttribFmt fmt = to_gl_vertex_format(a.format);
                    const uint32_t bit = 1u << a.location;
                    new_mask |= bit;
                    if ((st.enabled_attribs & bit) == 0)
                        gl_.enableVertexAttribArray(a.location);
                    if (fmt.integer)
                        gl_.vertexAttribIFormat(a.location, fmt.size, fmt.type, a.offset);
                    else
                        gl_.vertexAttribFormat(a.location, fmt.size, fmt.type, fmt.normalized, a.offset);
                    gl_.vertexAttribBinding(a.location, a.buffer);
                }
                uint32_t to_disable = st.enabled_attribs & ~new_mask;
                while (to_disable) {
                    const uint32_t loc = static_cast<uint32_t>(std::countr_zero(to_disable));
                    gl_.disableVertexAttribArray(loc);
                    to_disable &= to_disable - 1u;
                }
                for (uint32_t i = 0; i < layout.buffer_count; ++i) {
                    const uint32_t bit = 1u << i;
                    const bool want_div = layout.buffers[i].per_instance;
                    const bool have_div = (st.attrib_divisor_mask & bit) != 0;
                    if (want_div != have_div) {
                        gl_.vertexBindingDivisor(i, want_div ? 1u : 0u);
                        if (want_div)
                            st.attrib_divisor_mask |= bit;
                        else
                            st.attrib_divisor_mask &= ~bit;
                    }
                }
                st.enabled_attribs = new_mask;
                st.vlayout_cur = layout;
                st.vlayout_valid = true;
            }
            for (uint32_t i = 0; i < layout.buffer_count; ++i) {
                const BufferBinding& vb = vbufs[i];
                const GLuint vbo = vb.buffer ? ensure_buffer(reinterpret_cast<GlBuffer*>(vb.buffer)) : 0;
                const uint32_t stride = layout.buffers[i].stride;
                const uintptr_t inst_off = layout.buffers[i].per_instance
                                               ? static_cast<uintptr_t>(base_instance) * static_cast<uintptr_t>(stride)
                                               : 0u;
                const uintptr_t off = static_cast<uintptr_t>(vb.offset) + inst_off;
                if (st.bound_vbuf_id[i] != vbo || st.bound_vbuf_off[i] != off || st.bound_vbuf_stride[i] != stride) {
                    gl_.bindVertexBuffer(i, vbo, static_cast<GLintptr>(off), static_cast<GLsizei>(stride));
                    st.bound_vbuf_id[i] = vbo;
                    st.bound_vbuf_off[i] = off;
                    st.bound_vbuf_stride[i] = stride;
                }
                st.vlayout_vbufs[i] = vb;
            }
            st.vlayout_base_inst = base_instance;
            return;
        }

        if (same_layout && st.vlayout_base_inst == base_instance) {
            bool same = true;
            for (uint32_t i = 0; i < layout.buffer_count; ++i) {
                if (st.vlayout_vbufs[i].buffer != vbufs[i].buffer || st.vlayout_vbufs[i].offset != vbufs[i].offset) {
                    same = false;
                    break;
                }
            }
            if (same)
                return;
        }
        uint32_t new_mask = 0;
        for (uint32_t i = 0; i < layout.attribute_count; ++i) {
            const VertexAttribute& a = layout.attributes[i];
            const BufferBinding& vb = vbufs[a.buffer];
            if (!vb.buffer)
                continue;
            auto* buf = reinterpret_cast<GlBuffer*>(vb.buffer);
            const GLuint vbo = ensure_buffer(buf);
            const GlVertexAttribFmt fmt = to_gl_vertex_format(a.format);
            const uint32_t stride = layout.buffers[a.buffer].stride;
            const bool per_inst = layout.buffers[a.buffer].per_instance;
            const uintptr_t inst_off =
                per_inst ? static_cast<uintptr_t>(base_instance) * static_cast<uintptr_t>(stride) : 0u;
            const uintptr_t ptr = static_cast<uintptr_t>(vb.offset) + inst_off + a.offset;
            if (vbo != st.bound_vbo) {
                gl_.bindBuffer(GL_ARRAY_BUFFER, vbo);
                st.bound_vbo = vbo;
            }
            const uint32_t bit = 1u << a.location;
            new_mask |= bit;
            if ((st.enabled_attribs & bit) == 0)
                gl_.enableVertexAttribArray(a.location);
            if (fmt.integer)
                gl_.vertexAttribIPointer(a.location, fmt.size, fmt.type, static_cast<GLsizei>(stride),
                                         reinterpret_cast<const void*>(ptr));
            else
                gl_.vertexAttribPointer(a.location, fmt.size, fmt.type, fmt.normalized, static_cast<GLsizei>(stride),
                                        reinterpret_cast<const void*>(ptr));
            const bool want_div = per_inst;
            const bool have_div = (st.attrib_divisor_mask & bit) != 0;
            if (want_div != have_div) {
                gl_.vertexAttribDivisor(a.location, want_div ? 1u : 0u);
                if (want_div)
                    st.attrib_divisor_mask |= bit;
                else
                    st.attrib_divisor_mask &= ~bit;
            }
        }
        uint32_t to_disable = st.enabled_attribs & ~new_mask;
        while (to_disable) {
            const uint32_t loc = static_cast<uint32_t>(std::countr_zero(to_disable));
            gl_.disableVertexAttribArray(loc);
            to_disable &= to_disable - 1u;
        }
        st.enabled_attribs = new_mask;
        st.vlayout_cur = layout;
        st.vlayout_valid = true;
        st.vlayout_base_inst = base_instance;
        for (uint32_t i = 0; i < layout.buffer_count; ++i)
            st.vlayout_vbufs[i] = vbufs[i];
    }

    void apply_pipeline_state(GlCtxState& st, const GlPipeline* pipe, bool to_fbo) {
        if (st.state_valid && st.last_pipe == pipe && st.last_to_fbo == to_fbo)
            return;

        gl_.useProgram(pipe->program);
        st.cur_program = pipe->program;
        const float want_flip = to_fbo ? -1.0f : 1.0f;
        if (pipe->y_flip_loc >= 0 && pipe->last_y_flip != want_flip) {
            gl_.uniform1f(pipe->y_flip_loc, want_flip);
            pipe->last_y_flip = want_flip;
        }

        const bool init = !st.state_valid;
        const RasterizerState& r = pipe->desc.rasterizer;
        const bool want_cull = r.cull != CullMode::none;
        if (init || st.cull_enabled != want_cull) {
            if (want_cull)
                gl_.enable(GL_CULL_FACE);
            else
                gl_.disable(GL_CULL_FACE);
            st.cull_enabled = want_cull;
        }
        if (want_cull) {
            const GLenum mode = r.cull == CullMode::front ? GL_FRONT : GL_BACK;
            if (init || st.cull_mode != mode) {
                gl_.cullFace(mode);
                st.cull_mode = mode;
            }
        }
        // Flipping clip Y for FBO rendering flips triangle winding handedness, so invert front face to compensate.
        const bool ccw = r.front_face == FrontFace::counter_clockwise;
        const GLenum ff = (ccw ^ to_fbo) ? GL_CCW : GL_CW;
        if (init || st.front_face != ff) {
            gl_.frontFace(ff);
            st.front_face = ff;
        }
        if (gl_.polygonMode && !es_) {
            const GLenum fm = r.fill == FillMode::line ? GL_LINE : GL_FILL;
            if (init || st.fill_mode != fm) {
                gl_.polygonMode(GL_FRONT_AND_BACK, fm);
                st.fill_mode = fm;
            }
        }
        if (init || st.poly_offset_enabled != r.depth_bias) {
            if (r.depth_bias)
                gl_.enable(GL_POLYGON_OFFSET_FILL);
            else
                gl_.disable(GL_POLYGON_OFFSET_FILL);
            st.poly_offset_enabled = r.depth_bias;
        }
        if (r.depth_bias && (init || !st.poly_offset_valid || st.poly_slope != r.depth_bias_slope ||
                             st.poly_const != r.depth_bias_constant)) {
            gl_.polygonOffset(r.depth_bias_slope, r.depth_bias_constant);
            st.poly_slope = r.depth_bias_slope;
            st.poly_const = r.depth_bias_constant;
            st.poly_offset_valid = true;
        }
        if (caps_.depth_clamp && (init || st.depth_clamp_enabled != r.depth_clamp)) {
            if (r.depth_clamp)
                gl_.enable(GL_DEPTH_CLAMP);
            else
                gl_.disable(GL_DEPTH_CLAMP);
            st.depth_clamp_enabled = r.depth_clamp;
        }

        const DepthStencilState& ds = pipe->desc.depth_stencil;
        if (init || st.depth_test_enabled != ds.depth_test) {
            if (ds.depth_test)
                gl_.enable(GL_DEPTH_TEST);
            else
                gl_.disable(GL_DEPTH_TEST);
            st.depth_test_enabled = ds.depth_test;
        }
        if (ds.depth_test) {
            const GLenum df = to_gl_compare(ds.depth_compare);
            if (init || st.depth_func != df) {
                gl_.depthFunc(df);
                st.depth_func = df;
            }
        }
        if (init || st.depth_write != ds.depth_write) {
            gl_.depthMask(ds.depth_write ? GL_TRUE : GL_FALSE);
            st.depth_write = ds.depth_write;
        }
        if (init || st.stencil_test_enabled != ds.stencil_test) {
            if (ds.stencil_test)
                gl_.enable(GL_STENCIL_TEST);
            else
                gl_.disable(GL_STENCIL_TEST);
            st.stencil_test_enabled = ds.stencil_test;
        }
        if (ds.stencil_test) {
            gl_.stencilFuncSeparate(GL_FRONT, to_gl_compare(ds.front.compare), stencil_ref_, ds.stencil_read_mask);
            gl_.stencilFuncSeparate(GL_BACK, to_gl_compare(ds.back.compare), stencil_ref_, ds.stencil_read_mask);
            gl_.stencilOpSeparate(GL_FRONT, to_gl_stencil_op(ds.front.fail), to_gl_stencil_op(ds.front.depth_fail),
                                  to_gl_stencil_op(ds.front.pass));
            gl_.stencilOpSeparate(GL_BACK, to_gl_stencil_op(ds.back.fail), to_gl_stencil_op(ds.back.depth_fail),
                                  to_gl_stencil_op(ds.back.pass));
            gl_.stencilMaskSeparate(GL_FRONT_AND_BACK, ds.stencil_write_mask);
        }

        for (uint32_t i = 0; i < pipe->desc.color_target_count; ++i) {
            const ColorTarget& t = pipe->desc.color_targets[i];
            const uint8_t bit = static_cast<uint8_t>(1u << i);
            const uint8_t m = t.write_mask == 0 ? (write_r | write_g | write_b | write_a) : t.write_mask;
            if (init || (st.color_mask_valid & bit) == 0 || st.color_mask[i] != m) {
                const GLboolean r_m = (m & write_r) ? GL_TRUE : GL_FALSE;
                const GLboolean g_m = (m & write_g) ? GL_TRUE : GL_FALSE;
                const GLboolean b_m = (m & write_b) ? GL_TRUE : GL_FALSE;
                const GLboolean a_m = (m & write_a) ? GL_TRUE : GL_FALSE;
                if (gl_.colorMaski)
                    gl_.colorMaski(i, r_m, g_m, b_m, a_m);
                else if (i == 0)
                    gl_.colorMask(r_m, g_m, b_m, a_m);
                st.color_mask[i] = m;
                st.color_mask_valid |= bit;
            }
            if (init || (st.blend_enable_valid & bit) == 0 || st.blend_enabled[i] != t.blend) {
                if (gl_.enablei && gl_.disablei) {
                    if (t.blend)
                        gl_.enablei(GL_BLEND, i);
                    else
                        gl_.disablei(GL_BLEND, i);
                } else if (i == 0) {
                    if (t.blend)
                        gl_.enable(GL_BLEND);
                    else
                        gl_.disable(GL_BLEND);
                }
                st.blend_enabled[i] = t.blend;
                st.blend_enable_valid |= bit;
            }
            if (t.blend) {
                if (init || (st.blend_func_valid & bit) == 0 || st.src_color[i] != t.src_color ||
                    st.dst_color[i] != t.dst_color || st.src_alpha[i] != t.src_alpha ||
                    st.dst_alpha[i] != t.dst_alpha) {
                    if (gl_.blendFuncSeparatei)
                        gl_.blendFuncSeparatei(i, to_gl_blend_factor(t.src_color), to_gl_blend_factor(t.dst_color),
                                               to_gl_blend_factor(t.src_alpha), to_gl_blend_factor(t.dst_alpha));
                    else if (i == 0)
                        gl_.blendFuncSeparate(to_gl_blend_factor(t.src_color), to_gl_blend_factor(t.dst_color),
                                              to_gl_blend_factor(t.src_alpha), to_gl_blend_factor(t.dst_alpha));
                    st.src_color[i] = t.src_color;
                    st.dst_color[i] = t.dst_color;
                    st.src_alpha[i] = t.src_alpha;
                    st.dst_alpha[i] = t.dst_alpha;
                    st.blend_func_valid |= bit;
                }
                if (init || (st.blend_eq_valid & bit) == 0 || st.color_op[i] != t.color_op ||
                    st.alpha_op[i] != t.alpha_op) {
                    if (gl_.blendEquationSeparatei)
                        gl_.blendEquationSeparatei(i, to_gl_blend_op(t.color_op), to_gl_blend_op(t.alpha_op));
                    else if (i == 0)
                        gl_.blendEquationSeparate(to_gl_blend_op(t.color_op), to_gl_blend_op(t.alpha_op));
                    st.color_op[i] = t.color_op;
                    st.alpha_op[i] = t.alpha_op;
                    st.blend_eq_valid |= bit;
                }
            }
        }
        st.state_valid = true;
        st.last_pipe = pipe;
        st.last_to_fbo = to_fbo;
    }

    void exec_upload_texture(GlCtxState& st, const TextureTransfer& src, const TextureRegion& dst) {
        const auto* xfer = reinterpret_cast<const GlTransfer*>(src.transfer);
        const auto* tex = reinterpret_cast<const GlTexture*>(dst.texture);
        const GlFormat fmt = to_gl_format(tex->desc.format, es_);
        const uint8_t* bytes = xfer->data + src.offset;
        gl_.bindTexture(tex->target, tex->id);
        gl_.pixelStorei(GL_UNPACK_ALIGNMENT, 1);
        gl_.pixelStorei(GL_UNPACK_ROW_LENGTH, static_cast<GLint>(src.row_texels));
        gl_.pixelStorei(GL_UNPACK_IMAGE_HEIGHT, static_cast<GLint>(src.layer_rows));
        if (tex->desc.type == TextureType::tex2d) {
            if (fmt.compressed) {
                const uint32_t sz = format_bytes(tex->desc.format, dst.width, dst.height);
                gl_.compressedTexSubImage2D(GL_TEXTURE_2D, static_cast<GLint>(dst.mip_level), static_cast<GLint>(dst.x),
                                            static_cast<GLint>(dst.y), static_cast<GLsizei>(dst.width),
                                            static_cast<GLsizei>(dst.height), fmt.internal, static_cast<GLsizei>(sz),
                                            bytes);
            } else {
                gl_.texSubImage2D(GL_TEXTURE_2D, static_cast<GLint>(dst.mip_level), static_cast<GLint>(dst.x),
                                  static_cast<GLint>(dst.y), static_cast<GLsizei>(dst.width),
                                  static_cast<GLsizei>(dst.height), fmt.format, fmt.type, bytes);
            }
        } else if (tex->desc.type == TextureType::cube) {
            const GLenum face = GL_TEXTURE_CUBE_MAP_POSITIVE_X + dst.layer;
            if (fmt.compressed) {
                const uint32_t sz = format_bytes(tex->desc.format, dst.width, dst.height);
                gl_.compressedTexSubImage2D(face, static_cast<GLint>(dst.mip_level), static_cast<GLint>(dst.x),
                                            static_cast<GLint>(dst.y), static_cast<GLsizei>(dst.width),
                                            static_cast<GLsizei>(dst.height), fmt.internal, static_cast<GLsizei>(sz),
                                            bytes);
            } else {
                gl_.texSubImage2D(face, static_cast<GLint>(dst.mip_level), static_cast<GLint>(dst.x),
                                  static_cast<GLint>(dst.y), static_cast<GLsizei>(dst.width),
                                  static_cast<GLsizei>(dst.height), fmt.format, fmt.type, bytes);
            }
        } else {
            const GLint zoff =
                tex->desc.type == TextureType::tex3d ? static_cast<GLint>(dst.z) : static_cast<GLint>(dst.layer);
            gl_.texSubImage3D(tex->target, static_cast<GLint>(dst.mip_level), static_cast<GLint>(dst.x),
                              static_cast<GLint>(dst.y), zoff, static_cast<GLsizei>(dst.width),
                              static_cast<GLsizei>(dst.height), static_cast<GLsizei>(dst.depth), fmt.format, fmt.type,
                              bytes);
        }
        gl_.pixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        gl_.pixelStorei(GL_UNPACK_IMAGE_HEIGHT, 0);
        gl_.bindTexture(tex->target, 0);
        invalidate_active_tex_unit(st);
    }

    void exec_download_texture(GlCtxState& st, const TextureRegion& src, const TextureTransfer& dst) {
        const auto* tex = reinterpret_cast<const GlTexture*>(src.texture);
        const auto* xfer = reinterpret_cast<const GlTransfer*>(dst.transfer);
        const GlFormat fmt = to_gl_format(tex->desc.format, es_);
        bind_fbo(st, GL_READ_FRAMEBUFFER, st.read_fbo);
        reset_fbo(GL_READ_FRAMEBUFFER);
        gl_.pixelStorei(GL_PACK_ALIGNMENT, 1);
        gl_.pixelStorei(GL_PACK_ROW_LENGTH, static_cast<GLint>(dst.row_texels));
        const uint32_t layer_stride = format_bytes(tex->desc.format, dst.row_texels, dst.layer_rows);
        for (uint32_t z = 0; z < src.depth; ++z) {
            const uint32_t slice = tex->desc.type == TextureType::tex3d ? src.z + z : src.layer;
            attach_texture(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, src.mip_level, slice);
            gl_.readBuffer(GL_COLOR_ATTACHMENT0);
            gl_.readPixels(static_cast<GLint>(src.x), static_cast<GLint>(src.y), static_cast<GLsizei>(src.width),
                           static_cast<GLsizei>(src.height), fmt.format, fmt.type,
                           xfer->data + dst.offset + z * layer_stride);
        }
        gl_.pixelStorei(GL_PACK_ROW_LENGTH, 0);
        bind_fbo(st, GL_READ_FRAMEBUFFER, 0);
    }

    void exec_copy_texture(GlCtxState& st, const TextureRegion& src, const TextureLocation& dst) {
        const auto* stex = reinterpret_cast<const GlTexture*>(src.texture);
        const auto* dtex = reinterpret_cast<const GlTexture*>(dst.texture);
        // GL 4.3+ / GLES 3.2 fast path: direct image copy with zero FBO binds or attachment churn.
        if (gl_.copyImageSubData && !stex->renderbuffer && !dtex->renderbuffer &&
            to_gl_format(stex->desc.format, es_).internal == to_gl_format(dtex->desc.format, es_).internal) {
            const GLint sz = static_cast<GLint>(stex->desc.type == TextureType::tex3d ? src.z : src.layer);
            const GLint dz = static_cast<GLint>(dtex->desc.type == TextureType::tex3d ? dst.z : dst.layer);
            gl_.copyImageSubData(stex->id, stex->target, static_cast<GLint>(src.mip_level), static_cast<GLint>(src.x),
                                 static_cast<GLint>(src.y), sz, dtex->id, dtex->target,
                                 static_cast<GLint>(dst.mip_level), static_cast<GLint>(dst.x),
                                 static_cast<GLint>(dst.y), dz, static_cast<GLsizei>(src.width),
                                 static_cast<GLsizei>(src.height), static_cast<GLsizei>(src.depth));
            return;
        }
        const bool depth = format_info(stex->desc.format).depth;
        const GLenum att =
            depth ? (format_info(stex->desc.format).stencil ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT)
                  : GL_COLOR_ATTACHMENT0;
        const GLbitfield mask =
            depth ? (format_info(stex->desc.format).stencil ? (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)
                                                            : GL_DEPTH_BUFFER_BIT)
                  : GL_COLOR_BUFFER_BIT;
        bind_fbo(st, GL_READ_FRAMEBUFFER, st.read_fbo);
        bind_fbo(st, GL_DRAW_FRAMEBUFFER, st.draw_fbo);
        reset_fbo(GL_READ_FRAMEBUFFER);
        reset_fbo(GL_DRAW_FRAMEBUFFER);
        set_scissor_enabled(st, false);
        if (!es_ && (!st.srgb_known || st.srgb_enabled)) {
            gl_.disable(GL_FRAMEBUFFER_SRGB);
            st.srgb_enabled = false;
            st.srgb_known = true;
        }
        for (uint32_t z = 0; z < src.depth; ++z) {
            const uint32_t s_slice = stex->desc.type == TextureType::tex3d ? src.z + z : src.layer;
            const uint32_t d_slice = dtex->desc.type == TextureType::tex3d ? dst.z + z : dst.layer;
            attach_texture(GL_READ_FRAMEBUFFER, att, stex, src.mip_level, s_slice);
            attach_texture(GL_DRAW_FRAMEBUFFER, att, dtex, dst.mip_level, d_slice);
            if (!depth) {
                gl_.readBuffer(GL_COLOR_ATTACHMENT0);
                const GLenum db = GL_COLOR_ATTACHMENT0;
                gl_.drawBuffers(1, &db);
            }
            gl_.blitFramebuffer(
                static_cast<GLint>(src.x), static_cast<GLint>(src.y), static_cast<GLint>(src.x + src.width),
                static_cast<GLint>(src.y + src.height), static_cast<GLint>(dst.x), static_cast<GLint>(dst.y),
                static_cast<GLint>(dst.x + src.width), static_cast<GLint>(dst.y + src.height), mask, GL_NEAREST);
        }
        bind_fbo(st, GL_READ_FRAMEBUFFER, 0);
        bind_fbo(st, GL_DRAW_FRAMEBUFFER, 0);
    }

    void exec_blit(GlCtxState& st, const BlitDesc& desc, bool is_share) {
        const auto* stex = reinterpret_cast<const GlTexture*>(desc.source.texture);
        const auto* dtex = reinterpret_cast<const GlTexture*>(desc.destination.texture);
        set_scissor_enabled(st, false);
        (void)bind_cached_single_color_fbo(st, GL_READ_FRAMEBUFFER, stex, desc.source.mip_level,
                                           stex->desc.type == TextureType::tex3d ? desc.source.z : desc.source.layer,
                                           is_share);

        const bool to_default = dtex->swapchain;
        const bool want_srgb = !to_default && to_gl_format(dtex->desc.format, es_).srgb;
        if (!es_ && (!st.srgb_known || st.srgb_enabled != want_srgb)) {
            if (want_srgb)
                gl_.enable(GL_FRAMEBUFFER_SRGB);
            else
                gl_.disable(GL_FRAMEBUFFER_SRGB);
            st.srgb_enabled = want_srgb;
            st.srgb_known = true;
        }
        if (to_default) {
            bind_fbo(st, GL_DRAW_FRAMEBUFFER, 0);
            if (desc.load == LoadOp::clear) {
                if (!st.state_valid || (st.color_mask_valid & 1u) == 0 ||
                    st.color_mask[0] != (write_r | write_g | write_b | write_a)) {
                    gl_.colorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    st.color_mask[0] = write_r | write_g | write_b | write_a;
                    st.color_mask_valid |= 1u;
                    st.last_pipe = nullptr;
                }
                gl_.clearColor(desc.clear.r, desc.clear.g, desc.clear.b, desc.clear.a);
                gl_.clear(GL_COLOR_BUFFER_BIT);
            }
            const GLint h = static_cast<GLint>(dtex->desc.height);
            // Flip vertically onto default window framebuffer 0 so row 0 lands at the top of the window.
            gl_.blitFramebuffer(static_cast<GLint>(desc.source.x), static_cast<GLint>(desc.source.y),
                                static_cast<GLint>(desc.source.x + desc.source.width),
                                static_cast<GLint>(desc.source.y + desc.source.height),
                                static_cast<GLint>(desc.destination.x), h - static_cast<GLint>(desc.destination.y),
                                static_cast<GLint>(desc.destination.x + desc.destination.width),
                                h - static_cast<GLint>(desc.destination.y + desc.destination.height),
                                GL_COLOR_BUFFER_BIT, desc.filter == Filter::nearest ? GL_NEAREST : GL_LINEAR);
        } else {
            (void)bind_cached_single_color_fbo(
                st, GL_DRAW_FRAMEBUFFER, dtex, desc.destination.mip_level,
                dtex->desc.type == TextureType::tex3d ? desc.destination.z : desc.destination.layer, is_share);
            if (desc.load == LoadOp::clear) {
                if (!st.state_valid || (st.color_mask_valid & 1u) == 0 ||
                    st.color_mask[0] != (write_r | write_g | write_b | write_a)) {
                    gl_.colorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    st.color_mask[0] = write_r | write_g | write_b | write_a;
                    st.color_mask_valid |= 1u;
                    st.last_pipe = nullptr;
                }
                const GLfloat c[4] = {desc.clear.r, desc.clear.g, desc.clear.b, desc.clear.a};
                gl_.clearBufferfv(GL_COLOR, 0, c);
            }
            gl_.blitFramebuffer(static_cast<GLint>(desc.source.x), static_cast<GLint>(desc.source.y),
                                static_cast<GLint>(desc.source.x + desc.source.width),
                                static_cast<GLint>(desc.source.y + desc.source.height),
                                static_cast<GLint>(desc.destination.x), static_cast<GLint>(desc.destination.y),
                                static_cast<GLint>(desc.destination.x + desc.destination.width),
                                static_cast<GLint>(desc.destination.y + desc.destination.height), GL_COLOR_BUFFER_BIT,
                                desc.filter == Filter::nearest ? GL_NEAREST : GL_LINEAR);
        }
    }

    bool execute_cmd_buf(GlCmdBuf* cb, GlFence* fence) {
        if (cb->oom)
            return false;
        ScopedCtx ctx(*this, cb->present_window, cb->present_window == nullptr);
        if (!ctx.ok())
            return false;
        GlCtxState& st = ctx.is_share() ? share_state_ : main_state_;

        // Drain deferred non-owner buffer copies first (strict FIFO order) and wait on any share_ctx_ GPU fences.
        drain_pending_submits_locked(st);
        if (!ctx.is_share()) {
            wait_share_syncs_locked();
            drain_timer_queries_locked();
        }
        const bool time_this =
            !ctx.is_share() && has_timers_ && !cb->cmds.empty() && timer_pending_ < gl_timer_ring_size;
        uint32_t timer_slot = 0;
        if (time_this) {
            timer_slot = (timer_tail_ + timer_pending_) % gl_timer_ring_size;
            gl_.beginQuery(GL_TIME_ELAPSED, timer_queries_[timer_slot]);
        }

        // Upload all uniform data for this command buffer once into the packed ring UBO.
        if (!cb->uniform_bytes.empty()) {
            gl_.bindBuffer(GL_UNIFORM_BUFFER, st.uniform_ubo);
            gl_.bufferData(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(cb->uniform_bytes.size()),
                           cb->uniform_bytes.data(), GL_STREAM_DRAW);
        }

        if (!st.vao_bound) {
            gl_.bindVertexArray(st.vao);
            st.vao_bound = true;
        }
        RenderPassDesc cur_pass{};
        GLuint cur_draw_fbo = 0;
        bool to_fbo = true;
        Window* swapchain_staging_win = nullptr;
        uint32_t pass_w = 0, pass_h = 0;
        const GlPipeline* cur_pipe = nullptr;
        BufferBinding vbufs[max_vertex_buffers] = {};
        BufferBinding ibuf{};
        IndexSize isize = IndexSize::u16;
        bool vbufs_dirty = false;
        bool has_render_pass = false;

        for (const GlCmd& c : cb->cmds) {
            switch (c.kind) {
            case CmdKind::push_uniform: {
                const uint32_t binding = (c.uniform.stage == ShaderStage::compute    ? max_uniform_slots * 2u
                                          : c.uniform.stage == ShaderStage::fragment ? max_uniform_slots
                                                                                     : 0u) +
                                         c.uniform.slot;
                gl_.bindBufferRange(GL_UNIFORM_BUFFER, binding, st.uniform_ubo, static_cast<GLintptr>(c.uniform.offset),
                                    static_cast<GLsizeiptr>(c.uniform.size));
                break;
            }
            case CmdKind::begin_render_pass: {
                has_render_pass = true;
                cur_pass = c.render_pass;
                cur_pipe = nullptr;
                vbufs_dirty = true;
                to_fbo = !(cur_pass.color_count == 1 &&
                           reinterpret_cast<const GlTexture*>(cur_pass.color[0].texture)->swapchain);
                if (cur_pass.color_count > 0) {
                    const auto* t = reinterpret_cast<const GlTexture*>(cur_pass.color[0].texture);
                    pass_w = mip_extent(t->desc.width, cur_pass.color[0].mip_level);
                    pass_h = mip_extent(t->desc.height, cur_pass.color[0].mip_level);
                } else {
                    const auto* d = reinterpret_cast<const GlTexture*>(cur_pass.depth.texture);
                    pass_w = d->desc.width;
                    pass_h = d->desc.height;
                }
                set_scissor_enabled(st, false);
                swapchain_staging_win = nullptr;
                // OpenGL default framebuffer 0 cannot attach a user depth/stencil texture; stage swapchain passes
                // that pair with depth/stencil through a matching offscreen FBO so stencil/depth work identically.
                if (!to_fbo && cur_pass.depth.texture) {
                    const auto* sc = reinterpret_cast<const GlTexture*>(cur_pass.color[0].texture);
                    if (Window* win = find_window(sc->window); win && ensure_window_staging(st, *win, pass_w, pass_h)) {
                        if (cur_pass.color[0].load == LoadOp::load) {
                            if (!es_ && (!st.srgb_known || st.srgb_enabled)) {
                                gl_.disable(GL_FRAMEBUFFER_SRGB);
                                st.srgb_enabled = false;
                                st.srgb_known = true;
                            }
                            bind_fbo(st, GL_READ_FRAMEBUFFER, 0);
                            (void)bind_cached_single_color_fbo(st, GL_DRAW_FRAMEBUFFER, &win->staging, 0, 0,
                                                               ctx.is_share());
                            const GLint iw = static_cast<GLint>(pass_w), ih = static_cast<GLint>(pass_h);
                            gl_.blitFramebuffer(0, ih, iw, 0, 0, 0, iw, ih, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                        }
                        cur_pass.color[0].texture = reinterpret_cast<Texture*>(&win->staging);
                        to_fbo = true;
                        swapchain_staging_win = win;
                    }
                }
                if (!to_fbo) {
                    cur_draw_fbo = 0;
                    bind_fbo(st, GL_FRAMEBUFFER, 0);
                    if (!es_ && (!st.srgb_known || st.srgb_enabled)) {
                        gl_.disable(GL_FRAMEBUFFER_SRGB);
                        st.srgb_enabled = false;
                        st.srgb_known = true;
                    }
                    if (cur_pass.color[0].load == LoadOp::clear) {
                        if (!st.state_valid || (st.color_mask_valid & 1u) == 0 ||
                            st.color_mask[0] != (write_r | write_g | write_b | write_a)) {
                            gl_.colorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                            st.color_mask[0] = write_r | write_g | write_b | write_a;
                            st.color_mask_valid |= 1u;
                            st.last_pipe = nullptr;
                        }
                        gl_.clearColor(cur_pass.color[0].clear.r, cur_pass.color[0].clear.g, cur_pass.color[0].clear.b,
                                       cur_pass.color[0].clear.a);
                        gl_.clear(GL_COLOR_BUFFER_BIT);
                    }
                } else {
                    cur_draw_fbo = bind_cached_fbo(st, cur_pass);
                    bool any_srgb = false;
                    for (uint32_t i = 0; i < cur_pass.color_count; ++i) {
                        const auto* t = reinterpret_cast<const GlTexture*>(cur_pass.color[i].texture);
                        any_srgb = any_srgb || to_gl_format(t->desc.format, es_).srgb;
                    }
                    if (!es_ && (!st.srgb_known || st.srgb_enabled != any_srgb)) {
                        if (any_srgb)
                            gl_.enable(GL_FRAMEBUFFER_SRGB);
                        else
                            gl_.disable(GL_FRAMEBUFFER_SRGB);
                        st.srgb_enabled = any_srgb;
                        st.srgb_known = true;
                    }
                    for (uint32_t i = 0; i < cur_pass.color_count; ++i) {
                        if (cur_pass.color[i].load == LoadOp::clear) {
                            constexpr uint8_t all_rgba = write_r | write_g | write_b | write_a;
                            const uint8_t bit = static_cast<uint8_t>(1u << i);
                            if (!st.state_valid || (st.color_mask_valid & bit) == 0 || st.color_mask[i] != all_rgba) {
                                if (gl_.colorMaski)
                                    gl_.colorMaski(i, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                                else if (i == 0)
                                    gl_.colorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                                st.color_mask[i] = all_rgba;
                                st.color_mask_valid |= bit;
                                st.last_pipe = nullptr;
                            }
                            const Color& cl = cur_pass.color[i].clear;
                            const GLfloat v[4] = {cl.r, cl.g, cl.b, cl.a};
                            gl_.clearBufferfv(GL_COLOR, static_cast<GLint>(i), v);
                        }
                    }
                    if (cur_pass.depth.texture) {
                        const bool has_s = format_info(texture_desc(cur_pass.depth.texture).format).stencil;
                        if (cur_pass.depth.load == LoadOp::clear && has_s &&
                            cur_pass.depth.stencil_load == LoadOp::clear) {
                            if (!st.state_valid || !st.depth_write) {
                                gl_.depthMask(GL_TRUE);
                                st.depth_write = true;
                                st.last_pipe = nullptr;
                            }
                            gl_.stencilMaskSeparate(GL_FRONT_AND_BACK, 0xFF);
                            st.last_pipe = nullptr;
                            gl_.clearBufferfi(GL_DEPTH_STENCIL, 0, cur_pass.depth.clear_depth,
                                              cur_pass.depth.clear_stencil);
                        } else {
                            if (cur_pass.depth.load == LoadOp::clear) {
                                if (!st.state_valid || !st.depth_write) {
                                    gl_.depthMask(GL_TRUE);
                                    st.depth_write = true;
                                    st.last_pipe = nullptr;
                                }
                                gl_.clearBufferfv(GL_DEPTH, 0, &cur_pass.depth.clear_depth);
                            }
                            if (has_s && cur_pass.depth.stencil_load == LoadOp::clear) {
                                gl_.stencilMaskSeparate(GL_FRONT_AND_BACK, 0xFF);
                                st.last_pipe = nullptr;
                                gl_.clearStencil(cur_pass.depth.clear_stencil);
                                gl_.clear(GL_STENCIL_BUFFER_BIT);
                            }
                        }
                    }
                }
                const float fw = static_cast<float>(pass_w);
                const float fh = static_cast<float>(pass_h);
                if (!st.vp_known || st.vp_x != 0.0f || st.vp_y != 0.0f || st.vp_w != fw || st.vp_h != fh) {
                    gl_.viewport(0, 0, static_cast<GLsizei>(pass_w), static_cast<GLsizei>(pass_h));
                    st.vp_x = 0.0f;
                    st.vp_y = 0.0f;
                    st.vp_w = fw;
                    st.vp_h = fh;
                    st.vp_known = true;
                }
                if (!st.depth_range_known || st.depth_min != 0.0f || st.depth_max != 1.0f) {
                    if (gl_.depthRangef)
                        gl_.depthRangef(0.0f, 1.0f);
                    else if (gl_.depthRange)
                        gl_.depthRange(0.0, 1.0);
                    st.depth_min = 0.0f;
                    st.depth_max = 1.0f;
                    st.depth_range_known = true;
                }
                break;
            }
            case CmdKind::bind_pipeline:
                cur_pipe = reinterpret_cast<const GlPipeline*>(c.pipeline);
                if (cur_pipe) {
                    apply_pipeline_state(st, cur_pipe, to_fbo);
                    vbufs_dirty = true;
                }
                break;
            case CmdKind::set_viewport: {
                const GLfloat vx = c.viewport.x;
                const GLfloat vy =
                    to_fbo ? c.viewport.y : static_cast<GLfloat>(pass_h) - (c.viewport.y + c.viewport.height);
                if (!st.vp_known || st.vp_x != vx || st.vp_y != vy || st.vp_w != c.viewport.width ||
                    st.vp_h != c.viewport.height) {
                    if (gl_.viewportIndexedf)
                        gl_.viewportIndexedf(0, vx, vy, c.viewport.width, c.viewport.height);
                    else
                        gl_.viewport(static_cast<GLint>(vx), static_cast<GLint>(vy),
                                     static_cast<GLsizei>(c.viewport.width), static_cast<GLsizei>(c.viewport.height));
                    st.vp_x = vx;
                    st.vp_y = vy;
                    st.vp_w = c.viewport.width;
                    st.vp_h = c.viewport.height;
                    st.vp_known = true;
                }
                if (!st.depth_range_known || st.depth_min != c.viewport.min_depth ||
                    st.depth_max != c.viewport.max_depth) {
                    if (gl_.depthRangef)
                        gl_.depthRangef(c.viewport.min_depth, c.viewport.max_depth);
                    else if (gl_.depthRange)
                        gl_.depthRange(c.viewport.min_depth, c.viewport.max_depth);
                    st.depth_min = c.viewport.min_depth;
                    st.depth_max = c.viewport.max_depth;
                    st.depth_range_known = true;
                }
                break;
            }
            case CmdKind::set_scissor: {
                set_scissor_enabled(st, true);
                const GLint sy = to_fbo ? c.scissor.y : static_cast<GLint>(pass_h) - (c.scissor.y + c.scissor.height);
                if (!st.sc_rect_known || st.sc_x != c.scissor.x || st.sc_y != sy || st.sc_w != c.scissor.width ||
                    st.sc_h != c.scissor.height) {
                    gl_.scissor(c.scissor.x, sy, c.scissor.width, c.scissor.height);
                    st.sc_x = c.scissor.x;
                    st.sc_y = sy;
                    st.sc_w = c.scissor.width;
                    st.sc_h = c.scissor.height;
                    st.sc_rect_known = true;
                }
                break;
            }
            case CmdKind::set_blend_constants: gl_.blendColor(c.color.r, c.color.g, c.color.b, c.color.a); break;
            case CmdKind::set_stencil_reference:
                stencil_ref_ = c.stencil_ref;
                if (cur_pipe && cur_pipe->desc.depth_stencil.stencil_test) {
                    const DepthStencilState& ds = cur_pipe->desc.depth_stencil;
                    gl_.stencilFuncSeparate(GL_FRONT, to_gl_compare(ds.front.compare), stencil_ref_,
                                            ds.stencil_read_mask);
                    gl_.stencilFuncSeparate(GL_BACK, to_gl_compare(ds.back.compare), stencil_ref_,
                                            ds.stencil_read_mask);
                } else {
                    st.last_pipe = nullptr;
                }
                break;
            case CmdKind::bind_vertex_buffers:
                for (uint32_t i = 0; i < c.vbufs.count && c.vbufs.first_slot + i < max_vertex_buffers; ++i)
                    vbufs[c.vbufs.first_slot + i] = c.vbufs.bindings[i];
                vbufs_dirty = true;
                break;
            case CmdKind::bind_index_buffer: {
                ibuf = c.ibuf.binding;
                isize = c.ibuf.size;
                const GLuint ebo = ibuf.buffer ? ensure_buffer(reinterpret_cast<GlBuffer*>(ibuf.buffer)) : 0;
                if (st.bound_ebo != ebo) {
                    gl_.bindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
                    st.bound_ebo = ebo;
                }
                break;
            }
            case CmdKind::bind_samplers: {
                const uint32_t base = c.samplers.stage == ShaderStage::fragment ? max_sampler_bindings : 0u;
                for (uint32_t i = 0; i < c.samplers.count; ++i) {
                    const uint32_t unit = base + c.samplers.first_slot + i;
                    const auto* tex = reinterpret_cast<const GlTexture*>(c.samplers.bindings[i].texture);
                    const auto* smp = reinterpret_cast<const GlSampler*>(c.samplers.bindings[i].sampler);
                    const GLuint tid = tex ? tex->id : 0;
                    const GLenum ttarget = tex ? tex->target : GL_TEXTURE_2D;
                    const GLuint sid = smp ? smp->id : 0;
                    if (unit >= 32 || st.bound_tex_id[unit] != tid ||
                        (tid != 0 && st.bound_tex_target[unit] != ttarget)) {
                        if (gl_.bindTextureUnit && tid != 0) {
                            gl_.bindTextureUnit(unit, tid);
                        } else {
                            if (st.active_tex_unit != unit) {
                                gl_.activeTexture(GL_TEXTURE0 + unit);
                                st.active_tex_unit = unit;
                            }
                            gl_.bindTexture(ttarget, tid);
                        }
                        if (unit < 32) {
                            st.bound_tex_id[unit] = tid;
                            st.bound_tex_target[unit] = tid ? ttarget : 0;
                        }
                    }
                    if (unit >= 32 || st.bound_sampler[unit] != sid) {
                        gl_.bindSampler(unit, sid);
                        if (unit < 32)
                            st.bound_sampler[unit] = sid;
                    }
                }
                break;
            }
            case CmdKind::bind_storage_buffers: {
                const uint32_t base = c.storage.stage == ShaderStage::fragment ? max_gl_storage_buffers : 0u;
                for (uint32_t i = 0; i < c.storage.count && c.storage.first_slot + i < max_gl_storage_buffers; ++i) {
                    const uint32_t slot = base + c.storage.first_slot + i;
                    const GLuint bid =
                        c.storage.buffers[i] ? ensure_buffer(reinterpret_cast<GlBuffer*>(c.storage.buffers[i])) : 0;
                    if (slot >= 16 || st.bound_ssbo[slot] != bid) {
                        gl_.bindBufferBase(GL_SHADER_STORAGE_BUFFER, slot, bid);
                        if (slot < 16)
                            st.bound_ssbo[slot] = bid;
                    }
                }
                break;
            }
            case CmdKind::draw:
                if (cur_pipe) {
                    if (c.draw.first_instance != 0 && gl_.drawArraysInstancedBaseInstance) {
                        if (vbufs_dirty) {
                            apply_vertex_layout(st, cur_pipe, vbufs);
                            vbufs_dirty = false;
                        }
                        gl_.drawArraysInstancedBaseInstance(
                            to_gl_primitive(cur_pipe->desc.primitive), static_cast<GLint>(c.draw.first),
                            static_cast<GLsizei>(c.draw.count), static_cast<GLsizei>(c.draw.instances),
                            c.draw.first_instance);
                    } else {
                        if (vbufs_dirty || c.draw.first_instance != 0) {
                            apply_vertex_layout(st, cur_pipe, vbufs, c.draw.first_instance);
                            vbufs_dirty = c.draw.first_instance != 0;
                        }
                        gl_.drawArraysInstanced(to_gl_primitive(cur_pipe->desc.primitive),
                                                static_cast<GLint>(c.draw.first), static_cast<GLsizei>(c.draw.count),
                                                static_cast<GLsizei>(c.draw.instances));
                    }
                }
                break;
            case CmdKind::draw_indexed:
                if (cur_pipe) {
                    const GLenum itype = isize == IndexSize::u16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT;
                    const uintptr_t byte_off =
                        static_cast<uintptr_t>(ibuf.offset) +
                        static_cast<uintptr_t>(c.draw.first) * (isize == IndexSize::u16 ? 2u : 4u);
                    if (c.draw.first_instance != 0 && gl_.drawElementsInstancedBaseVertexBaseInstance) {
                        if (vbufs_dirty) {
                            apply_vertex_layout(st, cur_pipe, vbufs);
                            vbufs_dirty = false;
                        }
                        gl_.drawElementsInstancedBaseVertexBaseInstance(
                            to_gl_primitive(cur_pipe->desc.primitive), static_cast<GLsizei>(c.draw.count), itype,
                            reinterpret_cast<const void*>(byte_off), static_cast<GLsizei>(c.draw.instances),
                            c.draw.vertex_offset, c.draw.first_instance);
                    } else {
                        if (vbufs_dirty || c.draw.first_instance != 0) {
                            apply_vertex_layout(st, cur_pipe, vbufs, c.draw.first_instance);
                            vbufs_dirty = c.draw.first_instance != 0;
                        }
                        if (c.draw.vertex_offset != 0 && gl_.drawElementsInstancedBaseVertex)
                            gl_.drawElementsInstancedBaseVertex(
                                to_gl_primitive(cur_pipe->desc.primitive), static_cast<GLsizei>(c.draw.count), itype,
                                reinterpret_cast<const void*>(byte_off), static_cast<GLsizei>(c.draw.instances),
                                c.draw.vertex_offset);
                        else
                            gl_.drawElementsInstanced(
                                to_gl_primitive(cur_pipe->desc.primitive), static_cast<GLsizei>(c.draw.count), itype,
                                reinterpret_cast<const void*>(byte_off), static_cast<GLsizei>(c.draw.instances));
                    }
                }
                break;
            case CmdKind::draw_indirect:
                if (cur_pipe && c.indirect.buffer && c.indirect.count > 0) {
                    auto* buf = reinterpret_cast<GlBuffer*>(c.indirect.buffer);
                    const GLuint ind_id = ensure_buffer(buf);
                    const GLenum prim = to_gl_primitive(cur_pipe->desc.primitive);
                    if (gl_.multiDrawArraysIndirect) {
                        if (vbufs_dirty) {
                            apply_vertex_layout(st, cur_pipe, vbufs);
                            vbufs_dirty = false;
                        }
                        if (st.bound_indirect_buf != ind_id) {
                            gl_.bindBuffer(GL_DRAW_INDIRECT_BUFFER, ind_id);
                            st.bound_indirect_buf = ind_id;
                        }
                        gl_.multiDrawArraysIndirect(prim, reinterpret_cast<const void*>(uintptr_t{c.indirect.offset}),
                                                    static_cast<GLsizei>(c.indirect.count),
                                                    static_cast<GLsizei>(sizeof(IndirectDraw)));
                    } else if (gl_.drawArraysIndirect) {
                        if (vbufs_dirty) {
                            apply_vertex_layout(st, cur_pipe, vbufs);
                            vbufs_dirty = false;
                        }
                        if (st.bound_indirect_buf != ind_id) {
                            gl_.bindBuffer(GL_DRAW_INDIRECT_BUFFER, ind_id);
                            st.bound_indirect_buf = ind_id;
                        }
                        for (uint32_t d = 0; d < c.indirect.count; ++d) {
                            const uintptr_t off =
                                uintptr_t{c.indirect.offset} + static_cast<uintptr_t>(d) * sizeof(IndirectDraw);
                            gl_.drawArraysIndirect(prim, reinterpret_cast<const void*>(off));
                        }
                    } else if (c.indirect.offset + c.indirect.count * sizeof(IndirectDraw) <= buf->shadow.size()) {
                        const auto* draws =
                            reinterpret_cast<const IndirectDraw*>(buf->shadow.data() + c.indirect.offset);
                        for (uint32_t d = 0; d < c.indirect.count; ++d) {
                            if (draws[d].vertices == 0 || draws[d].instances == 0)
                                continue;
                            if (draws[d].first_instance != 0 && gl_.drawArraysInstancedBaseInstance) {
                                if (vbufs_dirty) {
                                    apply_vertex_layout(st, cur_pipe, vbufs);
                                    vbufs_dirty = false;
                                }
                                gl_.drawArraysInstancedBaseInstance(prim, static_cast<GLint>(draws[d].first_vertex),
                                                                    static_cast<GLsizei>(draws[d].vertices),
                                                                    static_cast<GLsizei>(draws[d].instances),
                                                                    draws[d].first_instance);
                            } else {
                                if (vbufs_dirty || draws[d].first_instance != 0) {
                                    apply_vertex_layout(st, cur_pipe, vbufs, draws[d].first_instance);
                                    vbufs_dirty = draws[d].first_instance != 0;
                                }
                                gl_.drawArraysInstanced(prim, static_cast<GLint>(draws[d].first_vertex),
                                                        static_cast<GLsizei>(draws[d].vertices),
                                                        static_cast<GLsizei>(draws[d].instances));
                            }
                        }
                    }
                }
                break;
            case CmdKind::draw_indexed_indirect:
                if (cur_pipe && c.indirect.buffer && c.indirect.count > 0) {
                    auto* buf = reinterpret_cast<GlBuffer*>(c.indirect.buffer);
                    const GLuint ind_id = ensure_buffer(buf);
                    const GLenum prim = to_gl_primitive(cur_pipe->desc.primitive);
                    const GLenum itype = isize == IndexSize::u16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT;
                    if (ibuf.offset == 0 && gl_.multiDrawElementsIndirect) {
                        if (vbufs_dirty) {
                            apply_vertex_layout(st, cur_pipe, vbufs);
                            vbufs_dirty = false;
                        }
                        if (st.bound_indirect_buf != ind_id) {
                            gl_.bindBuffer(GL_DRAW_INDIRECT_BUFFER, ind_id);
                            st.bound_indirect_buf = ind_id;
                        }
                        gl_.multiDrawElementsIndirect(
                            prim, itype, reinterpret_cast<const void*>(uintptr_t{c.indirect.offset}),
                            static_cast<GLsizei>(c.indirect.count), static_cast<GLsizei>(sizeof(IndexedIndirectDraw)));
                    } else if (ibuf.offset == 0 && gl_.drawElementsIndirect) {
                        if (vbufs_dirty) {
                            apply_vertex_layout(st, cur_pipe, vbufs);
                            vbufs_dirty = false;
                        }
                        if (st.bound_indirect_buf != ind_id) {
                            gl_.bindBuffer(GL_DRAW_INDIRECT_BUFFER, ind_id);
                            st.bound_indirect_buf = ind_id;
                        }
                        for (uint32_t d = 0; d < c.indirect.count; ++d) {
                            const uintptr_t off =
                                uintptr_t{c.indirect.offset} + static_cast<uintptr_t>(d) * sizeof(IndexedIndirectDraw);
                            gl_.drawElementsIndirect(prim, itype, reinterpret_cast<const void*>(off));
                        }
                    } else if (c.indirect.offset + c.indirect.count * sizeof(IndexedIndirectDraw) <=
                               buf->shadow.size()) {
                        const auto* draws =
                            reinterpret_cast<const IndexedIndirectDraw*>(buf->shadow.data() + c.indirect.offset);
                        const size_t stride = isize == IndexSize::u16 ? 2u : 4u;
                        for (uint32_t d = 0; d < c.indirect.count; ++d) {
                            if (draws[d].indices == 0 || draws[d].instances == 0)
                                continue;
                            const uintptr_t off = static_cast<uintptr_t>(ibuf.offset) +
                                                  static_cast<uintptr_t>(draws[d].first_index) * stride;
                            if (draws[d].first_instance != 0 && gl_.drawElementsInstancedBaseVertexBaseInstance) {
                                if (vbufs_dirty) {
                                    apply_vertex_layout(st, cur_pipe, vbufs);
                                    vbufs_dirty = false;
                                }
                                gl_.drawElementsInstancedBaseVertexBaseInstance(
                                    prim, static_cast<GLsizei>(draws[d].indices), itype,
                                    reinterpret_cast<const void*>(off), static_cast<GLsizei>(draws[d].instances),
                                    draws[d].vertex_offset, draws[d].first_instance);
                            } else {
                                if (vbufs_dirty || draws[d].first_instance != 0) {
                                    apply_vertex_layout(st, cur_pipe, vbufs, draws[d].first_instance);
                                    vbufs_dirty = draws[d].first_instance != 0;
                                }
                                if (draws[d].vertex_offset != 0 && gl_.drawElementsInstancedBaseVertex)
                                    gl_.drawElementsInstancedBaseVertex(prim, static_cast<GLsizei>(draws[d].indices),
                                                                        itype, reinterpret_cast<const void*>(off),
                                                                        static_cast<GLsizei>(draws[d].instances),
                                                                        draws[d].vertex_offset);
                                else
                                    gl_.drawElementsInstanced(prim, static_cast<GLsizei>(draws[d].indices), itype,
                                                              reinterpret_cast<const void*>(off),
                                                              static_cast<GLsizei>(draws[d].instances));
                            }
                        }
                    }
                }
                break;
            case CmdKind::end_render_pass:
                // Perform any MSAA color resolves requested by the render pass.
                if (to_fbo) {
                    bool any_resolve = false;
                    bool changed_read_buf = false;
                    for (uint32_t i = 0; i < cur_pass.color_count; ++i) {
                        const ColorAttachment& a = cur_pass.color[i];
                        if ((a.store == StoreOp::resolve || a.store == StoreOp::resolve_and_store) && a.resolve) {
                            if (!any_resolve) {
                                set_scissor_enabled(st, false);
                                any_resolve = true;
                            }
                            const auto* src = reinterpret_cast<const GlTexture*>(a.texture);
                            const auto* dst = reinterpret_cast<const GlTexture*>(a.resolve);
                            bind_fbo(st, GL_READ_FRAMEBUFFER, cur_draw_fbo);
                            gl_.readBuffer(GL_COLOR_ATTACHMENT0 + i);
                            if (i != 0)
                                changed_read_buf = true;
                            (void)bind_cached_single_color_fbo(st, GL_DRAW_FRAMEBUFFER, dst, 0, 0, ctx.is_share());
                            gl_.blitFramebuffer(0, 0, static_cast<GLint>(src->desc.width),
                                                static_cast<GLint>(src->desc.height), 0, 0,
                                                static_cast<GLint>(dst->desc.width),
                                                static_cast<GLint>(dst->desc.height), GL_COLOR_BUFFER_BIT, GL_NEAREST);
                        }
                    }
                    if (changed_read_buf) {
                        bind_fbo(st, GL_READ_FRAMEBUFFER, cur_draw_fbo);
                        gl_.readBuffer(GL_COLOR_ATTACHMENT0);
                    }
                    if (swapchain_staging_win) {
                        set_scissor_enabled(st, false);
                        if (!es_ && (!st.srgb_known || st.srgb_enabled)) {
                            gl_.disable(GL_FRAMEBUFFER_SRGB);
                            st.srgb_enabled = false;
                            st.srgb_known = true;
                        }
                        (void)bind_cached_single_color_fbo(st, GL_READ_FRAMEBUFFER, &swapchain_staging_win->staging, 0,
                                                           0, ctx.is_share());
                        bind_fbo(st, GL_DRAW_FRAMEBUFFER, 0);
                        const GLint iw = static_cast<GLint>(pass_w), ih = static_cast<GLint>(pass_h);
                        gl_.blitFramebuffer(0, 0, iw, ih, 0, ih, iw, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                        swapchain_staging_win = nullptr;
                    }
                }
                cur_pipe = nullptr;
                break;
            case CmdKind::begin_compute_pass:
                for (uint32_t i = 0; i < c.compute_pass.count; ++i) {
                    const WriteBufferBinding& wb = c.compute_pass.bindings[i];
                    auto* buf = reinterpret_cast<GlBuffer*>(wb.buffer);
                    const GLuint bid = ensure_buffer(buf);
                    if (wb.cycle && buf) {
                        gl_.bindBuffer(GL_SHADER_STORAGE_BUFFER, bid);
                        gl_.bufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(buf->desc.size), nullptr,
                                       GL_STREAM_DRAW);
                        invalidate_buffer_state(main_state_, buf);
                        invalidate_buffer_state(share_state_, buf);
                    }
                    const uint32_t slot = max_gl_compute_read_buffers + i;
                    if (slot >= 16 || st.bound_ssbo[slot] != bid) {
                        gl_.bindBufferBase(GL_SHADER_STORAGE_BUFFER, slot, bid);
                        if (slot < 16)
                            st.bound_ssbo[slot] = bid;
                    }
                }
                break;
            case CmdKind::bind_compute_pipeline:
                if (c.compute_pipeline) {
                    const GLuint prog = reinterpret_cast<const GlComputePipeline*>(c.compute_pipeline)->program;
                    if (!st.state_valid || st.cur_program != prog) {
                        gl_.useProgram(prog);
                        st.cur_program = prog;
                        st.last_pipe = nullptr;
                    }
                }
                break;
            case CmdKind::bind_compute_storage:
                for (uint32_t i = 0;
                     i < c.compute_storage.count && c.compute_storage.first_slot + i < max_gl_compute_read_buffers;
                     ++i) {
                    const uint32_t slot = c.compute_storage.first_slot + i;
                    const GLuint bid = c.compute_storage.buffers[i]
                                           ? ensure_buffer(reinterpret_cast<GlBuffer*>(c.compute_storage.buffers[i]))
                                           : 0;
                    if (slot >= 16 || st.bound_ssbo[slot] != bid) {
                        gl_.bindBufferBase(GL_SHADER_STORAGE_BUFFER, slot, bid);
                        if (slot < 16)
                            st.bound_ssbo[slot] = bid;
                    }
                }
                break;
            case CmdKind::dispatch:
                if (gl_.dispatchCompute)
                    gl_.dispatchCompute(c.dispatch.gx, c.dispatch.gy, c.dispatch.gz);
                break;
            case CmdKind::end_compute_pass:
                if (gl_.memoryBarrier)
                    gl_.memoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT |
                                      GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT | GL_ELEMENT_ARRAY_BARRIER_BIT |
                                      GL_BUFFER_UPDATE_BARRIER_BIT);
                break;
            case CmdKind::blit: exec_blit(st, c.blit, ctx.is_share()); break;
            case CmdKind::upload_buffer: {
                auto* buf = reinterpret_cast<GlBuffer*>(c.buf_xfer.region.buffer);
                const GLuint id = ensure_buffer(buf);
                const uint8_t* src_ptr =
                    c.buf_xfer.inlined
                        ? (cb->inline_bytes.data() + c.buf_xfer.inline_offset)
                        : (reinterpret_cast<const GlTransfer*>(c.buf_xfer.transfer)->data + c.buf_xfer.offset);
                if (!buf->shadow.empty() && c.buf_xfer.region.offset + c.buf_xfer.region.size <= buf->shadow.size())
                    std::memcpy(buf->shadow.data() + c.buf_xfer.region.offset, src_ptr, c.buf_xfer.region.size);
                gl_.bindBuffer(GL_COPY_WRITE_BUFFER, id);
                if (c.buf_xfer.cycle && c.buf_xfer.region.offset == 0 && c.buf_xfer.region.size == buf->desc.size) {
                    gl_.bufferData(GL_COPY_WRITE_BUFFER, static_cast<GLsizeiptr>(buf->desc.size), src_ptr,
                                   GL_STREAM_DRAW);
                    invalidate_buffer_state(main_state_, buf);
                    invalidate_buffer_state(share_state_, buf);
                } else {
                    if (c.buf_xfer.cycle) {
                        gl_.bufferData(GL_COPY_WRITE_BUFFER, static_cast<GLsizeiptr>(buf->desc.size), nullptr,
                                       GL_STREAM_DRAW);
                        invalidate_buffer_state(main_state_, buf);
                        invalidate_buffer_state(share_state_, buf);
                    }
                    gl_.bufferSubData(GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(c.buf_xfer.region.offset),
                                      static_cast<GLsizeiptr>(c.buf_xfer.region.size), src_ptr);
                }
                gl_.bindBuffer(GL_COPY_WRITE_BUFFER, 0);
                break;
            }
            case CmdKind::upload_texture: exec_upload_texture(st, c.tex_xfer.transfer, c.tex_xfer.region); break;
            case CmdKind::copy_buffer: {
                auto* src = reinterpret_cast<GlBuffer*>(c.copy_buf.src.buffer);
                auto* dst = reinterpret_cast<GlBuffer*>(c.copy_buf.dst);
                const GLuint src_id = ensure_buffer(src);
                const GLuint dst_id = ensure_buffer(dst);
                if (!dst->shadow.empty() && !src->shadow.empty() &&
                    c.copy_buf.src.offset + c.copy_buf.src.size <= src->shadow.size() &&
                    c.copy_buf.dst_offset + c.copy_buf.src.size <= dst->shadow.size())
                    std::memcpy(dst->shadow.data() + c.copy_buf.dst_offset, src->shadow.data() + c.copy_buf.src.offset,
                                c.copy_buf.src.size);
                gl_.bindBuffer(GL_COPY_READ_BUFFER, src_id);
                gl_.bindBuffer(GL_COPY_WRITE_BUFFER, dst_id);
                gl_.copyBufferSubData(
                    GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(c.copy_buf.src.offset),
                    static_cast<GLintptr>(c.copy_buf.dst_offset), static_cast<GLsizeiptr>(c.copy_buf.src.size));
                gl_.bindBuffer(GL_COPY_READ_BUFFER, 0);
                gl_.bindBuffer(GL_COPY_WRITE_BUFFER, 0);
                break;
            }
            case CmdKind::copy_texture: exec_copy_texture(st, c.copy_tex.src, c.copy_tex.dst); break;
            case CmdKind::download_buffer: {
                const auto* xfer = reinterpret_cast<const GlTransfer*>(c.buf_xfer.transfer);
                auto* buf = reinterpret_cast<GlBuffer*>(c.buf_xfer.region.buffer);
                const GLuint id = ensure_buffer(buf);
                gl_.bindBuffer(GL_COPY_READ_BUFFER, id);
                const void* mapped =
                    gl_.mapBufferRange(GL_COPY_READ_BUFFER, static_cast<GLintptr>(c.buf_xfer.region.offset),
                                       static_cast<GLsizeiptr>(c.buf_xfer.region.size), GL_MAP_READ_BIT);
                if (mapped) {
                    std::memcpy(xfer->data + c.buf_xfer.offset, mapped, c.buf_xfer.region.size);
                    gl_.unmapBuffer(GL_COPY_READ_BUFFER);
                }
                gl_.bindBuffer(GL_COPY_READ_BUFFER, 0);
                break;
            }
            case CmdKind::download_texture: exec_download_texture(st, c.tex_xfer.region, c.tex_xfer.transfer); break;
            }
        }

        if (time_this) {
            gl_.endQuery(GL_TIME_ELAPSED);
            bool has_claimed = false;
            for (const Window& w : windows_)
                has_claimed = has_claimed || w.window != nullptr;
            timer_ends_frame_[timer_slot] = cb->present_window != nullptr || (!has_claimed && has_render_pass);
            ++timer_pending_;
        }
        if (cb->present_window) {
            // Force swapchain alpha to 1.0 before presenting, matching Vulkan's VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR so
            // translucent game fades into framebuffer 0 never expose the compositor or parent window behind OpenGL.
            bind_fbo(st, GL_DRAW_FRAMEBUFFER, 0);
            set_scissor_enabled(st, false);
            gl_.colorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_TRUE);
            gl_.clearColor(0.0f, 0.0f, 0.0f, 1.0f);
            gl_.clear(GL_COLOR_BUFFER_BIT);
            gl_.colorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            st.color_mask[0] = write_r | write_g | write_b | write_a;
            st.color_mask_valid = 1u;
            st.last_pipe = nullptr;
#if defined(__linux__)
            if (Window* slot = find_window(cb->present_window); slot && slot->native.active())
                swap_native_surface(native_egl_, cb->present_window, slot->native);
            else
#endif
                SDL_GL_SwapWindow(cb->present_window);
        }
        if (fence) {
            if (ctx.is_share()) {
                // ScopedCtx::~ScopedCtx() calls glFinish() on share_ctx_, so this fence is already complete on return.
                fence->sync = nullptr;
                fence->signaled = true;
            } else {
                fence->sync = gl_.fenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
                fence->signaled = fence->sync == nullptr;
            }
        }
        if (!cb->present_window && !ctx.is_share() && (fence || time_this))
            gl_.flush();
        return true;
    }

    static constexpr uint32_t cmd_pool_cap = 8;

    SDL_Window* dummy_ = nullptr;
    SDL_GLContext ctx_ = nullptr;
    SDL_Window* share_dummy_ = nullptr;
    SDL_GLContext share_ctx_ = nullptr;
    SDL_Window* current_win_ = nullptr;
    bool owner_bound_ = false;
    bool es_ = false;
    GLint gl_major_ = 0;
    GLint gl_minor_ = 0;
    bool has_ssbo_ = false;
    bool has_timers_ = false;
    GlProcs gl_{};
    GlCtxState main_state_{};
    GlCtxState share_state_{};
    uint32_t ubo_align_ = 256;
    uint8_t stencil_ref_ = 0;
    bool has_anisotropy_ = false;
    float max_anisotropy_ = 1.0f;
    uint32_t max_samples_ = 1;
    GLuint timer_queries_[gl_timer_ring_size] = {};
    bool timer_ends_frame_[gl_timer_ring_size] = {};
    uint32_t timer_tail_ = 0;
    uint32_t timer_pending_ = 0;
    uint64_t accum_gpu_ns_ = 0;
    std::atomic<uint64_t> last_gpu_ns_{0};
    std::atomic<uint64_t> gpu_time_seq_{0};
#if defined(__linux__)
    NativeEgl native_egl_{};
#endif
    Window windows_[max_windows];
    uint32_t open_cmd_bufs_ = 0;
    GlCmdBuf* cmd_pool_[cmd_pool_cap] = {};
    uint32_t cmd_pool_count_ = 0;
    Vector<GlCmdBuf*> pending_submits_;
    GLsync pending_share_sync_ = nullptr;
    Vector<GLsync> dead_syncs_;
    Vector<DeferredRelease> deferred_;
    std::thread::id owner_thread_;
    std::mutex deferred_lock_;
    std::mutex pending_submit_lock_;
    std::mutex sync_lock_;
    std::mutex share_lock_;
    std::mutex gl_lock_;
};

bool try_create_context_ver(bool es, int major, int minor, bool debug, SDL_Window** out_win, SDL_GLContext* out_ctx,
                            SDL_Window** out_share_win, SDL_GLContext* out_share_ctx) {
    SDL_GL_ResetAttributes();
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, es ? SDL_GL_CONTEXT_PROFILE_ES : SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, major);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, minor);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    if (debug)
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_DEBUG_FLAG);
    SDL_Window* win = SDL_CreateWindow("sonarlib-gl", 1, 1, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!win)
        return false;
    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    if (!ctx) {
        SDL_DestroyWindow(win);
        return false;
    }
    // Create a shared context for background worker threads so the main thread can keep ctx permanently current.
    SDL_Window* share_win = nullptr;
    SDL_GLContext share_ctx = nullptr;
    SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 1);
    share_win = SDL_CreateWindow("sonarlib-gl-share", 1, 1, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (share_win) {
        share_ctx = SDL_GL_CreateContext(share_win);
        if (share_ctx) {
            SDL_GL_MakeCurrent(share_win, nullptr);
            SDL_GL_MakeCurrent(win, ctx);
        } else {
            SDL_DestroyWindow(share_win);
            share_win = nullptr;
        }
    }
    SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 0);
    *out_win = win;
    *out_ctx = ctx;
    *out_share_win = share_win;
    *out_share_ctx = share_ctx;
    return true;
}

bool try_create_context(bool es, bool debug, SDL_Window** out_win, SDL_GLContext* out_ctx, SDL_Window** out_share_win,
                        SDL_GLContext* out_share_ctx) {
    // Prefer GL 4.3 Core / GLES 3.1 so compute shaders and graphics storage buffers (SSBOs) work for the full GPU
    // sink; fall back to GL 3.3 Core / GLES 3.0 on older drivers.
    if (es)
        return try_create_context_ver(true, 3, 1, debug, out_win, out_ctx, out_share_win, out_share_ctx) ||
               try_create_context_ver(true, 3, 0, debug, out_win, out_ctx, out_share_win, out_share_ctx);
    return try_create_context_ver(false, 4, 3, debug, out_win, out_ctx, out_share_win, out_share_ctx) ||
           try_create_context_ver(false, 3, 3, debug, out_win, out_ctx, out_share_win, out_share_ctx);
}

} // namespace

sl_result create_gl_device(const DeviceDesc& desc, Device** out) {
    *out = nullptr;
    const uint32_t formats = desc.shader_formats ? desc.shader_formats : shader_all;
    if ((formats & (shader_glsl | shader_essl)) == 0) {
        SL_ERROR(log_module, "gl: caller accepts neither GLSL nor ESSL shaders");
        return SL_ERROR_UNSUPPORTED;
    }
    if (!acquire_gl_video())
        return SL_ERROR_UNSUPPORTED;

    const bool prefer_es =
        (desc.driver && (std::strcmp(desc.driver, "gles") == 0 || std::strcmp(desc.driver, "opengles") == 0)) ||
        ((formats & shader_glsl) == 0 && (formats & shader_essl) != 0);
    const bool try_order[2] = {prefer_es, !prefer_es};

    SDL_Window* win = nullptr;
    SDL_GLContext ctx = nullptr;
    SDL_Window* share_win = nullptr;
    SDL_GLContext share_ctx = nullptr;
    bool es = false;
    for (const bool want_es : try_order) {
        if ((want_es && (formats & shader_essl) == 0) || (!want_es && (formats & shader_glsl) == 0))
            continue;
        if (try_create_context(want_es, desc.debug, &win, &ctx, &share_win, &share_ctx)) {
            es = want_es;
            break;
        }
    }
    if (!ctx) {
        SL_ERROR(log_module, "no OpenGL 3.3 / GLES 3.0 context: %s", SDL_GetError());
        release_gl_video();
        return SL_ERROR_UNSUPPORTED;
    }

    GlProcs procs;
    if (!procs.load()) {
        if (share_ctx)
            SDL_GL_DestroyContext(share_ctx);
        if (share_win)
            SDL_DestroyWindow(share_win);
        SDL_GL_DestroyContext(ctx);
        SDL_DestroyWindow(win);
        release_gl_video();
        return SL_ERROR_UNSUPPORTED;
    }

    auto* device = mem_new<GlDevice>(win, ctx, share_win, share_ctx, es, procs);
    if (!device) {
        if (share_ctx)
            SDL_GL_DestroyContext(share_ctx);
        if (share_win)
            SDL_DestroyWindow(share_win);
        SDL_GL_DestroyContext(ctx);
        SDL_DestroyWindow(win);
        release_gl_video();
        return SL_ERROR_OUT_OF_MEMORY;
    }
    if (!device->init_objects_and_caps()) {
        device->destroy();
        return SL_ERROR_UNSUPPORTED;
    }
    SL_INFO(log_module, "GL backend on %s: %s", device->caps().driver, device->caps().device_name);
    *out = device;
    return SL_OK;
}

} // namespace sonar::gpu

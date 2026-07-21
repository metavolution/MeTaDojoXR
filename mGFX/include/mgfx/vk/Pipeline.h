// mgfx/vk/Pipeline.h — graphics pipeline using Vulkan 1.3 dynamic rendering.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// Phase 1 ships *one* pipeline class. It's intentionally not a full
// builder yet — the parameters that matter for the cube demo are exposed
// in the CreateInfo struct, with sane defaults for everything else.
// Phase 2+ can extend or specialize.
//
// Defaults:
//   - VK_POLYGON_MODE_FILL
//   - VK_CULL_MODE_BACK_BIT, VK_FRONT_FACE_CLOCKWISE
//     (CW pairs with the Y-flipped projection from math::perspectiveVk —
//      see principle P6 in 02-principles.md)
//   - VK_COMPARE_OP_LESS, depth test + write enabled
//   - blend disabled (set CreateInfo::alphaBlend = true to enable)
//   - dynamic state: viewport + scissor (no rebuild on resize)
//   - dynamic rendering: VkPipelineRenderingCreateInfo with single color +
//     depth attachment formats
//
// Shader loading: pass paths to compiled SPIR-V (.spv). The CMake build
// produces shaders/*.spv next to the demo binary; the demo passes
// "shaders/mesh.vert.spv" relative to its working directory.
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "mgfx/vk/Mesh.h"  // for VertexInputDescription

namespace mgfx::vk {

class Context;

class Pipeline {
public:
    struct CreateInfo {
        std::string vertexShaderPath;     // path to .spv
        std::string fragmentShaderPath;   // path to .spv

        VertexInputDescription vertexInput = vertexInputDescription();

        // Render targets — these MUST match what FrameLoop's FrameContext
        // gives the user. Pull from Swapchain::colorFormat() / depthFormat().
        VkFormat colorFormat = VK_FORMAT_B8G8R8A8_SRGB;
        VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;

        // Phase 3.6 — additional color attachment formats appended after
        // `colorFormat`. Empty = single-attachment pipeline (the historical
        // case). One entry = G-buffer pipeline (HDR + normal target). The
        // pipeline's blend state is replicated across all attachments by
        // default; toggle `maskAdditionalAttachmentsForBlend` to mask
        // those extras when alpha-blending — useful for the translucent
        // mesh pipeline that shares mesh.frag with opaque (which writes
        // both attachments) but should leave the opaque-resolved normals
        // untouched.
        std::vector<VkFormat> additionalColorFormats;
        // When true AND `alphaBlend` is true, the pipeline's
        // `additionalColorFormats` get colorWriteMask = 0 — the shader's
        // outputs at locations >= 1 are silently dropped without
        // corrupting the existing attachment contents. Has no effect for
        // non-blended pipelines (those write all attachments uniformly).
        bool maskAdditionalAttachmentsForBlend = false;

        // Push constant range. Default: 128 bytes, vert+frag visible
        // (covers the canonical mvp + model push block).
        std::uint32_t       pushConstantSize  = 128;
        VkShaderStageFlags  pushConstantStages = VK_SHADER_STAGE_VERTEX_BIT
                                               | VK_SHADER_STAGE_FRAGMENT_BIT;

        // Set layouts. Empty for Phase 1 (push-constant-only). Phase 2+
        // pushes set 0 (view+atmosphere+lights) and set 1 (material).
        std::vector<VkDescriptorSetLayout> setLayouts;

        // Specialization constants for the fragment shader.
        const VkSpecializationInfo* fragmentSpecializationInfo = nullptr;


        bool alphaBlend = false;
        // Phase 3.0 slice B — additive blend (SRC=ONE, DST=ONE). Used by
        // the bloom upsample chain so the destination mip accumulates the
        // larger-mip contribution onto its own downsampled value. Mutually
        // exclusive with `alphaBlend`; if both are true `alphaBlend` wins.
        bool additiveBlend = false;
        VkCullModeFlags cullMode = VK_CULL_MODE_BACK_BIT;

        // Phase 2.1: post pipelines write to a single sRGB attachment with
        // no depth and a CCW full-screen triangle. Knobs:
        //   depthTest=false       → disables depth test + write + treats
        //                            depthFormat=VK_FORMAT_UNDEFINED as
        //                            "no depth attachment" in dynamic
        //                            rendering.
        //   depthWrite=false      → keeps depthTest's compare on but stops
        //                            writes (translucent pass: reads scene
        //                            depth, blends colour, leaves depth
        //                            for the next translucent layer).
        //                            Writes are gated by depthTest as well
        //                            so depthTest=false implies no write.
        //   frontFace             → defaults to CW to pair with the
        //                            Y-flipped main projection (P6); flip
        //                            to CCW for full-screen passes that
        //                            don't go through the projection.
        bool         depthTest  = true;
        bool         depthWrite = true;
        VkFrontFace  frontFace  = VK_FRONT_FACE_CLOCKWISE;
    };

    struct ComputeCreateInfo {
        std::string computeShaderPath;

        std::uint32_t       pushConstantSize  = 128;
        VkShaderStageFlags  pushConstantStages = VK_SHADER_STAGE_COMPUTE_BIT;

        std::vector<VkDescriptorSetLayout> setLayouts;

        // Specialization constants for the compute shader.
        const VkSpecializationInfo* computeSpecializationInfo = nullptr;

    };

    Pipeline(Context& ctx, const CreateInfo& info);
    Pipeline(Context& ctx, const ComputeCreateInfo& info);
    ~Pipeline();

    Pipeline(const Pipeline&)            = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    VkPipeline       handle() const noexcept { return m_pipeline;       }
    VkPipelineLayout layout() const noexcept { return m_pipelineLayout; }

    // Helper: bind this pipeline + set viewport + scissor for a given extent.
    void bindAndSetViewport(VkCommandBuffer cmd, VkExtent2D extent) const;

private:
    VkShaderModule loadShader(const std::string& path) const;

    Context*         m_ctx            = nullptr;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline       m_pipeline       = VK_NULL_HANDLE;
};

}  // namespace mgfx::vk

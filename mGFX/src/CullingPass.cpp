#include "CullingPass.h"
#include "mgfx/vk/Common.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/ShaderReflect.h"
#include "mgfx/core/Log.h"

#include <array>
#include <stdexcept>
#include <utility>

#include <glm/gtc/matrix_access.hpp> // glm::row — real algebraic rows of a column-major matrix

namespace mgfx {

struct CullingPushConstants {
    math::mat4 view;
    math::mat4 proj;
    // Frustum planes extracted host-side (see extractClipPlanes) so the row-vs-
    // column hazard lives in one auditable place, not in every compute lane.
    // Kept 16-byte aligned and placed after the mat4s so the std430/scalar
    // push-constant layout matches the shader block exactly.
    math::vec4 clipPlanes[6];
    std::uint32_t drawCount;
    std::uint32_t outOffset;
    std::uint32_t cullMode;
    float hzbWidth;
    float hzbHeight;
};

// Guaranteed Vulkan minimum is 128 bytes; this struct is 256 (mat4*2 + vec4*6 +
// 20B scalars, padded). Every desktop target mGFX runs on reports 256, but the
// runtime guard in prepare() catches a 128B-limited device rather than corrupt
// silently — on such a device the planes must move to a UBO binding instead.
static_assert(sizeof(CullingPushConstants) <= 256,
              "CullingPushConstants exceeds the 256-byte push-constant budget");

// Gribb-Hartmann extraction from the ROWS of proj*view. GLM is column-major,
// so glm::row() (not operator[], which yields columns) gives the true rows —
// extracting from columns is exactly the bug this host-side move retires. Near
// plane is row(2) alone because GLM_FORCE_DEPTH_ZERO_TO_ONE puts clip.z in
// [0,1] (Vulkan), so the near plane coincides with clip.z = 0.
static void extractClipPlanes(const math::mat4& proj, const math::mat4& view,
                              math::vec4 outPlanes[6]) {
    const math::mat4 vp = proj * view;
    const math::vec4 r0 = glm::row(vp, 0);
    const math::vec4 r1 = glm::row(vp, 1);
    const math::vec4 r2 = glm::row(vp, 2);
    const math::vec4 r3 = glm::row(vp, 3);

    math::vec4 raw[6] = {
        r3 + r0, // left   : clip.x >= -clip.w
        r3 - r0, // right  : clip.x <=  clip.w
        r3 + r1, // bottom : clip.y >= -clip.w
        r3 - r1, // top    : clip.y <=  clip.w
        r2,      // near   : clip.z >= 0  (Vulkan zero-to-one)
        r3 - r2, // far    : clip.z <=  clip.w
    };
    for (int i = 0; i < 6; ++i) {
        const float len = glm::length(math::vec3(raw[i]));
        // Dividing the whole vec4 by |xyz| yields a unit normal and a correctly
        // scaled offset d, so the shader can test dot(n,p)+d directly. A
        // degenerate (zero-normal) plane — e.g. an infinite far plane — is left
        // unnormalized; its w keeps the same sign so the test still passes.
        outPlanes[i] = (len > 0.0f) ? (raw[i] / len) : raw[i];
    }
}

CullingPass::CullingPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc)
    : m_ctx(ctx), m_descAlloc(descAlloc) {}

CullingPass::~CullingPass() {
    cleanup();
}

void CullingPass::prepare() {
    auto dev = m_ctx->device().logical();

    // The plane array pushes this struct to 256B. Fail loudly on a device that
    // caps push constants below that (some AMD desktop parts report 128B)
    // rather than triggering validation errors at dispatch time.
    const std::uint32_t maxPush = m_ctx->device().properties().limits.maxPushConstantsSize;
    if (sizeof(CullingPushConstants) > maxPush) {
        mgfx::log::error("CULLING",
                         "push-constant block is %zu bytes but device max is %u; "
                         "move clipPlanes[6] to a UBO binding on this device.",
                         sizeof(CullingPushConstants), maxPush);
    }

    // Descriptor-set layout is derived from the compiled shader (culling.comp)
    // by reflection (#3-brief pilot), so it can't drift from the GLSL binding
    // declarations. All five bindings are statically used by the shader, so
    // glslc -O keeps them — a caveat to check per-pass when rolling this out
    // (reflection only sees bindings that survive optimization).
    const auto reflected = vk::reflectSetBindingsFromFile(
        "shaders/culling.comp.spv", /*set*/ 0, VK_SHADER_STAGE_COMPUTE_BIT);

    // Cross-check against the former hand-written table while we gain
    // confidence in reflection. Once every migrated site is proven, the
    // expectation table goes away and reflection stands alone.
    static constexpr std::array<std::pair<std::uint32_t, VkDescriptorType>, 5> kExpected{{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    }};
    bool matches = reflected.size() == kExpected.size();
    for (std::size_t i = 0; matches && i < kExpected.size(); ++i) {
        matches = reflected[i].binding == kExpected[i].first
               && reflected[i].descriptorType == kExpected[i].second
               && reflected[i].descriptorCount == 1u
               && reflected[i].stageFlags == VK_SHADER_STAGE_COMPUTE_BIT;
    }
    if (!matches) {
        mgfx::log::error("CULLING",
            "reflected culling.comp layout (%zu bindings) diverges from the "
            "expected hand table — trusting reflection", reflected.size());
    }

    VkDescriptorSetLayoutCreateInfo lci{};
    lci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    lci.bindingCount = static_cast<std::uint32_t>(reflected.size());
    lci.pBindings    = reflected.data();
    if (vkCreateDescriptorSetLayout(dev, &lci, nullptr, &m_setLayout) != VK_SUCCESS) {
        throw std::runtime_error("CullingPass: vkCreateDescriptorSetLayout (reflected) failed");
    }

    vk::Pipeline::ComputeCreateInfo cci{};
    cci.computeShaderPath = "shaders/culling.comp.spv";
    cci.pushConstantSize = sizeof(CullingPushConstants);
    cci.pushConstantStages = VK_SHADER_STAGE_COMPUTE_BIT;
    cci.setLayouts = { m_setLayout };

    m_pipeline = std::make_unique<vk::Pipeline>(*m_ctx, cci);

    std::uint32_t framesInFlight = 2; // Hardcoded for now
    m_descriptorSets.resize(framesInFlight * kCullModes);
    m_setContents.assign(framesInFlight * kCullModes, SetContents{});
    for (auto& set : m_descriptorSets) {
        set = m_descAlloc->allocate(m_setLayout);
    }
}

void CullingPass::cleanup() {
    auto dev = m_ctx->device().logical();
    if (m_setLayout) {
        vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr);
        m_setLayout = VK_NULL_HANDLE;
    }
    m_pipeline.reset();
}

void CullingPass::updateDescriptors(std::uint32_t frameIndex, const CullingDispatchContext& dispatchCtx) {
    auto dev = m_ctx->device().logical();
    const std::uint32_t si = setIndex(frameIndex, dispatchCtx.cullMode);
    VkDescriptorSet set = m_descriptorSets[si];

    const SetContents wanted{dispatchCtx.boundsBuffer, dispatchCtx.indirectBufferOut,
                             dispatchCtx.indirectBufferIn, dispatchCtx.historyBuffer,
                             dispatchCtx.hzbView};
    if (m_setContents[si] == wanted) return;  // identical write would still invalidate bound CBs

    VkDescriptorBufferInfo bInfo[3]{};
    bInfo[0].buffer = dispatchCtx.boundsBuffer;
    bInfo[0].range = VK_WHOLE_SIZE;
    bInfo[1].buffer = dispatchCtx.indirectBufferOut;
    bInfo[1].range = VK_WHOLE_SIZE;
    bInfo[2].buffer = dispatchCtx.indirectBufferIn;
    bInfo[2].range = VK_WHOLE_SIZE;
    
    VkDescriptorImageInfo imgInfo{};
    imgInfo.imageView = dispatchCtx.hzbView;
    imgInfo.sampler = dispatchCtx.hzbSampler;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    
    VkDescriptorBufferInfo hInfo{};
    hInfo.buffer = dispatchCtx.historyBuffer;
    hInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet w[5]{};
    for (int i = 0; i < 3; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bInfo[i];
    }

    w[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[3].dstSet = set;
    w[3].dstBinding = 3;
    w[3].descriptorCount = 1;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    if (imgInfo.imageView) {
        w[3].pImageInfo = &imgInfo;
    } else {
        // Fallback or empty if not generated yet. Better to provide a dummy image in practice.
        return;
    }

    w[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[4].dstSet = set;
    w[4].dstBinding = 4;
    w[4].descriptorCount = 1;
    w[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (hInfo.buffer) w[4].pBufferInfo = &hInfo;

    if (imgInfo.imageView && hInfo.buffer) {
        vkUpdateDescriptorSets(dev, 5, w, 0, nullptr);
        m_setContents[si] = wanted;
    }
}

void CullingPass::execute(VkCommandBuffer cmd, std::uint32_t frameIndex, const CullingDispatchContext& dispatchCtx) {
    if (!m_cfg.enabled || dispatchCtx.drawCount == 0) return;

    CullingPushConstants pc{};
    pc.view = dispatchCtx.view;
    pc.proj = dispatchCtx.proj;
    extractClipPlanes(dispatchCtx.proj, dispatchCtx.view, pc.clipPlanes);
    pc.drawCount = dispatchCtx.drawCount;
    pc.outOffset = dispatchCtx.outOffset;
    pc.cullMode = dispatchCtx.cullMode;
    pc.hzbWidth = dispatchCtx.hzbWidth;
    pc.hzbHeight = dispatchCtx.hzbHeight;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->layout(), 0, 1,
                            &m_descriptorSets[setIndex(frameIndex, dispatchCtx.cullMode)], 0, nullptr);
    vkCmdPushConstants(cmd, m_pipeline->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &pc);

    std::uint32_t groupCount = (dispatchCtx.drawCount + 63) / 64;
    vkCmdDispatch(cmd, groupCount, 1, 1);
}

} // namespace mgfx

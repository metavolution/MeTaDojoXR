#include "MeshPass.h"
#include "mgfx/pbr/RenderSchema.h"
#include "mgfx/vk/ShaderVariant.h"

namespace mgfx {

namespace {

enum class MeshPipelineVariant : std::uint8_t {
    OpaqueSingleSided,
    OpaqueDoubleSided,
    TranslucentSingleSided,
    TranslucentDoubleSided,
};

vk::Pipeline::CreateInfo makeMeshPipelineCreateInfo(
        VkFormat hdrFormat,
        VkFormat depthFormat,
        VkDescriptorSetLayout viewSetLayout,
        VkDescriptorSetLayout materialSetLayout,
        MeshPipelineVariant variant,
        bool writeNormalGBuffer) {
    const bool translucent =
        variant == MeshPipelineVariant::TranslucentSingleSided ||
        variant == MeshPipelineVariant::TranslucentDoubleSided;
    const bool doubleSided =
        variant == MeshPipelineVariant::OpaqueDoubleSided ||
        variant == MeshPipelineVariant::TranslucentDoubleSided;

    vk::Pipeline::CreateInfo pci{};
    pci.vertexShaderPath   = "shaders/mesh.vert.spv";
    // HDR-only tier drops the normal G-buffer output — selected by the same
    // //!variant define the build compiled, resolved through the shared naming
    // helper so this can't drift from the CMake rule (see mesh.frag).
    pci.fragmentShaderPath = writeNormalGBuffer
        ? vk::shaderVariantPath("shaders/mesh.frag")
        : vk::shaderVariantPath("shaders/mesh.frag", {{"MGFX_MESH_WRITE_NORMAL_GBUFFER", "0"}});
    pci.colorFormat        = hdrFormat;
    if (writeNormalGBuffer) {
        pci.additionalColorFormats = { hdrFormat, VK_FORMAT_R16G16_SFLOAT };
    }
    pci.depthFormat        = depthFormat;
    pci.pushConstantSize   = sizeof(pbr::MeshPushConstantBlock);
    pci.setLayouts         = { viewSetLayout, materialSetLayout };
    pci.cullMode           = doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;

    if (translucent) {
        pci.maskAdditionalAttachmentsForBlend = writeNormalGBuffer;
        pci.depthTest  = true;
        pci.depthWrite = false;
        pci.alphaBlend = true;
    }

    return pci;
}

} // namespace

MeshPass::MeshPass(vk::Context* ctx, const MeshPassConfig& cfg)
    : m_ctx(ctx), m_cfg(cfg) {
    initLayoutsAndPipeline();
    if (cfg.translucentEnabled) {
        initTranslucentPipeline();
    }
}

void MeshPass::initLayoutsAndPipeline() {
    m_pipeline = std::make_unique<vk::Pipeline>(*m_ctx,
        makeMeshPipelineCreateInfo(m_cfg.hdrFormat, m_cfg.depthFormat,
                                   m_cfg.viewSetLayout, m_cfg.materialSetLayout,
                                   MeshPipelineVariant::OpaqueSingleSided,
                                   true));
    m_pipelineDoubleSided = std::make_unique<vk::Pipeline>(*m_ctx,
        makeMeshPipelineCreateInfo(m_cfg.hdrFormat, m_cfg.depthFormat,
                                   m_cfg.viewSetLayout, m_cfg.materialSetLayout,
                                   MeshPipelineVariant::OpaqueDoubleSided,
                                   true));
    m_pipelineHdrOnly = std::make_unique<vk::Pipeline>(*m_ctx,
        makeMeshPipelineCreateInfo(m_cfg.hdrFormat, m_cfg.depthFormat,
                                   m_cfg.viewSetLayout, m_cfg.materialSetLayout,
                                   MeshPipelineVariant::OpaqueSingleSided,
                                   false));
    m_pipelineHdrOnlyDoubleSided = std::make_unique<vk::Pipeline>(*m_ctx,
        makeMeshPipelineCreateInfo(m_cfg.hdrFormat, m_cfg.depthFormat,
                                   m_cfg.viewSetLayout, m_cfg.materialSetLayout,
                                   MeshPipelineVariant::OpaqueDoubleSided,
                                   false));
}

void MeshPass::initTranslucentPipeline() {
    m_translucentPipeline = std::make_unique<vk::Pipeline>(*m_ctx,
        makeMeshPipelineCreateInfo(m_cfg.hdrFormat, m_cfg.depthFormat,
                                   m_cfg.viewSetLayout, m_cfg.materialSetLayout,
                                   MeshPipelineVariant::TranslucentSingleSided,
                                   true));
    m_translucentPipelineDoubleSided = std::make_unique<vk::Pipeline>(*m_ctx,
        makeMeshPipelineCreateInfo(m_cfg.hdrFormat, m_cfg.depthFormat,
                                   m_cfg.viewSetLayout, m_cfg.materialSetLayout,
                                   MeshPipelineVariant::TranslucentDoubleSided,
                                   true));
    m_translucentPipelineHdrOnly = std::make_unique<vk::Pipeline>(*m_ctx,
        makeMeshPipelineCreateInfo(m_cfg.hdrFormat, m_cfg.depthFormat,
                                   m_cfg.viewSetLayout, m_cfg.materialSetLayout,
                                   MeshPipelineVariant::TranslucentSingleSided,
                                   false));
    m_translucentPipelineHdrOnlyDoubleSided = std::make_unique<vk::Pipeline>(*m_ctx,
        makeMeshPipelineCreateInfo(m_cfg.hdrFormat, m_cfg.depthFormat,
                                   m_cfg.viewSetLayout, m_cfg.materialSetLayout,
                                   MeshPipelineVariant::TranslucentDoubleSided,
                                   false));
}

const vk::Pipeline* MeshPass::meshPipelineFor(MeshSurfacePass pass,
                                             bool doubleSided,
                                             const Engine::FrameRenderPlan& plan) const {
    if (pass == MeshSurfacePass::Translucent) {
        if (plan.writeNormalGBuffer) {
            if (doubleSided && m_translucentPipelineDoubleSided) {
                return m_translucentPipelineDoubleSided.get();
            }
            return m_translucentPipeline.get();
        }
        if (doubleSided && m_translucentPipelineHdrOnlyDoubleSided) {
            return m_translucentPipelineHdrOnlyDoubleSided.get();
        }
        return m_translucentPipelineHdrOnly.get();
    }

    if (plan.writeNormalGBuffer) {
        if (doubleSided) {
            return m_pipelineDoubleSided.get();
        }
        return m_pipeline.get();
    }
    if (doubleSided) {
        return m_pipelineHdrOnlyDoubleSided.get();
    }
    return m_pipelineHdrOnly.get();
}

void MeshPass::recordItemDraw(VkCommandBuffer cmd, const Drawable::Item& it,
                             VkPipelineLayout pipelineLayout,
                             bool bindMaterial,
                             std::uint32_t shadowCascadeIdx,
                             std::uint32_t shadowMatrixSpace,
                             std::uint32_t extraFeatureFlags,
                             MaterialLibrary* materialLibrary,
                             VkBuffer indirectBuffer,
                             std::uint32_t indirectOffset,
                             std::uint32_t itemIndex,
                             std::uint32_t* pBoundMaterial) {
    if (bindMaterial) {
        if (it.material >= materialLibrary->count()) {
            return;
        }
        if (!pBoundMaterial || *pBoundMaterial != it.material) {
            VkDescriptorSet matSet = materialLibrary->get(it.material).set;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipelineLayout, 1, 1, &matSet, 0, nullptr);
            if (pBoundMaterial) *pBoundMaterial = it.material;
        }
    }

    pbr::MeshPushConstantBlock pc{};
    pc.modelMatrix         = it.groupModel;
    pc.baseColor           = it.baseColorTint;
    pc.renderMode          = static_cast<std::uint32_t>(it.renderMode);
    pc.featureFlags        = it.featureFlags | extraFeatureFlags
                            | (it.hasSkinning ? pbr::kFeatureFlagSkinning : 0u);
    pc.shadowCascadeIdx    = shadowCascadeIdx;
    pc.shadowMatrixSpace   = shadowMatrixSpace;
    vkCmdPushConstants(cmd, pipelineLayout,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, sizeof(pc), &pc);

    VkDeviceSize off = it.instanceOffset;
    vkCmdBindVertexBuffers(cmd, vk::kInstanceBinding, 1, &it.instanceBuf, &off);

    if (indirectBuffer != VK_NULL_HANDLE) {
        VkBuffer vbo = it.dynamicVbo != VK_NULL_HANDLE ? it.dynamicVbo : it.mesh->vertexBuffer();
        VkDeviceSize vboOff = it.dynamicVbo != VK_NULL_HANDLE ? it.dynamicVboOffset : 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbo, &vboOff);
        vkCmdBindIndexBuffer(cmd, it.mesh->indexBuffer(), 0, VK_INDEX_TYPE_UINT32);
        
        vkCmdDrawIndexedIndirect(cmd, indirectBuffer, indirectOffset + itemIndex * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
    } else {
        VkBuffer vbo = it.dynamicVbo != VK_NULL_HANDLE ? it.dynamicVbo : it.mesh->vertexBuffer();
        VkDeviceSize vboOff = it.dynamicVbo != VK_NULL_HANDLE ? it.dynamicVboOffset : 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbo, &vboOff);
        vkCmdBindIndexBuffer(cmd, it.mesh->indexBuffer(), 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, it.indexCount, it.instanceCount, it.firstIndex, 0, 0);
    }
}

void MeshPass::playbackOpaqueMainPass(VkCommandBuffer cmd, VkDescriptorSet viewSet,
                                     const std::vector<Drawable::Item>& items,
                                     const Engine::FrameRenderPlan& plan,
                                     const VkExtent2D& extent,
                                     MaterialLibrary* materialLibrary,
                                     VkBuffer indirectBuffer,
                                     std::uint32_t indirectOffset) {
    auto drawBucket = [&](bool wantDoubleSided) {
        const vk::Pipeline* pipeline = meshPipelineFor(MeshSurfacePass::Opaque,
                                                       wantDoubleSided, plan);
        if (!pipeline) return;
        pipeline->bindAndSetViewport(cmd, extent);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipeline->layout(),
                                0, 1, &viewSet, 0, nullptr);
        std::uint32_t boundMaterial = ~0u;
        for (std::uint32_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            if (it.translucent) continue;
            if (it.doubleSided != wantDoubleSided) continue;
            recordItemDraw(cmd, it, pipeline->layout(),
                            true, 0u, pbr::kShadowMatrixSpaceCascade, 0u, materialLibrary, indirectBuffer, indirectOffset, i, &boundMaterial);
        }
    };
    drawBucket(false);
    drawBucket(true);
}

void MeshPass::playbackTranslucentMainPass(VkCommandBuffer cmd, VkDescriptorSet viewSet,
                                          const std::vector<Drawable::Item>& items,
                                          const Engine::FrameRenderPlan& plan,
                                          const VkExtent2D& extent,
                                          MaterialLibrary* materialLibrary,
                                          VkBuffer indirectBuffer,
                                          std::uint32_t indirectOffset) {
    if (!plan.hasTranslucent) return;
    if (!plan.translucentPipelinesAvailable) return;

    const std::uint32_t translucentExtraFlags =
        plan.refractionEnabled ? pbr::kFeatureFlagRefraction : 0u;
    const vk::Pipeline* boundPipeline = nullptr;
    
    // EDUCATIONAL: Why don't we sort translucent items by pipeline like we do in the opaque pass?
    // Opaque rendering relies on the depth buffer for visibility, so draw order doesn't matter. 
    // We can group all items using the same pipeline to minimize expensive state changes.
    // Translucent rendering, however, must follow the Painter's Algorithm (drawn strictly back-to-front).
    // Sorting by pipeline would destroy this depth sorting and break alpha blending. 
    // Therefore, we must iterate in the depth-sorted order and dynamically bind pipelines as they change.
    
    std::uint32_t boundMaterial = ~0u;
    for (std::uint32_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        if (!it.translucent) continue;
        const vk::Pipeline* pipeline = meshPipelineFor(MeshSurfacePass::Translucent,
                                                       it.doubleSided, plan);
        if (!pipeline) continue;
        if (boundPipeline != pipeline) {
            pipeline->bindAndSetViewport(cmd, extent);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipeline->layout(),
                                    0, 1, &viewSet, 0, nullptr);
            boundPipeline = pipeline;
            boundMaterial = ~0u;
        }
        recordItemDraw(cmd, it, pipeline->layout(),
                        true, 0u, pbr::kShadowMatrixSpaceCascade, translucentExtraFlags, materialLibrary, indirectBuffer, indirectOffset, i, &boundMaterial);
    }
}

void MeshPass::validate(std::vector<std::string>& failures) const {
    if (m_cfg.translucentEnabled && !translucentPipelinesAvailable()) {
        failures.push_back("quality.translucentEnabled but translucent pipeline missing");
    }
}

} // namespace mgfx

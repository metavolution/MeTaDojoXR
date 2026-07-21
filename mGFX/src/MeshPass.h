#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Pipeline.h"
#include "mgfx/Engine.h"
#include "mgfx/MaterialLibrary.h"

#include <memory>
#include <vector>
#include <string>

namespace mgfx {

struct MeshPassConfig {
    VkFormat hdrFormat;
    VkFormat depthFormat;
    VkDescriptorSetLayout viewSetLayout;
    VkDescriptorSetLayout materialSetLayout;
    bool translucentEnabled;
};

class MeshPass {
public:
    enum class MeshSurfacePass : std::uint8_t {
        Opaque,
        Translucent,
    };

    MeshPass(vk::Context* ctx, const MeshPassConfig& cfg);
    ~MeshPass() = default;

    void playbackOpaqueMainPass(VkCommandBuffer cmd, VkDescriptorSet viewSet,
                                const std::vector<Drawable::Item>& items,
                                const Engine::FrameRenderPlan& plan,
                                const VkExtent2D& extent,
                                MaterialLibrary* materialLibrary,
                                VkBuffer indirectBuffer = VK_NULL_HANDLE,
                                std::uint32_t indirectOffset = 0);

    void playbackTranslucentMainPass(VkCommandBuffer cmd, VkDescriptorSet viewSet,
                                     const std::vector<Drawable::Item>& items,
                                     const Engine::FrameRenderPlan& plan,
                                     const VkExtent2D& extent,
                                     MaterialLibrary* materialLibrary,
                                     VkBuffer indirectBuffer = VK_NULL_HANDLE,
                                     std::uint32_t indirectOffset = 0);

    void recordItemDraw(VkCommandBuffer cmd, const Drawable::Item& it,
                        VkPipelineLayout pipelineLayout,
                        bool bindMaterial,
                        std::uint32_t shadowCascadeIdx,
                        std::uint32_t shadowMatrixSpace,
                        std::uint32_t extraFeatureFlags,
                        MaterialLibrary* materialLibrary,
                        VkBuffer indirectBuffer = VK_NULL_HANDLE,
                        std::uint32_t indirectOffset = 0,
                        std::uint32_t itemIndex = 0,
                        std::uint32_t* pBoundMaterial = nullptr);

    const vk::Pipeline* meshPipelineFor(MeshSurfacePass pass,
                                        bool doubleSided,
                                        const Engine::FrameRenderPlan& plan) const;

    void validate(std::vector<std::string>& failures) const;

    bool translucentPipelinesAvailable() const {
        return m_translucentPipeline || m_translucentPipelineDoubleSided ||
               m_translucentPipelineHdrOnly || m_translucentPipelineHdrOnlyDoubleSided;
    }

private:
    void initLayoutsAndPipeline();
    void initTranslucentPipeline();

    vk::Context* m_ctx = nullptr;
    MeshPassConfig m_cfg;

    std::unique_ptr<vk::Pipeline> m_pipeline;
    std::unique_ptr<vk::Pipeline> m_pipelineDoubleSided;
    std::unique_ptr<vk::Pipeline> m_pipelineHdrOnly;
    std::unique_ptr<vk::Pipeline> m_pipelineHdrOnlyDoubleSided;

    std::unique_ptr<vk::Pipeline> m_translucentPipeline;
    std::unique_ptr<vk::Pipeline> m_translucentPipelineDoubleSided;
    std::unique_ptr<vk::Pipeline> m_translucentPipelineHdrOnly;
    std::unique_ptr<vk::Pipeline> m_translucentPipelineHdrOnlyDoubleSided;
};

} // namespace mgfx

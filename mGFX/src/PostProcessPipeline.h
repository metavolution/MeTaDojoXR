// mgfx/PostProcessPipeline.h
#pragma once

#include <vulkan/vulkan.h>
#include <memory>
#include <vector>

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/Common.h"
#include "vk/RenderGraph.h"
#include "mgfx/pbr/RenderSchema.h"
#include "HDRPass.h"
#include "BloomPass.h"
#include "PostProcessPass.h"
#include "AutoExposurePass.h"
#include "TAAPass.h"
#include "mgfx/FrameOrchestrator.h"
#include "MotionBlurPass.h"

namespace mgfx {
namespace vk { class RenderGraph; }

class Engine;

class PostProcessPipeline {
public:
    PostProcessPipeline(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, Engine* engine);
    ~PostProcessPipeline();

    void initialize(VkExtent2D currentExtent, const std::vector<vk::Buffer*>& viewBuffers,
                    const std::vector<vk::Buffer*>& atmosphereBuffers);
    void destroyTargets();
    void recreateTargetsIfNeeded(VkExtent2D currentExtent);

    void refreshRuntimeState(VkExtent2D currentExtent);
    
    HDRPass::Target& hdrTarget(std::uint32_t frameIdx) { return m_hdrPass->hdrTarget(frameIdx); }
    HDRPass::Target& normalTarget(std::uint32_t frameIdx) { return m_hdrPass->normalTarget(frameIdx); }

    HDRPass* hdrPass() const { return m_hdrPass.get(); }
    BloomPass* bloomPass() const { return m_bloomPass.get(); }
    PostProcessPass* postProcessPass() const { return m_postProcessPass.get(); }
    AutoExposurePass* autoExposurePass() const { return m_autoExposurePass.get(); }
    MotionBlurPass* motionBlurPass() const { return m_motionBlurPass.get(); }

    pbr::PostProcessPushConstantBlock resolvePushConstants(std::uint32_t frameIndex) const;
    pbr::PostProcessSettingsUBO resolveSettingsUBO(std::uint32_t frameIndex) const;
    void registerPasses(vk::RenderGraph& graph, const vk::FrameContext& fc, const FrameOrchestrator::ViewNames& names, bool writeNormalGBuffer, bool postNeedsDepth, VkImageView targetImageView, VkExtent2D targetExtent);

    bool refractionRuntimeResourcesAvailable() const;

    


    void validate(std::vector<std::string>& failures) const;

private:
    vk::Context* m_ctx = nullptr;
    vk::DescriptorAllocator* m_descAlloc = nullptr;
    Engine* m_engine = nullptr;

    std::unique_ptr<HDRPass> m_hdrPass;
    std::unique_ptr<TAAPass> m_taaPass;
    std::unique_ptr<BloomPass> m_bloomPass;
    std::unique_ptr<PostProcessPass> m_postProcessPass;
    std::unique_ptr<AutoExposurePass> m_autoExposurePass;
    std::unique_ptr<MotionBlurPass> m_motionBlurPass;
};

} // namespace mgfx

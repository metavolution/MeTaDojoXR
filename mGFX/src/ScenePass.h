#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/scene/Scene.h"
#include "mgfx/scene/SceneHandle.h"
#include "mgfx/Engine.h"
#include "mgfx/vk/Buffer.h"
#include "CullingPass.h"
#include "SkinningPass.h"
#include "HZBPass.h"
#include "LightCullingPass.h"
#include "VolumetricFogPass.h"
#include "SSCSPass.h"
#include "SSSRPass.h"
#include "VRSPass.h"
#include "mgfx/FrameOrchestrator.h"

namespace mgfx {

class Engine;
class PostProcessPipeline;

class ScenePass {
public:
    explicit ScenePass(vk::Context* ctx, Engine* engine, vk::DescriptorAllocator* descAlloc);
    ~ScenePass();

    void prepare(std::uint32_t width, std::uint32_t height);
    void prepareFrame(std::uint32_t frameIndex, std::vector<Drawable::Item>& items);
    
    // culling functions
    void executeCullingForView(VkCommandBuffer cmd, std::uint32_t frameIndex, const math::mat4& view, const math::mat4& proj, std::uint32_t viewIndex, std::uint32_t cullMode);
    void getCullingBufferAndOffset(std::uint32_t frameIndex, std::uint32_t viewIndex, std::uint32_t cullMode, VkBuffer& outIndirectBuffer, VkDeviceSize& outIndirectOffset) const;

    void recordOpaqueScene(const vk::FrameContext& fc,
                           VkDescriptorSet viewSet,
                           const std::vector<Drawable::Item>& items,
                           const Engine::FrameRenderPlan& plan,
                           std::uint32_t cullingViewIndex,
                           std::uint32_t cullMode,
                           PostProcessPipeline* postPipeline);

    void recordTranslucentScene(const vk::FrameContext& fc,
                                VkDescriptorSet viewSet,
                                const std::vector<Drawable::Item>& items,
                                const Engine::FrameRenderPlan& plan,
                                std::uint32_t cullingViewIndex,
                                PostProcessPipeline* postPipeline);

    void registerPasses(vk::RenderGraph& graph,
                        const vk::FrameContext& fc,
                        const struct FrameOrchestrator::ViewContext& view,
                        const Engine::FrameRenderPlan& plan,
                        class ShadowPass* shadowPass,
                        PostProcessPipeline* postPipeline,
                        const std::vector<Drawable::Item>& drawItems);

private:
    // Wraps the actual mesh draw playback (opaque or translucent) in its own
    // vkCmdBeginRendering/EndRendering scope against the shared HDR/normal/
    // depth targets. `cullMode` doubles as the "which opaque sub-pass" and
    // "is this the first write this frame" signal: cullMode==1 (EarlyOpaqueScene)
    // clears; every later scene pass (LateOpaqueScene, TranslucentScene) loads
    // and accumulates on top — see the RenderGraph pass ordering in registerPasses.
    void recordScenePassImpl(const vk::FrameContext& fc,
                             VkDescriptorSet viewSet,
                             const std::vector<Drawable::Item>& items,
                             const Engine::FrameRenderPlan& plan,
                             bool isTranslucent,
                             std::uint32_t cullingViewIndex,
                             std::uint32_t cullMode,
                             PostProcessPipeline* postPipeline);

    vk::Context* m_ctx = nullptr;
    Engine* m_engine = nullptr;
    vk::DescriptorAllocator* m_descAlloc = nullptr;
    
    std::unique_ptr<CullingPass> m_cullingPass;
    std::unique_ptr<class SkinningPass> m_skinningPass;
    std::unique_ptr<HZBPass> m_hzbPass;
    std::unique_ptr<LightCullingPass> m_lightCullingPass;
    std::unique_ptr<VolumetricFogPass> m_volumetricFogPass;
    std::unique_ptr<SSCSPass> m_sscsPass;
    std::unique_ptr<SSSRPass> m_sssrPass;
    std::unique_ptr<VRSPass> m_vrsPass;
public:
    LightCullingPass* lightCullingPass() const { return m_lightCullingPass.get(); }
    VolumetricFogPass* volumetricFogPass() const { return m_volumetricFogPass.get(); }
    SSCSPass* sscsPass() const { return m_sscsPass.get(); }
    SSSRPass* sssrPass() const { return m_sssrPass.get(); }
    VRSPass* vrsPass() const { return m_vrsPass.get(); }
private:
    
    static constexpr std::uint32_t kMaxCullingViews = 16;

    struct FrameCullingData {
        std::unique_ptr<vk::Buffer> boundsBuffer;
        std::unique_ptr<vk::Buffer> indirectIn;
        std::unique_ptr<vk::Buffer> indirectOutEarly;
        std::unique_ptr<vk::Buffer> indirectOutLate;
        std::unique_ptr<vk::Buffer> historyBuffer;
        std::unique_ptr<vk::Buffer> dynamicVbo;
        VkDeviceSize capacity = 0;
        VkDeviceSize vertexCapacity = 0;
        std::uint32_t drawCount = 0;
        std::vector<SkinningPass::DispatchContext> skinningDispatches;
    };
    std::vector<FrameCullingData> m_frameData;
};

} // namespace mgfx

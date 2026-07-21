#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/FrameLoop.h"
#include "mgfx/math/Types.h"
#include "mgfx/Engine.h"
#include "mgfx/ShadowPassConfig.h"

#include <vector>
#include <memory>
#include <array>
#include <functional>

namespace mgfx {


class ShadowPass {
public:
    ShadowPass(vk::Context* ctx, const ShadowPassConfig& cfg);
    ~ShadowPass();

    void initialize(VkDescriptorSetLayout viewSetLayout, VkDescriptorSetLayout materialSetLayout);
    void destroy();

    math::vec3 computeCascadeSplits(float near, float far, float lambda = 0.5f) const;

    std::array<math::mat4, pbr::kNumShadowCascades> computeCascadeLightSpaceMatrices(
        const pbr::LightsBlock* lb,
        const Camera& cam,
        float aspect) const;

    void assignShadowAtlasTiles(const pbr::LightSourceRegistry& reg);

    using RecordItemDrawFn = std::function<void(
        VkCommandBuffer cmd, const Drawable::Item& it,
        VkPipelineLayout pipelineLayout, bool bindMaterial,
        std::uint32_t shadowCascadeIdx, std::uint32_t shadowMatrixSpace,
        std::uint32_t itemIndex)>;

    void registerResources(vk::RenderGraph& graph, std::uint32_t frameIndex);

    void registerPasses(vk::RenderGraph& graph,
                      const vk::FrameContext& fc,
                      VkDescriptorSet viewSet,
                      const std::vector<Drawable::Item>& items,
                      bool pipelinesAvailable,
                      const RecordItemDrawFn& drawFn);

    void validate(std::vector<std::string>& failures) const;

    bool pipelinesAvailable() const { return m_shadowPipeline != nullptr; }

    VkSampler sampler() const { return m_sampler; }
    VkImageView cascadeView(std::uint32_t frameIdx, std::uint32_t cascadeIdx) const {
        if (m_targets.empty()) return m_atlasStub ? m_atlasStub->view() : VK_NULL_HANDLE;
        return m_targets[frameIdx].cascades[cascadeIdx].view;
    }
    VkImageView atlasView(std::uint32_t frameIdx) const {
        if (m_atlases.empty()) return m_atlasStub ? m_atlasStub->view() : VK_NULL_HANDLE;
        return m_atlases[frameIdx].view;
    }
    vk::Image* atlasStub() const { return m_atlasStub.get(); }

    const std::array<math::mat4, pbr::kMaxShadowedLights>& shadowedLightMatrices() const {
        return m_shadowedLightMatrices;
    }
    std::uint32_t shadowedLightCount() const { return m_shadowedLightCount; }
    const math::vec3& cascadeSplits() const { return m_cascadeSplits; }

    void setConfig(const ShadowPassConfig& cfg) { m_cfg = cfg; }
    const ShadowPassConfig& config() const { return m_cfg; }

    const std::string& cascadeName(std::uint32_t c) const { return m_cascadeNames[c]; }
    const std::string& passCascadeName(std::uint32_t c) const { return m_passCascadeNames[c]; }
    const std::string& atlasName() const { return m_atlasName; }
    const std::string& passAtlasName() const { return m_passAtlasName; }

private:
    struct ShadowCascade {
        VkImage        image  = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView    view   = VK_NULL_HANDLE;
    };
    struct ShadowTarget {
        std::array<ShadowCascade, pbr::kNumShadowCascades> cascades{};
    };
    struct ShadowAtlas {
        VkImage        image  = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView    view   = VK_NULL_HANDLE;
    };

    struct ShadowBucketKey {
        bool doubleSided = false;
        bool alphaTested = false;
    };

    struct ShadowPipelineChoice {
        const vk::Pipeline* pipeline = nullptr;
        bool                bindMaterial = false;
    };

    static constexpr std::array<ShadowBucketKey, 4> shadowBucketOrder() noexcept {
        return {{
            { false, false },
            { false, true  },
            { true,  false },
            { true,  true  },
        }};
    }

    ShadowPipelineChoice shadowPipelineFor(bool doubleSided, bool alphaTested) const;

    void playbackShadowPass(VkCommandBuffer cmd,
                            VkDescriptorSet viewSet,
                            const std::vector<Drawable::Item>& items,
                            std::uint32_t matrixIdx,
                            std::uint32_t matrixSpace,
                            const RecordItemDrawFn& drawFn);

    vk::Context* m_ctx = nullptr;
    ShadowPassConfig m_cfg;

    std::vector<ShadowTarget> m_targets;
    std::vector<ShadowAtlas> m_atlases;
    VkSampler m_sampler = VK_NULL_HANDLE;
    math::vec3 m_cascadeSplits = math::vec3(0.0f);

    std::unique_ptr<vk::Image> m_atlasStub;

    std::unique_ptr<vk::Pipeline> m_shadowOpaquePipeline;
    std::unique_ptr<vk::Pipeline> m_shadowOpaquePipelineDoubleSided;
    std::unique_ptr<vk::Pipeline> m_shadowPipeline;
    std::unique_ptr<vk::Pipeline> m_shadowPipelineDoubleSided;

    std::array<math::mat4, pbr::kMaxShadowedLights> m_shadowedLightMatrices{};
    std::uint32_t m_shadowedLightCount = 0;

    std::string m_cascadeNames[pbr::kNumShadowCascades];
    std::string m_passCascadeNames[pbr::kNumShadowCascades];
    std::string m_atlasName;
    std::string m_passAtlasName;
};

} // namespace mgfx

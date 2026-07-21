#pragma once

#include "mgfx/Camera.h"
#include "mgfx/vk/Common.h"
#include <memory>
#include <vector>

#include "mgfx/vk/FrameLoop.h"
#include "mgfx/vk/XRSwapchain.h"

namespace mgfx {
class Engine;
namespace vk { class Buffer; }

class ViewOrchestrator {
public:
    ViewOrchestrator(Engine* engine);
    ~ViewOrchestrator();

    void initialize();
    void allocate(uint32_t framesInFlight);
    void updateDescriptorSets();

    void writeViewUBO(const vk::FrameContext& fc, const Camera& cam, uint32_t eyeIndex, const vk::XRSwapchain::ViewPose* xrPose);
    void validate(std::vector<std::string>& failures) const;

    VkDescriptorSetLayout layout() const { return m_viewSetLayout; }
    VkDescriptorSet viewSet(uint32_t frameIndex, uint32_t eyeIndex) const { return m_viewSets[frameIndex * 2 + eyeIndex]; }
    const std::vector<VkDescriptorSet>& viewSets() const { return m_viewSets; }

    vk::Buffer* viewBuffer(uint32_t frameIndex, uint32_t eyeIndex) const { return m_viewBuffers[frameIndex * 2 + eyeIndex].get(); }

    math::mat4 lastViewProjection() const { return m_lastViewProjection; }
    math::mat4 lastView() const { return m_lastView; }
    math::mat4 lastProjection() const { return m_lastProjection; }
    bool lastViewProjectionValid() const { return m_lastViewProjectionValid; }
    float lastCamNear() const { return m_lastCamNear; }
    float lastCamFar() const { return m_lastCamFar; }

    const std::array<math::mat4, pbr::kNumShadowCascades>& cachedCascadeMats() const { return m_cachedCascadeMats; }

private:
    Engine* m_engine;

    VkDescriptorSetLayout m_viewSetLayout = VK_NULL_HANDLE;
    std::vector<std::unique_ptr<vk::Buffer>> m_viewBuffers;
    std::vector<VkDescriptorSet> m_viewSets;

    math::mat4 m_lastViewProjection = math::mat4(1.0f);
    math::mat4 m_lastView = math::mat4(1.0f);
    math::mat4 m_lastProjection = math::mat4(1.0f);
    math::mat4 m_prevViewProjection = math::mat4(1.0f);
    bool m_lastViewProjectionValid = false;
    uint32_t m_frameCount = 0;
    float m_lastCamNear = 0.1f;
    float m_lastCamFar = 100.0f;

    math::vec2 m_prevJitter = math::vec2(0.0f);

    math::vec3 m_cachedSplits = math::vec3(0.0f);
    std::array<math::mat4, pbr::kNumShadowCascades> m_cachedCascadeMats;
};

} // namespace mgfx

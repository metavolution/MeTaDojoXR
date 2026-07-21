// src/HDRPass.h
#pragma once

#include <vulkan/vulkan.h>
#include <vector>
#include "mgfx/vk/Context.h"

namespace mgfx {

struct HDRPassConfig {
    VkFormat hdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    std::uint32_t framesInFlight = 2;
    bool refractionEnabled = false;
    bool normalGBufferRequired = false;
};

class HDRPass {
public:
    friend class PostProcessPipeline;
    struct Target {
        VkImage        image  = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView    view   = VK_NULL_HANDLE;
        VkImageLayout  layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    HDRPass(vk::Context* ctx, const HDRPassConfig& cfg);
    ~HDRPass();

    void initialize(VkExtent2D currentExtent);
    void destroy();
    void recreateTargetsIfNeeded(VkExtent2D currentExtent, const HDRPassConfig& cfg);

    VkExtent2D extent() const { return m_extent; }
    const HDRPassConfig& config() const { return m_cfg; }
    VkSampler hdrSampler() const { return m_hdrSampler; }
    VkSampler depthSampler() const { return m_depthSampler; }
    VkSampler normalSampler() const { return m_normalSampler; }
    VkSampler opaqueSceneSampler() const { return m_opaqueSceneSampler; }

    Target& hdrTarget(std::uint32_t frameIdx) { return m_hdrTargets[frameIdx]; }
    Target& normalTarget(std::uint32_t frameIdx) { return m_normalTargets[frameIdx]; }
    Target& velocityTarget(std::uint32_t frameIdx) { return m_velocityTargets[frameIdx]; }
    Target& opaqueSceneTarget(std::uint32_t frameIdx) { return m_opaqueSceneTargets[frameIdx]; }

    const std::vector<Target>& hdrTargets() const { return m_hdrTargets; }
    const std::vector<Target>& normalTargets() const { return m_normalTargets; }
    const std::vector<Target>& velocityTargets() const { return m_velocityTargets; }
    const std::vector<Target>& opaqueSceneTargets() const { return m_opaqueSceneTargets; }

    bool refractionRuntimeResourcesAvailable() const;

private:
    void allocImage(Target& t, VkFormat fmt, VkImageUsageFlags usage);

    vk::Context* m_ctx = nullptr;
    HDRPassConfig m_cfg;
    VkExtent2D m_extent = {0, 0};

    VkSampler m_hdrSampler = VK_NULL_HANDLE;
    VkSampler m_depthSampler = VK_NULL_HANDLE;
    VkSampler m_normalSampler = VK_NULL_HANDLE;
    VkSampler m_opaqueSceneSampler = VK_NULL_HANDLE;

    std::vector<Target> m_hdrTargets;
    std::vector<Target> m_normalTargets;
    std::vector<Target> m_velocityTargets;
    std::vector<Target> m_opaqueSceneTargets;
};

} // namespace mgfx

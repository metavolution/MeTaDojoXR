#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Pipeline.h"

#include <vulkan/vulkan.h>
#include <memory>
#include <array>
#include <vector>

namespace mgfx {

class VolumetricFogPass {
public:
    explicit VolumetricFogPass(vk::Context* ctx);
    ~VolumetricFogPass();

    void initialize(VkExtent2D extent, VkDescriptorSetLayout viewLayout);
    
    // Updates descriptor sets and executes compute shaders (inject + accum)
    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex, 
                 VkDescriptorSet viewSet, VkImageView depthImageView, VkImageView shadowAtlasView);

    struct Target {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    VkImageView getFogTargetView(std::uint32_t frameIndex) const {
        return m_accumTargets[frameIndex % 2].view;
    }

private:
    void allocImage3D(Target& t, VkFormat fmt, VkImageUsageFlags usage, VkExtent3D extent);
    void cleanTarget(Target& t);

    vk::Context* m_ctx = nullptr;

    VkExtent3D m_gridExtent{160, 90, 64};
    
    VkSampler m_sampler = VK_NULL_HANDLE;
    
    // One descriptor pool, layout, etc.
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets;

    std::unique_ptr<vk::Pipeline> m_injectPipeline;
    std::unique_ptr<vk::Pipeline> m_accumPipeline;

    // 3D Textures for injection and accumulation
    std::array<Target, 2> m_injectTargets;
    std::array<Target, 2> m_accumTargets;
};

} // namespace mgfx

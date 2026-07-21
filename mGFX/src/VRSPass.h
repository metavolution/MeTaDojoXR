#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Pipeline.h"
#include <vulkan/vulkan.h>
#include <memory>
#include <array>

namespace mgfx {

class VRSPass {
public:
    explicit VRSPass(vk::Context* ctx);
    ~VRSPass();

    void initialize(VkExtent2D extent);
    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkImageView prevHdrView, VkImageView velocityView);

    struct Target {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    VkImageView getRateImageView(std::uint32_t frameIndex) const {
        return m_targets[frameIndex % 2].view;
    }

private:
    void allocImage(Target& t, VkFormat fmt, VkImageUsageFlags usage, VkExtent2D extent);
    void cleanTarget(Target& t);

    vk::Context* m_ctx = nullptr;
    // Note: VRS rate images are typically downscaled by the max fragment size (e.g., / 16 or / 8)
    VkExtent2D m_extent; 
    
    VkSampler m_sampler = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets;

    std::unique_ptr<vk::Pipeline> m_pipeline;
    std::array<Target, 2> m_targets;
};

} // namespace mgfx

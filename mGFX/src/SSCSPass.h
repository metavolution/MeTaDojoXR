#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Pipeline.h"
#include <vulkan/vulkan.h>
#include <memory>
#include <array>

namespace mgfx {

class SSCSPass {
public:
    explicit SSCSPass(vk::Context* ctx);
    ~SSCSPass();

    void initialize(VkExtent2D extent, VkDescriptorSetLayout viewLayout);
    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkDescriptorSet viewSet, VkImageView depthImageView);

    struct Target {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    VkImageView getMaskView(std::uint32_t frameIndex) const {
        return m_targets[frameIndex % 2].view;
    }
    VkSampler sampler() const { return m_sampler; }

private:
    void allocImage(Target& t, VkFormat fmt, VkImageUsageFlags usage, VkExtent2D extent);
    void cleanTarget(Target& t);

    vk::Context* m_ctx = nullptr;
    VkExtent2D m_extent;
    
    VkSampler m_sampler = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets;

    std::unique_ptr<vk::Pipeline> m_pipeline;
    std::array<Target, 2> m_targets;
};

} // namespace mgfx

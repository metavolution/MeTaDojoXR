// src/SSSRPass.h
#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Pipeline.h"
#include <vulkan/vulkan.h>
#include <memory>
#include <array>

namespace mgfx {

class SSSRPass {
public:
    SSSRPass(vk::Context* ctx);
    ~SSSRPass();

    void initialize(VkExtent2D extent, VkDescriptorSetLayout viewLayout);
    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkDescriptorSet viewSet, VkImageView depthImageView, VkImageView normalImageView, VkImageView hdrImageView);

private:
    vk::Context* m_ctx = nullptr;
    VkExtent2D m_extent = {0, 0};

    VkSampler m_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets{};

    std::unique_ptr<vk::Pipeline> m_pipeline;
};

} // namespace mgfx

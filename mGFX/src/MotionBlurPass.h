#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Pipeline.h"
#include <vulkan/vulkan.h>
#include <memory>

namespace mgfx {

class MotionBlurPass {
public:
    explicit MotionBlurPass(vk::Context* ctx);
    ~MotionBlurPass();

    void initialize(VkExtent2D extent);
    void recreateTargetsIfNeeded(VkExtent2D extent);
    void destroy();
    
    // Execute Motion Blur compute pass.
    void execute(VkCommandBuffer cmd, VkImageView hdrImageView, VkImageView velocityImageView, float motionBlurStrength);

    VkImageView resolvedTarget() const {
        return m_resolvedTarget.view;
    }

    // Underlying image for RenderGraph::registerImage.
    VkImage resolvedImage() const {
        return m_resolvedTarget.image;
    }

private:
    struct Target {
        VkImage        image  = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView    view   = VK_NULL_HANDLE;
    };

    void allocImage(Target& t, VkFormat fmt, VkImageUsageFlags usage);
    void cleanTarget(Target& t);

    vk::Context* m_ctx = nullptr;
    VkExtent2D m_extent = {0, 0};
    
    std::unique_ptr<vk::Pipeline> m_pipeline;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSet m_descriptorSet = VK_NULL_HANDLE;
    
    VkSampler m_sampler = VK_NULL_HANDLE;
    
    Target m_resolvedTarget;
};

} // namespace mgfx

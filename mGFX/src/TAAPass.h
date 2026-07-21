#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Pipeline.h"
#include <vulkan/vulkan.h>
#include <array>
#include <memory>

namespace mgfx {

class TAAPass {
public:
    explicit TAAPass(vk::Context* ctx);
    ~TAAPass();

    void initialize(VkExtent2D extent);
    void recreateTargetsIfNeeded(VkExtent2D extent);
    void destroy();
    
    // Execute TAA compute pass.
    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkImageView hdrImageView, VkImageView velocityImageView, VkImageView depthImageView);

    VkImageView resolvedTarget() const {
        return m_resolvedTarget.view;
    }

    // Underlying image for RenderGraph::registerImage (the graph tracks layout
    // transitions on the VkImage, not the view).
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
    std::array<VkDescriptorSet, 2> m_descriptorSets;
    
    VkSampler m_sampler = VK_NULL_HANDLE;
    
    std::array<Target, 2> m_historyTargets;
    Target m_resolvedTarget;

    // False until the history targets have been transitioned out of UNDEFINED.
    // Reset on (re)allocation; primed on the first execute so the read-side
    // history (never written on frame 0) has a valid SHADER_READ layout.
    bool m_historyPrimed = false;
};

} // namespace mgfx

#pragma once

#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/Image.h"
#include <vector>
#include <memory>

namespace mgfx {

// Hi-Z depth pyramid: mip 0 mirrors the scene depth (max-reduced 2×2
// neighbourhood), each further mip is a 2×2 max reduce of the previous one.
// Built as a chain of hzb_reduce.comp dispatches — one per mip — instead of
// AMD SPD: the pyramid feeds occlusion culling, so correctness beats the
// single-dispatch elegance here.
class HZBPass {
public:
    HZBPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc);
    ~HZBPass();

    void prepare(std::uint32_t width, std::uint32_t height, std::uint32_t framesInFlight);
    void cleanup();

    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkImageView inputDepth);

    VkImageView hzbView(std::uint32_t frameIndex) const { return m_hzbImages[frameIndex] ? m_hzbImages[frameIndex]->view() : VK_NULL_HANDLE; }
    VkSampler hzbSampler() const { return m_sampler; }
    std::uint32_t width() const { return m_width; }
    std::uint32_t height() const { return m_height; }

private:
    vk::Context* m_ctx;
    vk::DescriptorAllocator* m_descAlloc;

    std::uint32_t m_width = 0;
    std::uint32_t m_height = 0;
    std::uint32_t m_mips = 0;

    std::vector<std::unique_ptr<vk::Image>> m_hzbImages;
    std::vector<std::vector<VkImageView>> m_mipViews; // per frame, per mip
    VkSampler m_sampler = VK_NULL_HANDLE;

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::unique_ptr<vk::Pipeline> m_pipeline;

    std::vector<std::vector<VkDescriptorSet>> m_descriptorSets;  // per frame, per mip
    std::vector<VkImageView> m_lastDepthInput;                   // per frame — mip-0 set rewrite guard
};

} // namespace mgfx

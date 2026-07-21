#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/Pipeline.h"
#include "mgfx/pbr/RenderSchema.h"
#include "mgfx/vk/FrameLoop.h"

#include <vector>
#include <memory>
#include <array>

namespace mgfx {

struct BloomPassConfig {
    bool enabled = true;
    float threshold = 1.0f;
    float intensity = 1.0f;
    float strength = 0.05f;
    std::uint32_t mipCount = 5;
    VkFormat hdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    std::uint32_t framesInFlight = 2;
};

class BloomPass {
public:
    friend class PostProcessPipeline;
    BloomPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, const BloomPassConfig& cfg);
    ~BloomPass();

    void initialize(VkExtent2D hdrExtent, const std::vector<VkImageView>& hdrViews, std::vector<VkDescriptorSet>& postSets);
    void destroy();

    void ensureRuntimeResources(const std::vector<VkImageView>& hdrViews);
    void recreateTargetsIfNeeded(VkExtent2D hdrExtent, std::vector<VkDescriptorSet>& postSets);
    void render(VkCommandBuffer cmd, std::uint32_t frameIndex, VkImage hdrImage, VkImageView hdrView);
    void refreshRuntimeState(const std::vector<VkImageView>& hdrViews, VkExtent2D hdrExtent);

    void setConfig(const BloomPassConfig& cfg) { m_cfg = cfg; }
    void setMipCount(std::uint32_t n);
    const BloomPassConfig& config() const { return m_cfg; }

    // Used when disabled to stub the post.frag binding 1
    void stubPostDescriptor(std::vector<VkDescriptorSet>& postSets, VkDescriptorImageInfo stubInfo);

    VkSampler sampler() const { return m_sampler; }

private:
    struct BloomMip {
        VkImageView view = VK_NULL_HANDLE;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        VkDescriptorSet sampleSet = VK_NULL_HANDLE;
    };
    struct BloomTarget {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView fullView = VK_NULL_HANDLE;
        std::uint32_t mipCount = 0;
        std::array<BloomMip, pbr::kMaxBloomMips> mips{};
    };

    vk::Context* m_ctx = nullptr;
    vk::DescriptorAllocator* m_descAlloc = nullptr;
    BloomPassConfig m_cfg;

    std::vector<BloomTarget> m_targets;
    VkExtent2D m_baseExtent = {0, 0};
    std::uint32_t m_mipCountAlloc = 0;

    VkSampler m_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> m_hdrSets;
    std::unique_ptr<vk::Pipeline> m_combinePipeline;
    std::unique_ptr<vk::Pipeline> m_additivePipeline;
};

} // namespace mgfx

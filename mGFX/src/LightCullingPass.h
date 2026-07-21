#pragma once

#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/math/Types.h"
#include <vector>
#include <memory>

namespace mgfx {

class LightCullingPass {
public:
    LightCullingPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc);
    ~LightCullingPass();

    void prepare();
    void cleanup();

    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex,
                 VkBuffer lightsBuffer, math::mat4 view, math::mat4 proj, std::uint32_t width, std::uint32_t height);

    VkBuffer clusterGridBuffer(std::uint32_t frameIndex) const { return m_clusterGridBuffers[frameIndex]->handle(); }
    VkBuffer clusterIndicesBuffer(std::uint32_t frameIndex) const { return m_clusterIndicesBuffers[frameIndex]->handle(); }

    static constexpr std::uint32_t kGridX = 16;
    static constexpr std::uint32_t kGridY = 9;
    static constexpr std::uint32_t kGridZ = 24;
    static constexpr std::uint32_t kMaxLights = 4096;
    static constexpr std::uint32_t kMaxIndices = kGridX * kGridY * kGridZ * 128;

private:
    vk::Context* m_ctx;
    vk::DescriptorAllocator* m_descAlloc;

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::unique_ptr<vk::Pipeline> m_pipeline;

    std::vector<VkDescriptorSet> m_descriptorSets;
    std::vector<std::unique_ptr<vk::Buffer>> m_clusterGridBuffers;
    std::vector<std::unique_ptr<vk::Buffer>> m_clusterIndicesBuffers;
    std::vector<VkBuffer> m_lastLightsBuffer;  // per-frame write cache (skip redundant updates)
};

} // namespace mgfx

#pragma once

#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/math/Types.h"
#include <array>
#include <vector>
#include <memory>

namespace mgfx {

struct CullingConfig {
    bool enabled = true;
};

class CullingPass {
public:
    CullingPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc);
    ~CullingPass();

    void prepare();
    void cleanup();

    struct CullingDispatchContext {
        std::uint32_t drawCount;
        VkBuffer boundsBuffer;
        VkBuffer indirectBufferOut;
        VkBuffer indirectBufferIn;
        VkBuffer historyBuffer;
        VkImageView hzbView;
        VkSampler hzbSampler;
        math::mat4 view;
        math::mat4 proj;
        std::uint32_t outOffset;
        std::uint32_t cullMode; // 0=Frustum, 1=Early, 2=Late
        float hzbWidth;
        float hzbHeight;
    };

    void updateDescriptors(std::uint32_t frameIndex, const CullingDispatchContext& dispatchCtx);
    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex, const CullingDispatchContext& dispatchCtx);

private:
    // Early and late culling run in the same command buffer with different
    // indirect-output buffers. They must NOT share a descriptor set: updating
    // a set that is already bound in the recording command buffer invalidates
    // it (VUID) and makes the early dispatch consume the late bindings.
    static constexpr std::uint32_t kCullModes = 3; // frustum / early / late
    std::uint32_t setIndex(std::uint32_t frameIndex, std::uint32_t cullMode) const {
        return frameIndex * kCullModes + (cullMode < kCullModes ? cullMode : 0);
    }

    // Snapshot of what a set currently holds so identical re-writes can be
    // skipped — a redundant vkUpdateDescriptorSets still invalidates any
    // recording command buffer that already bound the set.
    struct SetContents {
        VkBuffer bounds = VK_NULL_HANDLE;
        VkBuffer out = VK_NULL_HANDLE;
        VkBuffer in = VK_NULL_HANDLE;
        VkBuffer history = VK_NULL_HANDLE;
        VkImageView hzb = VK_NULL_HANDLE;
        bool operator==(const SetContents&) const = default;
    };

    vk::Context* m_ctx;
    vk::DescriptorAllocator* m_descAlloc;
    CullingConfig m_cfg;

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::unique_ptr<vk::Pipeline> m_pipeline;

    std::vector<VkDescriptorSet> m_descriptorSets;  // [frame * kCullModes + mode]
    std::vector<SetContents>     m_setContents;     // parallel to m_descriptorSets
};

} // namespace mgfx

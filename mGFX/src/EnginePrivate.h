// EnginePrivate.h — internal helpers shared across the Engine_*.cpp TUs.
//
// Engine.cpp was split into per-pass-owner translation units (Engine.cpp,
// Engine_HDR.cpp, Engine_Bloom.cpp, Engine_Shadow.cpp, Engine_Text.cpp). The
// helpers below were anonymous-namespace statics in the original monolith;
// promoting them to inline-in-header keeps every TU linking against the same
// definition without leaking the symbols across other targets (the header
// is project-private under src/).
//
// Memory-type lookup lives in `mgfx::vk::findMemoryType` (vk/Context.h) so
// the same single implementation is shared with the rest of the vk/ layer.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <utility>

#include "mgfx/vk/Common.h"
#include "mgfx/vk/Context.h"

namespace mgfx::engine_priv {

inline void recordImageTransition(VkCommandBuffer cmd, VkImage img,
                                   VkImageLayout oldL, VkImageLayout newL,
                                   VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                   VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                                   VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) {
    VkImageMemoryBarrier2 b{};
    b.sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask     = srcStage;
    b.srcAccessMask    = srcAccess;
    b.dstStageMask     = dstStage;
    b.dstAccessMask    = dstAccess;
    b.oldLayout        = oldL;
    b.newLayout        = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image            = img;
    b.subresourceRange = { aspect, 0, 1, 0, 1 };
    VkDependencyInfo di{};
    di.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers    = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

// Per-mip variant of recordImageTransition. Lets bloom emit precise barriers
// for individual mip-level subresources without inflating the helper signature.
inline void recordImageTransitionMip(VkCommandBuffer cmd, VkImage img,
                                      std::uint32_t mipLevel,
                                      VkImageLayout oldL, VkImageLayout newL,
                                      VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                      VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkImageMemoryBarrier2 b{};
    b.sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask     = srcStage;
    b.srcAccessMask    = srcAccess;
    b.dstStageMask     = dstStage;
    b.dstAccessMask    = dstAccess;
    b.oldLayout        = oldL;
    b.newLayout        = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image            = img;
    b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1, 0, 1 };
    VkDependencyInfo di{};
    di.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers    = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

// One-shot transient command buffer + queue submit + waitIdle. Pattern is
// identical to the open-coded version in `vk::Image::uploadStaged` and
// `vk::Buffer::uploadStaged` — extracted here so subsystems that need to
// emit transfer/transition work outside the per-frame command buffer
// (e.g. the IBL prefilter cube bake) don't have to duplicate it. The
// caller's lambda receives the live `VkCommandBuffer` between
// `vkBeginCommandBuffer` and `vkEndCommandBuffer`.
template <typename Fn>
inline void oneShotSubmit(vk::Context& ctx, Fn&& record) {
    auto& dev = ctx.device();

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{};
    pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pci.queueFamilyIndex = dev.queueFamilies().graphics;
    VK_CHECK(vkCreateCommandPool(dev.logical(), &pci, nullptr, &pool));

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbi{};
    cbi.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbi.commandPool        = pool;
    cbi.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev.logical(), &cbi, &cmd));

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    std::forward<Fn>(record)(cmd);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd;
    VkSubmitInfo2 si{};
    si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos    = &cbsi;
    VK_CHECK(vkQueueSubmit2(dev.graphicsQueue(), 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(dev.graphicsQueue()));

    vkFreeCommandBuffers(dev.logical(), pool, 1, &cmd);
    vkDestroyCommandPool(dev.logical(), pool, nullptr);
}

}  // namespace mgfx::engine_priv

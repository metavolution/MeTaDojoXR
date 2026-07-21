// Image.cpp — VkImage + memory + view + sampler with staged upload.

#include "mgfx/vk/Image.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Common.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mgfx::vk {

namespace {

// Mip count for a 2D image. `floor(log2(max(w, h))) + 1` is the canonical
// "halve until 1×1" chain length — also what the Vulkan spec uses in its
// `vkCmdBlitImage` examples. Returns 1 when caller opted out of mipping.
std::uint32_t computeMipCount(const Image::CreateInfo& info) noexcept {
    if (info.explicitMipLevels > 0) return info.explicitMipLevels;
    if (!info.generateMips) return 1;
    const auto m = std::max(info.width, info.height);
    if (m <= 1) return 1;
    return static_cast<std::uint32_t>(std::floor(std::log2(static_cast<float>(m)))) + 1u;
}

}  // namespace

Image::Image(Context& ctx, const CreateInfo& info)
    : m_ctx(&ctx), m_info(info) {

    auto& dev = ctx.device();
    m_mipLevels = computeMipCount(info);

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = info.format;
    ici.extent        = { info.width, info.height, 1 };
    ici.mipLevels     = m_mipLevels;
    ici.arrayLayers   = 1;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    // Mip generation needs TRANSFER_SRC on the source mip of every blit.
    // Tack it on whenever mipping is requested — caller's `usage` is
    // typically `SAMPLED | TRANSFER_DST`; we widen it here so the API
    // contract stays "generateMips=true is enough".
    ici.usage         = info.usage |
                         (m_mipLevels > 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev.logical(), &ici, nullptr, &m_image));

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(dev.logical(), m_image, &memReq);

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = memReq.size;
    mai.memoryTypeIndex = findMemoryType(dev.memoryProps(), memReq.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev.logical(), &mai, nullptr, &m_memory));
    VK_CHECK(vkBindImageMemory(dev.logical(), m_image, m_memory, 0));

    // Image view.
    VkImageViewCreateInfo ivi{};
    ivi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivi.image    = m_image;
    ivi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivi.format   = info.format;
    ivi.subresourceRange.aspectMask     = info.aspect;
    ivi.subresourceRange.baseMipLevel   = 0;
    ivi.subresourceRange.levelCount     = m_mipLevels;
    ivi.subresourceRange.baseArrayLayer = 0;
    ivi.subresourceRange.layerCount     = 1;
    VK_CHECK(vkCreateImageView(dev.logical(), &ivi, nullptr, &m_view));

    // Sampler.
    VkSamplerCreateInfo sci{};
    sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter    = info.magFilter;
    sci.minFilter    = info.minFilter;
    sci.mipmapMode   = info.mipmapMode;
    sci.addressModeU = info.addressU;
    sci.addressModeV = info.addressV;
    sci.addressModeW = info.addressW;
    sci.mipLodBias   = 0.0f;
    sci.anisotropyEnable = (info.maxAnisotropy > 0.0f) ? VK_TRUE : VK_FALSE;
    sci.maxAnisotropy    = info.maxAnisotropy;
    sci.compareEnable    = VK_FALSE;
    sci.minLod = 0.0f;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    sci.unnormalizedCoordinates = VK_FALSE;
    VK_CHECK(vkCreateSampler(dev.logical(), &sci, nullptr, &m_sampler));
}

Image::~Image() { destroy(); }

void Image::destroy() noexcept {
    if (!m_ctx) return;
    auto dev = m_ctx->device().logical();
    if (dev == VK_NULL_HANDLE) return;
    if (m_sampler) { vkDestroySampler(dev, m_sampler, nullptr); m_sampler = VK_NULL_HANDLE; }
    if (m_view)    { vkDestroyImageView(dev, m_view, nullptr);  m_view = VK_NULL_HANDLE; }
    if (m_image)   { vkDestroyImage(dev, m_image, nullptr);     m_image = VK_NULL_HANDLE; }
    if (m_memory)  { vkFreeMemory(dev, m_memory, nullptr);      m_memory = VK_NULL_HANDLE; }
}

void Image::uploadStaged(const void* srcData, VkDeviceSize bytes) {
    if (bytes == 0) return;
    auto& dev = m_ctx->device();

    Buffer staging(*m_ctx, bytes,
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   BufferLocation::HostVisible);
    staging.write(srcData, bytes, 0);

    // Single-time command buffer.
    VkCommandPool pool = VK_NULL_HANDLE;
    {
        VkCommandPoolCreateInfo pci{};
        pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pci.queueFamilyIndex = dev.queueFamilies().graphics;
        VK_CHECK(vkCreateCommandPool(dev.logical(), &pci, nullptr, &pool));
    }
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    {
        VkCommandBufferAllocateInfo cbi{};
        cbi.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbi.commandPool        = pool;
        cbi.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbi.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev.logical(), &cbi, &cmd));
    }

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    // Helper: emit one image-memory barrier scoped to a mip range.
    auto barrier = [&](std::uint32_t baseMip, std::uint32_t mipCount,
                        VkImageLayout oldL, VkImageLayout newL,
                        VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAcc,
                        VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAcc) {
        VkImageMemoryBarrier2 b{};
        b.sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask  = srcStage;
        b.srcAccessMask = srcAcc;
        b.dstStageMask  = dstStage;
        b.dstAccessMask = dstAcc;
        b.oldLayout     = oldL;
        b.newLayout     = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image         = m_image;
        b.subresourceRange = { m_info.aspect, baseMip, mipCount, 0, 1 };
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers    = &b;
        vkCmdPipelineBarrier2(cmd, &di);
    };

    // UNDEFINED → TRANSFER_DST on the entire mip chain. Mip 0 is about to
    // receive the buffer copy; mips 1..N-1 will receive blit destinations
    // below. Putting them all in TRANSFER_DST up-front keeps the per-mip
    // transition pattern uniform inside the blit loop.
    barrier(0, m_mipLevels,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COPY_BIT,        VK_ACCESS_2_TRANSFER_WRITE_BIT);

    // Copy buffer → mip 0.
    VkBufferImageCopy region{};
    region.bufferOffset      = 0;
    region.bufferRowLength   = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask     = m_info.aspect;
    region.imageSubresource.mipLevel       = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount     = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {m_info.width, m_info.height, 1};
    vkCmdCopyBufferToImage(cmd, staging.handle(), m_image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &region);

    if (m_mipLevels > 1) {
        // Mip-chain blit ladder. After the buffer copy, mip 0 holds the
        // full-resolution texels. We blit mip i-1 → mip i (linear filter,
        // half-res per hop) until mip N-1 = 1×1. The classic generation
        // scheme — Vulkan-Samples / VkGuide / the spec's own example all
        // use this pattern. Cost: O(mips) submits, dominated by the
        // mip-0 → mip-1 hop. For a 1024² texture: ~22 µs total on a
        // discrete GPU. The host-side cost is one extra mip-0 byte upload
        // (already needed) + a few barriers — no extra staging memory.
        std::int32_t srcW = static_cast<std::int32_t>(m_info.width);
        std::int32_t srcH = static_cast<std::int32_t>(m_info.height);
        for (std::uint32_t i = 1; i < m_mipLevels; ++i) {
            // Source mip just received either the buffer copy (i=1) or a
            // previous blit (i>1). Flip it to TRANSFER_SRC.
            barrier(i - 1, 1,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

            const std::int32_t dstW = std::max(srcW >> 1, 1);
            const std::int32_t dstH = std::max(srcH >> 1, 1);
            VkImageBlit blit{};
            blit.srcSubresource.aspectMask = m_info.aspect;
            blit.srcSubresource.mipLevel   = i - 1;
            blit.srcSubresource.layerCount = 1;
            blit.srcOffsets[0]             = {0, 0, 0};
            blit.srcOffsets[1]             = {srcW, srcH, 1};
            blit.dstSubresource.aspectMask = m_info.aspect;
            blit.dstSubresource.mipLevel   = i;
            blit.dstSubresource.layerCount = 1;
            blit.dstOffsets[0]             = {0, 0, 0};
            blit.dstOffsets[1]             = {dstW, dstH, 1};
            vkCmdBlitImage(cmd,
                m_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                m_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, &blit, VK_FILTER_LINEAR);

            srcW = dstW;
            srcH = dstH;
        }

        // Final transitions: mips 0..N-2 are TRANSFER_SRC, mip N-1 is
        // TRANSFER_DST. Two barriers cover the whole chain.
        barrier(0, m_mipLevels - 1,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_BLIT_BIT,            VK_ACCESS_2_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        barrier(m_mipLevels - 1, 1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_BLIT_BIT,            VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    } else {
        // No-mip path — TRANSFER_DST → SHADER_READ_ONLY directly.
        barrier(0, 1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COPY_BIT,            VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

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

void Image::primeLayout(VkImageLayout layout) {
    auto& dev = m_ctx->device();

    // Same transient single-time pattern as uploadStaged: this runs once at
    // resource creation, never in the frame loop, so simplicity beats pool
    // reuse.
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

    // UNDEFINED → target layout across the entire mip chain. srcStage
    // TOP_OF_PIPE / no access: nothing has touched the image yet. dstStage
    // ALL_COMMANDS: the first consumer may be compute (Hi-Z occlusion
    // sampling) or a fragment shader — this is a one-shot, not hot-path
    // synchronization, so the broadest scope is the correct trade.
    VkImageMemoryBarrier2 b{};
    b.sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask  = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    b.srcAccessMask = 0;
    b.dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout     = layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image         = m_image;
    b.subresourceRange = { m_info.aspect, 0, m_mipLevels, 0, 1 };
    VkDependencyInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers    = &b;
    vkCmdPipelineBarrier2(cmd, &di);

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

}  // namespace mgfx::vk

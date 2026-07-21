#include "mgfx/vk/AsyncUploader.h"
#include <stdexcept>
#include <cstring>

namespace mgfx::vk {

AsyncUploader::AsyncUploader(const Context& ctx) : m_ctx(ctx) {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = m_ctx.device().queueFamilies().transfer;

    if (vkCreateCommandPool(m_ctx.device().logical(), &poolInfo, nullptr, &m_cmdPool) != VK_SUCCESS) {
        throw std::runtime_error("failed to create command pool for AsyncUploader");
    }

    m_batches.resize(MAX_BATCHES);
    for (std::size_t i = 0; i < MAX_BATCHES; ++i) {
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = m_cmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;

        if (vkAllocateCommandBuffers(m_ctx.device().logical(), &allocInfo, &m_batches[i].cmdBuffer) != VK_SUCCESS) {
            throw std::runtime_error("failed to allocate command buffer for AsyncUploader");
        }

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT; // Create signaled so first wait succeeds
        if (vkCreateFence(m_ctx.device().logical(), &fenceInfo, nullptr, &m_batches[i].fence) != VK_SUCCESS) {
            throw std::runtime_error("failed to create fence for AsyncUploader");
        }
    }
}

AsyncUploader::~AsyncUploader() {
    waitAll();
    for (auto& batch : m_batches) {
        cleanupBatch(batch);
        vkDestroyFence(m_ctx.device().logical(), batch.fence, nullptr);
    }
    vkDestroyCommandPool(m_ctx.device().logical(), m_cmdPool, nullptr);
}

void AsyncUploader::cleanupBatch(TransferBatch& batch) {
    for (auto& sb : batch.stagingBuffers) {
        vkDestroyBuffer(m_ctx.device().logical(), sb.buffer, nullptr);
        vkFreeMemory(m_ctx.device().logical(), sb.memory, nullptr);
    }
    batch.stagingBuffers.clear();
    
    if (batch.currentStaging.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(m_ctx.device().logical(), batch.currentStaging.buffer, nullptr);
        vkFreeMemory(m_ctx.device().logical(), batch.currentStaging.memory, nullptr);
        batch.currentStaging = StagingBuffer{};
    }
}

void AsyncUploader::beginCommand(TransferBatch& batch) {
    if (batch.inFlight) {
        vkWaitForFences(m_ctx.device().logical(), 1, &batch.fence, VK_TRUE, UINT64_MAX);
        batch.inFlight = false;
        cleanupBatch(batch);
        vkResetCommandBuffer(batch.cmdBuffer, 0);
    }

    if (!batch.hasCommands) {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(batch.cmdBuffer, &beginInfo);
        batch.hasCommands = true;
    }
}

void AsyncUploader::ensureStagingCapacity(TransferBatch& batch, std::size_t size) {
    if (batch.currentStaging.size - batch.currentStaging.offset >= size && batch.currentStaging.buffer != VK_NULL_HANDLE) {
        return;
    }
    
    if (batch.currentStaging.buffer != VK_NULL_HANDLE) {
        batch.stagingBuffers.push_back(batch.currentStaging);
    }

    std::size_t newSize = std::max<std::size_t>(16 * 1024 * 1024, size); // 16 MB default or size

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = newSize;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    StagingBuffer newStaging;
    if (vkCreateBuffer(m_ctx.device().logical(), &bufferInfo, nullptr, &newStaging.buffer) != VK_SUCCESS) {
        throw std::runtime_error("failed to create staging buffer for AsyncUploader");
    }

    VkMemoryRequirements memRequirements;
    vkGetBufferMemoryRequirements(m_ctx.device().logical(), newStaging.buffer, &memRequirements);

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memRequirements.size;
    allocInfo.memoryTypeIndex = findMemoryType(m_ctx.device().memoryProps(), memRequirements.memoryTypeBits, 
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    if (vkAllocateMemory(m_ctx.device().logical(), &allocInfo, nullptr, &newStaging.memory) != VK_SUCCESS) {
        throw std::runtime_error("failed to allocate staging buffer memory for AsyncUploader");
    }

    vkBindBufferMemory(m_ctx.device().logical(), newStaging.buffer, newStaging.memory, 0);
    vkMapMemory(m_ctx.device().logical(), newStaging.memory, 0, newSize, 0, &newStaging.mapped);
    
    newStaging.size = newSize;
    newStaging.offset = 0;
    batch.currentStaging = newStaging;
}

void AsyncUploader::uploadBuffer(VkBuffer dst, std::size_t offset, std::size_t size, const void* data) {
    std::lock_guard<std::mutex> lock(m_mutex);
    TransferBatch& batch = m_batches[m_currentBatchIndex];
    beginCommand(batch);
    ensureStagingCapacity(batch, size);

    std::memcpy(static_cast<char*>(batch.currentStaging.mapped) + batch.currentStaging.offset, data, size);

    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = batch.currentStaging.offset;
    copyRegion.dstOffset = offset;
    copyRegion.size = size;

    vkCmdCopyBuffer(batch.cmdBuffer, batch.currentStaging.buffer, dst, 1, &copyRegion);

    // Queue ownership transfer: RELEASE from transferQueue
    uint32_t transferFamily = m_ctx.device().queueFamilies().transfer;
    uint32_t graphicsFamily = m_ctx.device().queueFamilies().graphics;
    
    if (transferFamily != graphicsFamily) {
        VkBufferMemoryBarrier releaseBarrier{};
        releaseBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        releaseBarrier.srcQueueFamilyIndex = transferFamily;
        releaseBarrier.dstQueueFamilyIndex = graphicsFamily;
        releaseBarrier.buffer = dst;
        releaseBarrier.offset = offset;
        releaseBarrier.size = size;
        releaseBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        releaseBarrier.dstAccessMask = 0;

        vkCmdPipelineBarrier(batch.cmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                             0, nullptr, 1, &releaseBarrier, 0, nullptr);
    }

    batch.currentStaging.offset += size;
}

void AsyncUploader::uploadImage(VkImage dst, VkExtent3D extent, VkFormat format, 
                                std::uint32_t baseMipLevel, std::uint32_t mipLevels,
                                std::uint32_t baseArrayLayer, std::uint32_t layerCount,
                                const void* data, std::size_t size) {
    std::lock_guard<std::mutex> lock(m_mutex);
    TransferBatch& batch = m_batches[m_currentBatchIndex];
    beginCommand(batch);
    ensureStagingCapacity(batch, size);

    std::memcpy(static_cast<char*>(batch.currentStaging.mapped) + batch.currentStaging.offset, data, size);

    // 1. Transition image to TRANSFER_DST_OPTIMAL
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = dst;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = baseMipLevel;
    barrier.subresourceRange.levelCount = mipLevels;
    barrier.subresourceRange.baseArrayLayer = baseArrayLayer;
    barrier.subresourceRange.layerCount = layerCount;
    barrier.srcAccessMask = 0;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

    vkCmdPipelineBarrier(batch.cmdBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &barrier);

    // 2. Copy buffer to image
    VkBufferImageCopy region{};
    region.bufferOffset = batch.currentStaging.offset;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = baseMipLevel;
    region.imageSubresource.baseArrayLayer = baseArrayLayer;
    region.imageSubresource.layerCount = layerCount;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = extent;

    vkCmdCopyBufferToImage(batch.cmdBuffer, batch.currentStaging.buffer, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    // 3. Queue ownership transfer: RELEASE from transferQueue
    uint32_t transferFamily = m_ctx.device().queueFamilies().transfer;
    uint32_t graphicsFamily = m_ctx.device().queueFamilies().graphics;
    
    if (transferFamily != graphicsFamily) {
        VkImageMemoryBarrier releaseBarrier{};
        releaseBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        releaseBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        releaseBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        releaseBarrier.srcQueueFamilyIndex = transferFamily;
        releaseBarrier.dstQueueFamilyIndex = graphicsFamily;
        releaseBarrier.image = dst;
        releaseBarrier.subresourceRange = barrier.subresourceRange;
        releaseBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        releaseBarrier.dstAccessMask = 0; // Release barrier has no dst access mask requirement

        vkCmdPipelineBarrier(batch.cmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &releaseBarrier);
    } else {
        // If queues are the same, just transition layout
        VkImageMemoryBarrier layoutBarrier{};
        layoutBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        layoutBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        layoutBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        layoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        layoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        layoutBarrier.image = dst;
        layoutBarrier.subresourceRange = barrier.subresourceRange;
        layoutBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        layoutBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        vkCmdPipelineBarrier(batch.cmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &layoutBarrier);
    }

    batch.currentStaging.offset += size;
}

VkFence AsyncUploader::submit() {
    std::lock_guard<std::mutex> lock(m_mutex);
    return submitLocked();
}

VkFence AsyncUploader::submitLocked() {
    TransferBatch& batch = m_batches[m_currentBatchIndex];
    if (!batch.hasCommands) {
        return VK_NULL_HANDLE;
    }

    vkEndCommandBuffer(batch.cmdBuffer);

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &batch.cmdBuffer;

    vkResetFences(m_ctx.device().logical(), 1, &batch.fence);
    if (vkQueueSubmit(m_ctx.device().transferQueue(), 1, &submitInfo, batch.fence) != VK_SUCCESS) {
        throw std::runtime_error("failed to submit transfer command buffer");
    }

    batch.inFlight = true;
    batch.hasCommands = false;
    
    VkFence retFence = batch.fence;
    
    // Move to next batch
    m_currentBatchIndex = (m_currentBatchIndex + 1) % MAX_BATCHES;
    
    return retFence;
}

void AsyncUploader::flushAndWait() {
    std::lock_guard<std::mutex> lock(m_mutex);
    submitLocked();
    waitAllLocked();
}

void AsyncUploader::waitAll() {
    std::lock_guard<std::mutex> lock(m_mutex);
    waitAllLocked();
}

void AsyncUploader::waitAllLocked() {
    std::vector<VkFence> fences;
    for (const auto& batch : m_batches) {
        if (batch.inFlight) {
            fences.push_back(batch.fence);
        }
    }
    if (!fences.empty()) {
        vkWaitForFences(m_ctx.device().logical(), fences.size(), fences.data(), VK_TRUE, UINT64_MAX);
        for (auto& batch : m_batches) {
            if (batch.inFlight) {
                batch.inFlight = false;
                cleanupBatch(batch);
                vkResetCommandBuffer(batch.cmdBuffer, 0);
            }
        }
    }
}

} // namespace mgfx::vk

#pragma once

#include <vulkan/vulkan.h>
#include <mutex>
#include <vector>
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Buffer.h"

namespace mgfx::vk {

// Asynchronously batches and uploads data via a dedicated transfer queue.
class AsyncUploader {
public:
    explicit AsyncUploader(const Context& ctx);
    ~AsyncUploader();

    AsyncUploader(const AsyncUploader&) = delete;
    AsyncUploader& operator=(const AsyncUploader&) = delete;

    // Enqueue a buffer copy operation.
    // The data is immediately copied to a staging buffer internally.
    void uploadBuffer(VkBuffer dst, std::size_t offset, std::size_t size, const void* data);

    // Enqueue an image copy operation.
    // The data is immediately copied to a staging buffer internally.
    void uploadImage(VkImage dst, VkExtent3D extent, VkFormat format, 
                     std::uint32_t baseMipLevel, std::uint32_t mipLevels,
                     std::uint32_t baseArrayLayer, std::uint32_t layerCount,
                     const void* data, std::size_t size);

    // Submits the batched transfers to the Vulkan transfer queue.
    // Returns a fence that is signaled when the transfer completes.
    // CAUTION: the returned fence stays owned by an internal batch; once
    // enough further submits wrap the batch ring, it gets reset and reused.
    // Waiting on it from another thread races that reset — prefer
    // flushAndWait() unless you can guarantee no concurrent submits.
    VkFence submit();

    // Submit any batched commands and block until every in-flight transfer
    // completes, entirely under the internal lock. No fence handle escapes,
    // so concurrent uploader threads cannot reset a fence this thread is
    // still waiting on (the submit()-then-wait pattern could).
    void flushAndWait();

    // Block until all submitted transfers complete.
    void waitAll();

private:
    const Context& m_ctx;
    VkCommandPool m_cmdPool;

    struct StagingBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::size_t size = 0;
        std::size_t offset = 0;
        void* mapped = nullptr;
    };

    struct TransferBatch {
        VkCommandBuffer cmdBuffer = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        std::vector<StagingBuffer> stagingBuffers;
        StagingBuffer currentStaging;
        bool inFlight = false;
        bool hasCommands = false;
    };

    static constexpr std::size_t MAX_BATCHES = 3;
    std::vector<TransferBatch> m_batches;
    std::size_t m_currentBatchIndex = 0;

    std::mutex m_mutex;

    void ensureStagingCapacity(TransferBatch& batch, std::size_t size);
    void beginCommand(TransferBatch& batch);
    void cleanupBatch(TransferBatch& batch);
    VkFence submitLocked();   // caller holds m_mutex
    void    waitAllLocked();  // caller holds m_mutex
};

} // namespace mgfx::vk

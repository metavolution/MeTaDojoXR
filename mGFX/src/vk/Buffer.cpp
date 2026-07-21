// Buffer.cpp — VkBuffer + VkDeviceMemory wrapper.

#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Common.h"

#include <cstring>
#include <stdexcept>

namespace mgfx::vk {

namespace {

VkMemoryPropertyFlags propertiesFor(BufferLocation loc) {
    switch (loc) {
        case BufferLocation::HostVisible:
            return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                 | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        case BufferLocation::DeviceLocal:
            return VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    }
    return VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
}

}  // namespace

Buffer::Buffer(Context& ctx, VkDeviceSize size,
               VkBufferUsageFlags usage, BufferLocation location)
    : m_ctx(&ctx), m_size(size), m_location(location) {

    auto& dev = ctx.device();

    // For DeviceLocal buffers we need TRANSFER_DST so uploadStaged() can
    // copy into them. We add it unconditionally — it doesn't hurt and
    // simplifies the API.
    VkBufferUsageFlags finalUsage = usage;
    if (location == BufferLocation::DeviceLocal) {
        finalUsage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = finalUsage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev.logical(), &bci, nullptr, &m_buffer));

    VkMemoryRequirements memReq{};
    vkGetBufferMemoryRequirements(dev.logical(), m_buffer, &memReq);

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = memReq.size;
    mai.memoryTypeIndex = findMemoryType(dev.memoryProps(),
                                          memReq.memoryTypeBits,
                                          propertiesFor(location));
    VK_CHECK(vkAllocateMemory(dev.logical(), &mai, nullptr, &m_memory));
    VK_CHECK(vkBindBufferMemory(dev.logical(), m_buffer, m_memory, 0));

    if (location == BufferLocation::HostVisible) {
        VK_CHECK(vkMapMemory(dev.logical(), m_memory, 0, size, 0, &m_mapped));
    }
}

Buffer::~Buffer() { destroy(); }

Buffer::Buffer(Buffer&& o) noexcept
    : m_ctx(o.m_ctx), m_buffer(o.m_buffer), m_memory(o.m_memory),
      m_size(o.m_size), m_location(o.m_location), m_mapped(o.m_mapped) {
    o.m_ctx    = nullptr;
    o.m_buffer = VK_NULL_HANDLE;
    o.m_memory = VK_NULL_HANDLE;
    o.m_size   = 0;
    o.m_mapped = nullptr;
}

Buffer& Buffer::operator=(Buffer&& o) noexcept {
    if (this != &o) {
        destroy();
        m_ctx     = o.m_ctx;
        m_buffer  = o.m_buffer;
        m_memory  = o.m_memory;
        m_size    = o.m_size;
        m_location = o.m_location;
        m_mapped  = o.m_mapped;
        o.m_ctx    = nullptr;
        o.m_buffer = VK_NULL_HANDLE;
        o.m_memory = VK_NULL_HANDLE;
        o.m_size   = 0;
        o.m_mapped = nullptr;
    }
    return *this;
}

void Buffer::destroy() noexcept {
    if (!m_ctx) return;
    auto dev = m_ctx->device().logical();
    if (dev == VK_NULL_HANDLE) return;
    if (m_mapped) {
        vkUnmapMemory(dev, m_memory);
        m_mapped = nullptr;
    }
    if (m_buffer) { vkDestroyBuffer(dev, m_buffer, nullptr); m_buffer = VK_NULL_HANDLE; }
    if (m_memory) { vkFreeMemory(dev, m_memory, nullptr);    m_memory = VK_NULL_HANDLE; }
}

void Buffer::write(const void* src, VkDeviceSize bytes, VkDeviceSize offset) {
    if (m_location != BufferLocation::HostVisible) {
        throw std::runtime_error("Buffer::write requires HostVisible location");
    }
    if (offset + bytes > m_size) {
        throw std::runtime_error("Buffer::write out of bounds");
    }
    std::memcpy(static_cast<char*>(m_mapped) + offset, src, bytes);
    // HOST_COHERENT memory is auto-flushed; no vkFlushMappedMemoryRanges.
}

void Buffer::uploadStaged(const void* src, VkDeviceSize bytes, VkDeviceSize offset) {
    if (m_location != BufferLocation::DeviceLocal) {
        throw std::runtime_error("Buffer::uploadStaged requires DeviceLocal location");
    }
    if (offset + bytes > m_size) {
        throw std::runtime_error("Buffer::uploadStaged out of bounds");
    }
    auto& dev = m_ctx->device();

    Buffer staging(*m_ctx, bytes,
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   BufferLocation::HostVisible);
    staging.write(src, bytes, 0);

    // Single-time command buffer for the copy.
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

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = offset;
    region.size      = bytes;
    vkCmdCopyBuffer(cmd, staging.handle(), m_buffer, 1, &region);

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

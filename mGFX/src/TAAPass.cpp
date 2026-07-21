#include "TAAPass.h"
#include "mgfx/vk/Common.h"
#include <stdexcept>
#include <array>

namespace mgfx {

TAAPass::TAAPass(vk::Context* ctx) : m_ctx(ctx) {}

TAAPass::~TAAPass() {
    destroy();
    auto dev = m_ctx->device().logical();
    if (m_sampler) { vkDestroySampler(dev, m_sampler, nullptr); m_sampler = VK_NULL_HANDLE; }
    m_pipeline.reset();
    if (m_setLayout) { vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr); m_setLayout = VK_NULL_HANDLE; }
    if (m_descPool) { vkDestroyDescriptorPool(dev, m_descPool, nullptr); m_descPool = VK_NULL_HANDLE; }
}

void TAAPass::destroy() {
    for (auto& t : m_historyTargets) cleanTarget(t);
    cleanTarget(m_resolvedTarget);
}

void TAAPass::allocImage(Target& t, VkFormat fmt, VkImageUsageFlags usage) {
    auto dev = m_ctx->device().logical();
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = { m_extent.width, m_extent.height, 1 };
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &t.image));

    VkMemoryRequirements memReq;
    vkGetImageMemoryRequirements(dev, t.image, &memReq);

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = memReq.size;
    mai.memoryTypeIndex = vk::findMemoryType(m_ctx->device().memoryProps(), memReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &t.memory));
    VK_CHECK(vkBindImageMemory(dev, t.image, t.memory, 0));

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = t.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = 1;
    VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &t.view));
}

void TAAPass::cleanTarget(Target& t) {
    auto dev = m_ctx->device().logical();
    if (t.view)   { vkDestroyImageView(dev, t.view, nullptr);  t.view   = VK_NULL_HANDLE; }
    if (t.image)  { vkDestroyImage(dev, t.image, nullptr);     t.image  = VK_NULL_HANDLE; }
    if (t.memory) { vkFreeMemory(dev, t.memory, nullptr);      t.memory = VK_NULL_HANDLE; }
}

void TAAPass::initialize(VkExtent2D extent) {
    auto dev = m_ctx->device().logical();
    m_extent = extent;

    {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &m_sampler));
    }

    {
        std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
        // Input HDR
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // Input Velocity
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // History Target (read)
        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // Output Target (write)
        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // Input Depth
        bindings[4].binding = 4;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = static_cast<uint32_t>(bindings.size());
        lci.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &m_setLayout));
    }

    {
        VkDescriptorPoolSize poolSizes[] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8 },
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 }
        };
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = 2;
        VK_CHECK(vkCreateDescriptorPool(dev, &poolInfo, nullptr, &m_descPool));

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = m_descPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &m_setLayout;
        
        VK_CHECK(vkAllocateDescriptorSets(dev, &allocInfo, &m_descriptorSets[0]));
        VK_CHECK(vkAllocateDescriptorSets(dev, &allocInfo, &m_descriptorSets[1]));
    }

    {
        vk::Pipeline::ComputeCreateInfo cpci{};
        cpci.computeShaderPath = "shaders/taa.comp.spv";
        cpci.setLayouts = { m_setLayout };
        m_pipeline = std::make_unique<vk::Pipeline>(*m_ctx, cpci);
    }

    recreateTargetsIfNeeded(extent);
}

void TAAPass::recreateTargetsIfNeeded(VkExtent2D extent) {
    if (m_extent.width == extent.width && m_extent.height == extent.height && m_resolvedTarget.image) {
        return;
    }
    m_extent = extent;
    if (m_extent.width == 0 || m_extent.height == 0) return;

    cleanTarget(m_historyTargets[0]);
    cleanTarget(m_historyTargets[1]);
    cleanTarget(m_resolvedTarget);

    allocImage(m_historyTargets[0], VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    allocImage(m_historyTargets[1], VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    allocImage(m_resolvedTarget, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    // Freshly allocated history targets are in VK_IMAGE_LAYOUT_UNDEFINED; the
    // first execute() primes them to SHADER_READ_ONLY (see below) so the
    // read-side history — never written on the first frame — is sampled from a
    // valid layout instead of UNDEFINED.
    m_historyPrimed = false;
}

void TAAPass::execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkImageView hdrImageView, VkImageView velocityImageView, VkImageView depthImageView) {
    auto dev = m_ctx->device().logical();
    
    uint32_t currentIdx = frameIndex % 2;
    uint32_t historyIdx = (frameIndex + 1) % 2;

    // One-time prime: transition both freshly-allocated history targets out of
    // UNDEFINED into SHADER_READ_ONLY. Without this the read-side history (which
    // is never written on the first frame) is sampled while still UNDEFINED —
    // a submit-time layout error. Contents are undefined for the first frame,
    // which is correct: TAA has no valid history yet and converges within a
    // frame or two.
    if (!m_historyPrimed) {
        VkImageMemoryBarrier2 prime[2]{};
        for (int i = 0; i < 2; ++i) {
            prime[i].sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            prime[i].srcStageMask     = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            prime[i].srcAccessMask    = VK_ACCESS_2_NONE;
            prime[i].dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            prime[i].dstAccessMask    = VK_ACCESS_2_SHADER_READ_BIT;
            prime[i].oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED;
            prime[i].newLayout        = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            prime[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            prime[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            prime[i].image            = m_historyTargets[i].image;
            prime[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        VkDependencyInfo primeDep{};
        primeDep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        primeDep.imageMemoryBarrierCount = 2;
        primeDep.pImageMemoryBarriers    = prime;
        vkCmdPipelineBarrier2(cmd, &primeDep);
        m_historyPrimed = true;
    }

    VkDescriptorImageInfo hdrInfo{ m_sampler, hdrImageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo velInfo{ m_sampler, velocityImageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo histInfo{ m_sampler, m_historyTargets[historyIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo outInfo{ VK_NULL_HANDLE, m_resolvedTarget.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo depthInfo{ m_sampler, depthImageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

    std::array<VkWriteDescriptorSet, 5> writes{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = m_descriptorSets[currentIdx];
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &hdrInfo;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = m_descriptorSets[currentIdx];
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &velInfo;

    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = m_descriptorSets[currentIdx];
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &histInfo;

    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = m_descriptorSets[currentIdx];
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[3].pImageInfo = &outInfo;
    
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = m_descriptorSets[currentIdx];
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[4].pImageInfo = &depthInfo;

    vkUpdateDescriptorSets(dev, 5, writes.data(), 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->layout(), 0, 1, &m_descriptorSets[currentIdx], 0, nullptr);

    vkCmdDispatch(cmd, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8, 1);
    
    // Barrier to ensure compute completes before next step
    VkImageMemoryBarrier2 barrier1{};
    barrier1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier1.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier1.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrier1.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier1.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier1.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier1.image = m_resolvedTarget.image;
    barrier1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dep1{};
    dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep1.imageMemoryBarrierCount = 1;
    dep1.pImageMemoryBarriers = &barrier1;
    vkCmdPipelineBarrier2(cmd, &dep1);
    
    // Copy resolved target to history for next frame
    VkImageMemoryBarrier2 barrier2{};
    barrier2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier2.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    barrier2.srcAccessMask = VK_ACCESS_2_NONE;
    barrier2.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier2.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier2.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier2.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier2.image = m_historyTargets[currentIdx].image;
    barrier2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dep2{};
    dep2.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep2.imageMemoryBarrierCount = 1;
    dep2.pImageMemoryBarriers = &barrier2;
    vkCmdPipelineBarrier2(cmd, &dep2);

    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {m_extent.width, m_extent.height, 1};
    vkCmdCopyImage(cmd, m_resolvedTarget.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 
                   m_historyTargets[currentIdx].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    // Transition back for next use
    VkImageMemoryBarrier2 barrier3{};
    barrier3.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier3.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier3.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier3.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier3.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    barrier3.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier3.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier3.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier3.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier3.image = m_historyTargets[currentIdx].image;
    barrier3.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dep3{};
    dep3.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep3.imageMemoryBarrierCount = 1;
    dep3.pImageMemoryBarriers = &barrier3;
    vkCmdPipelineBarrier2(cmd, &dep3);

    VkImageMemoryBarrier2 barrier4{};
    barrier4.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier4.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier4.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier4.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    barrier4.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    barrier4.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    // Leave the resolved target in GENERAL — the layout the RenderGraph records
    // for nameTAATarget's write. The graph then inserts the GENERAL -> SHADER_
    // READ_ONLY transition for the downstream reader (motion blur / bloom) from
    // its .read() declaration. Ending in SHADER_READ_ONLY here would desync the
    // graph's tracked layout and make that downstream barrier spec-invalid.
    barrier4.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier4.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier4.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier4.image = m_resolvedTarget.image;
    barrier4.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dep4{};
    dep4.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep4.imageMemoryBarrierCount = 1;
    dep4.pImageMemoryBarriers = &barrier4;
    vkCmdPipelineBarrier2(cmd, &dep4);
}

} // namespace mgfx

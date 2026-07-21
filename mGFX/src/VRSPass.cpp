#include "VRSPass.h"
#include "mgfx/vk/Common.h"

namespace mgfx {

VRSPass::VRSPass(vk::Context* ctx) : m_ctx(ctx) {}

VRSPass::~VRSPass() {
    auto dev = m_ctx->device().logical();
    if (m_sampler) { vkDestroySampler(dev, m_sampler, nullptr); m_sampler = VK_NULL_HANDLE; }
    m_pipeline.reset();
    if (m_setLayout) { vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr); m_setLayout = VK_NULL_HANDLE; }
    if (m_descPool) { vkDestroyDescriptorPool(dev, m_descPool, nullptr); m_descPool = VK_NULL_HANDLE; }
    for (auto& t : m_targets) cleanTarget(t);
}

void VRSPass::allocImage(Target& t, VkFormat fmt, VkImageUsageFlags usage, VkExtent2D extent) {
    auto dev = m_ctx->device().logical();
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = { extent.width, extent.height, 1 };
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

void VRSPass::cleanTarget(Target& t) {
    auto dev = m_ctx->device().logical();
    if (t.view)   { vkDestroyImageView(dev, t.view, nullptr);  t.view   = VK_NULL_HANDLE; }
    if (t.image)  { vkDestroyImage(dev, t.image, nullptr);     t.image  = VK_NULL_HANDLE; }
    if (t.memory) { vkFreeMemory(dev, t.memory, nullptr);      t.memory = VK_NULL_HANDLE; }
}

void VRSPass::initialize(VkExtent2D extent) {
    auto dev = m_ctx->device().logical();
    // Shading rate image is typically scaled down. Assuming texel size of 16x16 pixels.
    m_extent = { (extent.width + 15) / 16, (extent.height + 15) / 16 };

    {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &m_sampler));
    }

    for (int i = 0; i < 2; ++i) {
        allocImage(m_targets[i], VK_FORMAT_R8_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, m_extent);
    }

    {
        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
        // Input Prev HDR
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // Input Velocity
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // Output VRS Mask
        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = static_cast<uint32_t>(bindings.size());
        lci.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &m_setLayout));
    }

    {
        VkDescriptorPoolSize poolSizes[] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 },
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
        cpci.computeShaderPath = "shaders/vrs.comp.spv";
        cpci.setLayouts = { m_setLayout };
        m_pipeline = std::make_unique<vk::Pipeline>(*m_ctx, cpci);
    }
}

void VRSPass::execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkImageView prevHdrView, VkImageView velocityView) {
    auto dev = m_ctx->device().logical();
    uint32_t currentIdx = frameIndex % 2;

    VkImageMemoryBarrier2 barrierGen{};
    barrierGen.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrierGen.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    barrierGen.srcAccessMask = VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR;
    barrierGen.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrierGen.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrierGen.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrierGen.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrierGen.image = m_targets[currentIdx].image;
    barrierGen.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo depGen{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    depGen.imageMemoryBarrierCount = 1;
    depGen.pImageMemoryBarriers = &barrierGen;
    vkCmdPipelineBarrier2(cmd, &depGen);

    VkDescriptorImageInfo hdrInfo{ m_sampler, prevHdrView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo velInfo{ m_sampler, velocityView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo outInfo{ VK_NULL_HANDLE, m_targets[currentIdx].view, VK_IMAGE_LAYOUT_GENERAL };

    std::array<VkWriteDescriptorSet, 3> writes{};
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
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[2].pImageInfo = &outInfo;
    vkUpdateDescriptorSets(dev, 3, writes.data(), 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->layout(), 0, 1, &m_descriptorSets[currentIdx], 0, nullptr);
    vkCmdDispatch(cmd, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8, 1);

    VkImageMemoryBarrier2 barrierRead{};
    barrierRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrierRead.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrierRead.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrierRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    barrierRead.dstAccessMask = VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR;
    barrierRead.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrierRead.newLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR;
    barrierRead.image = m_targets[currentIdx].image;
    barrierRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    
    VkDependencyInfo depRead{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    depRead.imageMemoryBarrierCount = 1;
    depRead.pImageMemoryBarriers = &barrierRead;
    vkCmdPipelineBarrier2(cmd, &depRead);
}

} // namespace mgfx

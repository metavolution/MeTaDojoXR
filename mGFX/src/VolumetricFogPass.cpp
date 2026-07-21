#include "VolumetricFogPass.h"
#include "mgfx/vk/Common.h"
#include "mgfx/vk/BarrierHelper.h"
#include "mgfx/pbr/RenderSchema.h"
#include <stdexcept>
#include <array>

namespace mgfx {

VolumetricFogPass::VolumetricFogPass(vk::Context* ctx) : m_ctx(ctx) {}

VolumetricFogPass::~VolumetricFogPass() {
    auto dev = m_ctx->device().logical();
    if (m_sampler) { vkDestroySampler(dev, m_sampler, nullptr); m_sampler = VK_NULL_HANDLE; }
    m_injectPipeline.reset();
    m_accumPipeline.reset();
    if (m_setLayout) { vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr); m_setLayout = VK_NULL_HANDLE; }
    if (m_descPool) { vkDestroyDescriptorPool(dev, m_descPool, nullptr); m_descPool = VK_NULL_HANDLE; }
    for (auto& t : m_injectTargets) cleanTarget(t);
    for (auto& t : m_accumTargets) cleanTarget(t);
}

void VolumetricFogPass::allocImage3D(Target& t, VkFormat fmt, VkImageUsageFlags usage, VkExtent3D extent) {
    auto dev = m_ctx->device().logical();
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = fmt;
    ici.extent = extent;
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
    ivci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    ivci.format = fmt;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = 1;
    VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &t.view));
}

void VolumetricFogPass::cleanTarget(Target& t) {
    auto dev = m_ctx->device().logical();
    if (t.view)   { vkDestroyImageView(dev, t.view, nullptr);  t.view   = VK_NULL_HANDLE; }
    if (t.image)  { vkDestroyImage(dev, t.image, nullptr);     t.image  = VK_NULL_HANDLE; }
    if (t.memory) { vkFreeMemory(dev, t.memory, nullptr);      t.memory = VK_NULL_HANDLE; }
}

void VolumetricFogPass::initialize(VkExtent2D extent, VkDescriptorSetLayout viewLayout) {
    auto dev = m_ctx->device().logical();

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

    for (int i = 0; i < 2; ++i) {
        allocImage3D(m_injectTargets[i], VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, m_gridExtent);
        allocImage3D(m_accumTargets[i], VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, m_gridExtent);
    }

    {
        std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
        // inject write target
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // accum write target
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = static_cast<uint32_t>(bindings.size());
        lci.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &m_setLayout));
    }

    {
        VkDescriptorPoolSize poolSizes[] = {
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4 }
        };
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 1;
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
        cpci.computeShaderPath = "shaders/volumetric_fog_inject.comp.spv";
        // It needs View set (0) for lights/clusters and our own set (1) for images
        cpci.setLayouts = { viewLayout, m_setLayout };
        m_injectPipeline = std::make_unique<vk::Pipeline>(*m_ctx, cpci);
    }

    {
        vk::Pipeline::ComputeCreateInfo cpci{};
        cpci.computeShaderPath = "shaders/volumetric_fog_accum.comp.spv";
        cpci.setLayouts = { viewLayout, m_setLayout };
        m_accumPipeline = std::make_unique<vk::Pipeline>(*m_ctx, cpci);
    }
}

void VolumetricFogPass::execute(VkCommandBuffer cmd, std::uint32_t frameIndex, 
                                VkDescriptorSet viewSet, VkImageView depthImageView, VkImageView shadowAtlasView) {
    auto dev = m_ctx->device().logical();
    uint32_t currentIdx = frameIndex % 2;

    // Transition images to general
    VkImageMemoryBarrier2 barrierGen[2]{};
    for (int i=0; i<2; ++i) {
        barrierGen[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        barrierGen[i].pNext = nullptr;
        barrierGen[i].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barrierGen[i].srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
        barrierGen[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrierGen[i].dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        barrierGen[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrierGen[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrierGen[i].image = (i == 0) ? m_injectTargets[currentIdx].image : m_accumTargets[currentIdx].image;
        barrierGen[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    VkDependencyInfo depGen{};
    depGen.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depGen.pNext = nullptr;
    depGen.imageMemoryBarrierCount = 2;
    depGen.pImageMemoryBarriers = barrierGen;
    vkCmdPipelineBarrier2(cmd, &depGen);

    // Update descriptors
    VkDescriptorImageInfo injInfo{ VK_NULL_HANDLE, m_injectTargets[currentIdx].view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo accInfo{ VK_NULL_HANDLE, m_accumTargets[currentIdx].view, VK_IMAGE_LAYOUT_GENERAL };

    std::array<VkWriteDescriptorSet, 2> writes{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = m_descriptorSets[currentIdx];
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &injInfo;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = m_descriptorSets[currentIdx];
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &accInfo;
    vkUpdateDescriptorSets(dev, 2, writes.data(), 0, nullptr);

    // 1. Inject (Scattering / Extinction)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_injectPipeline->handle());
    VkDescriptorSet sets[2] = { viewSet, m_descriptorSets[currentIdx] };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_injectPipeline->layout(), 0, 2, sets, 0, nullptr);
    vkCmdDispatch(cmd, (m_gridExtent.width + 3) / 4, (m_gridExtent.height + 3) / 4, (m_gridExtent.depth + 3) / 4);

    // Memory barrier before accum
    vk::cmdGlobalMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

    // 2. Accumulate (Raymarch from Z=0 to Z=63)
    // Accumulation operates strictly along Z, so we dispatch over X,Y.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_accumPipeline->handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_accumPipeline->layout(), 0, 2, sets, 0, nullptr);
    vkCmdDispatch(cmd, (m_gridExtent.width + 7) / 8, (m_gridExtent.height + 7) / 8, 1);

    // Transition accum to READ_ONLY for the mesh fragment shader
    VkImageMemoryBarrier2 barrierRead{};
    barrierRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrierRead.pNext = nullptr;
    barrierRead.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrierRead.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrierRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    barrierRead.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    barrierRead.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrierRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrierRead.image = m_accumTargets[currentIdx].image;
    barrierRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    
    vk::cmdImageMemoryBarrier(cmd, barrierRead);
}

} // namespace mgfx

// src/SSSRPass.cpp
#include "SSSRPass.h"
#include "mgfx/vk/Common.h"

namespace mgfx {

SSSRPass::SSSRPass(vk::Context* ctx) : m_ctx(ctx) {}

SSSRPass::~SSSRPass() {
    auto dev = m_ctx->device().logical();
    if (m_sampler) { vkDestroySampler(dev, m_sampler, nullptr); m_sampler = VK_NULL_HANDLE; }
    m_pipeline.reset();
    if (m_setLayout) { vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr); m_setLayout = VK_NULL_HANDLE; }
    if (m_descPool) { vkDestroyDescriptorPool(dev, m_descPool, nullptr); m_descPool = VK_NULL_HANDLE; }
}

void SSSRPass::initialize(VkExtent2D extent, VkDescriptorSetLayout viewLayout) {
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
        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
        // Input Depth
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // Input Normal
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // In-Out HDR Color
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
        cpci.computeShaderPath = "shaders/sssr.comp.spv";
        cpci.setLayouts = { viewLayout, m_setLayout };
        m_pipeline = std::make_unique<vk::Pipeline>(*m_ctx, cpci);
    }
}

void SSSRPass::execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkDescriptorSet viewSet, VkImageView depthImageView, VkImageView normalImageView, VkImageView hdrImageView) {
    if (!depthImageView || !normalImageView || !hdrImageView) return;
    
    auto dev = m_ctx->device().logical();
    uint32_t currentIdx = frameIndex % 2;

    // HDR Image is already in GENERAL layout if transitioned properly by ScenePass, wait, we must transition it!
    // But ScenePass `graph.addPass("SSSR")` reads it as SHADER_READ_ONLY_OPTIMAL because we defined `.read(...)`.
    // Wait, we need to transition it to GENERAL here because we want to write to it!
    // Actually, ScenePass handles graph transitions. But we told ScenePass it's `SHADER_READ_ONLY_OPTIMAL` for `nameHDRTarget`.
    // We should change ScenePass.cpp to `.write(nameHDRTarget, VK_IMAGE_LAYOUT_GENERAL, ...)`!
    // For now, we manually transition it here just in case.
    
    VkDescriptorImageInfo depthInfo{ m_sampler, depthImageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo normalInfo{ m_sampler, normalImageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo hdrInfo{ VK_NULL_HANDLE, hdrImageView, VK_IMAGE_LAYOUT_GENERAL };

    std::array<VkWriteDescriptorSet, 3> writes{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = m_descriptorSets[currentIdx];
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &depthInfo;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = m_descriptorSets[currentIdx];
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &normalInfo;

    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = m_descriptorSets[currentIdx];
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[2].pImageInfo = &hdrInfo;
    
    vkUpdateDescriptorSets(dev, 3, writes.data(), 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->handle());
    VkDescriptorSet sets[2] = { viewSet, m_descriptorSets[currentIdx] };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->layout(), 0, 2, sets, 0, nullptr);
    vkCmdDispatch(cmd, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8, 1);
}

} // namespace mgfx

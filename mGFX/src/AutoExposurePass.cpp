// src/AutoExposurePass.cpp
#include "AutoExposurePass.h"
#include "mgfx/vk/Common.h"
#include <cmath>
#include <iostream>

namespace mgfx {

struct PushConstants {
    float minLogLum;
    float inverseLogLumRange;
    float timeDelta;
};

AutoExposurePass::AutoExposurePass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, std::uint32_t framesInFlight)
    : m_ctx(ctx), m_descAlloc(descAlloc), m_framesInFlight(framesInFlight) {}

AutoExposurePass::~AutoExposurePass() {
    cleanup();
}

void AutoExposurePass::prepare() {
    auto dev = m_ctx->device().logical();

    m_setLayout = vk::DescriptorSetLayoutBuilder()
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT) // hdrColor
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT) // HistogramBlock
        .addBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT) // ExposureBlock
        .build(dev);

    vk::Pipeline::ComputeCreateInfo cciHistogram{};
    cciHistogram.computeShaderPath = "shaders/exposure_histogram.comp.spv";
    cciHistogram.pushConstantSize = sizeof(PushConstants);
    cciHistogram.pushConstantStages = VK_SHADER_STAGE_COMPUTE_BIT;
    cciHistogram.setLayouts = { m_setLayout };
    m_histogramPipeline = std::make_unique<vk::Pipeline>(*m_ctx, cciHistogram);

    vk::Pipeline::ComputeCreateInfo cciAverage{};
    cciAverage.computeShaderPath = "shaders/exposure_average.comp.spv";
    cciAverage.pushConstantSize = sizeof(PushConstants);
    cciAverage.pushConstantStages = VK_SHADER_STAGE_COMPUTE_BIT;
    cciAverage.setLayouts = { m_setLayout };
    m_averagePipeline = std::make_unique<vk::Pipeline>(*m_ctx, cciAverage);

    m_histogramBuffers.resize(m_framesInFlight);
    m_exposureBuffers.resize(m_framesInFlight);
    m_descriptorSets.resize(m_framesInFlight);

    for (std::uint32_t i = 0; i < m_framesInFlight; ++i) {
        // 256 uint bins
        m_histogramBuffers[i] = std::make_unique<vk::Buffer>(*m_ctx, 256 * sizeof(std::uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, vk::BufferLocation::DeviceLocal);

        // 1 float exposure
        m_exposureBuffers[i] = std::make_unique<vk::Buffer>(*m_ctx, sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, vk::BufferLocation::DeviceLocal);

        // Device-local memory starts as garbage. post.frag multiplies every
        // pixel by currentExposure, and exposure_average.comp's `<= 0` init
        // check cannot recover from NaN garbage — seed a neutral 1.0 so the
        // first frames are correct with auto-exposure on OR off.
        const float kNeutralExposure = 1.0f;
        m_exposureBuffers[i]->uploadStaged(&kNeutralExposure, sizeof(float));

        const std::uint32_t zeroBins[256]{};
        m_histogramBuffers[i]->uploadStaged(zeroBins, sizeof(zeroBins));

        m_descriptorSets[i] = m_descAlloc->allocate(m_setLayout);

        VkDescriptorBufferInfo hi{};
        hi.buffer = m_histogramBuffers[i]->handle();
        hi.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo ei{};
        ei.buffer = m_exposureBuffers[i]->handle();
        ei.range = VK_WHOLE_SIZE;

        VkWriteDescriptorSet w[2]{};
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = m_descriptorSets[i];
        w[0].dstBinding = 1;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[0].pBufferInfo = &hi;

        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet = m_descriptorSets[i];
        w[1].dstBinding = 2;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].pBufferInfo = &ei;

        vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
    }
}

void AutoExposurePass::cleanup() {
    auto dev = m_ctx->device().logical();
    if (m_setLayout) {
        vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr);
        m_setLayout = VK_NULL_HANDLE;
    }
    m_histogramPipeline.reset();
    m_averagePipeline.reset();
    m_histogramBuffers.clear();
    m_exposureBuffers.clear();
}

void AutoExposurePass::updateDescriptors(std::uint32_t frameIndex, VkImageView hdrView, VkSampler hdrSampler) {
    auto dev = m_ctx->device().logical();

    VkDescriptorImageInfo iiHdr{};
    iiHdr.sampler = hdrSampler;
    iiHdr.imageView = hdrView;
    iiHdr.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = m_descriptorSets[frameIndex];
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &iiHdr;

    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
}

void AutoExposurePass::execute(VkCommandBuffer cmd, std::uint32_t frameIndex, float timeDelta, VkExtent2D hdrExtent, bool enabled, float minLogLum, float maxLogLum) {
    if (!enabled) return;

    PushConstants pc{};
    pc.minLogLum = minLogLum;
    pc.inverseLogLumRange = 1.0f / (maxLogLum - minLogLum);
    pc.timeDelta = timeDelta;

    VkDescriptorSet set = m_descriptorSets[frameIndex];

    // Dispatch Histogram
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_histogramPipeline->handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_histogramPipeline->layout(), 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, m_histogramPipeline->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);

    std::uint32_t groupCountX = (hdrExtent.width + 15) / 16;
    std::uint32_t groupCountY = (hdrExtent.height + 15) / 16;
    vkCmdDispatch(cmd, groupCountX, groupCountY, 1);

    // EDUCATIONAL: Intra-Pass Synchronization
    // We manually insert this barrier rather than splitting the pass in the RenderGraph.
    // The histogram and average steps are tightly coupled compute operations. Keeping them
    // in a single pass reduces RenderGraph node overhead and simplifies orchestration.
    VkMemoryBarrier2 memBarrier{};
    memBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    memBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    memBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo depInfo1{};
    depInfo1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depInfo1.memoryBarrierCount = 1;
    depInfo1.pMemoryBarriers = &memBarrier;
    vkCmdPipelineBarrier2(cmd, &depInfo1);

    // Dispatch Average
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_averagePipeline->handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_averagePipeline->layout(), 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, m_averagePipeline->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);

    vkCmdDispatch(cmd, 1, 1, 1);

    // EDUCATIONAL: Inter-Pass Synchronization Escape Hatch
    // The exposure buffer is not tracked by the RenderGraph since it's a raw buffer binding
    // read directly via descriptors rather than an attachment. We manually guarantee its 
    // visibility to the subsequent PostProcess fragment shader here.
    VkMemoryBarrier2 memBarrier2{};
    memBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    memBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memBarrier2.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    memBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    memBarrier2.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;

    VkDependencyInfo depInfo2{};
    depInfo2.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depInfo2.memoryBarrierCount = 1;
    depInfo2.pMemoryBarriers = &memBarrier2;
    vkCmdPipelineBarrier2(cmd, &depInfo2);
}

} // namespace mgfx

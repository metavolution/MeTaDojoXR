#include "LightCullingPass.h"
#include "mgfx/vk/Common.h"
#include "mgfx/vk/Context.h"
#include <cmath>

namespace mgfx {

struct LightCullingPushConstants {
    math::mat4 view;
    math::mat4 invProj;
    std::uint32_t screenDims[2];
    float zNear;
    float zFar;
    float scale;
    float bias;
};

LightCullingPass::LightCullingPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc)
    : m_ctx(ctx), m_descAlloc(descAlloc) {}

LightCullingPass::~LightCullingPass() {
    cleanup();
}

void LightCullingPass::prepare() {
    auto dev = m_ctx->device().logical();

    m_setLayout = vk::DescriptorSetLayoutBuilder()
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build(dev);

    vk::Pipeline::ComputeCreateInfo cci{};
    cci.computeShaderPath = "shaders/light_cull.comp.spv";
    cci.pushConstantSize = sizeof(LightCullingPushConstants);
    cci.pushConstantStages = VK_SHADER_STAGE_COMPUTE_BIT;
    cci.setLayouts = { m_setLayout };

    m_pipeline = std::make_unique<vk::Pipeline>(*m_ctx, cci);

    std::uint32_t framesInFlight = 2; // Fixed for now
    m_descriptorSets.resize(framesInFlight);
    m_clusterGridBuffers.resize(framesInFlight);
    m_clusterIndicesBuffers.resize(framesInFlight);

    for (std::uint32_t i = 0; i < framesInFlight; ++i) {
        m_descriptorSets[i] = m_descAlloc->allocate(m_setLayout);
        
        m_clusterGridBuffers[i] = std::make_unique<vk::Buffer>(*m_ctx, kGridX * kGridY * kGridZ * sizeof(std::uint32_t) * 2,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::BufferLocation::DeviceLocal);
            
        m_clusterIndicesBuffers[i] = std::make_unique<vk::Buffer>(*m_ctx, (kMaxIndices + 1) * sizeof(std::uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::BufferLocation::DeviceLocal);
    }
}

void LightCullingPass::cleanup() {
    auto dev = m_ctx->device().logical();
    if (m_setLayout) {
        vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr);
        m_setLayout = VK_NULL_HANDLE;
    }
    m_pipeline.reset();
    m_clusterGridBuffers.clear();
    m_clusterIndicesBuffers.clear();
}

void LightCullingPass::execute(VkCommandBuffer cmd, std::uint32_t frameIndex,
                               VkBuffer lightsBuffer, math::mat4 view, math::mat4 proj, std::uint32_t width, std::uint32_t height) {
    if (!lightsBuffer) return;

    auto dev = m_ctx->device().logical();

    // Skip identical re-writes: contents are per-frameIndex constants, and a
    // redundant vkUpdateDescriptorSets invalidates command buffers that still
    // have this set bound.
    if (m_lastLightsBuffer.size() <= frameIndex) m_lastLightsBuffer.resize(frameIndex + 1, VK_NULL_HANDLE);
    const bool dirty = m_lastLightsBuffer[frameIndex] != lightsBuffer;

    VkDescriptorBufferInfo bInfo[3]{};
    bInfo[0].buffer = lightsBuffer;
    bInfo[0].range = VK_WHOLE_SIZE;
    bInfo[1].buffer = m_clusterGridBuffers[frameIndex]->handle();
    bInfo[1].range = VK_WHOLE_SIZE;
    bInfo[2].buffer = m_clusterIndicesBuffers[frameIndex]->handle();
    bInfo[2].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet w[3]{};
    for (int i = 0; i < 3; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = m_descriptorSets[frameIndex];
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bInfo[i];
    }
    if (dirty) {
        vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);
        m_lastLightsBuffer[frameIndex] = lightsBuffer;
    }

    // Reset the global light-index counter (first uint of the indices
    // buffer). The shader must not do this itself: workgroups race.
    vkCmdFillBuffer(cmd, m_clusterIndicesBuffers[frameIndex]->handle(), 0, sizeof(std::uint32_t), 0);
    VkMemoryBarrier2 fillBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    fillBarrier.srcStageMask  = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    fillBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    fillBarrier.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    fillBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    VkDependencyInfo fillDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    fillDep.memoryBarrierCount = 1;
    fillDep.pMemoryBarriers = &fillBarrier;
    vkCmdPipelineBarrier2(cmd, &fillDep);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->layout(), 0, 1, &m_descriptorSets[frameIndex], 0, nullptr);

    LightCullingPushConstants pc{};
    pc.view = view;
    pc.invProj = glm::inverse(proj);
    pc.screenDims[0] = width;
    pc.screenDims[1] = height;
    
    // Extract near and far from proj
    pc.zNear = 0.1f;
    pc.zFar = 1000.0f; // Need proper extraction or injection, use typical defaults
    
    pc.scale = static_cast<float>(kGridZ) / std::log2(pc.zFar / pc.zNear);
    pc.bias  = -(static_cast<float>(kGridZ) * std::log2(pc.zNear) / std::log2(pc.zFar / pc.zNear));

    vkCmdPushConstants(cmd, m_pipeline->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(LightCullingPushConstants), &pc);

    // One thread per (x,y) tile, depth is handled in Z
    vkCmdDispatch(cmd, 1, 1, kGridZ); // Local size is 16x9x1 so dispatching 1x1xZ launches exactly what we need
}

} // namespace mgfx

// src/AutoExposurePass.h
#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/Buffer.h"

#include <vector>
#include <memory>
#include <vulkan/vulkan.h>

namespace mgfx {


class AutoExposurePass {
public:
    AutoExposurePass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, std::uint32_t framesInFlight);
    ~AutoExposurePass();

    void prepare();
    void cleanup();

    void updateDescriptors(std::uint32_t frameIndex, VkImageView hdrView, VkSampler hdrSampler);

    void execute(VkCommandBuffer cmd, std::uint32_t frameIndex, float timeDelta, VkExtent2D hdrExtent, bool enabled, float minLogLum, float maxLogLum);

    vk::Buffer* getExposureBuffer(std::uint32_t frameIndex) const { return m_exposureBuffers[frameIndex].get(); }

    
    

private:
    vk::Context* m_ctx = nullptr;
    vk::DescriptorAllocator* m_descAlloc = nullptr;
    std::uint32_t m_framesInFlight = 0;
    

    std::unique_ptr<vk::Pipeline> m_histogramPipeline;
    std::unique_ptr<vk::Pipeline> m_averagePipeline;

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> m_descriptorSets;

    std::vector<std::unique_ptr<vk::Buffer>> m_histogramBuffers;
    std::vector<std::unique_ptr<vk::Buffer>> m_exposureBuffers;
};

} // namespace mgfx

// src/PostProcessPass.h
#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/Pipeline.h"
#include "mgfx/pbr/RenderSchema.h"
#include "mgfx/IRenderPass.h"
#include "mgfx/RenderQuality.h"

#include <vector>

#include <memory>
#include <vulkan/vulkan.h>

namespace mgfx {

class PostProcessPass : public IRenderPass {
public:
    PostProcessPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, std::uint32_t framesInFlight, VkFormat colorFormat, const RenderQuality& quality);

    ~PostProcessPass() override;

    void prepare() override;
    void cleanup() override;

    void initDescriptors(const std::vector<vk::Buffer*>& viewBuffers,
                         const std::vector<vk::Buffer*>& atmosphereBuffers);
    void updateExposureDescriptor(std::uint32_t frameIndex, vk::Buffer* exposureBuffer);

    void updateHdrDescriptor(std::uint32_t frameIndex, VkImageView hdrView, VkSampler hdrSampler);
    void updateDepthAndNormalsDescriptor(std::uint32_t frameIndex, VkImageView depthView, VkSampler depthSampler, VkImageView normalsView, VkSampler normalsSampler);

    std::vector<VkDescriptorSet>& descriptorSets() { return m_postSets; }
    VkDescriptorSetLayout setLayout() const { return m_postSetLayout; }

    void setPushConstants(const pbr::PostProcessPushConstantBlock& push) { m_pushConstants = push; }
    void setSettings(const pbr::PostProcessSettingsUBO& settings);
    void execute(const vk::FrameContext& fc) override;
    void executeView(const vk::FrameContext& fc, VkImageView targetImageView, VkExtent2D targetExtent);

private:
    vk::Context* m_ctx = nullptr;
    vk::DescriptorAllocator* m_descAlloc = nullptr;
    std::uint32_t m_framesInFlight = 0;
    VkFormat m_colorFormat = VK_FORMAT_UNDEFINED;
    RenderQuality m_quality;


    VkDescriptorSetLayout m_postSetLayout = VK_NULL_HANDLE;
    std::unique_ptr<vk::Pipeline> m_postPipeline;
    std::vector<VkDescriptorSet> m_postSets;

    pbr::PostProcessPushConstantBlock m_pushConstants{};
    pbr::PostProcessSettingsUBO m_settings{};
    std::vector<std::unique_ptr<vk::Buffer>> m_settingsBuffers;
};

} // namespace mgfx

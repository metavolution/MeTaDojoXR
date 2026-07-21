#include "HZBPass.h"
#include "mgfx/vk/Common.h"
#include "mgfx/vk/Context.h"
#include <cmath>
#include <algorithm>

namespace mgfx {

struct HZBReducePushConstants {
    math::vec2 invOutResolution;
};

namespace {
std::uint32_t mipDim(std::uint32_t base, std::uint32_t mip) {
    return std::max(base >> mip, 1u);
}
}

HZBPass::HZBPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc)
    : m_ctx(ctx), m_descAlloc(descAlloc) {}

HZBPass::~HZBPass() {
    cleanup();
}

void HZBPass::prepare(std::uint32_t width, std::uint32_t height, std::uint32_t framesInFlight) {
    auto dev = m_ctx->device().logical();
    m_width = width;
    m_height = height;
    m_mips = static_cast<std::uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1;

    m_hzbImages.resize(framesInFlight);
    m_mipViews.resize(framesInFlight);
    m_descriptorSets.resize(framesInFlight);
    m_lastDepthInput.assign(framesInFlight, VK_NULL_HANDLE);

    for (std::uint32_t f = 0; f < framesInFlight; ++f) {
        vk::Image::CreateInfo ici{};
        ici.width = width;
        ici.height = height;
        ici.format = VK_FORMAT_R32_SFLOAT;
        ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.explicitMipLevels = m_mips;
        m_hzbImages[f] = std::make_unique<vk::Image>(*m_ctx, ici);
        // The pyramid is a *temporal* resource: frame N's early cull samples
        // frame N-1's build. On the first frame there is no previous build,
        // so without this prime the culling shader samples an
        // UNDEFINED-layout image — spec-illegal (VUID-09600), even though
        // the values don't matter (the visibility history is seeded to
        // "visible", so frame-0 cull results are correct regardless of what
        // the pyramid holds). Priming makes the layout legal; execute()'s
        // own UNDEFINED→GENERAL discard transition per mip is unaffected.
        m_hzbImages[f]->primeLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        m_mipViews[f].resize(m_mips);
        for (std::uint32_t m = 0; m < m_mips; ++m) {
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.image = m_hzbImages[f]->handle();
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = VK_FORMAT_R32_SFLOAT;
            vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1 };
            vkCreateImageView(dev, &vci, nullptr, &m_mipViews[f][m]);
        }
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = static_cast<float>(m_mips);
    vkCreateSampler(dev, &sci, nullptr, &m_sampler);

    m_setLayout = vk::DescriptorSetLayoutBuilder()
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .build(dev);

    vk::Pipeline::ComputeCreateInfo cci{};
    cci.computeShaderPath = "shaders/hzb_reduce.comp.spv";
    cci.pushConstantSize = sizeof(HZBReducePushConstants);
    cci.pushConstantStages = VK_SHADER_STAGE_COMPUTE_BIT;
    cci.setLayouts = { m_setLayout };
    m_pipeline = std::make_unique<vk::Pipeline>(*m_ctx, cci);

    // One set per (frame, mip): input = previous mip (or scene depth for
    // mip 0), output = this mip. All but the mip-0 input are known now.
    for (std::uint32_t f = 0; f < framesInFlight; ++f) {
        m_descriptorSets[f].resize(m_mips);
        for (std::uint32_t m = 0; m < m_mips; ++m) {
            m_descriptorSets[f][m] = m_descAlloc->allocate(m_setLayout);
        }
        for (std::uint32_t m = 1; m < m_mips; ++m) {
            VkDescriptorImageInfo in{};
            in.sampler = m_sampler;
            in.imageView = m_mipViews[f][m - 1];
            in.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo out{};
            out.imageView = m_mipViews[f][m];
            out.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkWriteDescriptorSet w[2]{};
            w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[0].dstSet = m_descriptorSets[f][m];
            w[0].dstBinding = 0;
            w[0].descriptorCount = 1;
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[0].pImageInfo = &in;
            w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[1].dstSet = m_descriptorSets[f][m];
            w[1].dstBinding = 1;
            w[1].descriptorCount = 1;
            w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[1].pImageInfo = &out;
            vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
        }
    }
}

void HZBPass::cleanup() {
    auto dev = m_ctx->device().logical();
    if (m_sampler) {
        vkDestroySampler(dev, m_sampler, nullptr);
        m_sampler = VK_NULL_HANDLE;
    }
    for (auto& frameViews : m_mipViews) {
        for (auto v : frameViews) {
            vkDestroyImageView(dev, v, nullptr);
        }
    }
    m_mipViews.clear();
    if (m_setLayout) {
        vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr);
        m_setLayout = VK_NULL_HANDLE;
    }
    m_pipeline.reset();
    m_hzbImages.clear();
}

void HZBPass::execute(VkCommandBuffer cmd, std::uint32_t frameIndex, VkImageView inputDepth) {
    if (m_mips == 0 || inputDepth == VK_NULL_HANDLE) return;

    auto dev = m_ctx->device().logical();

    // Mip 0 reads the per-frame scene depth; rewrite its set only when the
    // view changes (a redundant update would invalidate pending CBs that
    // still reference the set).
    if (m_lastDepthInput[frameIndex] != inputDepth) {
        VkDescriptorImageInfo in{};
        in.sampler = m_sampler;
        in.imageView = inputDepth;
        in.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkDescriptorImageInfo out{};
        out.imageView = m_mipViews[frameIndex][0];
        out.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

        VkWriteDescriptorSet w[2]{};
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = m_descriptorSets[frameIndex][0];
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo = &in;
        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet = m_descriptorSets[frameIndex][0];
        w[1].dstBinding = 1;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[1].pImageInfo = &out;
        vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
        m_lastDepthInput[frameIndex] = inputDepth;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->handle());

    VkImageMemoryBarrier imb{};
    imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.image = m_hzbImages[frameIndex]->handle();

    for (std::uint32_t m = 0; m < m_mips; ++m) {
        // This mip: whatever it held before → GENERAL for the compute write.
        imb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        imb.srcAccessMask = 0;
        imb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        imb.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1 };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &imb);

        const std::uint32_t w = mipDim(m_width, m);
        const std::uint32_t h = mipDim(m_height, m);

        HZBReducePushConstants pc{};
        pc.invOutResolution = { 1.0f / static_cast<float>(w), 1.0f / static_cast<float>(h) };

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->layout(), 0, 1,
                                &m_descriptorSets[frameIndex][m], 0, nullptr);
        vkCmdPushConstants(cmd, m_pipeline->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (w + 15) / 16, (h + 15) / 16, 1);

        // Written mip → SHADER_READ_ONLY: the next mip samples it, and the
        // final state of every level is what occlusion culling binds.
        imb.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        imb.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        imb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &imb);
    }
}

} // namespace mgfx

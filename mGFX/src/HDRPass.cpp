#include "HDRPass.h"
#include "mgfx/vk/Common.h"
#include <stdexcept>

namespace mgfx {

HDRPass::HDRPass(vk::Context* ctx, const HDRPassConfig& cfg)
    : m_ctx(ctx), m_cfg(cfg) {}

HDRPass::~HDRPass() {
    destroy();
}

void HDRPass::initialize(VkExtent2D currentExtent) {
    auto dev = m_ctx->device().logical();

    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod       = 1.0f;
        sci.borderColor  = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &m_hdrSampler));
    }
    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_NEAREST;
        sci.minFilter    = VK_FILTER_NEAREST;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.compareEnable = VK_FALSE;
        sci.maxLod       = 1.0f;
        sci.borderColor  = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &m_depthSampler));
    }
    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod       = 1.0f;
        sci.borderColor  = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &m_normalSampler));
    }
    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod       = 1.0f;
        sci.borderColor  = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &m_opaqueSceneSampler));
    }

    m_hdrTargets.resize(m_cfg.framesInFlight);
    m_normalTargets.resize(m_cfg.framesInFlight);
    m_velocityTargets.resize(m_cfg.framesInFlight);
    m_opaqueSceneTargets.resize(m_cfg.framesInFlight);

    recreateTargetsIfNeeded(currentExtent, m_cfg);
}

void HDRPass::destroy() {
    if (!m_ctx) return;
    auto dev = m_ctx->device().logical();

    if (m_hdrSampler) { vkDestroySampler(dev, m_hdrSampler, nullptr); m_hdrSampler = VK_NULL_HANDLE; }
    if (m_depthSampler) { vkDestroySampler(dev, m_depthSampler, nullptr); m_depthSampler = VK_NULL_HANDLE; }
    if (m_normalSampler) { vkDestroySampler(dev, m_normalSampler, nullptr); m_normalSampler = VK_NULL_HANDLE; }
    if (m_opaqueSceneSampler) { vkDestroySampler(dev, m_opaqueSceneSampler, nullptr); m_opaqueSceneSampler = VK_NULL_HANDLE; }

    auto cleanTarget = [&](Target& t) {
        if (t.view)   { vkDestroyImageView(dev, t.view, nullptr);  t.view   = VK_NULL_HANDLE; }
        if (t.image)  { vkDestroyImage(dev, t.image, nullptr);     t.image  = VK_NULL_HANDLE; }
        if (t.memory) { vkFreeMemory(dev, t.memory, nullptr);      t.memory = VK_NULL_HANDLE; }
        t.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    for (auto& t : m_hdrTargets) cleanTarget(t);
    for (auto& t : m_normalTargets) cleanTarget(t);
    for (auto& t : m_velocityTargets) cleanTarget(t);
    for (auto& t : m_opaqueSceneTargets) cleanTarget(t);
}

void HDRPass::recreateTargetsIfNeeded(VkExtent2D currentExtent, const HDRPassConfig& cfg) {
    const bool sameExtent = (currentExtent.width == m_extent.width && currentExtent.height == m_extent.height);
    const bool cfgChanged = (cfg.refractionEnabled != m_cfg.refractionEnabled) ||
                            (cfg.normalGBufferRequired != m_cfg.normalGBufferRequired);

    const bool hdrReady = !m_hdrTargets.empty() && m_hdrTargets.front().image != VK_NULL_HANDLE;
    const bool normalReady = !m_normalTargets.empty() && m_normalTargets.front().image != VK_NULL_HANDLE;
    const bool normalMatches = cfg.normalGBufferRequired ? normalReady : !normalReady;
    
    const bool refractionReady = !m_opaqueSceneTargets.empty() && m_opaqueSceneTargets.front().image != VK_NULL_HANDLE;
    const bool refractionMatches = cfg.refractionEnabled ? refractionReady : !refractionReady;

    if (sameExtent && !cfgChanged && hdrReady && normalMatches && refractionMatches) {
        return;
    }
    if (currentExtent.width == 0 || currentExtent.height == 0) return;

    m_cfg = cfg;
    m_extent = currentExtent;

    auto dev = m_ctx->device().logical();
    auto cleanTarget = [&](Target& t) {
        if (t.view)   { vkDestroyImageView(dev, t.view, nullptr);  t.view   = VK_NULL_HANDLE; }
        if (t.image)  { vkDestroyImage(dev, t.image, nullptr);     t.image  = VK_NULL_HANDLE; }
        if (t.memory) { vkFreeMemory(dev, t.memory, nullptr);      t.memory = VK_NULL_HANDLE; }
        t.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    VkImageUsageFlags hdrExtra = m_cfg.refractionEnabled ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0;
    // STORAGE unconditionally: SSSR composites reflections into the HDR target
    // in-place via an image2D binding. Gating this on a quality flag would let an
    // early (pre-SSR-config) allocation create the target without STORAGE, then
    // force a mid-run reallocation the moment SSR is detected — which destroys
    // image views the in-flight view descriptor sets still reference. A constant
    // usage bit is a negligible cost and keeps the target's lifetime stable.
    hdrExtra |= VK_IMAGE_USAGE_STORAGE_BIT;
    for (auto& t : m_hdrTargets) {
        cleanTarget(t);
        allocImage(t, m_cfg.hdrFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | hdrExtra);
    }

    for (auto& t : m_normalTargets) {
        cleanTarget(t);
        if (m_cfg.normalGBufferRequired) {
            allocImage(t, m_cfg.hdrFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        }
    }

    for (auto& t : m_velocityTargets) {
        cleanTarget(t);
        // TAA requires velocity
        allocImage(t, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    }

    for (auto& t : m_opaqueSceneTargets) {
        cleanTarget(t);
        if (m_cfg.refractionEnabled) {
            allocImage(t, m_cfg.hdrFormat, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        }
    }
}

void HDRPass::allocImage(Target& t, VkFormat fmt, VkImageUsageFlags usage) {
    auto& dev = m_ctx->device();
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = fmt;
    ici.extent        = { m_extent.width, m_extent.height, 1 };
    ici.mipLevels     = 1;
    ici.arrayLayers   = 1;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = usage;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev.logical(), &ici, nullptr, &t.image));

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev.logical(), t.image, &mr);
    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = mr.size;
    mai.memoryTypeIndex = vk::findMemoryType(dev.memoryProps(), mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev.logical(), &mai, nullptr, &t.memory));
    VK_CHECK(vkBindImageMemory(dev.logical(), t.image, t.memory, 0));

    VkImageViewCreateInfo ivi{};
    ivi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivi.image    = t.image;
    ivi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivi.format   = fmt;
    ivi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    VK_CHECK(vkCreateImageView(dev.logical(), &ivi, nullptr, &t.view));
    t.layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

bool HDRPass::refractionRuntimeResourcesAvailable() const {
    if (!m_cfg.refractionEnabled) return true;
    return !m_opaqueSceneTargets.empty() && m_opaqueSceneTargets.front().image != VK_NULL_HANDLE;
}

} // namespace mgfx

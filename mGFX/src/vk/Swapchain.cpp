// Swapchain.cpp — VkSwapchainKHR + image views + depth attachment.

#include "mgfx/vk/Swapchain.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Common.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace mgfx::vk {

namespace {

VkSurfaceFormatKHR pickSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& fs,
                                      VkFormat preferred) {
    // First pass: exact preferred + sRGB color space.
    for (auto& f : fs) {
        if (f.format == preferred && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            return f;
        }
    }
    // Second pass: any sRGB-encoded format.
    for (auto& f : fs) {
        if (f.format == VK_FORMAT_B8G8R8A8_SRGB || f.format == VK_FORMAT_R8G8B8A8_SRGB) {
            return f;
        }
    }
    // Fallback: whatever the driver gave us first.
    return fs.front();
}

VkPresentModeKHR pickPresentMode(const std::vector<VkPresentModeKHR>& modes,
                                  bool preferMailbox, bool preferImmediate) {
    if (preferMailbox) {
        for (auto m : modes) if (m == VK_PRESENT_MODE_MAILBOX_KHR) return m;
    }
    if (preferImmediate) {
        for (auto m : modes) if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) return m;
    }
    // FIFO is required by spec; always available.
    return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D pickExtent(const VkSurfaceCapabilitiesKHR& caps,
                      int fbWidth, int fbHeight) {
    if (caps.currentExtent.width != UINT32_MAX) {
        return caps.currentExtent;
    }
    VkExtent2D actual{
        static_cast<std::uint32_t>(fbWidth),
        static_cast<std::uint32_t>(fbHeight),
    };
    actual.width  = std::clamp(actual.width,
                                caps.minImageExtent.width,
                                caps.maxImageExtent.width);
    actual.height = std::clamp(actual.height,
                                caps.minImageExtent.height,
                                caps.maxImageExtent.height);
    return actual;
}

}  // namespace

Swapchain::Swapchain(Context& ctx) : Swapchain(ctx, CreateInfo{}) {}

Swapchain::Swapchain(Context& ctx, const CreateInfo& info)
    : m_ctx(&ctx), m_info(info) {
    create();
}

Swapchain::~Swapchain() {
    destroy();
}

void Swapchain::create() {
    auto& dev = m_ctx->device();
    VkSurfaceKHR surface = m_ctx->surface().handle();

    // Surface capabilities.
    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
        dev.physical(), surface, &caps));

    // Surface formats.
    std::uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(dev.physical(), surface, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> fs(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(dev.physical(), surface, &fmtCount, fs.data());
    auto pickedFormat = pickSurfaceFormat(fs, m_info.preferredColor);
    m_colorFormat = pickedFormat.format;

    // Present modes.
    std::uint32_t pmCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(dev.physical(), surface, &pmCount, nullptr);
    std::vector<VkPresentModeKHR> pms(pmCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(dev.physical(), surface, &pmCount, pms.data());
    m_presentMode = pickPresentMode(pms, m_info.preferMailbox, m_info.preferImmediate);

    auto [fbW, fbH] = m_ctx->framebufferSize();
    m_extent = pickExtent(caps, fbW, fbH);
    if (m_extent.width == 0 || m_extent.height == 0) {
        // Window minimized — caller should retry next frame.
        return;
    }

    std::uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount) {
        imageCount = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR sci{};
    sci.sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface          = surface;
    sci.minImageCount    = imageCount;
    sci.imageFormat      = pickedFormat.format;
    sci.imageColorSpace  = pickedFormat.colorSpace;
    sci.imageExtent      = m_extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                         | VK_IMAGE_USAGE_TRANSFER_DST_BIT;  // allow blit/clear
    if (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) {
        sci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;   // CPU readback (FrameLoop::requestCapture)
    }

    auto qf = dev.queueFamilies();
    std::uint32_t fams[2] = { qf.graphics, qf.present };
    if (qf.graphics == qf.present) {
        sci.imageSharingMode      = VK_SHARING_MODE_EXCLUSIVE;
    } else {
        sci.imageSharingMode      = VK_SHARING_MODE_CONCURRENT;
        sci.queueFamilyIndexCount = 2;
        sci.pQueueFamilyIndices   = fams;
    }

    sci.preTransform   = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode    = m_presentMode;
    sci.clipped        = VK_TRUE;
    sci.oldSwapchain   = VK_NULL_HANDLE;

    VK_CHECK(vkCreateSwapchainKHR(dev.logical(), &sci, nullptr, &m_swapchain));

    // Pull color images + create views.
    std::uint32_t actualCount = 0;
    vkGetSwapchainImagesKHR(dev.logical(), m_swapchain, &actualCount, nullptr);
    m_images.resize(actualCount);
    vkGetSwapchainImagesKHR(dev.logical(), m_swapchain, &actualCount, m_images.data());

    m_views.resize(actualCount);
    for (std::uint32_t i = 0; i < actualCount; ++i) {
        VkImageViewCreateInfo ivi{};
        ivi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivi.image    = m_images[i];
        ivi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivi.format   = m_colorFormat;
        ivi.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        ivi.subresourceRange.baseMipLevel   = 0;
        ivi.subresourceRange.levelCount     = 1;
        ivi.subresourceRange.baseArrayLayer = 0;
        ivi.subresourceRange.layerCount     = 1;
        VK_CHECK(vkCreateImageView(dev.logical(), &ivi, nullptr, &m_views[i]));
    }

    // Allocate one depth image, shared across swapchain images.
    m_depthFormat = m_info.preferredDepth;

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = m_depthFormat;
    ici.extent        = { m_extent.width, m_extent.height, 1 };
    ici.mipLevels     = 1;
    ici.arrayLayers   = 1;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    // SAMPLED_BIT lets the post-pass SSAO sample this image after the
    // opaque pass writes it (Phase 3.5). Costs no extra memory; only
    // adds a usage bit so the driver picks a tile-friendly layout.
    ici.usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                      | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev.logical(), &ici, nullptr, &m_depthImage));

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(dev.logical(), m_depthImage, &memReq);

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = memReq.size;
    mai.memoryTypeIndex = findMemoryType(dev.memoryProps(), memReq.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev.logical(), &mai, nullptr, &m_depthMemory));
    VK_CHECK(vkBindImageMemory(dev.logical(), m_depthImage, m_depthMemory, 0));

    VkImageViewCreateInfo divi{};
    divi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    divi.image    = m_depthImage;
    divi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    divi.format   = m_depthFormat;
    divi.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_DEPTH_BIT;
    divi.subresourceRange.baseMipLevel   = 0;
    divi.subresourceRange.levelCount     = 1;
    divi.subresourceRange.baseArrayLayer = 0;
    divi.subresourceRange.layerCount     = 1;
    VK_CHECK(vkCreateImageView(dev.logical(), &divi, nullptr, &m_depthView));
}

void Swapchain::destroy() noexcept {
    if (!m_ctx) return;
    auto dev = m_ctx->device().logical();
    if (dev == VK_NULL_HANDLE) return;

    if (m_depthView)   { vkDestroyImageView(dev, m_depthView, nullptr);   m_depthView = VK_NULL_HANDLE; }
    if (m_depthImage)  { vkDestroyImage(dev, m_depthImage, nullptr);      m_depthImage = VK_NULL_HANDLE; }
    if (m_depthMemory) { vkFreeMemory(dev, m_depthMemory, nullptr);       m_depthMemory = VK_NULL_HANDLE; }

    for (auto v : m_views) {
        if (v) vkDestroyImageView(dev, v, nullptr);
    }
    m_views.clear();
    m_images.clear();

    if (m_swapchain) { vkDestroySwapchainKHR(dev, m_swapchain, nullptr); m_swapchain = VK_NULL_HANDLE; }
}

void Swapchain::recreate() {
    if (!m_ctx) return;
    auto& dev = m_ctx->device();

    // If minimized, block until restored.
    auto [w, h] = m_ctx->framebufferSize();
    while (w == 0 || h == 0) {
        m_ctx->waitEvents();
        auto [w2, h2] = m_ctx->framebufferSize();
        w = w2; h = h2;
    }
    dev.waitIdle();
    destroy();
    create();
}

}  // namespace mgfx::vk

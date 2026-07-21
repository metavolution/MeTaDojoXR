// mgfx/vk/Swapchain.h — VkSwapchainKHR + per-image views + depth attachment.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// In Vulkan 1.3 with dynamic rendering we no longer need VkRenderPass /
// VkFramebuffer. The swapchain therefore boils down to:
//
//     - a VkSwapchainKHR
//     - N color images (provided by the swapchain)
//     - N color image views (we create)
//     - one depth image + view (shared across all swapchain images, since
//       depth doesn't survive frame boundaries anyway)
//
// On framebuffer resize we destroy and re-create everything via `recreate()`.
//
// Format choice:
//   Color    — prefer VK_FORMAT_B8G8R8A8_SRGB (sRGB transfer) so the GPU
//              applies the encoding at store, freeing the shader to write
//              linear. Fallback to UNORM if SRGB unavailable; this means
//              the post-process pass must do the encode itself.
//   Depth    — VK_FORMAT_D32_SFLOAT (32-bit float, no stencil). D24S8 is
//              ubiquitous but D32_SFLOAT has better precision and is
//              required by Vulkan 1.0 — no stencil-availability dance.
//
// Present mode default: FIFO_KHR (vsync, always supported). MAILBOX if
// present, opt-in via CreateInfo.
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace mgfx::vk {

class Context;

class Swapchain {
public:
    struct CreateInfo {
        bool preferMailbox     = false;
        // Uncapped presentation (may tear): picked after MAILBOX, before the
        // FIFO fallback. For profiling and offline capture runs where vsync
        // wait must not mask the true render cost.
        bool preferImmediate   = false;
        VkFormat preferredColor = VK_FORMAT_B8G8R8A8_SRGB;
        VkFormat preferredDepth = VK_FORMAT_D32_SFLOAT;
    };

    explicit Swapchain(Context& ctx);
    Swapchain(Context& ctx, const CreateInfo& info);
    ~Swapchain();
    Swapchain(const Swapchain&)            = delete;
    Swapchain& operator=(const Swapchain&) = delete;
    Swapchain(Swapchain&&)                 = delete;
    Swapchain& operator=(Swapchain&&)      = delete;

    VkSwapchainKHR handle() const noexcept { return m_swapchain; }

    VkFormat colorFormat() const noexcept { return m_colorFormat; }
    VkFormat depthFormat() const noexcept { return m_depthFormat; }

    VkExtent2D extent() const noexcept { return m_extent; }

    std::uint32_t imageCount() const noexcept {
        return static_cast<std::uint32_t>(m_images.size());
    }

    VkImage     image(std::uint32_t i)     const noexcept { return m_images[i]; }
    VkImageView imageView(std::uint32_t i) const noexcept { return m_views[i]; }

    VkImage     depthImage()     const noexcept { return m_depthImage;     }
    VkImageView depthImageView() const noexcept { return m_depthView;      }

    VkPresentModeKHR presentMode() const noexcept { return m_presentMode; }

    // Destroy + re-create. Call on out-of-date / suboptimal / window resize.
    // Caller must waitIdle() first to drain anything bound to the old views.
    void recreate();

private:
    void   create();
    void   destroy() noexcept;

    Context*  m_ctx        = nullptr;
    CreateInfo m_info{};

    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;
    VkFormat       m_colorFormat = VK_FORMAT_UNDEFINED;
    VkFormat       m_depthFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D     m_extent      = {0, 0};
    VkPresentModeKHR m_presentMode = VK_PRESENT_MODE_FIFO_KHR;

    std::vector<VkImage>     m_images;
    std::vector<VkImageView> m_views;

    VkImage        m_depthImage  = VK_NULL_HANDLE;
    VkDeviceMemory m_depthMemory = VK_NULL_HANDLE;
    VkImageView    m_depthView   = VK_NULL_HANDLE;
};

}  // namespace mgfx::vk

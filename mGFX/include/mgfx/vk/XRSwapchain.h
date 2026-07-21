#pragma once

#include <vulkan/vulkan.h>
#include <vector>

#ifdef MGFX_ENABLE_XR
#define XR_USE_GRAPHICS_API_VULKAN
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>
#endif

namespace mgfx::vk {

class XRContext;

class XRSwapchain {
public:
    XRSwapchain(XRContext& xrContext, VkInstance vkInstance, VkPhysicalDevice vkPhysicalDevice, VkDevice vkDevice);
    ~XRSwapchain();

    // Initialize session and swapchains
    void initialize(uint32_t queueFamilyIndex, uint32_t queueIndex);

    void waitFrame();
    void beginFrame();
    void endFrame();

    // XR swapchain operations per eye
    uint32_t acquireImage(uint32_t eyeIndex);
    void waitImage(uint32_t eyeIndex);
    void releaseImage(uint32_t eyeIndex);

    uint32_t viewCount() const;
    VkImage image(uint32_t eyeIndex, uint32_t imageIndex) const;
    VkImageView imageView(uint32_t eyeIndex, uint32_t imageIndex) const;
    VkExtent2D extent(uint32_t eyeIndex) const;

    // Off-center projection and pose
    struct ViewPose {
        float orientation[4]; // x, y, z, w
        float position[3];    // x, y, z
        float fov[4];         // angleLeft, angleRight, angleUp, angleDown
    };
    bool locateViews(std::vector<ViewPose>& outViews);

private:
    XRContext& m_xrContext;
    VkInstance m_vkInstance;
    VkPhysicalDevice m_vkPhysicalDevice;
    VkDevice m_vkDevice;

#ifdef MGFX_ENABLE_XR
    XrSession m_session = XR_NULL_HANDLE;
    XrSpace m_appSpace = XR_NULL_HANDLE;
    XrFrameState m_frameState{};
    
    struct EyeSwapchain {
        XrSwapchain handle = XR_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<XrSwapchainImageVulkanKHR> images;
        std::vector<VkImageView> imageViews;
    };
    std::vector<EyeSwapchain> m_swapchains;
    
    std::vector<XrView> m_views;
#endif
};

} // namespace mgfx::vk

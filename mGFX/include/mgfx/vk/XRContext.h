#pragma once

#include <vulkan/vulkan.h>
#include <vector>
#include <string>

#ifdef MGFX_ENABLE_XR
#define XR_USE_GRAPHICS_API_VULKAN
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>
#endif

namespace mgfx::vk {

class XRContext {
public:
    struct CreateInfo {
        const char* appName = "mGFX XR";
    };

    XRContext(const CreateInfo& info);
    ~XRContext();

    // true if OpenXR is enabled and an XrInstance was successfully created
    bool isValid() const;

    // Call before creating the Vulkan Instance
    std::vector<const char*> requiredVulkanInstanceExtensions() const;

    // Call after creating the Vulkan Instance to get the required physical device
    VkPhysicalDevice getVulkanPhysicalDevice(VkInstance vkInstance) const;

#ifdef MGFX_ENABLE_XR
    XrInstance getInstance() const { return m_instance; }
    XrSystemId getSystemId() const { return m_systemId; }
#endif

private:
#ifdef MGFX_ENABLE_XR
    XrInstance m_instance = XR_NULL_HANDLE;
    XrSystemId m_systemId = XR_NULL_SYSTEM_ID;
    mutable std::vector<std::string> m_requiredInstanceExtensionsStorage;
#endif
};

} // namespace mgfx::vk

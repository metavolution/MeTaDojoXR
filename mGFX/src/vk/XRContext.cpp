#include "mgfx/vk/XRContext.h"
#include <cstring>
#include <stdexcept>
#include <string>

namespace mgfx::vk {

XRContext::XRContext(const CreateInfo& info) {
#ifdef MGFX_ENABLE_XR
    // 1. Create XrInstance
    const char* extensions[] = {
        XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME
    };

    XrInstanceCreateInfo createInfo{};
    createInfo.type = XR_TYPE_INSTANCE_CREATE_INFO;
    createInfo.enabledExtensionCount = 1;
    createInfo.enabledExtensionNames = extensions;

    strncpy(createInfo.applicationInfo.applicationName, info.appName, XR_MAX_APPLICATION_NAME_SIZE - 1);
    createInfo.applicationInfo.applicationVersion = 1;
    strncpy(createInfo.applicationInfo.engineName, "mGFX", XR_MAX_APPLICATION_NAME_SIZE - 1);
    createInfo.applicationInfo.engineVersion = 1;
    createInfo.applicationInfo.apiVersion = XR_CURRENT_API_VERSION;

    if (xrCreateInstance(&createInfo, &m_instance) != XR_SUCCESS) {
        throw std::runtime_error("mgfx::vk::XRContext: Failed to create XrInstance. Is an OpenXR runtime installed and active?");
    }

    // 2. Get XrSystemId
    XrSystemGetInfo systemInfo{};
    systemInfo.type = XR_TYPE_SYSTEM_GET_INFO;
    systemInfo.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    if (xrGetSystem(m_instance, &systemInfo, &m_systemId) != XR_SUCCESS) {
        xrDestroyInstance(m_instance);
        throw std::runtime_error("mgfx::vk::XRContext: Failed to find an HMD OpenXR system.");
    }
#endif
}

XRContext::~XRContext() {
#ifdef MGFX_ENABLE_XR
    if (m_instance != XR_NULL_HANDLE) {
        xrDestroyInstance(m_instance);
        m_instance = XR_NULL_HANDLE;
    }
#endif
}

bool XRContext::isValid() const {
#ifdef MGFX_ENABLE_XR
    return m_instance != XR_NULL_HANDLE && m_systemId != XR_NULL_SYSTEM_ID;
#else
    return false;
#endif
}

std::vector<const char*> XRContext::requiredVulkanInstanceExtensions() const {
#ifdef MGFX_ENABLE_XR
    if (!isValid()) return {};

    PFN_xrGetVulkanInstanceExtensionsKHR pfnGetVulkanInstanceExtensionsKHR = nullptr;
    xrGetInstanceProcAddr(m_instance, "xrGetVulkanInstanceExtensionsKHR", 
                          reinterpret_cast<PFN_xrVoidFunction*>(&pfnGetVulkanInstanceExtensionsKHR));
    if (!pfnGetVulkanInstanceExtensionsKHR) {
        throw std::runtime_error("mgfx::vk::XRContext: xrGetVulkanInstanceExtensionsKHR not found");
    }

    uint32_t bufferSize = 0;
    pfnGetVulkanInstanceExtensionsKHR(m_instance, m_systemId, 0, &bufferSize, nullptr);

    std::string extensionsString(bufferSize, '\0');
    pfnGetVulkanInstanceExtensionsKHR(m_instance, m_systemId, bufferSize, &bufferSize, extensionsString.data());

    m_requiredInstanceExtensionsStorage.clear();
    std::vector<const char*> extensions;
    size_t start = 0;
    for (size_t i = 0; i <= extensionsString.length(); ++i) {
        if (extensionsString[i] == ' ' || extensionsString[i] == '\0') {
            if (i > start) {
                m_requiredInstanceExtensionsStorage.push_back(extensionsString.substr(start, i - start));
            }
            start = i + 1;
        }
    }
    
    for (const auto& str : m_requiredInstanceExtensionsStorage) {
        extensions.push_back(str.c_str());
    }
    return extensions;
#else
    return {};
#endif
}

VkPhysicalDevice XRContext::getVulkanPhysicalDevice(VkInstance vkInstance) const {
#ifdef MGFX_ENABLE_XR
    if (!isValid()) return VK_NULL_HANDLE;

    PFN_xrGetVulkanGraphicsDevice2KHR pfnGetVulkanGraphicsDevice2KHR = nullptr;
    xrGetInstanceProcAddr(m_instance, "xrGetVulkanGraphicsDevice2KHR",
                          reinterpret_cast<PFN_xrVoidFunction*>(&pfnGetVulkanGraphicsDevice2KHR));
    if (!pfnGetVulkanGraphicsDevice2KHR) {
        throw std::runtime_error("mgfx::vk::XRContext: xrGetVulkanGraphicsDevice2KHR not found");
    }

    XrVulkanGraphicsDeviceGetInfoKHR getInfo{};
    getInfo.type = XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR;
    getInfo.systemId = m_systemId;
    getInfo.vulkanInstance = vkInstance;

    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    if (pfnGetVulkanGraphicsDevice2KHR(m_instance, &getInfo, &physicalDevice) != XR_SUCCESS) {
        throw std::runtime_error("mgfx::vk::XRContext: xrGetVulkanGraphicsDevice2KHR failed");
    }

    return physicalDevice;
#else
    return VK_NULL_HANDLE;
#endif
}

} // namespace mgfx::vk

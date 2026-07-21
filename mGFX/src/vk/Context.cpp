// Context.cpp — Instance + Surface + Device implementations.

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Common.h"
#include "mgfx/vk/XRSwapchain.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace mgfx::vk {

// ─── debug-utils messenger ────────────────────────────────────────────────
namespace {

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT /*types*/,
        const VkDebugUtilsMessengerCallbackDataEXT* data,
        void* /*userData*/) {
    const char* tag = "INFO";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)        tag = "ERROR";
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) tag = "WARN";
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT) return VK_FALSE;

    std::fprintf(stderr, "[mgfx::vk %s] %s\n", tag,
                 (data && data->pMessage) ? data->pMessage : "(no message)");
    return VK_FALSE;  // never abort the offending call
}

bool layerPresent(const char* name) {
    std::uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties(&count, layers.data());
    for (auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) return true;
    }
    return false;
}

bool instanceExtensionPresent(const char* name) {
    std::uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, exts.data());
    for (auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

void appendUniqueExtension(std::vector<const char*>& extensions, const char* name) {
    if (!name) return;
    for (const char* existing : extensions) {
        if (existing && std::strcmp(existing, name) == 0) return;
    }
    extensions.push_back(name);
}

void appendUniqueExtensions(std::vector<const char*>& extensions,
                            const std::vector<const char*>& extra) {
    for (const char* name : extra) appendUniqueExtension(extensions, name);
}

VkDebugUtilsMessengerCreateInfoEXT defaultMessengerInfo() {
    VkDebugUtilsMessengerCreateInfoEXT i{};
    i.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    i.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
                      | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    i.messageType     = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
                      | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
                      | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    i.pfnUserCallback = &debugCallback;
    return i;
}

}  // namespace

// ─── Instance ─────────────────────────────────────────────────────────────
Instance::Instance(const CreateInfo& info) {
    // App info — we promise Vulkan 1.3 minimum.
    VkApplicationInfo app{};
    app.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName   = info.appName;
    app.applicationVersion = info.appVersion;
    app.pEngineName        = "mGFX";
    app.engineVersion      = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app.apiVersion         = VK_API_VERSION_1_3;

    // Layers — only validation if requested *and* present.
    std::vector<const char*> layers;
    bool wantValidation = info.enableValidation;
    if (wantValidation) {
        const char* kKhronos = "VK_LAYER_KHRONOS_validation";
        if (layerPresent(kKhronos)) {
            layers.push_back(kKhronos);
        } else {
            std::fprintf(stderr,
                "[mgfx::vk] validation requested but VK_LAYER_KHRONOS_validation "
                "not installed — proceeding without\n");
            wantValidation = false;
        }
    }

    // Extensions — caller's required (e.g. VK_KHR_surface + platform) plus
    // VK_EXT_debug_utils when validation is on.
    std::vector<const char*> extensions = info.extraExtensions;
    if (wantValidation && instanceExtensionPresent(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        appendUniqueExtension(extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    } else {
        wantValidation = false;
    }

    VkInstanceCreateInfo ici{};
    ici.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo        = &app;
    ici.enabledLayerCount       = static_cast<std::uint32_t>(layers.size());
    ici.ppEnabledLayerNames     = layers.data();
    ici.enabledExtensionCount   = static_cast<std::uint32_t>(extensions.size());
    ici.ppEnabledExtensionNames = extensions.data();

    // Pre-instance debug messenger (catches errors during create/destroy).
    auto messengerInfo = defaultMessengerInfo();
    if (wantValidation) {
        ici.pNext = &messengerInfo;
    }

    VK_CHECK(vkCreateInstance(&ici, nullptr, &m_instance));

    if (wantValidation) {
        auto vkCreateDebugUtilsMessengerEXT =
            reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(m_instance, "vkCreateDebugUtilsMessengerEXT"));
        if (vkCreateDebugUtilsMessengerEXT) {
            VK_CHECK(vkCreateDebugUtilsMessengerEXT(m_instance, &messengerInfo,
                                                    nullptr, &m_debugMessenger));
        }
    }
}

Instance::~Instance() {
    if (m_debugMessenger) {
        auto vkDestroyDebugUtilsMessengerEXT =
            reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(m_instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (vkDestroyDebugUtilsMessengerEXT) {
            vkDestroyDebugUtilsMessengerEXT(m_instance, m_debugMessenger, nullptr);
        }
        m_debugMessenger = VK_NULL_HANDLE;
    }
    if (m_instance) {
        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
}

// ─── Surface ──────────────────────────────────────────────────────────────
Surface::Surface(VkInstance instance, VkSurfaceKHR surface)
    : m_instance(instance), m_surface(surface) {}

Surface::~Surface() {
    if (m_surface) {
        vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
        m_surface = VK_NULL_HANDLE;
    }
}

// ─── Device pick + logical creation ───────────────────────────────────────
namespace {

QueueFamilyIndices findQueueFamilies(VkPhysicalDevice phys, VkSurfaceKHR surface) {
    QueueFamilyIndices q{};
    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, nullptr);
    std::vector<VkQueueFamilyProperties> fams(count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, fams.data());
    for (std::uint32_t i = 0; i < count; ++i) {
        if (q.graphics == UINT32_MAX &&
            (fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            q.graphics = i;
        }
        if (q.present == UINT32_MAX) {
            VkBool32 canPresent = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface, &canPresent);
            if (canPresent) q.present = i;
        }
        if (q.transfer == UINT32_MAX && (fams[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            q.transfer = i; // Prefer dedicated transfer queue
        }
        if (q.complete()) break;
    }
    // Fallback if no dedicated transfer queue is found
    if (q.transfer == UINT32_MAX) {
        for (std::uint32_t i = 0; i < count; ++i) {
            if (fams[i].queueFlags & VK_QUEUE_TRANSFER_BIT) {
                q.transfer = i;
                break;
            }
        }
    }
    return q;
}

bool deviceExtensionPresent(VkPhysicalDevice phys, const char* name) {
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, exts.data());
    for (auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

constexpr const char* kRequiredBackendFeatures =
    "dynamic rendering + sync2 + timeline semaphore + descriptor indexing "
    "+ buffer device address + swapchain + graphics queue + present queue";

void queryBackendFeatureSupport(VkPhysicalDevice phys,
                                VkPhysicalDeviceVulkan12Features& f12,
                                VkPhysicalDeviceVulkan13Features& f13) {
    f12 = {};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    f13 = {};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.pNext = &f12;

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
}

bool hasRequiredBackendFeatures(const VkPhysicalDeviceVulkan12Features& f12,
                                const VkPhysicalDeviceVulkan13Features& f13) {
    return f13.dynamicRendering
        && f13.synchronization2
        && f13.shaderDemoteToHelperInvocation
        && f12.timelineSemaphore
        && f12.descriptorIndexing
        && f12.bufferDeviceAddress
        && f12.scalarBlockLayout;
}

// Score a candidate; higher = better. Returns 0 if disqualified.
int scoreDevice(VkPhysicalDevice phys, VkSurfaceKHR surface) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);

    if (props.apiVersion < VK_API_VERSION_1_3) return 0;
    if (!findQueueFamilies(phys, surface).complete()) return 0;
    if (!deviceExtensionPresent(phys, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) return 0;

    // Query the documented backend contract before accepting a device.
    VkPhysicalDeviceVulkan13Features f13{};
    VkPhysicalDeviceVulkan12Features f12{};
    queryBackendFeatureSupport(phys, f12, f13);
    if (!hasRequiredBackendFeatures(f12, f13)) return 0;

    int score = 1;
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)   score += 1000;
    else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 100;
    return score;
}

}  // namespace

Device::Device(VkInstance instance, VkSurfaceKHR surface, VkPhysicalDevice forcePhysicalDevice) {
    std::uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    if (count == 0) {
        throw std::runtime_error("vkEnumeratePhysicalDevices found 0 devices");
    }
    std::vector<VkPhysicalDevice> physicalDevices(count);
    vkEnumeratePhysicalDevices(instance, &count, physicalDevices.data());

    if (forcePhysicalDevice != VK_NULL_HANDLE) {
        m_physical = forcePhysicalDevice;
        // Verify the forced device supports the requirements
        if (scoreDevice(m_physical, surface) == 0) {
            throw std::runtime_error("mgfx::vk::Device forced physical device does not meet requirements");
        }
    } else {
        int bestScore = 0;
        for (const auto& dev : physicalDevices) {
            int s = scoreDevice(dev, surface);
            if (s > bestScore) {
                bestScore = s;
                m_physical = dev;
            }
        }
    }

    if (m_physical == VK_NULL_HANDLE) {
        throw std::runtime_error(
            std::string("no Vulkan 1.3 device with ") + kRequiredBackendFeatures);
    }
    m_queueFamilies = findQueueFamilies(m_physical, surface);
    vkGetPhysicalDeviceProperties(m_physical, &m_properties);
    vkGetPhysicalDeviceMemoryProperties(m_physical, &m_memoryProps);
    m_deviceName = m_properties.deviceName;

    std::fprintf(stderr, "[mgfx::vk] picked GPU: %s (Vk %u.%u.%u)\n",
                 m_deviceName.c_str(),
                 VK_VERSION_MAJOR(m_properties.apiVersion),
                 VK_VERSION_MINOR(m_properties.apiVersion),
                 VK_VERSION_PATCH(m_properties.apiVersion));

    // Build queue-create infos. Most GPUs use one family for both graphics
    // and present; a few need two. We deduplicate via a set.
    std::set<std::uint32_t> uniqFamilies = {m_queueFamilies.graphics, m_queueFamilies.present, m_queueFamilies.transfer};
    float prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qcis;
    for (auto fam : uniqFamilies) {
        VkDeviceQueueCreateInfo qci{};
        qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = fam;
        qci.queueCount       = 1;
        qci.pQueuePriorities = &prio;
        qcis.push_back(qci);
    }

    // Query supported features so we can opt into the optional ones (i.e.
    // samplerAnisotropy) only when the device exposes them. The required
    // 1.3 features were already checked in `scoreDevice`.
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR supportedFsrFeatures{};
    supportedFsrFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;

    VkPhysicalDeviceFeatures2 supported2{};
    supported2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    supported2.pNext = &supportedFsrFeatures;
    vkGetPhysicalDeviceFeatures2(m_physical, &supported2);
    m_samplerAnisotropy = (supported2.features.samplerAnisotropy == VK_TRUE);

    if (deviceExtensionPresent(m_physical, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME)) {
        m_supportsFragmentShadingRate = (supportedFsrFeatures.pipelineFragmentShadingRate == VK_TRUE) ||
                                        (supportedFsrFeatures.attachmentFragmentShadingRate == VK_TRUE);
    } else {
        m_supportsFragmentShadingRate = false;
    }

    // Required backend features. Keep this enable chain in lockstep with
    // scoreDevice() so accepted devices and created devices share one
    // explicit contract.
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.timelineSemaphore   = VK_TRUE;
    f12.descriptorIndexing  = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    f12.scalarBlockLayout   = VK_TRUE;

    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.pNext             = &f12;
    f13.dynamicRendering  = VK_TRUE;
    f13.synchronization2  = VK_TRUE;
    f13.shaderDemoteToHelperInvocation = VK_TRUE;

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f13;
    // Phase 3.6 — independentBlend lets a multi-attachment pipeline have
    // per-attachment blend state. Used by the translucent mesh pipeline
    // (G-buffer aware): attachment 0 (HDR) does SRC_ALPHA blending,
    // attachment 1 (normal G-buffer) is mask-only (colorWriteMask = 0).
    // 1.0-era core feature available on every desktop GPU; not a
    // portability concern.
    f2.features.independentBlend = VK_TRUE;
    // Albedo-class textures upload with maxAnisotropy=8 in Engine_Scene;
    // the matching device feature MUST be enabled here or sampler
    // creation fails Vulkan validation. We only enable it when the
    // device actually supports it — `Device::supportsAnisotropy()`
    // is the gate Engine_Scene reads.
    f2.features.samplerAnisotropy = m_samplerAnisotropy ? VK_TRUE : VK_FALSE;

    std::vector<const char*> deviceExts = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
    };
    if (m_supportsFragmentShadingRate) {
        deviceExts.push_back(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
    }
    
    // We need enabledFsrFeatures to live until vkCreateDevice
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR enabledFsrFeatures{};
    enabledFsrFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
    enabledFsrFeatures.pipelineFragmentShadingRate = m_supportsFragmentShadingRate ? VK_TRUE : VK_FALSE;
    enabledFsrFeatures.attachmentFragmentShadingRate = m_supportsFragmentShadingRate ? VK_TRUE : VK_FALSE;
    
    if (m_supportsFragmentShadingRate) {
        f12.pNext = &enabledFsrFeatures;
    }

    VkDeviceCreateInfo dci{};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = &f2;
    dci.queueCreateInfoCount    = static_cast<std::uint32_t>(qcis.size());
    dci.pQueueCreateInfos       = qcis.data();
    dci.enabledExtensionCount   = static_cast<std::uint32_t>(deviceExts.size());
    dci.ppEnabledExtensionNames = deviceExts.data();
    // Layers on devices are deprecated since Vk 1.1; don't pass them.

    VK_CHECK(vkCreateDevice(m_physical, &dci, nullptr, &m_device));

    vkGetDeviceQueue(m_device, m_queueFamilies.graphics, 0, &m_graphicsQueue);
    vkGetDeviceQueue(m_device, m_queueFamilies.present,  0, &m_presentQueue);
    vkGetDeviceQueue(m_device, m_queueFamilies.transfer, 0, &m_transferQueue);
}

Device::~Device() {
    if (m_device) {
        vkDestroyDevice(m_device, nullptr);
        m_device = VK_NULL_HANDLE;
    }
}

void Device::waitIdle() const {
    if (m_device) vkDeviceWaitIdle(m_device);
}

// ─── Context aggregate ────────────────────────────────────────────────────
Context::Context(const CreateInfo& info) {
    const bool externalSurface = static_cast<bool>(info.surfaceFactory);

    std::vector<const char*> extensions;
    
    if (info.enableXR) {
        XRContext::CreateInfo xrInfo;
        xrInfo.appName = info.appName;
        m_xrContext = std::make_unique<XRContext>(xrInfo);
        if (m_xrContext->isValid()) {
            appendUniqueExtensions(extensions, m_xrContext->requiredVulkanInstanceExtensions());
        }
    }

    if (externalSurface) {
        if (!info.framebufferSizeProvider) {
            throw std::runtime_error(
                "mgfx::vk::Context external surface requires framebufferSizeProvider");
        }
        appendUniqueExtensions(extensions, info.instanceExtensions);
        m_framebufferSizeProvider = info.framebufferSizeProvider;
        m_shouldCloseCallback     = info.shouldCloseCallback;
        m_pollEventsCallback      = info.pollEventsCallback;
        m_waitEventsCallback      = info.waitEventsCallback;
        m_consumeResizedCallback  = info.consumeResizedCallback;
    } else {
        m_window = std::make_unique<Window>(info.width, info.height, info.title);
        appendUniqueExtensions(extensions, Window::requiredInstanceExtensions());
        appendUniqueExtensions(extensions, info.instanceExtensions);
    }

    m_instance = std::make_unique<Instance>(Instance::CreateInfo{
        .appName            = info.appName,
        .appVersion         = info.appVersion,
        .extraExtensions    = extensions,
        .enableValidation   = info.enableValidation,
    });

    VkSurfaceKHR rawSurface = VK_NULL_HANDLE;
    if (externalSurface) {
        rawSurface = info.surfaceFactory(m_instance->handle());
    } else {
        rawSurface = m_window->createSurface(m_instance->handle());
    }
    if (rawSurface == VK_NULL_HANDLE) {
        throw std::runtime_error("mgfx::vk::Context surfaceFactory returned VK_NULL_HANDLE");
    }

    m_surface = std::make_unique<Surface>(m_instance->handle(), rawSurface);
    
    VkPhysicalDevice pd = info.forcePhysicalDevice;
    if (pd == VK_NULL_HANDLE && m_xrContext && m_xrContext->isValid()) {
        pd = m_xrContext->getVulkanPhysicalDevice(m_instance->handle());
    }

    m_device  = std::make_unique<Device>(m_instance->handle(), m_surface->handle(), pd);

    if (m_xrContext && m_xrContext->isValid()) {
        m_xrSwapchain = std::make_unique<XRSwapchain>(*m_xrContext, m_instance->handle(), m_device->physical(), m_device->logical());
        m_xrSwapchain->initialize(m_device->queueFamilies().graphics, 0);
    }
}

Context::~Context() = default;

Window& Context::window() {
    if (!m_window) {
        throw std::runtime_error("mgfx::vk::Context has no GLFW Window; this is an external-surface context");
    }
    return *m_window;
}

const Window& Context::window() const {
    if (!m_window) {
        throw std::runtime_error("mgfx::vk::Context has no GLFW Window; this is an external-surface context");
    }
    return *m_window;
}

std::pair<int, int> Context::framebufferSize() const {
    if (m_window) return m_window->framebufferSize();
    return m_framebufferSizeProvider();
}

bool Context::shouldClose() const {
    if (m_window) return m_window->shouldClose();
    return m_shouldCloseCallback ? m_shouldCloseCallback() : false;
}

void Context::pollEvents() const {
    if (m_window) {
        m_window->pollEvents();
        return;
    }
    if (m_pollEventsCallback) m_pollEventsCallback();
}

void Context::waitEvents() const {
    if (m_window) {
        m_window->waitEvents();
        return;
    }
    if (m_waitEventsCallback) m_waitEventsCallback();
}

bool Context::consumeResizedFlag() {
    if (m_window) return m_window->consumeResizedFlag();
    return m_consumeResizedCallback ? m_consumeResizedCallback() : false;
}

}  // namespace mgfx::vk

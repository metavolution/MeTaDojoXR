// mgfx/vk/Context.h — Vulkan instance, surface, physical device, logical device.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// We split the Vulkan setup into four RAII types that compose:
//
//     Window       (GLFW handle)
//     Instance     (VkInstance + debug messenger)
//     Surface      (VkSurfaceKHR — raw handle wrapped for ordered destroy)
//     Device       (VkPhysicalDevice + VkDevice + queues)
//
// Why split? Each has a clear lifetime contract:
//   - Instance must outlive Surface
//   - Surface must outlive Device
//   - Device must outlive every pipeline / buffer / image / fence
//
// Context owns these RAII objects in unique_ptrs and resets them by normal
// member destruction order: Device dies before Surface, Surface before
// Instance, and the optional Window last.
//
// `Context` is the convenience aggregate that owns all four and wires up
// construction in the correct order. For a simple desktop demo you just
// say `Context ctx({ .width = 1280, .height = 720 });` and get a GLFW
// window. Platform hosts can instead provide the instance extensions,
// a surface factory, and framebuffer-size callbacks; this is the narrow
// seam future Android code needs without changing Device/Swapchain.
//
// Vulkan 1.3 features we *require* (queried during physical-device pick,
// fail to construct otherwise):
//   - dynamicRendering          (Vk1.3 — replaces VkRenderPass / VkFramebuffer)
//   - synchronization2          (Vk1.3 — vkCmdPipelineBarrier2 + VkDependencyInfo)
//   - timelineSemaphore         (Vk1.2)
//   - bufferDeviceAddress       (Vk1.2 — for VMA-flavored allocation)
//   - descriptorIndexing        (Vk1.2 — for set-1 texture array)
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

#include "mgfx/vk/Window.h"
#include "mgfx/vk/XRContext.h"

namespace mgfx::vk {

// ─── Instance ─────────────────────────────────────────────────────────────
class Instance {
public:
    struct CreateInfo {
        const char* appName    = "mGFX";
        std::uint32_t appVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
        std::vector<const char*> extraExtensions;   // VK_KHR_surface + platform surface extension(s)
        bool enableValidation = true;               // auto-disabled if VK_LAYER_KHRONOS_validation absent
    };

    explicit Instance(const CreateInfo& info);
    ~Instance();
    Instance(const Instance&)            = delete;
    Instance& operator=(const Instance&) = delete;
    Instance(Instance&&)                 = delete;
    Instance& operator=(Instance&&)      = delete;

    VkInstance handle() const noexcept { return m_instance; }
    bool validationEnabled() const noexcept { return m_debugMessenger != VK_NULL_HANDLE; }

private:
    VkInstance m_instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
};

// ─── Surface ──────────────────────────────────────────────────────────────
// Tiny RAII wrapper so the destruction ordering between Device and Instance
// works out without manual cleanup in Context's destructor.
class Surface {
public:
    Surface(VkInstance instance, VkSurfaceKHR surface);
    ~Surface();
    Surface(const Surface&)            = delete;
    Surface& operator=(const Surface&) = delete;
    Surface(Surface&&)                 = delete;
    Surface& operator=(Surface&&)      = delete;

    VkSurfaceKHR handle() const noexcept { return m_surface; }

private:
    VkInstance   m_instance = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface  = VK_NULL_HANDLE;
};

// ─── Device ───────────────────────────────────────────────────────────────
struct QueueFamilyIndices {
    std::uint32_t graphics = UINT32_MAX;
    std::uint32_t present  = UINT32_MAX;
    std::uint32_t transfer = UINT32_MAX;
    bool complete() const noexcept {
        return graphics != UINT32_MAX && present != UINT32_MAX && transfer != UINT32_MAX;
    }
};

class Device {
public:
    Device(VkInstance instance, VkSurfaceKHR surface, VkPhysicalDevice forcePhysicalDevice = VK_NULL_HANDLE);
    ~Device();
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&)                 = delete;
    Device& operator=(Device&&)      = delete;

    VkPhysicalDevice physical() const noexcept { return m_physical; }
    VkDevice         logical()  const noexcept { return m_device;   }

    VkQueue graphicsQueue() const noexcept { return m_graphicsQueue; }
    VkQueue presentQueue()  const noexcept { return m_presentQueue;  }
    VkQueue transferQueue() const noexcept { return m_transferQueue; }

    QueueFamilyIndices queueFamilies() const noexcept { return m_queueFamilies; }

    const VkPhysicalDeviceProperties& properties()        const noexcept { return m_properties; }
    const std::string&                deviceName()        const noexcept { return m_deviceName; }
    const VkPhysicalDeviceMemoryProperties& memoryProps() const noexcept { return m_memoryProps; }

    // Whether the chosen device exposed `samplerAnisotropy` and the
    // engine actually enabled it at vkCreateDevice time. Callers that
    // request `VkSamplerCreateInfo::anisotropyEnable = VK_TRUE` MUST
    // gate that on this flag — Vulkan validation rejects an enabled
    // anisotropy sampler when the feature wasn't requested. Practically
    // all desktop GPUs support it, but a few llvmpipe / mobile profiles
    // do not, so we keep the dependency soft.
    bool supportsAnisotropy() const noexcept { return m_samplerAnisotropy; }
    bool supportsFragmentShadingRate() const noexcept { return m_supportsFragmentShadingRate; }

    void waitIdle() const;

private:
    VkPhysicalDevice m_physical      = VK_NULL_HANDLE;
    VkDevice         m_device        = VK_NULL_HANDLE;
    VkQueue          m_graphicsQueue = VK_NULL_HANDLE;
    VkQueue          m_presentQueue  = VK_NULL_HANDLE;
    VkQueue          m_transferQueue = VK_NULL_HANDLE;
    QueueFamilyIndices m_queueFamilies{};

    VkPhysicalDeviceProperties       m_properties{};
    VkPhysicalDeviceMemoryProperties m_memoryProps{};
    std::string                      m_deviceName;
    bool                             m_samplerAnisotropy = false;
    bool                             m_supportsFragmentShadingRate = false;
};

// ─── Memory type lookup ───────────────────────────────────────────────────
// Walk the device's memory-type table and return the first index whose
// `propertyFlags` covers `want` and whose bit is set in `typeBits` (the
// `memoryTypeBits` mask returned by vkGetBufferMemoryRequirements /
// vkGetImageMemoryRequirements). This is the canonical Vulkan-spec dance
// — every buffer + image allocation does it. Lives here as one inline
// definition so vk::Buffer, vk::Image, vk::Swapchain, and the Engine_*
// translation units all agree on a single implementation.
//
// Throws if no compatible memory type exists (impossible on any conformant
// physical device for the property combinations mGFX uses, but the spec
// permits it, and silently picking the wrong type is worse).
inline std::uint32_t findMemoryType(const VkPhysicalDeviceMemoryProperties& props,
                                     std::uint32_t typeBits,
                                     VkMemoryPropertyFlags want) {
    for (std::uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) &&
            (props.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    throw std::runtime_error("mgfx::vk::findMemoryType: no Vulkan memory type matches requested properties");
}

// ─── Context (aggregate) ──────────────────────────────────────────────────
class Context {
public:
    struct CreateInfo {
        int  width             = 1280;
        int  height            = 720;
        const char* title      = "mGFX";
        const char* appName    = "mGFX";
        std::uint32_t appVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
        bool enableValidation  = true;
        bool enableXR          = false;
        VkPhysicalDevice forcePhysicalDevice = VK_NULL_HANDLE;

        // Optional platform-hosted surface path. Leave `surfaceFactory`
        // empty for the default GLFW-owned desktop window. When supplied,
        // `instanceExtensions` must include VK_KHR_surface plus the platform
        // surface extension (for example VK_KHR_android_surface on Android), and
        // `framebufferSizeProvider` must return the drawable pixel extent.
        std::vector<const char*> instanceExtensions;
        std::function<VkSurfaceKHR(VkInstance)> surfaceFactory;
        std::function<std::pair<int, int>()> framebufferSizeProvider;
        std::function<bool()> shouldCloseCallback;
        std::function<void()> pollEventsCallback;
        std::function<void()> waitEventsCallback;
        std::function<bool()> consumeResizedCallback;
    };

    explicit Context(const CreateInfo& info);
    Context() : Context(CreateInfo{}) {}
    ~Context();

    Context(const Context&)            = delete;
    Context& operator=(const Context&) = delete;

    // Field accessors. Order is "logical use order" not declaration order.
    bool hasWindow() const noexcept { return static_cast<bool>(m_window); }
    Window&         window();
    const Window&   window() const;
    Instance&       instance()        noexcept { return *m_instance; }
    const Instance& instance()  const noexcept { return *m_instance; }
    Surface&        surface()         noexcept { return *m_surface; }
    const Surface&  surface()   const noexcept { return *m_surface; }
    Device&         device()          noexcept { return *m_device; }
    const Device&   device()    const noexcept { return *m_device; }
    
    bool            hasXR() const noexcept { return m_xrContext && m_xrContext->isValid(); }
    XRContext*      xrContext()       noexcept { return m_xrContext.get(); }
    const XRContext* xrContext() const noexcept { return m_xrContext.get(); }
    class XRSwapchain* xrSwapchain()  noexcept { return m_xrSwapchain.get(); }

    std::pair<int, int> framebufferSize() const;
    bool shouldClose() const;
    void pollEvents() const;
    void waitEvents() const;
    bool consumeResizedFlag();

private:
    // Member declaration order controls teardown: Device dies first,
    // Surface before Instance, and the optional Window last.
    std::unique_ptr<Window>   m_window;
    std::unique_ptr<Instance> m_instance;
    std::unique_ptr<Surface>  m_surface;
    std::unique_ptr<Device>   m_device;
    std::unique_ptr<XRContext> m_xrContext;
    std::unique_ptr<class XRSwapchain> m_xrSwapchain;
    std::function<std::pair<int, int>()> m_framebufferSizeProvider;
    std::function<bool()>                m_shouldCloseCallback;
    std::function<void()>                m_pollEventsCallback;
    std::function<void()>                m_waitEventsCallback;
    std::function<bool()>                m_consumeResizedCallback;
};

}  // namespace mgfx::vk

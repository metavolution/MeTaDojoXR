// Window.cpp — GLFW window + Vulkan surface creation.
//
// Desktop-only: the GLFW window is the default host. On Android the platform
// window lives in AndroidWindow.cpp (#ifdef ANDROID) and this whole TU compiles
// to nothing, so the unconditional <GLFW/glfw3.h> include never reaches an NDK
// build. The two are symmetric selectors of the same Context::CreateInfo seam.
#ifndef ANDROID

#include "mgfx/vk/Window.h"
#include "mgfx/vk/Common.h"

#include <atomic>
#include <stdexcept>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

namespace mgfx::vk {

namespace {

std::atomic<bool> g_glfwInitialized{false};

}  // namespace

void initGLFW() {
    bool expected = false;
    if (!g_glfwInitialized.compare_exchange_strong(expected, true)) {
        return;  // already initialized
    }
    if (glfwInit() != GLFW_TRUE) {
        g_glfwInitialized.store(false);
        const char* desc = nullptr;
        glfwGetError(&desc);
        throw std::runtime_error(std::string("glfwInit failed: ") +
                                 (desc ? desc : "unknown error"));
    }
    if (glfwVulkanSupported() != GLFW_TRUE) {
        g_glfwInitialized.store(false);
        glfwTerminate();
        throw std::runtime_error("glfw reports no Vulkan support on this system");
    }
}

Window::Window(int width, int height, const char* title) {
    initGLFW();
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE,  GLFW_TRUE);

    m_window = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (m_window == nullptr) {
        const char* desc = nullptr;
        glfwGetError(&desc);
        throw std::runtime_error(std::string("glfwCreateWindow failed: ") +
                                 (desc ? desc : "unknown error"));
    }
    glfwSetWindowUserPointer(m_window, this);
    glfwSetFramebufferSizeCallback(m_window, &Window::onFramebufferResize);
}

Window::~Window() {
    if (m_window) {
        glfwDestroyWindow(m_window);
        m_window = nullptr;
    }
    // Note: we deliberately do NOT call glfwTerminate(). Some platforms
    // leak per-thread state across re-init cycles; the OS reclaims on
    // process exit anyway. This matches the older codebase's behavior.
}

bool Window::shouldClose() const {
    return glfwWindowShouldClose(m_window) == GLFW_TRUE;
}

void Window::pollEvents() const {
    glfwPollEvents();
}

void Window::waitEvents() const {
    glfwWaitEvents();
}

std::pair<int, int> Window::framebufferSize() const {
    int w = 0, h = 0;
    glfwGetFramebufferSize(m_window, &w, &h);
    return {w, h};
}

bool Window::consumeResizedFlag() noexcept {
    bool was = m_resized;
    m_resized = false;
    return was;
}

std::vector<const char*> Window::requiredInstanceExtensions() {
    initGLFW();
    std::uint32_t count = 0;
    const char** names = glfwGetRequiredInstanceExtensions(&count);
    if (names == nullptr) {
        throw std::runtime_error(
            "glfwGetRequiredInstanceExtensions returned null — "
            "no Vulkan-compatible windowing system?");
    }
    return std::vector<const char*>(names, names + count);
}

VkSurfaceKHR Window::createSurface(VkInstance instance) const {
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VK_CHECK(glfwCreateWindowSurface(instance, m_window, nullptr, &surface));
    return surface;
}

void Window::onFramebufferResize(GLFWwindow* w, int /*width*/, int /*height*/) {
    auto* self = static_cast<Window*>(glfwGetWindowUserPointer(w));
    if (self) {
        self->m_resized = true;
    }
}

}  // namespace mgfx::vk

#endif  // !ANDROID

#include "mgfx/vk/XRSwapchain.h"
#include "mgfx/vk/XRContext.h"
#include <stdexcept>

namespace mgfx::vk {

XRSwapchain::XRSwapchain(XRContext& xrContext, VkInstance vkInstance, VkPhysicalDevice vkPhysicalDevice, VkDevice vkDevice)
    : m_xrContext(xrContext), m_vkInstance(vkInstance), m_vkPhysicalDevice(vkPhysicalDevice), m_vkDevice(vkDevice) {
#ifdef MGFX_ENABLE_XR
    m_frameState.type = XR_TYPE_FRAME_STATE;
    m_frameState.next = nullptr;
#endif
}

XRSwapchain::~XRSwapchain() {
#ifdef MGFX_ENABLE_XR
    if (!m_xrContext.isValid()) return;

    for (auto& eye : m_swapchains) {
        for (auto view : eye.imageViews) {
            if (view != VK_NULL_HANDLE) {
                vkDestroyImageView(m_vkDevice, view, nullptr);
            }
        }
        if (eye.handle != XR_NULL_HANDLE) {
            xrDestroySwapchain(eye.handle);
        }
    }
    
    if (m_appSpace != XR_NULL_HANDLE) {
        xrDestroySpace(m_appSpace);
    }
    
    if (m_session != XR_NULL_HANDLE) {
        xrDestroySession(m_session);
    }
#endif
}

void XRSwapchain::initialize(uint32_t queueFamilyIndex, uint32_t queueIndex) {
#ifdef MGFX_ENABLE_XR
    if (!m_xrContext.isValid()) return;

    XrInstance instance = m_xrContext.getInstance();
    XrSystemId systemId = m_xrContext.getSystemId();

    XrGraphicsBindingVulkan2KHR graphicsBinding{};
    graphicsBinding.type = XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR;
    graphicsBinding.instance = m_vkInstance;
    graphicsBinding.physicalDevice = m_vkPhysicalDevice;
    graphicsBinding.device = m_vkDevice;
    graphicsBinding.queueFamilyIndex = queueFamilyIndex;
    graphicsBinding.queueIndex = queueIndex;

    XrSessionCreateInfo sessionInfo{};
    sessionInfo.type = XR_TYPE_SESSION_CREATE_INFO;
    sessionInfo.next = &graphicsBinding;
    sessionInfo.systemId = systemId;

    if (xrCreateSession(instance, &sessionInfo, &m_session) != XR_SUCCESS) {
        throw std::runtime_error("mgfx::vk::XRSwapchain: Failed to create XrSession");
    }

    XrReferenceSpaceCreateInfo spaceInfo{};
    spaceInfo.type = XR_TYPE_REFERENCE_SPACE_CREATE_INFO;
    spaceInfo.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_STAGE;
    spaceInfo.poseInReferenceSpace.orientation = {0, 0, 0, 1};
    spaceInfo.poseInReferenceSpace.position = {0, 0, 0};

    if (xrCreateReferenceSpace(m_session, &spaceInfo, &m_appSpace) != XR_SUCCESS) {
        spaceInfo.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
        if (xrCreateReferenceSpace(m_session, &spaceInfo, &m_appSpace) != XR_SUCCESS) {
            throw std::runtime_error("mgfx::vk::XRSwapchain: Failed to create reference space");
        }
    }

    uint32_t viewCount = 0;
    xrEnumerateViewConfigurationViews(instance, systemId, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &viewCount, nullptr);
    std::vector<XrViewConfigurationView> viewConfigs(viewCount, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
    xrEnumerateViewConfigurationViews(instance, systemId, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, viewCount, &viewCount, viewConfigs.data());

    uint32_t formatCount = 0;
    xrEnumerateSwapchainFormats(m_session, 0, &formatCount, nullptr);
    std::vector<int64_t> formats(formatCount);
    xrEnumerateSwapchainFormats(m_session, formatCount, &formatCount, formats.data());

    int64_t chosenFormat = formats[0];
    for (auto f : formats) {
        if (f == VK_FORMAT_R8G8B8A8_SRGB) {
            chosenFormat = f;
            break;
        }
    }

    m_swapchains.resize(viewCount);
    for (uint32_t i = 0; i < viewCount; ++i) {
        XrSwapchainCreateInfo swapchainInfo{};
        swapchainInfo.type = XR_TYPE_SWAPCHAIN_CREATE_INFO;
        swapchainInfo.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
        swapchainInfo.format = chosenFormat;
        swapchainInfo.sampleCount = viewConfigs[i].recommendedSwapchainSampleCount;
        swapchainInfo.width = viewConfigs[i].recommendedImageRectWidth;
        swapchainInfo.height = viewConfigs[i].recommendedImageRectHeight;
        swapchainInfo.faceCount = 1;
        swapchainInfo.arraySize = 1;
        swapchainInfo.mipCount = 1;

        if (xrCreateSwapchain(m_session, &swapchainInfo, &m_swapchains[i].handle) != XR_SUCCESS) {
            throw std::runtime_error("mgfx::vk::XRSwapchain: Failed to create swapchain");
        }
        
        m_swapchains[i].width = swapchainInfo.width;
        m_swapchains[i].height = swapchainInfo.height;

        uint32_t imageCount = 0;
        xrEnumerateSwapchainImages(m_swapchains[i].handle, 0, &imageCount, nullptr);
        m_swapchains[i].images.resize(imageCount, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN_KHR});
        xrEnumerateSwapchainImages(m_swapchains[i].handle, imageCount, &imageCount, reinterpret_cast<XrSwapchainImageBaseHeader*>(m_swapchains[i].images.data()));

        m_swapchains[i].imageViews.resize(imageCount);
        for (uint32_t j = 0; j < imageCount; ++j) {
            VkImageViewCreateInfo viewInfo{};
            viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            viewInfo.image = m_swapchains[i].images[j].image;
            viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            viewInfo.format = static_cast<VkFormat>(chosenFormat);
            viewInfo.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            viewInfo.subresourceRange.baseMipLevel = 0;
            viewInfo.subresourceRange.levelCount = 1;
            viewInfo.subresourceRange.baseArrayLayer = 0;
            viewInfo.subresourceRange.layerCount = 1;

            if (vkCreateImageView(m_vkDevice, &viewInfo, nullptr, &m_swapchains[i].imageViews[j]) != VK_SUCCESS) {
                throw std::runtime_error("mgfx::vk::XRSwapchain: Failed to create Vulkan ImageView");
            }
        }
    }
    m_views.resize(viewCount, {XR_TYPE_VIEW});
#endif
}

void XRSwapchain::waitFrame() {
#ifdef MGFX_ENABLE_XR
    if (m_session == XR_NULL_HANDLE) return;
    XrFrameWaitInfo waitInfo{};
    waitInfo.type = XR_TYPE_FRAME_WAIT_INFO;
    xrWaitFrame(m_session, &waitInfo, &m_frameState);
#endif
}

void XRSwapchain::beginFrame() {
#ifdef MGFX_ENABLE_XR
    if (m_session == XR_NULL_HANDLE) return;
    XrFrameBeginInfo beginInfo{};
    beginInfo.type = XR_TYPE_FRAME_BEGIN_INFO;
    xrBeginFrame(m_session, &beginInfo);
#endif
}

void XRSwapchain::endFrame() {
#ifdef MGFX_ENABLE_XR
    if (m_session == XR_NULL_HANDLE) return;

    std::vector<XrCompositionLayerProjectionView> projectionViews(m_views.size());
    for (size_t i = 0; i < m_views.size(); ++i) {
        projectionViews[i].type = XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW;
        projectionViews[i].next = nullptr;
        projectionViews[i].pose = m_views[i].pose;
        projectionViews[i].fov = m_views[i].fov;
        projectionViews[i].subImage.swapchain = m_swapchains[i].handle;
        projectionViews[i].subImage.imageRect.offset = {0, 0};
        projectionViews[i].subImage.imageRect.extent = {(int32_t)m_swapchains[i].width, (int32_t)m_swapchains[i].height};
        projectionViews[i].subImage.imageArrayIndex = 0;
    }

    XrCompositionLayerProjection projectionLayer{};
    projectionLayer.type = XR_TYPE_COMPOSITION_LAYER_PROJECTION;
    projectionLayer.next = nullptr;
    projectionLayer.layerFlags = 0;
    projectionLayer.space = m_appSpace;
    projectionLayer.viewCount = (uint32_t)projectionViews.size();
    projectionLayer.views = projectionViews.data();

    const XrCompositionLayerBaseHeader* const layers[] = {
        reinterpret_cast<const XrCompositionLayerBaseHeader*>(&projectionLayer)
    };

    XrFrameEndInfo endInfo{};
    endInfo.type = XR_TYPE_FRAME_END_INFO;
    endInfo.displayTime = m_frameState.predictedDisplayTime;
    endInfo.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    endInfo.layerCount = projectionViews.empty() ? 0 : 1;
    endInfo.layers = projectionViews.empty() ? nullptr : layers;
    xrEndFrame(m_session, &endInfo);
#endif
}

uint32_t XRSwapchain::acquireImage(uint32_t eyeIndex) {
#ifdef MGFX_ENABLE_XR
    if (m_session == XR_NULL_HANDLE || eyeIndex >= m_swapchains.size()) return 0;
    
    uint32_t imageIndex = 0;
    XrSwapchainImageAcquireInfo acquireInfo{};
    acquireInfo.type = XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO;
    xrAcquireSwapchainImage(m_swapchains[eyeIndex].handle, &acquireInfo, &imageIndex);
    return imageIndex;
#else
    return 0;
#endif
}

void XRSwapchain::waitImage(uint32_t eyeIndex) {
#ifdef MGFX_ENABLE_XR
    if (m_session == XR_NULL_HANDLE || eyeIndex >= m_swapchains.size()) return;
    
    XrSwapchainImageWaitInfo waitInfo{};
    waitInfo.type = XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO;
    waitInfo.timeout = XR_INFINITE_DURATION;
    xrWaitSwapchainImage(m_swapchains[eyeIndex].handle, &waitInfo);
#endif
}

void XRSwapchain::releaseImage(uint32_t eyeIndex) {
#ifdef MGFX_ENABLE_XR
    if (m_session == XR_NULL_HANDLE || eyeIndex >= m_swapchains.size()) return;
    
    XrSwapchainImageReleaseInfo releaseInfo{};
    releaseInfo.type = XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO;
    xrReleaseSwapchainImage(m_swapchains[eyeIndex].handle, &releaseInfo);
#endif
}

bool XRSwapchain::locateViews(std::vector<ViewPose>& outViews) {
#ifdef MGFX_ENABLE_XR
    if (m_session == XR_NULL_HANDLE || m_appSpace == XR_NULL_HANDLE) return false;

    XrViewLocateInfo locateInfo{};
    locateInfo.type = XR_TYPE_VIEW_LOCATE_INFO;
    locateInfo.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
    locateInfo.displayTime = m_frameState.predictedDisplayTime;
    locateInfo.space = m_appSpace;

    XrViewState viewState{};
    viewState.type = XR_TYPE_VIEW_STATE;

    uint32_t viewCountOutput = 0;
    if (xrLocateViews(m_session, &locateInfo, &viewState, (uint32_t)m_views.size(), &viewCountOutput, m_views.data()) != XR_SUCCESS) {
        return false;
    }

    if ((viewState.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT) == 0 ||
        (viewState.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT) == 0) {
        return false;
    }

    outViews.resize(viewCountOutput);
    for (uint32_t i = 0; i < viewCountOutput; ++i) {
        const auto& pose = m_views[i].pose;
        outViews[i].orientation[0] = pose.orientation.x;
        outViews[i].orientation[1] = pose.orientation.y;
        outViews[i].orientation[2] = pose.orientation.z;
        outViews[i].orientation[3] = pose.orientation.w;
        
        outViews[i].position[0] = pose.position.x;
        outViews[i].position[1] = pose.position.y;
        outViews[i].position[2] = pose.position.z;
        
        const auto& fov = m_views[i].fov;
        outViews[i].fov[0] = fov.angleLeft;
        outViews[i].fov[1] = fov.angleRight;
        outViews[i].fov[2] = fov.angleUp;
        outViews[i].fov[3] = fov.angleDown;
    }
    return true;
#else
    return false;
#endif
}

} // namespace mgfx::vk

namespace mgfx::vk {

uint32_t XRSwapchain::viewCount() const {
#ifdef MGFX_ENABLE_XR
    return m_swapchains.size();
#else
    return 0;
#endif
}

VkImage XRSwapchain::image(uint32_t eyeIndex, uint32_t imageIndex) const {
#ifdef MGFX_ENABLE_XR
    if (eyeIndex < m_swapchains.size() && imageIndex < m_swapchains[eyeIndex].images.size())
        return m_swapchains[eyeIndex].images[imageIndex].image;
#endif
    return VK_NULL_HANDLE;
}

VkImageView XRSwapchain::imageView(uint32_t eyeIndex, uint32_t imageIndex) const {
#ifdef MGFX_ENABLE_XR
    if (eyeIndex < m_swapchains.size() && imageIndex < m_swapchains[eyeIndex].imageViews.size())
        return m_swapchains[eyeIndex].imageViews[imageIndex];
#endif
    return VK_NULL_HANDLE;
}

VkExtent2D XRSwapchain::extent(uint32_t eyeIndex) const {
#ifdef MGFX_ENABLE_XR
    if (eyeIndex < m_swapchains.size())
        return {m_swapchains[eyeIndex].width, m_swapchains[eyeIndex].height};
#endif
    return {0, 0};
}

} // namespace mgfx::vk

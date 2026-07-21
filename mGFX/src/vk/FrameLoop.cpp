// FrameLoop.cpp — per-frame acquire/record/submit/present.

#include "mgfx/vk/FrameLoop.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Swapchain.h"
#include "mgfx/vk/Common.h"
#include "mgfx/vk/XRSwapchain.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace mgfx::vk {

namespace {

double nowSeconds() {
    using clock = std::chrono::steady_clock;
    static const auto start = clock::now();
    return std::chrono::duration<double>(clock::now() - start).count();
}

// Opt-in per-phase frame profiling: MGFX_FRAME_TRACE=1 prints a breakdown for
// any frame whose total exceeds ~2 vsync periods. Diagnostic-only — zero cost
// when the env var is absent beyond a cached bool and a few clock reads.
bool frameTraceEnabled() {
    static const bool on = std::getenv("MGFX_FRAME_TRACE") != nullptr;
    return on;
}

}  // namespace

FrameLoop::FrameLoop(Context& ctx, Swapchain& swap)
    : FrameLoop(ctx, swap, CreateInfo{}) {}

FrameLoop::FrameLoop(Context& ctx, Swapchain& swap, const CreateInfo& info)
    : m_ctx(&ctx), m_swap(&swap),
      m_framesInFlight(info.framesInFlight) {
    if (m_framesInFlight == 0) m_framesInFlight = 1;
    allocatePerFrameResources();
}

FrameLoop::~FrameLoop() {
    destroyPerFrameResources();
}

void FrameLoop::allocatePerFrameResources() {
    auto& dev = m_ctx->device();

    VkCommandPoolCreateInfo pci{};
    pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = dev.queueFamilies().graphics;
    VK_CHECK(vkCreateCommandPool(dev.logical(), &pci, nullptr, &m_cmdPool));

    m_cmdBuffers.resize(m_framesInFlight);
    VkCommandBufferAllocateInfo cbi{};
    cbi.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbi.commandPool        = m_cmdPool;
    cbi.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = m_framesInFlight;
    VK_CHECK(vkAllocateCommandBuffers(dev.logical(), &cbi, m_cmdBuffers.data()));

    // Sync objects:
    //   - imageReadySemaphores: per frame-in-flight (signaled by
    //     vkAcquireNextImageKHR, waited at submit). Sized to framesInFlight.
    //   - renderDoneSemaphores: per *swapchain image index* (signaled at
    //     submit, waited at present). Sized to swap.imageCount() because the
    //     present engine may not have consumed a semaphore by the time we
    //     wrap around to that frame slot. See Vulkan validation
    //     VUID-vkQueueSubmit2-semaphore-03868.
    //   - inFlightFences: per frame-in-flight (CPU↔GPU throttle).
    m_imageReadySemaphores.resize(m_framesInFlight);
    m_renderDoneSemaphores.resize(m_swap->imageCount());
    m_inFlightFences.resize(m_framesInFlight);

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;  // first wait must succeed

    for (std::uint32_t i = 0; i < m_framesInFlight; ++i) {
        VK_CHECK(vkCreateSemaphore(dev.logical(), &sci, nullptr, &m_imageReadySemaphores[i]));
        VK_CHECK(vkCreateFence(dev.logical(),     &fci, nullptr, &m_inFlightFences[i]));
    }
    for (std::uint32_t i = 0; i < m_renderDoneSemaphores.size(); ++i) {
        VK_CHECK(vkCreateSemaphore(dev.logical(), &sci, nullptr, &m_renderDoneSemaphores[i]));
    }
}

void FrameLoop::destroyPerFrameResources() noexcept {
    if (!m_ctx) return;
    auto dev = m_ctx->device().logical();
    if (dev == VK_NULL_HANDLE) return;

    for (auto s : m_imageReadySemaphores) if (s) vkDestroySemaphore(dev, s, nullptr);
    for (auto s : m_renderDoneSemaphores) if (s) vkDestroySemaphore(dev, s, nullptr);
    for (auto f : m_inFlightFences)       if (f) vkDestroyFence(dev, f, nullptr);
    m_imageReadySemaphores.clear();
    m_renderDoneSemaphores.clear();
    m_inFlightFences.clear();

    if (m_cmdPool) { vkDestroyCommandPool(dev, m_cmdPool, nullptr); m_cmdPool = VK_NULL_HANDLE; }
    m_cmdBuffers.clear();
    m_captureBuffer.reset();
}

void FrameLoop::rebuildRenderDoneSemaphores() {
    // Safe only right after Swapchain::recreate(): it waitIdle()s the device,
    // so no submitted frame still references the old semaphores. Without this,
    // a recreate that changes imageCount() leaves m_renderDoneSemaphores at
    // the old size and the present path indexes past the vector.
    auto dev = m_ctx->device().logical();
    for (auto s : m_renderDoneSemaphores) if (s) vkDestroySemaphore(dev, s, nullptr);
    m_renderDoneSemaphores.assign(m_swap->imageCount(), VK_NULL_HANDLE);

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    for (auto& s : m_renderDoneSemaphores) {
        VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &s));
    }
}

void FrameLoop::recordTransition(VkCommandBuffer cmd, VkImage img,
                                  VkImageLayout oldL, VkImageLayout newL,
                                  VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                  VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                                  VkImageAspectFlags aspect) {
    VkImageMemoryBarrier2 b{};
    b.sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask     = srcStage;
    b.srcAccessMask    = srcAccess;
    b.dstStageMask     = dstStage;
    b.dstAccessMask    = dstAccess;
    b.oldLayout        = oldL;
    b.newLayout        = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image            = img;
    b.subresourceRange = { aspect, 0, 1, 0, 1 };

    VkDependencyInfo di{};
    di.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers    = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

bool FrameLoop::drawFrame(const RecordFn& record) {
    auto& dev = m_ctx->device();
    auto  dlog = dev.logical();

    // Time accounting.
    double now = nowSeconds();
    if (!m_haveFirstFrame) {
        m_firstFrameTimeSec = now;
        m_lastFrameTimeSec  = now;
        m_haveFirstFrame    = true;
    }
    double dt    = now - m_lastFrameTimeSec;
    double total = now - m_firstFrameTimeSec;
    m_lastFrameTimeSec = now;

    // EDUCATIONAL: Check for zero extent (minimized window) before acquiring an image.
    // Vulkan operations on a 0x0 swapchain are invalid and can crash or deadlock.
    // Early-out saves CPU cycles and handles window minimizing gracefully.
    if (m_swap->extent().width == 0 || m_swap->extent().height == 0) {
        return false;
    }

    const bool trace = frameTraceEnabled();
    const double tStart = trace ? nowSeconds() : 0.0;

    // 1. Wait for slot to be free.
    VK_CHECK(vkWaitForFences(dlog, 1, &m_inFlightFences[m_currentFrame],
                             VK_TRUE, UINT64_MAX));
    const double tFence = trace ? nowSeconds() : 0.0;

    if (m_ctx->hasXR() && m_ctx->xrSwapchain()) {
        m_ctx->xrSwapchain()->waitFrame();
        m_ctx->xrSwapchain()->beginFrame();
    }

    // 2. Acquire next image. Recreate if out of date / suboptimal.
    std::uint32_t imageIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(
        dlog, m_swap->handle(), UINT64_MAX,
        m_imageReadySemaphores[m_currentFrame], VK_NULL_HANDLE, &imageIndex);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        m_swap->recreate();
        rebuildRenderDoneSemaphores();
        return false;
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        throwVk("vkAcquireNextImageKHR", acq, __FILE__, __LINE__);
    }

    const double tAcquire = trace ? nowSeconds() : 0.0;

    // Reset fence after acquire (so we don't deadlock on early-out paths).
    VK_CHECK(vkResetFences(dlog, 1, &m_inFlightFences[m_currentFrame]));

    // 3. Begin command buffer.
    VkCommandBuffer cmd = m_cmdBuffers[m_currentFrame];
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    // EDUCATIONAL: We previously performed manual image layout transitions here 
    // (UNDEFINED -> COLOR_ATTACHMENT -> PRESENT_SRC). However, this hardcoded flow 
    // violates modularity and breaks XR paths which may require TRANSFER_SRC_OPTIMAL.
    // By removing these manual transitions, we delegate 100% of Vulkan synchronization 
    // and layout management to the RenderGraph, ensuring correct, optimal, and 
    // fault-tolerant execution flow regardless of the rendering techniques used.

    // 5. User callback records the actual draw work (now manages its own barriers).
    FrameContext fc{};
    fc.cmd                = cmd;
    fc.swapchainImage     = m_swap->image(imageIndex);
    fc.swapchainImageView = m_swap->imageView(imageIndex);
    fc.depthImage         = m_swap->depthImage();
    fc.depthImageView     = m_swap->depthImageView();
    fc.extent             = m_swap->extent();
    fc.frameIndex         = m_currentFrame;
    fc.imageIndex         = imageIndex;
    fc.deltaSeconds       = dt;
    fc.totalSeconds       = total;
    const double tRecordBegin = trace ? nowSeconds() : 0.0;
    if (record) record(fc);
    const double tRecordEnd = trace ? nowSeconds() : 0.0;

    // One-shot capture: append a readback of the finished frame. The render
    // graph leaves the swapchain image PRESENT_SRC on the desktop path; the
    // XR present path uses a different final layout, so skip it there.
    const bool capturing =
        static_cast<bool>(m_captureFn) && !(m_ctx->hasXR() && m_ctx->xrSwapchain());
    if (capturing) {
        const VkDeviceSize bytes =
            VkDeviceSize(fc.extent.width) * fc.extent.height * 4u;
        if (!m_captureBuffer || m_captureBuffer->size() < bytes) {
            m_captureBuffer = std::make_unique<Buffer>(
                *m_ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                BufferLocation::HostVisible);
        }
        recordTransition(cmd, fc.swapchainImage,
                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.imageExtent      = { fc.extent.width, fc.extent.height, 1 };
        vkCmdCopyImageToBuffer(cmd, fc.swapchainImage,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               m_captureBuffer->handle(), 1, &region);
        recordTransition(cmd, fc.swapchainImage,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT);
    }

    VK_CHECK(vkEndCommandBuffer(cmd));

    // 7. Submit (sync2-style).
    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd;

    VkSemaphoreSubmitInfo waitInfo{};
    waitInfo.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    waitInfo.semaphore = m_imageReadySemaphores[m_currentFrame];
    waitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkSemaphoreSubmitInfo signalInfo{};
    signalInfo.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    signalInfo.semaphore = m_renderDoneSemaphores[imageIndex];   // keyed by image
    signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;

    VkSubmitInfo2 si{};
    si.sType                    = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.waitSemaphoreInfoCount   = 1;
    si.pWaitSemaphoreInfos      = &waitInfo;
    si.commandBufferInfoCount   = 1;
    si.pCommandBufferInfos      = &cbsi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos    = &signalInfo;

    VK_CHECK(vkQueueSubmit2(dev.graphicsQueue(), 1, &si,
                            m_inFlightFences[m_currentFrame]));
    const double tSubmit = trace ? nowSeconds() : 0.0;

    // 8. Present.
    VkPresentInfoKHR pi{};
    pi.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores    = &m_renderDoneSemaphores[imageIndex];
    VkSwapchainKHR sc     = m_swap->handle();
    pi.swapchainCount     = 1;
    pi.pSwapchains        = &sc;
    pi.pImageIndices      = &imageIndex;

    VkResult pres = vkQueuePresentKHR(dev.presentQueue(), &pi);
    bool needRecreate = (pres == VK_ERROR_OUT_OF_DATE_KHR
                      || pres == VK_SUBOPTIMAL_KHR
                      || m_ctx->consumeResizedFlag());
    if (needRecreate) {
        m_swap->recreate();
        rebuildRenderDoneSemaphores();
    } else if (pres != VK_SUCCESS) {
        throwVk("vkQueuePresentKHR", pres, __FILE__, __LINE__);
    }

    if (m_ctx->hasXR() && m_ctx->xrSwapchain()) {
        m_ctx->xrSwapchain()->endFrame();
    }

    // Deliver the capture: the frame's fence covers the readback copy.
    if (capturing) {
        VK_CHECK(vkWaitForFences(dlog, 1, &m_inFlightFences[m_currentFrame],
                                 VK_TRUE, UINT64_MAX));
        CaptureResult cr;
        cr.width  = fc.extent.width;
        cr.height = fc.extent.height;
        cr.format = m_swap->colorFormat();
        cr.pixels = static_cast<const std::uint8_t*>(m_captureBuffer->mapped());
        CaptureFn fn = std::move(m_captureFn);
        m_captureFn = nullptr;
        fn(cr);
    }

    if (trace) {
        const double tEnd = nowSeconds();
        const double totalMs = (tEnd - tStart) * 1000.0;
        if (totalMs > 33.0) {
            std::fprintf(stderr,
                "[mgfx frame-trace] total %.1fms: fenceWait %.1f, acquire %.1f, "
                "preRecord %.1f, record %.1f, submit %.1f, present %.1f\n",
                totalMs,
                (tFence - tStart) * 1000.0,
                (tAcquire - tFence) * 1000.0,
                (tRecordBegin - tAcquire) * 1000.0,
                (tRecordEnd - tRecordBegin) * 1000.0,
                (tSubmit - tRecordEnd) * 1000.0,
                (tEnd - tSubmit) * 1000.0);
        }
    }

    m_currentFrame = (m_currentFrame + 1) % m_framesInFlight;
    return true;
}

void FrameLoop::waitIdle() const {
    if (m_ctx) m_ctx->device().waitIdle();
}

}  // namespace mgfx::vk

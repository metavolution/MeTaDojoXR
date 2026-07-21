// mgfx/vk/FrameLoop.h — per-frame acquire / record / submit / present.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// FrameLoop is the *cadence layer*. It runs the classic Vulkan frame:
//
//     1. wait for in-flight fence of frame slot i
//     2. acquire next swapchain image (signal imageReady semaphore)
//     3. begin recording into slot i's command buffer
//     4. callback into user code: `record(VkCommandBuffer cmd, FrameContext fc)`
//     5. end recording
//     6. submit (wait imageReady, signal renderDone, fence)
//     7. present (wait renderDone)
//     8. flip slot i = (i + 1) % framesInFlight
//
// On VK_ERROR_OUT_OF_DATE_KHR or VK_SUBOPTIMAL_KHR (or after a window
// resize), we waitIdle, recreate the swapchain, skip the present, and
// continue.
//
// Why two frames in flight? The classic compromise:
//   - 1 frame: low latency, GPU stalls at present
//   - 3 frames: max throughput, +1 frame latency, +1 image worth of memory
//   - 2 frames: best balance — overlapping CPU prep with GPU exec without
//                noticeable lag
//
// We expose the slot count in CreateInfo if the demo wants to override.
//
// User callback signature:
//
//     std::function<void(VkCommandBuffer cmd, const FrameContext& fc)>
//
// where FrameContext bundles everything the user needs:
//   - swapchainImage / swapchainImageView (current image to render to)
//   - depthImage / depthImageView         (shared depth)
//   - extent                              (current size)
//   - frameIndex                          (slot 0..framesInFlight-1)
//   - imageIndex                          (swapchain image 0..N-1)
//
// The user records *only* the rendering work; FrameLoop handles the
// barrier transitions to attachment-optimal at frame start and to
// present-src at frame end.
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <vulkan/vulkan.h>

namespace mgfx::vk {

class Buffer;
class Context;
class Swapchain;

struct FrameContext {
    VkCommandBuffer cmd                = VK_NULL_HANDLE;
    VkImage         swapchainImage     = VK_NULL_HANDLE;
    VkImageView     swapchainImageView = VK_NULL_HANDLE;
    VkImage         depthImage         = VK_NULL_HANDLE;
    VkImageView     depthImageView     = VK_NULL_HANDLE;
    VkExtent2D      extent             = {0, 0};
    std::uint32_t   frameIndex         = 0;   // 0..framesInFlight-1
    std::uint32_t   imageIndex         = 0;   // 0..imageCount-1
    double          deltaSeconds       = 0.0; // since previous frame
    double          totalSeconds       = 0.0; // since first frame
};

using RecordFn = std::function<void(const FrameContext&)>;

// One-shot CPU readback of a presented frame (see FrameLoop::requestCapture).
// `pixels` is tightly packed (rowPitch = width * 4 bytes) in the swapchain's
// color format (typically BGRA8 sRGB) and is only valid during the callback.
struct CaptureResult {
    std::uint32_t width  = 0;
    std::uint32_t height = 0;
    VkFormat      format = VK_FORMAT_UNDEFINED;
    const std::uint8_t* pixels = nullptr;
};

using CaptureFn = std::function<void(const CaptureResult&)>;

class FrameLoop {
public:
    struct CreateInfo {
        std::uint32_t framesInFlight = 2;
    };

    FrameLoop(Context& ctx, Swapchain& swap);
    FrameLoop(Context& ctx, Swapchain& swap, const CreateInfo& info);
    ~FrameLoop();
    FrameLoop(const FrameLoop&)            = delete;
    FrameLoop& operator=(const FrameLoop&) = delete;

    // Advance one frame. Returns false if the swapchain needed to recreate
    // and the user's record callback was *not* invoked; the demo should
    // simply continue to the next iteration of its outer loop. Returns
    // true on a successful render-and-present cycle.
    bool drawFrame(const RecordFn& record);

    // Wait for all GPU work to finish. Call before destroying this object
    // or before recreating dependent resources from outside.
    void waitIdle() const;

    // Request a one-shot CPU readback of the next successfully presented
    // frame. The callback fires synchronously inside that drawFrame after
    // the frame's fence signals (this stalls the loop for one frame — a
    // debug/verification tool, not a hot-path feature). Requires the
    // swapchain to have TRANSFER_SRC usage (Swapchain adds it when the
    // surface supports it); skipped silently on the XR present path.
    void requestCapture(CaptureFn fn) { m_captureFn = std::move(fn); }

    std::uint32_t framesInFlight() const noexcept { return m_framesInFlight; }

private:
    void allocatePerFrameResources();
    void destroyPerFrameResources() noexcept;
    // Rebuild the per-swapchain-image renderDone semaphores after a swapchain
    // recreate: imageCount can change, and these are indexed by image index.
    void rebuildRenderDoneSemaphores();

    void recordTransition(VkCommandBuffer cmd, VkImage img,
                          VkImageLayout oldL, VkImageLayout newL,
                          VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                          VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                          VkImageAspectFlags aspect);

    Context*   m_ctx  = nullptr;
    Swapchain* m_swap = nullptr;

    std::uint32_t m_framesInFlight = 2;
    std::uint32_t m_currentFrame   = 0;

    VkCommandPool m_cmdPool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> m_cmdBuffers;
    std::vector<VkSemaphore>     m_imageReadySemaphores;
    std::vector<VkSemaphore>     m_renderDoneSemaphores;
    std::vector<VkFence>         m_inFlightFences;

    double m_lastFrameTimeSec  = 0.0;
    double m_firstFrameTimeSec = 0.0;
    bool   m_haveFirstFrame    = false;

    CaptureFn               m_captureFn;      // pending one-shot readback
    std::unique_ptr<Buffer> m_captureBuffer;  // lazily sized host-visible staging
};

}  // namespace mgfx::vk

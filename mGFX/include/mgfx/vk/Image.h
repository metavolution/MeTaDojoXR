// mgfx/vk/Image.h — VkImage + VkImageView + VkSampler + memory.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// An Image bundles four resources whose lifetimes are coupled in practice:
//
//     VkImage        — the GPU image
//     VkDeviceMemory — the backing memory (one allocation per Image; Phase 2
//                      may swap in VMA suballocation)
//     VkImageView    — what shaders reference
//     VkSampler      — filtering / wrap state
//
// We bundle the sampler because every place we *use* an image as a texture
// also picks a sampler; separating them is busywork. The (image, sampler)
// pair maps naturally to a `combinedImageSampler` descriptor.
//
// Phase 1.7 ships a simple all-in-one constructor:
//
//     Image(ctx, width, height, format, usage, samplerCreateInfo, hasMips=false)
//
// Plus an `uploadStaged(data, bytes)` helper that:
//   1. uploads bytes to a temporary staging buffer
//   2. transitions image to TRANSFER_DST
//   3. vkCmdCopyBufferToImage
//   4. transitions image to SHADER_READ_ONLY_OPTIMAL
//
// For Phase 2+ texture loading: we'll add stb_image as a vendored header
// and a `loadFromFile()` factory that wraps Image + uploadStaged.
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <cstdint>

#include <vulkan/vulkan.h>

namespace mgfx::vk {

class Context;

class Image {
public:
    struct CreateInfo {
        std::uint32_t width  = 1;
        std::uint32_t height = 1;
        VkFormat      format = VK_FORMAT_R8G8B8A8_SRGB;
        VkImageUsageFlags usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;

        // Sampler config (sensible defaults for an albedo texture).
        VkFilter             magFilter   = VK_FILTER_LINEAR;
        VkFilter             minFilter   = VK_FILTER_LINEAR;
        VkSamplerMipmapMode  mipmapMode  = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        VkSamplerAddressMode addressU    = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        VkSamplerAddressMode addressV    = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        VkSamplerAddressMode addressW    = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        float                maxAnisotropy = 0.0f;       // 0 = anisotropy disabled
        // Phase 4.opt — when true, allocate `floor(log2(max(w,h)))+1` mip
        // levels and have `uploadStaged` build the chain via successive
        // `vkCmdBlitImage` calls (LINEAR filter, half-resolution per hop).
        // The sampler's `mipmapMode` controls how the GPU filters between
        // mips at sample time — kept LINEAR by default, so sampling at
        // distance reads a properly-filtered down-scaled mip rather than
        // aliasing mip 0. Implies TRANSFER_SRC_BIT usage so the blits can
        // sample the higher mip.
        bool                 generateMips = false;
        std::uint32_t        explicitMipLevels = 0;
    };

    Image(Context& ctx, const CreateInfo& info);
    ~Image();
    Image(const Image&)            = delete;
    Image& operator=(const Image&) = delete;

    VkImage     handle() const noexcept { return m_image;   }
    VkImageView view()   const noexcept { return m_view;    }
    VkSampler   sampler() const noexcept { return m_sampler; }
    VkFormat      format() const noexcept { return m_info.format; }
    std::uint32_t width()  const noexcept { return m_info.width;  }
    std::uint32_t height() const noexcept { return m_info.height; }
    std::uint32_t mipLevels() const noexcept { return m_mipLevels; }

    // Upload `bytes` of `srcData` to the image. Image is left in
    // VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL on success.
    void uploadStaged(const void* srcData, VkDeviceSize bytes);

    // One-time transition of the whole image (every mip) from UNDEFINED to
    // `layout`, submitted and waited immediately. For images that are
    // *consumed before they are first written* — e.g. a temporal resource
    // like the Hi-Z pyramid, whose frame-N consumer reads frame N-1's
    // output: on frame 0 there is no previous output, and sampling an
    // UNDEFINED-layout image is illegal (VUID-09600) even if the values
    // read are never trusted. Contents after priming are undefined garbage;
    // only the *layout* becomes valid — callers must still make frame-0
    // results harmless (the culling history seed does exactly that).
    void primeLayout(VkImageLayout layout);

    // Convenience for descriptor binding.
    VkDescriptorImageInfo descriptorInfo() const noexcept {
        VkDescriptorImageInfo i{};
        i.sampler     = m_sampler;
        i.imageView   = m_view;
        i.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        return i;
    }

private:
    void destroy() noexcept;

    Context*        m_ctx       = nullptr;
    CreateInfo      m_info{};
    VkImage         m_image     = VK_NULL_HANDLE;
    VkDeviceMemory  m_memory    = VK_NULL_HANDLE;
    VkImageView     m_view      = VK_NULL_HANDLE;
    VkSampler       m_sampler   = VK_NULL_HANDLE;
    // Phase 4.opt — actual mip count. 1 when `CreateInfo::generateMips`
    // was false (or the image is already 1×1); otherwise computed from
    // image extent in the constructor.
    std::uint32_t   m_mipLevels = 1;
};

}  // namespace mgfx::vk

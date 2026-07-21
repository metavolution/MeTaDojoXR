#pragma once
#include <cstdint>
#include <vulkan/vulkan.h>

namespace mgfx {

struct TextPassConfig {
    bool enabled = true;
    std::uint32_t framesInFlight = 2;
    std::uint32_t maxTextGlyphsPerFrame = 4096;
    VkFormat colorFormat = VK_FORMAT_R8G8B8A8_SRGB;
    const char* fontPath = nullptr;
    float fontPixelHeight = 32.0f;
    std::uint32_t fontAtlasSize = 512;
};

} // namespace mgfx

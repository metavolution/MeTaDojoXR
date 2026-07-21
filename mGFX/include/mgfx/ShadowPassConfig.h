#pragma once
#include <cstdint>

namespace mgfx {

struct ShadowPassConfig {
    bool shadowsEnabled = true;
    std::uint32_t framesInFlight = 2;
    std::uint32_t shadowMapSize = 2048;
    float shadowOrthoHalfExtent = 6.0f;
    float shadowZNear = 0.1f;
    float shadowZFar = 30.0f;
    float shadowCameraDistance = 12.0f;
    std::uint32_t shadowAtlasSize = 2048;
};

} // namespace mgfx

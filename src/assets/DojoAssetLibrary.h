#pragma once

#include <string>

#include "mgfx/Engine.h"
#include "mgfx/scene/UniversalAssetLoader.h"

namespace mdojo {

// One loaded, GPU-adopted asset plus the CPU-side bounds needed to place it.
struct LoadedAsset {
    mgfx::scene::SceneHandle handle;
    std::string sourcePath;
    mgfx::math::vec3 aabbMin{0.0f};
    mgfx::math::vec3 aabbMax{0.0f};
    std::size_t objectCount = 0;
    std::size_t meshCount = 0;
    std::size_t materialCount = 0;
    std::size_t textureCount = 0;
    std::size_t triangleCount = 0;
    bool hasBounds = false;
    bool valid = false;
};

// Thin wrapper over mGFX's UniversalAssetLoader: registers the glTF loader
// once, loads a file, computes its world AABB, and adopts it into the engine.
// mDojoXR owns *which* assets load and *where* they go; mGFX owns the rest.
class DojoAssetLibrary {
public:
    DojoAssetLibrary();

    LoadedAsset load(mgfx::Engine& engine, const std::string& path);

    // Uniform scale + translate so the asset's max half-extent becomes
    // `targetHalfExtent`, centred on `targetCentre` in X/Z, with the AABB
    // bottom resting at world y = floorY.
    static mgfx::math::mat4 placeOnFloor(const LoadedAsset& asset,
                                         const mgfx::math::vec3& targetCentre,
                                         float targetHalfExtent,
                                         float floorY = 0.0f);

private:
    mgfx::scene::UniversalAssetLoader m_loader;
};

}  // namespace mdojo

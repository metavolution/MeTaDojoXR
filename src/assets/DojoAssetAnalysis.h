#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>

#include "mgfx/scene/Scene.h"

namespace mdojo {

struct AssetCpuSummary {
    std::string sourcePath;
    mgfx::math::vec3 aabbMin{0.0f};
    mgfx::math::vec3 aabbMax{0.0f};
    std::size_t objectCount = 0;
    std::size_t meshCount = 0;
    std::size_t materialCount = 0;
    std::size_t textureCount = 0;
    std::size_t triangleCount = 0;
    bool hasBounds = false;
};

// Shared readiness contract for the desktop preview. A loader can parse a
// glTF successfully yet produce no drawable geometry; that is not a usable
// room or saber asset. Keep this CPU-only so preflight and live loading make
// the same decision before the latter allocates/adopts GPU resources.
inline bool isRenderableAssetSummary(const AssetCpuSummary& summary) {
    return summary.hasBounds && summary.meshCount > 0 && summary.triangleCount > 0;
}

// `textureCount` counts source images carried by the CPU scene. This is useful
// provenance, not a visual-quality verdict: a scene may use vertex colours or
// contain an image that no material ultimately binds.
inline bool hasTextureSources(const AssetCpuSummary& summary) {
    return summary.textureCount > 0;
}

inline AssetCpuSummary summarizeCpuScene(const std::string& path,
                                         const mgfx::scene::Scene& scene) {
    AssetCpuSummary out;
    out.sourcePath = path;
    out.objectCount = scene.objects.size();
    out.meshCount = scene.meshes.size();
    out.materialCount = scene.materials.size();
    out.textureCount = scene.textures.size();
    out.triangleCount = scene.triangleCount();

    mgfx::math::vec3 lo(std::numeric_limits<float>::max());
    mgfx::math::vec3 hi(-std::numeric_limits<float>::max());
    bool any = false;
    for (const auto& o : scene.objects) {
        if (o.mesh < 0 || static_cast<std::size_t>(o.mesh) >= scene.meshes.size()) continue;
        const auto& mesh = scene.meshes[static_cast<std::size_t>(o.mesh)];
        for (const auto& v : mesh.vertices) {
            const mgfx::math::vec4 pw = o.transform * mgfx::math::vec4(v.position, 1.0f);
            lo = mgfx::math::vec3(std::min(lo.x, pw.x),
                                  std::min(lo.y, pw.y),
                                  std::min(lo.z, pw.z));
            hi = mgfx::math::vec3(std::max(hi.x, pw.x),
                                  std::max(hi.y, pw.y),
                                  std::max(hi.z, pw.z));
            any = true;
        }
    }

    out.hasBounds = any;
    out.aabbMin = any ? lo : mgfx::math::vec3(0.0f);
    out.aabbMax = any ? hi : mgfx::math::vec3(0.0f);
    return out;
}

}  // namespace mdojo

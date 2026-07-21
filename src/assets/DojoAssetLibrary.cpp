#include "assets/DojoAssetLibrary.h"

#include <cstdio>

#include "assets/DojoAssetCpuLoad.h"
#include "assets/DojoAssetPlacement.h"

namespace mdojo {

using namespace mgfx;

DojoAssetLibrary::DojoAssetLibrary() {
    registerDojoGltfLoader(m_loader);
}

LoadedAsset DojoAssetLibrary::load(Engine& engine, const std::string& path) {
    LoadedAsset out;
    out.sourcePath = path;

    CpuAssetLoadResult loaded = loadGltfAssetCpu(m_loader, path);
    if (!loaded.exists) {
        std::fprintf(stderr, "[mdojoxr] asset file missing: %s\n", path.c_str());
        return out;
    }

    if (!loaded.loaded) {
        std::fprintf(stderr, "[mdojoxr] asset load FAILED: %s\n", path.c_str());
        for (const auto& diagnostic : loaded.diagnostics) {
            std::fprintf(stderr, "[mdojoxr]   %s\n", diagnostic.c_str());
        }
        return out;
    }

    // World AABB from the CPU-side scene (vertex data is discarded on adopt).
    const AssetCpuSummary& summary = loaded.summary;
    out.objectCount = summary.objectCount;
    out.meshCount = summary.meshCount;
    out.materialCount = summary.materialCount;
    out.textureCount = summary.textureCount;
    out.triangleCount = summary.triangleCount;
    out.hasBounds = summary.hasBounds;

    // Match --preflight-assets exactly: a parse-success scene with no drawable
    // geometry must not suppress DojoScene's independent procedural fallback
    // or allocate GPU resources that can never contribute a draw.
    if (!isRenderableAssetSummary(summary)) {
        std::fprintf(stderr,
                     "[mdojoxr] asset is not renderable (need bounds, mesh, triangles): %s\n",
                     path.c_str());
        return out;
    }

    std::printf("[mdojoxr] loaded %s: %zu objects / %zu meshes / %zu materials / %zu textures / %zu tris\n",
                path.c_str(), out.objectCount, out.meshCount, out.materialCount,
                out.textureCount, out.triangleCount);
    if (!hasTextureSources(summary)) {
        std::printf("[mdojoxr] asset has no texture sources: %s\n", path.c_str());
    }
    if (summary.hasBounds) {
        const math::vec3 centre = (summary.aabbMin + summary.aabbMax) * 0.5f;
        const math::vec3 ext = (summary.aabbMax - summary.aabbMin) * 0.5f;
        std::printf("[mdojoxr] asset bounds %s: centre=(%.3f, %.3f, %.3f) "
                    "halfExtent=(%.3f, %.3f, %.3f)\n",
                    path.c_str(), centre.x, centre.y, centre.z, ext.x, ext.y, ext.z);
    } else {
        std::fprintf(stderr, "[mdojoxr] asset has no mesh bounds: %s\n", path.c_str());
    }

    out.handle  = engine.adopt(loaded.outcome.scene);
    out.aabbMin = summary.aabbMin;
    out.aabbMax = summary.aabbMax;
    out.valid   = true;
    return out;
}

math::mat4 DojoAssetLibrary::placeOnFloor(const LoadedAsset& asset,
                                          const math::vec3& targetCentre,
                                          float targetHalfExtent,
                                          float floorY) {
    AssetCpuSummary summary;
    summary.sourcePath = asset.sourcePath;
    summary.aabbMin = asset.aabbMin;
    summary.aabbMax = asset.aabbMax;
    summary.objectCount = asset.objectCount;
    summary.meshCount = asset.meshCount;
    summary.materialCount = asset.materialCount;
    summary.textureCount = asset.textureCount;
    summary.triangleCount = asset.triangleCount;
    summary.hasBounds = asset.hasBounds;
    return planAssetOnFloor(summary, targetCentre, targetHalfExtent, floorY).model;
}

}  // namespace mdojo

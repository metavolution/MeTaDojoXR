#include "assets/DojoAssetCpuLoad.h"

#include <filesystem>
#include <memory>
#include <utility>

#include "mgfx/scene/gltf/GLTFLoader.h"

namespace mdojo {

void registerDojoGltfLoader(mgfx::scene::UniversalAssetLoader& loader) {
    loader.registerFormatLoader(std::make_unique<mgfx::scene::gltf::GLTFLoader>());
}

CpuAssetLoadResult loadGltfAssetCpu(mgfx::scene::UniversalAssetLoader& loader,
                                    const std::string& path) {
    CpuAssetLoadResult out;
    out.summary.sourcePath = path;

    std::error_code ec;
    out.exists = std::filesystem::exists(path, ec) && !ec;
    if (!out.exists) {
        out.diagnostics.push_back("asset file missing: " + path);
        return out;
    }

    auto outcome = loader.loadAsset(path);
    for (const auto& d : outcome.diagnostics) {
        out.diagnostics.push_back(d.message);
    }
    if (!outcome.success) {
        out.diagnostics.push_back("asset load failed: " + path);
        out.outcome = std::move(outcome);
        return out;
    }

    out.summary = summarizeCpuScene(path, outcome.scene);
    out.loaded = true;
    out.outcome = std::move(outcome);
    return out;
}

}  // namespace mdojo

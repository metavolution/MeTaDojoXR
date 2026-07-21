#include "assets/DojoAssetPreflight.h"

#include "assets/DojoAssetCpuLoad.h"

namespace mdojo {

AssetPreflightResult preflightGltfAsset(const std::string& path) {
    mgfx::scene::UniversalAssetLoader loader;
    registerDojoGltfLoader(loader);
    const CpuAssetLoadResult loaded = loadGltfAssetCpu(loader, path);

    AssetPreflightResult out;
    out.summary = loaded.summary;
    out.diagnostics = loaded.diagnostics;
    out.exists = loaded.exists;
    out.loaded = loaded.loaded;
    return out;
}

}  // namespace mdojo

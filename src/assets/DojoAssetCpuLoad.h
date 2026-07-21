#pragma once

#include <string>
#include <vector>

#include "assets/DojoAssetAnalysis.h"
#include "mgfx/scene/IAssetFormatLoader.h"
#include "mgfx/scene/UniversalAssetLoader.h"

namespace mdojo {

struct CpuAssetLoadResult {
    mgfx::scene::FormatLoadOutcome outcome;
    AssetCpuSummary summary;
    std::vector<std::string> diagnostics;
    bool exists = false;
    bool loaded = false;
};

void registerDojoGltfLoader(mgfx::scene::UniversalAssetLoader& loader);
CpuAssetLoadResult loadGltfAssetCpu(mgfx::scene::UniversalAssetLoader& loader,
                                    const std::string& path);

}  // namespace mdojo

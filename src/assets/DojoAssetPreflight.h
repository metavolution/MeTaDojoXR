#pragma once

#include <string>
#include <vector>

#include "assets/DojoAssetAnalysis.h"

namespace mdojo {

struct AssetPreflightResult {
    AssetCpuSummary summary;
    std::vector<std::string> diagnostics;
    bool exists = false;
    bool loaded = false;
};

// CPU-only asset load check. It intentionally stops before Engine::adopt,
// Vulkan resource creation, or any window setup.
AssetPreflightResult preflightGltfAsset(const std::string& path);

}  // namespace mdojo

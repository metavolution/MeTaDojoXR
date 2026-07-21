#pragma once

// One construction-time policy: map user-facing asset options to the assets
// the selected desktop scene is actually allowed to adopt. Keeping this above
// both preflight and rendering prevents validation from drifting away from the
// runtime fallback path.

#include <string>

#include "app/AppOptions.h"

namespace mdojo {

struct SceneAssetSelection {
    std::string roomAssetPath;   // empty selects DojoScene's procedural shell
    std::string saberAssetPath;  // always required; DojoScene has its own fallback
    bool usesProceduralRoom = false;
};

inline SceneAssetSelection selectSceneAssets(const AppOptions& options) {
    SceneAssetSelection selection;
    selection.usesProceduralRoom = options.proceduralRoom;
    selection.roomAssetPath = selection.usesProceduralRoom ? std::string{} : options.roomAsset;
    selection.saberAssetPath = options.saberAsset;
    return selection;
}

}  // namespace mdojo

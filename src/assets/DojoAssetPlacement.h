#pragma once

#include <algorithm>

#include <glm/gtc/matrix_transform.hpp>

#include "assets/DojoAssetAnalysis.h"

namespace mdojo {

struct AssetFloorPlacementPlan {
    mgfx::math::mat4 model{1.0f};
    mgfx::math::vec3 assetCentre{0.0f};
    mgfx::math::vec3 assetHalfExtent{0.0f};
    float uniformScale = 1.0f;
    bool usedBounds = false;
};

inline AssetFloorPlacementPlan planAssetOnFloor(const AssetCpuSummary& asset,
                                                const mgfx::math::vec3& targetCentre,
                                                float targetHalfExtent,
                                                float floorY = 0.0f) {
    AssetFloorPlacementPlan plan;
    if (!asset.hasBounds) {
        plan.model = glm::translate(mgfx::math::mat4(1.0f),
                                    mgfx::math::vec3(targetCentre.x, floorY, targetCentre.z));
        return plan;
    }

    plan.usedBounds = true;
    plan.assetCentre = (asset.aabbMin + asset.aabbMax) * 0.5f;
    plan.assetHalfExtent = (asset.aabbMax - asset.aabbMin) * 0.5f;
    const float maxHalf = std::max({
        plan.assetHalfExtent.x,
        plan.assetHalfExtent.y,
        plan.assetHalfExtent.z,
        1.0e-6f,
    });
    plan.uniformScale = targetHalfExtent / maxHalf;

    // Scale about the asset AABB centre, then drop the scaled bottom onto floorY.
    const float bottomAfterScale = (asset.aabbMin.y - plan.assetCentre.y) * plan.uniformScale;
    mgfx::math::mat4 model(1.0f);
    model = glm::translate(model, mgfx::math::vec3(targetCentre.x,
                                                   floorY - bottomAfterScale,
                                                   targetCentre.z));
    model = glm::scale(model, mgfx::math::vec3(plan.uniformScale));
    model = glm::translate(model, -plan.assetCentre);
    plan.model = model;
    return plan;
}

}  // namespace mdojo

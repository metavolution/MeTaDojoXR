#pragma once

// Pure presentation math for the desktop dojo scene.
//
// Gameplay owns truth (`SaberSegment`, `Target`, the combat arena).
// The renderer only needs stable model matrices. Keeping this layer header-only
// and Vulkan-free lets tests validate draw preparation without constructing
// mGFX, a window, or GPU resources.

#include <algorithm>
#include <cmath>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "gameplay/Saber.h"
#include "gameplay/Target.h"

namespace mdojo {

struct TargetDrawState {
    bool visible = false;
    bool flashing = false;
    glm::mat4 model{1.0f};
};

inline glm::quat yAxisToDirection(const glm::vec3& dir) {
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    const float d = glm::dot(up, dir);
    if (d > 0.9999f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (d < -0.9999f) return glm::quat(0.0f, 1.0f, 0.0f, 0.0f);
    const glm::vec3 axis = glm::normalize(glm::cross(up, dir));
    return glm::angleAxis(std::acos(glm::clamp(d, -1.0f, 1.0f)), axis);
}

inline glm::mat4 gripPoseModel(const TrackingPose& pose) {
    glm::mat4 model(1.0f);
    model = glm::translate(model, posePosition(pose));
    model = model * glm::mat4_cast(poseRotation(pose));
    return model;
}

inline glm::mat4 saberBladeModel(const SaberSegment& saber, float radius) {
    const glm::vec3 delta = saber.tip - saber.base;
    const float len = glm::length(delta);
    if (len <= 1.0e-6f) return glm::mat4(1.0f);

    glm::mat4 model(1.0f);
    model = glm::translate(model, (saber.base + saber.tip) * 0.5f);
    model = model * glm::mat4_cast(yAxisToDirection(delta / len));
    model = glm::scale(model, glm::vec3(radius, len, radius));
    return model;
}

inline glm::mat4 saberHandleFitToAabb(const glm::vec3& aabbMin,
                                      const glm::vec3& aabbMax,
                                      float targetHalfExtent = 0.14f) {
    const glm::vec3 centre = (aabbMin + aabbMax) * 0.5f;
    const glm::vec3 ext = (aabbMax - aabbMin) * 0.5f;
    const float maxHalf = std::max({ext.x, ext.y, ext.z, 1.0e-6f});
    const float scale = targetHalfExtent / maxHalf;

    glm::mat4 fit(1.0f);
    fit = glm::scale(fit, glm::vec3(scale));
    fit = glm::translate(fit, -centre);
    return fit;
}

// Shortest-arc rotation taking unit vector `from` onto unit vector `to`.
inline glm::quat rotationBetween(const glm::vec3& from, const glm::vec3& to) {
    const float d = glm::dot(from, to);
    if (d > 0.9999f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (d < -0.9999f) {
        // Any axis perpendicular to `from` works for the 180° case.
        glm::vec3 axis = glm::cross(glm::vec3(1.0f, 0.0f, 0.0f), from);
        if (glm::dot(axis, axis) < 1.0e-6f)
            axis = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), from);
        return glm::angleAxis(glm::pi<float>(), glm::normalize(axis));
    }
    const glm::vec3 axis = glm::normalize(glm::cross(from, to));
    return glm::angleAxis(std::acos(glm::clamp(d, -1.0f, 1.0f)), axis);
}

// Fit a saber GLB to the grip: rotate the model's blade axis (asset-space
// direction the blade runs along — models are often authored in a leaning
// display pose) onto -Z so it agrees with SaberSegment's grip-forward blade
// convention, scale the blade-axis extent to `totalLength`, recentre on the
// AABB centre, and anchor the pommel end at the grip origin.
inline glm::mat4 saberModelFitToGrip(const glm::vec3& aabbMin,
                                     const glm::vec3& aabbMax,
                                     const glm::vec3& bladeAxisInModel,
                                     float totalLength = 1.1f) {
    const glm::vec3 axis = glm::normalize(bladeAxisInModel);
    const glm::vec3 centre = (aabbMin + aabbMax) * 0.5f;

    // Extent along the blade axis: project the AABB half-diagonal.
    const glm::vec3 he = (aabbMax - aabbMin) * 0.5f;
    const float halfLen = std::max(
        std::abs(he.x * axis.x) + std::abs(he.y * axis.y) + std::abs(he.z * axis.z),
        1.0e-6f);
    const float scale = totalLength / (2.0f * halfLen);

    glm::mat4 fit(1.0f);
    fit = glm::translate(fit, glm::vec3(0.0f, 0.0f, -0.5f * totalLength));
    fit = fit * glm::mat4_cast(rotationBetween(axis, glm::vec3(0.0f, 0.0f, -1.0f)));
    fit = glm::scale(fit, glm::vec3(scale));
    fit = glm::translate(fit, -centre);
    return fit;
}

inline glm::mat4 fallbackSaberHandleModel(const glm::mat4& gripModel) {
    return glm::scale(gripModel, glm::vec3(0.04f, 0.12f, 0.04f));
}

// Presentation-only controller proxy. The left hand has no gameplay mesh, but
// showing a compact marker makes mock, desktop, and replay tracking legible
// without granting the renderer any input or simulation authority.
inline glm::mat4 trackedHandMarkerModel(const TrackingPose& pose) {
    return glm::scale(gripPoseModel(pose), glm::vec3(0.055f, 0.070f, 0.090f));
}

inline TargetDrawState targetDrawState(const Target& target, float hitFlash01) {
    TargetDrawState state;
    state.visible = target.alive || hitFlash01 > 0.0f;
    state.flashing = hitFlash01 > 0.0f;
    if (!state.visible) return state;

    const float scale = target.alive
        ? target.radius
        : target.radius * (1.0f + 1.5f * (1.0f - hitFlash01));
    state.model = glm::translate(glm::mat4(1.0f), target.position);
    state.model = glm::scale(state.model, glm::vec3(scale));
    return state;
}

}  // namespace mdojo

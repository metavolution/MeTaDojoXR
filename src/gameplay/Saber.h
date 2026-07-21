#pragma once

// Saber = a line segment derived from the right-controller grip pose.
// Concept mined from MeTaDoJoXR CombatSweepHelpers (buildCombatSaberSegment):
// blade extends along the grip's forward axis (-Z in OpenXR grip space).

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "tracking/TrackingFrame.h"

namespace mdojo {

struct SaberSegment {
    glm::vec3 base{0.0f};  // grip position
    glm::vec3 tip{0.0f};   // base + bladeDir * length
};

inline glm::quat poseRotation(const TrackingPose& pose) {
    // TrackingPose stores x y z w; glm::quat wants w x y z.
    return glm::quat(pose.orientation[3], pose.orientation[0],
                     pose.orientation[1], pose.orientation[2]);
}

inline glm::vec3 posePosition(const TrackingPose& pose) {
    return glm::vec3(pose.position[0], pose.position[1], pose.position[2]);
}

inline SaberSegment saberFromPose(const TrackingPose& gripPose, float bladeLength = 0.9f) {
    SaberSegment s;
    s.base = posePosition(gripPose);
    const glm::vec3 bladeDir = poseRotation(gripPose) * glm::vec3(0.0f, 0.0f, -1.0f);
    s.tip  = s.base + bladeDir * bladeLength;
    return s;
}

// Distance from a point to a segment (classic closest-point clamp).
inline float segmentPointDistance(const SaberSegment& s, const glm::vec3& p) {
    const glm::vec3 ab = s.tip - s.base;
    const float len2 = glm::dot(ab, ab);
    const float t = (len2 > 1e-8f)
        ? glm::clamp(glm::dot(p - s.base, ab) / len2, 0.0f, 1.0f)
        : 0.0f;
    return glm::length(p - (s.base + ab * t));
}

}  // namespace mdojo

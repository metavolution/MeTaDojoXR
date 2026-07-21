#pragma once

// Scripted tracking for desktop runs without an XR runtime.
// Concept mined from MeTaDoJoXR src/core/ScriptedTrackingScenarios.cpp
// (scenarioSaberSwingHorizontal): a standing user swinging the right
// hand through a horizontal arc, so the saber/target loop and the
// recorder are exercisable end-to-end without hardware.

#include <cmath>

#include "xr/OpenXRSession.h"

namespace mdojo {

inline XRSample mockSaberSwingSample(double t) {
    XRSample s;
    s.timeNs = static_cast<int64_t>(t * 1.0e9);

    s.headTracked = true;
    s.head.position[0] = 0.0f;
    s.head.position[1] = 1.70f;
    s.head.position[2] = 0.0f;

    // Right hand: horizontal arc sweeping ±60° in front of the user,
    // elbow height, blade orientation yawing with the sweep.
    const float sweep = 1.05f * std::sin(static_cast<float>(t) * 2.2f);  // rad
    const float reach = 0.55f;
    s.rightTracked = true;
    s.rightPose.position[0] = reach * std::sin(sweep);
    s.rightPose.position[1] = 1.25f;
    s.rightPose.position[2] = -reach * std::cos(sweep);
    // Quaternion for yaw around +Y by `sweep`: (0, sin(a/2), 0, cos(a/2)).
    s.rightPose.orientation[1] = std::sin(sweep * 0.5f);
    s.rightPose.orientation[3] = std::cos(sweep * 0.5f);
    s.rightState.trigger = (std::sin(static_cast<float>(t) * 0.9f) > 0.6f) ? 1.0f : 0.0f;

    // Left hand: a slow guard-idle sway around the hip rest, phase-offset
    // from the saber arm. Deliberately low amplitude and ALWAYS below the
    // off-hand guard-arm band (MovementCoverage::kOffHandRaiseBandM, 0.55 m
    // under the 1.70 m head -> "raised" means y >= 1.15; this hand peaks at
    // 1.00), so gameplay behavior is unchanged — the sway exists so the
    // analytics layer (hand travel, asymmetry index, reach-map symmetry)
    // receives real off-hand motion on hardware-free runs instead of the
    // degenerate constant point it saw before. Pure function of t, like the
    // rest of this sample: replays and repeat runs stay bit-identical.
    const float sway = static_cast<float>(t) * 1.3f;
    s.leftTracked = true;
    s.leftPose.position[0] = -0.25f + 0.10f * std::sin(sway);
    s.leftPose.position[1] = 0.95f + 0.05f * std::sin(sway * 0.7f + 1.0f);
    s.leftPose.position[2] = -0.10f - 0.08f * std::cos(sway);

    return s;
}

}  // namespace mdojo

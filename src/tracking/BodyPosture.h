#pragma once

// Shared, recorder-truth body predicates. These live beside TrackingFrame so
// capture sources, analytics, and rules use one physical vocabulary without
// making tracking depend on gameplay or rendering.

#include "tracking/TrackingFrame.h"

namespace mdojo::BodyPosture {

// A raised off-hand sits no more than this distance below the tracked head.
// It is deliberately a pose threshold, not a block result: CombatArena
// remains authoritative for collision and scoring.
constexpr float kOffHandGuardRaiseBandM = 0.55f;

inline bool offHandGuardRaised(const TrackingFrame& frame) {
    return frame.headsetTracked && frame.leftControllerTracked &&
        (frame.leftControllerPose.position[1] - frame.headsetPose.position[1]) >=
            -kOffHandGuardRaiseBandM;
}

}  // namespace mdojo::BodyPosture

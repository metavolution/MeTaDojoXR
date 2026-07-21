#pragma once

// Canonical semantic gate for persisted tracking truth. Container CRCs prove
// bytes were not damaged; this gate proves those bytes are safe to become a
// simulation clock and pose/input data. Both writer and reader use it so a
// completed live recording is replay-valid by construction.

#include <cmath>
#include <cstddef>
#include <string>

#include "tracking/TrackingFrame.h"

namespace mdojo {

inline bool finiteTrackingPose(const TrackingPose& pose) {
    for (float value : pose.position) {
        if (!std::isfinite(value)) return false;
    }
    for (float value : pose.orientation) {
        if (!std::isfinite(value)) return false;
    }
    return true;
}

inline bool finiteControllerState(const ControllerState& controller) {
    return std::isfinite(controller.trigger) &&
           std::isfinite(controller.grip) &&
           std::isfinite(controller.thumbstickX) &&
           std::isfinite(controller.thumbstickY);
}

inline bool validateTrackingFrame(const TrackingFrame& frame,
                                  const TrackingFrame* previous,
                                  std::size_t ordinal,
                                  std::string& error,
                                  const char* frameContext = "replay") {
    if (!std::isfinite(frame.appTimeSeconds) ||
        !finiteTrackingPose(frame.headsetPose) ||
        !finiteTrackingPose(frame.leftControllerPose) ||
        !finiteTrackingPose(frame.rightControllerPose) ||
        !finiteControllerState(frame.leftController) ||
        !finiteControllerState(frame.rightController)) {
        error = "non-finite tracking value at " + std::string(frameContext) +
                " frame " + std::to_string(ordinal);
        return false;
    }
    if (previous && frame.frameIndex <= previous->frameIndex) {
        error = "non-monotonic frame index at " + std::string(frameContext) +
                " frame " + std::to_string(ordinal);
        return false;
    }
    if (previous && frame.appTimeSeconds < previous->appTimeSeconds) {
        error = "non-monotonic app time at " + std::string(frameContext) +
                " frame " + std::to_string(ordinal);
        return false;
    }
    return true;
}

}  // namespace mdojo

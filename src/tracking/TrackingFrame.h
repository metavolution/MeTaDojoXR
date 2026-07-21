#pragma once

// Compact POD tracking frame — the binary-serializable recorder truth.
// Deliberately separate from gameplay and renderer state (XR truth pipeline).
//
// This is the mDojoXR v1 frame: head + two controllers + input state,
// 152 bytes at 90 Hz ≈ 13.7 KB/s. Extend by appending fields and bumping
// kTrackingFileVersion; readers use the header's frameSize to zero-extend
// older recordings (same discipline as MeTaDoJoXR's .dojoxr format).

#include <cstdint>

namespace mdojo {

struct TrackingPose {
    float position[3]    = {0.0f, 0.0f, 0.0f};
    float orientation[4] = {0.0f, 0.0f, 0.0f, 1.0f};  // x y z w
};

namespace ControllerButton {
    constexpr uint32_t Primary   = 1u << 0;  // A / X
    constexpr uint32_t Secondary = 1u << 1;  // B / Y
    constexpr uint32_t Menu      = 1u << 2;
    constexpr uint32_t Thumb     = 1u << 3;  // thumbstick click
}

struct ControllerState {
    float    trigger     = 0.0f;   // 0..1
    float    grip        = 0.0f;   // 0..1
    float    thumbstickX = 0.0f;   // -1..1
    float    thumbstickY = 0.0f;   // -1..1
    uint32_t buttons     = 0;      // ControllerButton bitmask
};

struct TrackingFrame {
    uint64_t frameIndex             = 0;
    double   appTimeSeconds         = 0.0;
    int64_t  predictedDisplayTimeNs = 0;   // XrTime when live, 0 when mocked

    TrackingPose headsetPose;
    TrackingPose leftControllerPose;
    TrackingPose rightControllerPose;

    uint8_t headsetTracked         = 0;
    uint8_t leftControllerTracked  = 0;
    uint8_t rightControllerTracked = 0;
    uint8_t sourceIsMock           = 0;    // 1 when generated without an XR runtime

    ControllerState leftController;
    ControllerState rightController;
};

static_assert(sizeof(TrackingFrame) == 152, "TrackingFrame layout changed — bump file version");

}  // namespace mdojo

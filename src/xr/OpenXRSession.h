#pragma once

// Tracking-only OpenXR session (XR_MND_headless).
//
// mDojoXR v1 renders on mGFX's desktop window; OpenXR supplies session,
// poses, and input state only. This keeps the renderer and XR fully
// decoupled (one-way flow) and works against Monado without a headset
// frame loop. Stereo rendering into the HMD is a later phase.
//
// Compiled in all builds: without MDOJO_HAS_OPENXR every method is a
// cheap "unavailable" stub so the app degrades to mock tracking.

#include <cstdint>

#include "tracking/TrackingFrame.h"

namespace mdojo {

// One raw XR read: recorder truth, sampled once per app frame.
struct XRSample {
    int64_t timeNs = 0;                 // XrTime the poses were located at

    TrackingPose head;
    bool headTracked = false;

    TrackingPose leftPose;
    bool leftTracked = false;
    ControllerState leftState;

    TrackingPose rightPose;
    bool rightTracked = false;
    ControllerState rightState;
};

class OpenXRSession {
public:
    OpenXRSession() = default;
    ~OpenXRSession();

    OpenXRSession(const OpenXRSession&) = delete;
    OpenXRSession& operator=(const OpenXRSession&) = delete;

    // Create instance + headless session + actions. Returns false (with a
    // log line) when no runtime / no headless support — caller falls back
    // to mock tracking. Safe to call once.
    bool initialize();

    // True once the session reached a state where action sync is legal.
    bool running() const { return m_running; }

    // Pump events + sync actions + locate poses. Returns false when the
    // session is not (yet/anymore) in a sampleable state.
    bool sample(XRSample& out);

    void shutdown();

private:
    bool m_running = false;
#ifdef MDOJO_HAS_OPENXR
    struct Impl;
    Impl* m_impl = nullptr;
#endif
};

}  // namespace mdojo

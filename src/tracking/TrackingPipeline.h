#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "tracking/DesktopInputState.h"
#include "tracking/TrackingFrame.h"
#include "tracking/TrackingRecorder.h"
#include "xr/OpenXRSession.h"

namespace mdojo {

class DesktopTrackingSource;
class ReplayTrackingSource;

class TrackingPipeline {
public:
    struct CaptureResult {
        TrackingFrame frame;
        double simulationTimeSeconds = 0.0;
        bool live = false;
        bool replayComplete = false;
    };

    // basicGame selects the mouse/keyboard tracking source instead of the
    // scripted mock whenever XR is not live. XR, when enabled and running,
    // always wins (recorder truth stays live-first).
    explicit TrackingPipeline(bool enableXR, bool basicGame = false,
                              const std::string& replayPath = {},
                              bool replayOnce = false);
    ~TrackingPipeline();

    TrackingPipeline(const TrackingPipeline&) = delete;
    TrackingPipeline& operator=(const TrackingPipeline&) = delete;

    bool beginRecording(const std::string& sessionDir);
    CaptureResult capture(double appTimeSeconds);
    bool shutdown();

    // Basic-game mode: the app pushes the current window input before each
    // capture. Ignored when the pipeline was not built with basicGame.
    void setDesktopInput(const DesktopInputState& input) { m_desktopInput = input; }

    bool xrLive() const { return m_xrLive; }
    bool replaying() const { return m_replaying; }
    bool replayComplete() const { return m_replayComplete; }
    size_t replayFrameCount() const;
    uint64_t liveTrackedFrames() const { return m_liveTrackedFrames; }
    bool recording() const { return m_recorder.recording(); }
    bool recordingFailed() const { return m_recorder.recordingFailed(); }
    // Only a cleanly finalized recording is eligible to own per-recording
    // sidecars. A failed/partial stream falls back to session-directory ones.
    const std::string& completedRecordingPath() const { return m_recorder.completedFilePath(); }

private:
    OpenXRSession m_xr;
    TrackingRecorder m_recorder;
    std::unique_ptr<DesktopTrackingSource> m_desktop;  // non-null in basic-game
    std::unique_ptr<ReplayTrackingSource> m_replay;    // non-null in replay mode
    DesktopInputState m_desktopInput;
    TrackingFrame m_lastReplayFrame;
    double m_lastReplaySimulationTimeSeconds = 0.0;
    double m_lastCaptureTime = 0.0;
    bool m_hasCaptured = false;
    bool m_hasReplayFrame = false;
    bool m_xrLive = false;
    bool m_replaying = false;
    bool m_replayOnce = false;
    bool m_replayComplete = false;
    bool m_shutdown = false;
    uint64_t m_liveTrackedFrames = 0;
};

}  // namespace mdojo

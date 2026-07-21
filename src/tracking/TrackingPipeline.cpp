#include "tracking/TrackingPipeline.h"

#include <algorithm>
#include <cstdio>

#include "tracking/DesktopTrackingSource.h"
#include "tracking/MockTrackingSource.h"
#include "tracking/ReplayTrackingSource.h"

namespace mdojo {

TrackingPipeline::TrackingPipeline(bool enableXR, bool basicGame,
                                   const std::string& replayPath,
                                   bool replayOnce)
    : m_replayOnce(replayOnce) {
    if (!replayPath.empty()) {
        m_replay = std::make_unique<ReplayTrackingSource>();
        m_replaying = m_replay->load(replayPath);
        if (!m_replaying) {
            std::fprintf(stderr, "[mdojoxr] replay unavailable: %s\n",
                         m_replay->error().c_str());
            m_replay.reset();
        }
    }

    m_xrLive = !m_replaying && enableXR && m_xr.initialize();
    if (!m_replaying && enableXR && !m_xrLive) {
        std::printf("[mdojoxr] no XR session — using %s tracking\n",
                    basicGame ? "mouse/keyboard" : "mock saber-swing");
    }
    if (!m_replaying && basicGame) {
        m_desktop = std::make_unique<DesktopTrackingSource>();
    }
}

TrackingPipeline::~TrackingPipeline() {
    shutdown();
}

bool TrackingPipeline::beginRecording(const std::string& sessionDir) {
    if (m_shutdown) return false;
    if (m_replaying) return false;
    return m_recorder.begin(sessionDir);
}

TrackingPipeline::CaptureResult TrackingPipeline::capture(double appTimeSeconds) {
    if (m_replaying && m_replay) {
        if (m_replayComplete && m_hasReplayFrame) {
            CaptureResult result;
            result.live = false;
            result.frame = m_lastReplayFrame;
            result.simulationTimeSeconds = m_lastReplaySimulationTimeSeconds;
            result.replayComplete = true;
            return result;
        }

        const ReplayTrackingSource::ReplaySample replay =
            m_replay->nextSample(!m_replayOnce);
        CaptureResult result;
        result.live = false;
        result.frame = replay.frame;
        result.simulationTimeSeconds = replay.simulationTimeSeconds;
        m_lastReplayFrame = replay.frame;
        m_lastReplaySimulationTimeSeconds = replay.simulationTimeSeconds;
        m_hasReplayFrame = true;
        m_replayComplete = m_replayOnce && m_replay->exhausted();
        result.replayComplete = m_replayComplete;
        return result;
    }

    XRSample sample;
    const bool live = m_xrLive && m_xr.sample(sample);
    if (live) {
        ++m_liveTrackedFrames;
    } else if (m_desktop) {
        const float dt = m_hasCaptured
            ? std::max(0.0f, static_cast<float>(appTimeSeconds - m_lastCaptureTime))
            : 0.0f;
        sample = m_desktop->sample(m_desktopInput, appTimeSeconds, dt);
    } else {
        sample = mockSaberSwingSample(appTimeSeconds);
    }
    m_lastCaptureTime = appTimeSeconds;
    m_hasCaptured = true;

    CaptureResult result;
    result.live = live;
    result.frame = m_recorder.capture(sample, appTimeSeconds, !live);
    result.simulationTimeSeconds = appTimeSeconds;
    return result;
}

size_t TrackingPipeline::replayFrameCount() const {
    return m_replay ? m_replay->frameCount() : 0;
}

bool TrackingPipeline::shutdown() {
    if (m_shutdown) return !m_recorder.recordingFailed();
    const bool recordingOk = m_recorder.end();
    m_xr.shutdown();
    m_shutdown = true;
    return recordingOk;
}

}  // namespace mdojo

#pragma once

// Raw capture stage of the XR truth pipeline:
//   XRSample (or mock) -> TrackingFrame -> BinarySessionWriter
// Recorder truth is not gameplay truth: gameplay reads the same
// TrackingFrame value, but this class never depends on gameplay state.

#include "persistence/BinarySessionWriter.h"
#include "tracking/TrackingFrame.h"
#include "xr/OpenXRSession.h"

namespace mdojo {

class TrackingRecorder {
public:
    bool begin(const std::string& sessionDir) {
        m_recordingFailed = false;
        m_completedFilePath.clear();
        BinarySessionWriter::Config cfg;
        cfg.outputDirectory = sessionDir;
        m_recordingAttempted = true;
        const bool started = m_writer.beginSession(cfg);
        m_recordingFailed = !started;
        return started;
    }

    // Build the canonical frame for this tick and (if recording) persist it.
    // Returns the frame so gameplay can consume the same truth.
    TrackingFrame capture(const XRSample& sample, double appTimeSeconds, bool isMock) {
        TrackingFrame f;
        f.frameIndex             = m_frameIndex++;
        f.appTimeSeconds         = appTimeSeconds;
        f.predictedDisplayTimeNs = sample.timeNs;
        f.headsetPose            = sample.head;
        f.leftControllerPose     = sample.leftPose;
        f.rightControllerPose    = sample.rightPose;
        f.headsetTracked         = sample.headTracked ? 1 : 0;
        f.leftControllerTracked  = sample.leftTracked ? 1 : 0;
        f.rightControllerTracked = sample.rightTracked ? 1 : 0;
        f.sourceIsMock           = isMock ? 1 : 0;
        f.leftController         = sample.leftState;
        f.rightController        = sample.rightState;
        if (m_writer.isActive() && !m_writer.pushFrame(f)) m_recordingFailed = true;
        return f;
    }

    bool end() {
        if (m_writer.isActive() && !m_writer.endSession()) m_recordingFailed = true;
        if (!m_recordingAttempted) return true;
        if (m_recordingFailed || m_writer.failed()) return false;
        m_completedFilePath = m_writer.filePath();
        return true;
    }

    bool recording() const { return m_writer.isActive(); }
    bool recordingFailed() const { return m_recordingFailed || m_writer.failed(); }
    uint64_t framesWritten() const { return m_writer.framesWritten(); }
    const std::string& completedFilePath() const { return m_completedFilePath; }

private:
    BinarySessionWriter m_writer;
    uint64_t m_frameIndex = 0;
    bool m_recordingAttempted = false;
    bool m_recordingFailed = false;
    std::string m_completedFilePath;
};

}  // namespace mdojo

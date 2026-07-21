#include "tracking/ReplayTrackingSource.h"

#include <utility>

#include "persistence/BinarySessionReader.h"

namespace mdojo {

bool ReplayTrackingSource::load(const std::string& path) {
    BinarySessionReadResult result = readBinarySessionFrames(path);
    m_diagnostics = std::move(result.diagnostics);
    m_error = std::move(result.error);
    m_frames = std::move(result.frames);
    m_cursor = 0;
    m_completedLoops = 0;
    m_exhausted = false;

    if (!result.ok) return false;
    if (m_frames.empty()) {
        m_error = "replay session has no verified frames: " + path;
        return false;
    }
    return true;
}

TrackingFrame ReplayTrackingSource::nextFrame() {
    return nextSample().frame;
}

ReplayTrackingSource::ReplaySample ReplayTrackingSource::nextSample() {
    return nextSample(true);
}

ReplayTrackingSource::ReplaySample ReplayTrackingSource::nextSample(bool loop) {
    if (m_frames.empty() || m_exhausted) return {};

    TrackingFrame frame = m_frames[m_cursor];
    const double replayTime =
        static_cast<double>(m_completedLoops) * loopDurationSeconds() +
        (frame.appTimeSeconds - firstFrameTimeSeconds());

    ++m_cursor;
    if (m_cursor >= m_frames.size()) {
        ++m_completedLoops;
        if (loop) {
            m_cursor = 0;
        } else {
            m_exhausted = true;
        }
    }

    return ReplaySample{frame, replayTime};
}

double ReplayTrackingSource::loopDurationSeconds() const {
    if (m_frames.size() < 2) return 1.0 / 90.0;

    const double first = m_frames.front().appTimeSeconds;
    const double last = m_frames.back().appTimeSeconds;
    const double span = last - first;
    if (span <= 0.0) return 1.0 / 90.0;

    const double avgStep = span / static_cast<double>(m_frames.size() - 1);
    return span + avgStep;
}

double ReplayTrackingSource::firstFrameTimeSeconds() const {
    return m_frames.empty() ? 0.0 : m_frames.front().appTimeSeconds;
}

}  // namespace mdojo

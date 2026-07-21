#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tracking/TrackingFrame.h"

namespace mdojo {

class ReplayTrackingSource {
public:
    struct ReplaySample {
        TrackingFrame frame;
        double simulationTimeSeconds = 0.0;
    };

    bool load(const std::string& path);

    bool valid() const { return !m_frames.empty(); }
    const std::string& error() const { return m_error; }
    const std::vector<std::string>& diagnostics() const { return m_diagnostics; }
    size_t frameCount() const { return m_frames.size(); }
    size_t cursor() const { return m_cursor; }

    // Returns frames in order and loops at EOF so the desktop presentation
    // loop can keep running without a separate replay UI/timeline.
    TrackingFrame nextFrame();
    ReplaySample nextSample();
    ReplaySample nextSample(bool loop);
    bool exhausted() const { return m_exhausted; }

private:
    double loopDurationSeconds() const;
    double firstFrameTimeSeconds() const;

    std::vector<TrackingFrame> m_frames;
    std::vector<std::string> m_diagnostics;
    std::string m_error;
    size_t m_cursor = 0;
    uint64_t m_completedLoops = 0;
    bool m_exhausted = false;
};

}  // namespace mdojo

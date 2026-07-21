#pragma once

// Frame-time statistics for the desktop preview loop.
//
// Charter §6: the renderer should be easy to profile, with no per-frame heap
// allocations in the hot path. This is the smallest instrument that satisfies
// both: a fixed-bucket histogram (0.25 ms buckets up to 60 ms + overflow),
// O(1) per frame, percentiles walked once at exit. Header-only and clock-free
// (callers feed wall-clock deltas), so a contract test can validate the
// percentile math with synthetic frames.

#include <algorithm>
#include <array>
#include <cstdint>

namespace mdojo {

class FrameStats {
public:
    static constexpr double kBucketMs   = 0.25;
    static constexpr std::size_t kBuckets = 241;  // [0..60ms) + overflow bucket

    void addFrame(double dtSeconds) {
        if (dtSeconds < 0.0) return;
        const double ms = dtSeconds * 1000.0;
        const auto bucket = std::min<std::size_t>(
            static_cast<std::size_t>(ms / kBucketMs), kBuckets - 1);
        ++m_counts[bucket];
        ++m_frames;
        m_totalMs = m_totalMs + ms;
        m_maxMs   = std::max(m_maxMs, ms);
    }

    std::uint32_t frames() const { return m_frames; }
    double        maxMs() const { return m_maxMs; }
    double        averageMs() const { return m_frames ? m_totalMs / m_frames : 0.0; }

    // p in (0,100]. Returns the upper edge of the bucket holding the p-th
    // percentile frame (overflow bucket reports the exact observed max).
    double percentileMs(double p) const {
        if (m_frames == 0) return 0.0;
        const auto rank = static_cast<std::uint64_t>(
            std::clamp(p, 0.0, 100.0) / 100.0 * m_frames + 0.5);
        std::uint64_t seen = 0;
        for (std::size_t i = 0; i < kBuckets; ++i) {
            seen += m_counts[i];
            if (seen >= rank) {
                return i == kBuckets - 1 ? m_maxMs
                                         : static_cast<double>(i + 1) * kBucketMs;
            }
        }
        return m_maxMs;
    }

private:
    std::array<std::uint32_t, kBuckets> m_counts{};
    std::uint32_t m_frames  = 0;
    double        m_totalMs = 0.0;
    double        m_maxMs   = 0.0;
};

}  // namespace mdojo

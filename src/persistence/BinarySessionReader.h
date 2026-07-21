#pragma once

// Verified reader for mDojoXR tracking sessions.
// This is the inverse of BinarySessionWriter for the v1 same-size frame
// format: verified chunks are returned, a truncated trailing chunk is dropped,
// and CRC/magic/version mismatches fail loudly.

#include <string>
#include <vector>

#include "tracking/TrackingFrame.h"

namespace mdojo {

struct BinarySessionReadResult {
    bool ok = false;
    bool droppedTrailingChunk = false;
    std::string error;
    std::vector<std::string> diagnostics;
    std::vector<TrackingFrame> frames;
};

BinarySessionReadResult readBinarySessionFrames(const std::string& path);

}  // namespace mdojo

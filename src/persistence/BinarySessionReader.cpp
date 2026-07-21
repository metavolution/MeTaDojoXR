#include "persistence/BinarySessionReader.h"

#include <cstring>
#include <fstream>
#include <utility>

#include "persistence/BinarySessionWriter.h"
#include "tracking/TrackingFrameValidation.h"

namespace mdojo {

namespace {

constexpr uint32_t kMaxReadableFramesPerChunk = 1'000'000;

template <typename T>
bool readPod(std::ifstream& in, T& out) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

void fail(BinarySessionReadResult& out, std::string message) {
    out.ok = false;
    out.error = std::move(message);
}

bool atEof(std::ifstream& in) {
    return in.peek() == std::ifstream::traits_type::eof();
}

}  // namespace

BinarySessionReadResult readBinarySessionFrames(const std::string& path) {
    BinarySessionReadResult out;

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fail(out, "cannot open session: " + path);
        return out;
    }

    SessionFileHeader header{};
    if (!readPod(in, header)) {
        fail(out, "cannot read session header: " + path);
        return out;
    }
    if (std::memcmp(header.magic, "MDOJOXR1", 8) != 0) {
        fail(out, "bad session magic: " + path);
        return out;
    }
    if (header.version != kTrackingFileVersion) {
        fail(out, "unsupported tracking file version: " + std::to_string(header.version));
        return out;
    }
    if (header.endianProbe != kTrackingEndianProbe) {
        fail(out, "bad endian probe in session: " + path);
        return out;
    }
    if (header.frameSize != sizeof(TrackingFrame)) {
        fail(out, "unsupported tracking frame size: " + std::to_string(header.frameSize));
        return out;
    }

    while (!atEof(in)) {
        SessionChunkHeader chunk{};
        if (!readPod(in, chunk)) {
            out.droppedTrailingChunk = true;
            out.diagnostics.push_back("dropped truncated trailing chunk header");
            break;
        }
        if (std::memcmp(chunk.chunkMagic, "CHNK", 4) != 0) {
            fail(out, "bad chunk magic in session: " + path);
            return out;
        }
        if (chunk.frameCount > kMaxReadableFramesPerChunk) {
            fail(out, "chunk frame count is implausibly large: " +
                      std::to_string(chunk.frameCount));
            return out;
        }

        std::vector<TrackingFrame> frames(chunk.frameCount);
        const std::streamsize payloadBytes =
            static_cast<std::streamsize>(frames.size() * sizeof(TrackingFrame));
        if (!in.read(reinterpret_cast<char*>(frames.data()), payloadBytes)) {
            out.droppedTrailingChunk = true;
            out.diagnostics.push_back("dropped truncated trailing chunk payload");
            break;
        }

        SessionChunkFooter footer{};
        if (!readPod(in, footer)) {
            out.droppedTrailingChunk = true;
            out.diagnostics.push_back("dropped truncated trailing chunk footer");
            break;
        }
        if (std::memcmp(footer.chunkEndMagic, "CHND", 4) != 0) {
            fail(out, "bad chunk footer magic in session: " + path);
            return out;
        }
        if (footer.chunkCrc32 != chunk.crc32) {
            fail(out, "chunk footer CRC mismatch in session: " + path);
            return out;
        }

        const uint32_t actualCrc =
            BinarySessionWriter::crc32(frames.data(), frames.size() * sizeof(TrackingFrame));
        if (actualCrc != chunk.crc32) {
            fail(out, "chunk payload CRC mismatch in session: " + path);
            return out;
        }

        for (const TrackingFrame& frame : frames) {
            const TrackingFrame* previous = out.frames.empty() ? nullptr : &out.frames.back();
            std::string frameError;
            if (!validateTrackingFrame(frame, previous, out.frames.size(), frameError)) {
                fail(out, std::move(frameError));
                return out;
            }
            out.frames.push_back(frame);
        }

    }

    out.ok = true;
    return out;
}

}  // namespace mdojo

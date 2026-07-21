#pragma once

// One universal primitive for the JSON sidecar layer: write a small text
// document to disk, all-or-report-false. Every sidecar writer (combat,
// movement, achievements, career) funnels through here instead of each
// hand-rolling the same fopen/fwrite/fclose block.
//
// Educational notes on the deliberate choices:
//  * C stdio, not fstream — the error path is explicit and deterministic
//    (charter: no exceptions in runtime paths); a failed open or short
//    write returns false and the caller decides what that means.
//  * "wb" so the bytes on disk are exactly the bytes in `text` on every
//    platform (no newline translation) — the Python review tools parse
//    these files and byte-stability keeps their checks honest.
//  * No fsync, unlike BinarySessionWriter: the .mdojoxr recording is the
//    session's irreplaceable truth and pays for durability; sidecars are
//    derived documents that a crash may legally tear, because every reader
//    (report_session.py, loadCareerProfile, ...) already treats a corrupt
//    sidecar as absent and degrades gracefully.

#include <cstdio>
#include <string>

namespace mdojo {

inline bool writeSidecarText(const std::string& path, const std::string& text) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool ok = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    std::fclose(file);
    return ok;
}

}  // namespace mdojo

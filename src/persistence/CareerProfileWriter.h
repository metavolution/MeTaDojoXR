#pragma once

// Career profile sidecar -- read/write side for persistence/CareerProfile.h.
// Unlike the three per-run sidecars, this one is *read* as well as written:
// each run's exit path loads the prior career.json (if any), merges this
// run's summaries in, and writes it back. The reader is a small fixed-field
// scanner, not a general JSON parser -- safe because the input is always
// either our own writer's fixed-shape output or absent/foreign/corrupt, and
// every one of those non-matching cases is handled as "start a fresh
// profile", matching the persistence layer's existing safe-fallback
// conventions (e.g. BinarySessionReader's truncated-tail handling).

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "persistence/BoundedFormat.h"
#include "persistence/CareerProfile.h"
#include "persistence/SidecarFile.h"

namespace mdojo {

// The movement-pillar fields are appended to the same v1 document: the reader
// below is absent-tolerant (each field defaults when its key is missing), so an
// old career.json still loads and a new one still round-trips -- the identical
// additive-growth discipline the movement/combat summaries follow. `ok`
// (optional) reports whether the whole document fit, so writeCareerProfile can
// refuse to persist a truncated (corrupt) profile rather than silently clip it.
inline std::string careerProfileJson(const CareerProfile& p, bool* ok = nullptr) {
    char buf[640];  // headroom past the grown ~430-char document
    const bool fit = formatInto(buf, sizeof(buf),
        "{\n"
        "  \"schema\": \"mdojoxr.career.v1\",\n"
        "  \"sessionsPlayed\": %u,\n"
        "  \"totalPlaySeconds\": %.3f,\n"
        "  \"totalDeflectionsEver\": %u,\n"
        "  \"totalDronesDestroyedEver\": %u,\n"
        "  \"totalOffHandBlocksEver\": %u,\n"
        "  \"bestComboEver\": %u,\n"
        "  \"totalPromptsEver\": %u,\n"
        "  \"bestReachCoverage01\": %.3f,\n"
        "  \"bestHandSymmetry01\": %.3f,\n"
        "  \"bestFlowSmoothness01\": %.3f,\n"
        "  \"bestSessionStars\": %u,\n"
        "  \"totalHoldsCompleted\": %u,\n"
        "  \"lastFocus\": %u,\n"
        "  \"achievementsEverMask\": %u\n"
        "}\n",
        p.sessionsPlayed, p.totalPlaySeconds, p.totalDeflectionsEver,
        p.totalDronesDestroyed, p.totalOffHandBlocks, p.bestComboEver,
        p.totalPromptsEver,
        static_cast<double>(p.bestReachCoverage01),
        static_cast<double>(p.bestHandSymmetry01),
        static_cast<double>(p.bestFlowSmoothness01),
        static_cast<unsigned>(p.bestSessionStars),
        p.totalHoldsCompleted,
        static_cast<unsigned>(p.lastFocus),
        p.achievementsEverMask);
    if (ok) *ok = fit;
    return std::string(buf);
}

inline bool writeCareerProfile(const std::string& path, const CareerProfile& p) {
    bool fit = true;
    const std::string json = careerProfileJson(p, &fit);
    if (!fit) return false;  // never persist a truncated (corrupt) career profile
    return writeSidecarText(path, json);
}

namespace detail {

// Finds `"key": <value>` and parses the numeric value that follows. Returns
// `fallback` if the key isn't found or the value doesn't parse -- corrupt or
// foreign input degrades to "field absent", never a crash or garbage value.
inline double readNumberField(const std::string& text, const char* key, double fallback) {
    const std::string needle = std::string("\"") + key + "\":";
    const auto pos = text.find(needle);
    if (pos == std::string::npos) return fallback;
    std::istringstream iss(text.substr(pos + needle.size()));
    double value = fallback;
    iss >> value;
    return iss.fail() ? fallback : value;
}

}  // namespace detail

// Loads a career profile from `path`. A missing file, an unreadable file, or
// a file with the wrong/foreign schema all safely yield a fresh
// (default-constructed) profile -- a first-ever run and a corrupted file
// look identical to the caller, both simply "start counting from zero".
inline CareerProfile loadCareerProfile(const std::string& path) {
    CareerProfile out;

    std::ifstream file(path, std::ios::binary);
    if (!file) return out;
    std::ostringstream ss;
    ss << file.rdbuf();
    const std::string text = ss.str();
    if (text.find("\"schema\": \"mdojoxr.career.v1\"") == std::string::npos) return out;

    out.sessionsPlayed       = static_cast<uint32_t>(detail::readNumberField(text, "sessionsPlayed", 0));
    out.totalPlaySeconds     = detail::readNumberField(text, "totalPlaySeconds", 0.0);
    out.totalDeflectionsEver = static_cast<uint32_t>(detail::readNumberField(text, "totalDeflectionsEver", 0));
    out.totalDronesDestroyed = static_cast<uint32_t>(detail::readNumberField(text, "totalDronesDestroyedEver", 0));
    out.totalOffHandBlocks   = static_cast<uint32_t>(detail::readNumberField(text, "totalOffHandBlocksEver", 0));
    out.bestComboEver        = static_cast<uint32_t>(detail::readNumberField(text, "bestComboEver", 0));
    out.totalPromptsEver     = static_cast<uint32_t>(detail::readNumberField(text, "totalPromptsEver", 0));
    // Movement-pillar progression (absent in a v1 file written before these
    // were added -> each safely defaults to 0, i.e. "no best yet").
    out.bestReachCoverage01  = static_cast<float>(detail::readNumberField(text, "bestReachCoverage01", 0.0));
    out.bestHandSymmetry01   = static_cast<float>(detail::readNumberField(text, "bestHandSymmetry01", 0.0));
    out.bestFlowSmoothness01 = static_cast<float>(detail::readNumberField(text, "bestFlowSmoothness01", 0.0));
    out.bestSessionStars     = static_cast<uint8_t>(detail::readNumberField(text, "bestSessionStars", 0));
    out.totalHoldsCompleted  = static_cast<uint32_t>(detail::readNumberField(text, "totalHoldsCompleted", 0));
    out.lastFocus            = static_cast<uint8_t>(detail::readNumberField(text, "lastFocus", 0));
    out.achievementsEverMask = static_cast<uint32_t>(detail::readNumberField(text, "achievementsEverMask", 0));

    return out;
}

}  // namespace mdojo

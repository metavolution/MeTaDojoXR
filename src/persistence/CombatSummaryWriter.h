#pragma once

// Combat summary sidecar — the truth-capture counterpart to the movement report
// (tools/report_session.py). Serialises a SessionSummary to a small JSON
// document (schema mdojoxr.combatSummary.v1) written next to the .mdojoxr
// recording, or to the session dir when not recording, so a run's combat
// outcome survives into report/review without re-simulating.
//
// Hand-rolled JSON on purpose: mDojoXR carries no JSON dependency and the shape
// is fixed and tiny. The mode/stage labels are authored constants (no quotes or
// backslashes), so no escaping is required. Header-only + Vulkan-free so tests
// can validate the document headless.

#include <cstdio>
#include <string>

#include "gameplay/GameSystem.h"
#include "persistence/BoundedFormat.h"
#include "persistence/SidecarFile.h"

namespace mdojo {

// `ok` (optional) reports whether the whole document fit `buf`; the returned
// string is the (snprintf-truncated) buffer content regardless, so existing
// content-assertion callers are unchanged while writeCombatSummary can refuse
// to persist a truncated body.
inline std::string combatSummaryJson(const SessionSummary& s, bool* ok = nullptr) {
    char buf[896];
    const bool fit = formatInto(buf, sizeof(buf),
        "{\n"
        "  \"schema\": \"mdojoxr.combatSummary.v1\",\n"
        "  \"mode\": \"%s\",\n"
        "  \"stage\": \"%s\",\n"
        "  \"frames\": %u,\n"
        "  \"durationSeconds\": %.3f,\n"
        "  \"score\": %u,\n"
        "  \"deflections\": %u,\n"
        "  \"dronesDestroyed\": %u,\n"
        "  \"hitsTaken\": %u,\n"
        "  \"offHandBlocks\": %u,\n"
        "  \"bestCombo\": %u,\n"
        "  \"hullRemaining\": %.1f,\n"
        "  \"stageSeconds\": %.3f,\n"
        "  \"stagesCleared\": %u,\n"
        "  \"holdsCompleted\": %u,\n"
        "  \"outcome\": \"%s\"\n"
        "}\n",
        s.mode, s.stage, s.frames, s.durationSeconds, s.score, s.deflections,
        s.dronesDestroyed, s.hitsTaken, s.offHandBlocks, s.bestCombo,
        static_cast<double>(s.hullRemaining),
        static_cast<double>(s.stageSeconds), s.stagesCleared, s.holdsCompleted,
        s.defeated ? "defeated" : "active");
    if (ok) *ok = fit;
    return std::string(buf);
}

inline bool writeCombatSummary(const std::string& path, const SessionSummary& s) {
    bool fit = true;
    const std::string json = combatSummaryJson(s, &fit);
    if (!fit) return false;  // never persist a truncated (corrupt) sidecar body
    return writeSidecarText(path, json);
}

}  // namespace mdojo

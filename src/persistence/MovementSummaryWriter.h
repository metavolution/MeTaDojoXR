#pragma once

// Movement summary sidecar — the movement-pillar counterpart to
// CombatSummaryWriter.h. Serialises a MovementSummary (movement/
// MovementCoverage.h) to a small JSON document (schema
// mdojoxr.movementSummary.v1) written next to the .mdojoxr recording, or to
// the session dir when not recording, so a run's live coaching history
// survives into report/review without re-simulating.
//
// Combat truth already had this (CombatSummaryWriter); movement coaching did
// not, even though the vision's Core Goals describe the same
// capture->persist->review loop for both pillars. Same hand-rolled-JSON
// approach on purpose: no JSON dependency, fixed tiny shape, header-only and
// Vulkan-free so tests validate the document headless.

#include <cstdio>
#include <string>

#include "movement/MovementCoverage.h"
#include "persistence/BoundedFormat.h"
#include "persistence/SidecarFile.h"

namespace mdojo {

// `ok` (optional) reports whether the whole document fit `buf`; the string is
// the (snprintf-truncated) buffer content regardless, so existing content-
// assertion callers are unchanged while writeMovementSummary can refuse to
// persist a truncated body.
inline std::string movementSummaryJson(const MovementSummary& s, bool* ok = nullptr) {
    char buf[768];  // sized with headroom past the current ~520-char document
    const bool fit = formatInto(buf, sizeof(buf),
        "{\n"
        "  \"schema\": \"mdojoxr.movementSummary.v1\",\n"
        "  \"frames\": %u,\n"
        "  \"durationSeconds\": %.3f,\n"
        "  \"overheadPrompts\": %u,\n"
        "  \"lowGuardPrompts\": %u,\n"
        "  \"sidewaysPrompts\": %u,\n"
        "  \"offHandPrompts\": %u,\n"
        "  \"promptActiveSeconds\": %.3f,\n"
        "  \"rightHandTravelM\": %.3f,\n"
        "  \"leftHandTravelM\": %.3f,\n"
        "  \"travelAsymmetryIndex\": %.3f,\n"
        "  \"reachEnvelopeCoverage01\": %.3f,\n"
        "  \"reachDeadCellCount\": %u,\n"
        "  \"flowSmoothness01\": %.3f,\n"
        "  \"flowSampleSeconds\": %.3f,\n"
        "  \"stillnessSeconds\": %.3f,\n"
        "  \"peakHandSpeedMps\": %.3f,\n"
        "  \"jerkyPrompts\": %u\n"
        "}\n",
        s.frames, s.durationSeconds, s.overheadPrompts, s.lowGuardPrompts,
        s.sidewaysPrompts, s.offHandPrompts, static_cast<double>(s.promptActiveSeconds),
        static_cast<double>(s.rightHandTravelM), static_cast<double>(s.leftHandTravelM),
        static_cast<double>(s.travelAsymmetryIndex),
        static_cast<double>(s.reachEnvelopeCoverage01), s.reachDeadCellCount,
        static_cast<double>(s.flowSmoothness01), static_cast<double>(s.flowSampleSeconds),
        static_cast<double>(s.stillnessSeconds), static_cast<double>(s.peakHandSpeedMps),
        s.jerkyPrompts);
    if (ok) *ok = fit;
    return std::string(buf);
}

inline bool writeMovementSummary(const std::string& path, const MovementSummary& s) {
    bool fit = true;
    const std::string json = movementSummaryJson(s, &fit);
    if (!fit) return false;  // never persist a truncated (corrupt) sidecar body
    return writeSidecarText(path, json);
}

}  // namespace mdojo

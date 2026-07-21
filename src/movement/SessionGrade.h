#pragma once

// SessionGrade — the capstone synthesis of the movement-truth pillars into one
// actionable verdict.
//
// The vision's serious-game loop exists to "expose movement gaps, asymmetries,
// and underused ranges of motion -> turn those gaps into actionable training
// prompts". Each session already measures three such pillars; this turns them
// into a single answer a player actually wants at the end of a run:
//
//   * reach coverage   — how much of the trainable reach envelope was used
//   * hand symmetry     — how even left/right hand travel was
//   * swing smoothness  — how continuous (non-jerky) the motion was
//
// Each becomes a 0..1 sub-score; their mean is the overall score, quantised to
// a 0..5 star tier; and the single weakest *assessed* pillar is named as the
// focus for next session — the gap, made actionable.
//
// This is DERIVED analytics, not stored truth: it is a pure function of a
// MovementSummary (movement/MovementCoverage.h), so it adds no schema field and
// never distorts persistence (charter §8/§9 one-way flow: analytics -> derived
// -> presentation). A pillar is only assessed when its underlying measure is
// trustworthy — smoothness needs the same >=5 s motion gate the runtime applies
// before it writes a verdict; symmetry needs both hands to have travelled
// enough for the asymmetry index to mean anything. Header-only and dependency-
// light so the runtime end-screen, the review tool, and a contract test all
// read the exact same grade. The thresholds are mirrored in
// tools/report_session.py (session_grade) — keep the two in lockstep.

#include <algorithm>
#include <cstdint>

#include "movement/FlowQuality.h"
#include "movement/MovementCoverage.h"

namespace mdojo {

struct SessionGrade {
    // The weakest assessed pillar — the dimension to train next.
    //
    // PERSISTENCE CONTRACT (append-only): the raw enum value is written to
    // career.json as `lastFocus` (persistence/CareerProfile.h) and mapped back
    // by index in tools/progress_report.py's FOCUS_LABELS. Like AchievementId,
    // it is therefore APPEND-ONLY — only add new members at the end and never
    // reorder or remove one, or old career files (and the Python label table)
    // would silently mismap. Readers must stay tolerant of an out-of-range
    // value (sessionFocusLabel already returns "balanced" for one).
    enum class Focus : uint8_t {
        Balanced,        // every assessed pillar is already strong
        ReachCoverage,   // underused reach envelope
        Symmetry,        // one-sided hand travel
        Smoothness,      // jerky, non-continuous motion
    };

    float   score01           = 0.0f;   // overall, mean of the assessed pillars
    uint8_t stars             = 0;      // 0..5 tier quantised from score01
    Focus   focus             = Focus::Balanced;
    // Per-pillar sub-scores in [0,1]; an unassessed pillar reports -1.
    float   reachScore01      = -1.0f;
    float   symmetryScore01   = -1.0f;
    float   smoothnessScore01 = -1.0f;
    uint8_t assessedPillars   = 0;      // how many pillars backed the score (>=1)
};

// A pillar at or above this counts as "strong" and is not named as a focus.
inline constexpr float kSessionStrongPillar01 = 0.80f;
// Combined two-hand travel below this leaves symmetry unassessed (mirrors
// MovementCoverage's kMinTravelForAsymmetryM: an idle session has no symmetry
// story to tell).
inline constexpr float kSessionMinTravelM = 2.0f;

// One-word focus label, mirrored in tools/report_session.py.
inline const char* sessionFocusLabel(SessionGrade::Focus f) {
    switch (f) {
        case SessionGrade::Focus::Balanced:      return "balanced";
        case SessionGrade::Focus::ReachCoverage: return "reach coverage";
        case SessionGrade::Focus::Symmetry:      return "hand symmetry";
        case SessionGrade::Focus::Smoothness:    return "swing smoothness";
    }
    return "balanced";
}

inline SessionGrade gradeSession(const MovementSummary& s) {
    SessionGrade g;
    const auto clamp01 = [](float x) { return std::clamp(x, 0.0f, 1.0f); };

    // Reach coverage is always assessable (0 when nothing was tracked is itself
    // a fair "no reach shown" score, and reach is the pillar the whole adaptive
    // loop is built around — it anchors the grade).
    g.reachScore01 = clamp01(s.reachEnvelopeCoverage01);
    float sum   = g.reachScore01;
    float worst = g.reachScore01;
    SessionGrade::Focus worstFocus = SessionGrade::Focus::ReachCoverage;
    uint8_t n = 1;

    // Symmetry: only when both hands travelled enough for travelAsymmetryIndex
    // (|R-L|/(R+L), 0 = even) to be meaningful. Higher symmetry -> higher score.
    if ((s.rightHandTravelM + s.leftHandTravelM) >= kSessionMinTravelM) {
        g.symmetryScore01 = clamp01(1.0f - s.travelAsymmetryIndex);
        sum += g.symmetryScore01;
        ++n;
        if (g.symmetryScore01 < worst) {
            worst = g.symmetryScore01;
            worstFocus = SessionGrade::Focus::Symmetry;
        }
    }

    // Smoothness: only past the same motion gate the runtime uses before it
    // trusts a smoothness verdict (FlowQuality::kMinVerdictSeconds).
    if (s.flowSampleSeconds >= FlowQuality::kMinVerdictSeconds) {
        g.smoothnessScore01 = clamp01(s.flowSmoothness01);
        sum += g.smoothnessScore01;
        ++n;
        if (g.smoothnessScore01 < worst) {
            worst = g.smoothnessScore01;
            worstFocus = SessionGrade::Focus::Smoothness;
        }
    }

    g.assessedPillars = n;
    g.score01 = sum / static_cast<float>(n);
    // Focus is the weakest pillar, unless every assessed pillar already clears
    // the "strong" bar (a genuinely balanced, well-rounded session).
    g.focus = (worst >= kSessionStrongPillar01) ? SessionGrade::Focus::Balanced : worstFocus;
    // Stars: 0..5, evenly quantised from the overall score (round-to-nearest).
    g.stars = static_cast<uint8_t>(clamp01(g.score01) * 5.0f + 0.5f);
    if (g.stars > 5) g.stars = 5;
    return g;
}

}  // namespace mdojo

#pragma once

// TrainingFocus — turns the career's carried-over verdict into a concrete,
// session-opening training directive.
//
// The vision's loop ends in "progression persistence". SessionGrade already
// distils each run into a weakest-pillar Focus, and CareerProfile persists it
// as lastFocus -- described there as "the cross-session carry-over that turns a
// per-run verdict into a training thread". Until now that thread was only
// *reported* at startup ("carry-over focus: reach coverage"). This plans it:
// each carried focus becomes
//
//   (a) a fixed-width, HUD-ready title (e.g. "FOCUS: REACH"),
//   (b) a coaching directive the session opens on, and
//   (c) a normalised per-pillar emphasis knob-set a mode can scale its adaptive
//       mechanic by -- the same analytics->rules bias the live reach-warp
//       already applies, now *seeded from the previous session's verdict*.
//
// Pure and deterministic: a function of the CareerProfile alone -- no IO, no
// RNG, no renderer/gameplay dependency (one-way flow: derived analytics ->
// presentation/rules intent). Header-only. The emphasis knobs are the stable
// extension point: a mode opts in when it chooses to (e.g. scaling its
// reach-warp strength by emphasis.reach), so wiring a mode to the carried focus
// never has to reopen this file. At most one knob is ever raised -- the carried
// focus -- so a consumer reads a single scalar without branching.

#include <cstddef>
#include <cstdint>
#include <string>

#include "movement/SessionGrade.h"
#include "persistence/BoundedFormat.h"
#include "persistence/CareerProfile.h"

namespace mdojo {

// Per-pillar training emphasis in [0,1]. 0 = no extra bias (the authored
// default a mode uses with no carry-over); 1 = train this pillar hardest.
struct FocusEmphasis {
    float reach      = 0.0f;
    float symmetry   = 0.0f;
    float smoothness = 0.0f;
};

// Fixed HUD-title capacity -- small enough that the title is always renderable
// and BoundedFormat can prove every literal below fits (charter: no silent
// truncation). Sized to sit inside HudModel's label PODs for a future HUD banner.
inline constexpr std::size_t kFocusTitleCap = 24;

struct FocusPlan {
    SessionGrade::Focus focus = SessionGrade::Focus::Balanced;
    char                title[kFocusTitleCap] = {};  // e.g. "FOCUS: REACH"
    std::string         directive;                   // the session-open coaching line
    FocusEmphasis       emphasis;                    // the mode-tunable bias
    bool                warmUp = false;              // true on a first-ever session
    uint32_t            sessionNumber = 1;           // 1-based; the run about to start
};

// Plan the upcoming session's focus from the persisted career. A zero-session
// profile (first-ever run, or an absent/corrupt career.json -- loadCareerProfile
// yields the same) is a warm-up: no verdict exists yet, so nothing is
// emphasised and the directive invites free movement. Otherwise the carried
// lastFocus selects the directive and raises its one emphasis knob.
inline FocusPlan planTrainingFocus(const CareerProfile& career) {
    FocusPlan plan;
    plan.sessionNumber = career.sessionsPlayed + 1;

    if (career.sessionsPlayed == 0) {
        plan.warmUp = true;
        plan.focus  = SessionGrade::Focus::Balanced;
        (void)formatInto(plan.title, sizeof(plan.title), "FOCUS: WARM-UP");
        plan.directive =
            "first session -- move freely; your training focus will emerge from "
            "how you move";
        return plan;
    }

    // Tolerant of an out-of-range persisted byte: SessionGrade::Focus is
    // append-only, so an older/newer career file must never trip us -- fall back
    // to Balanced, exactly as sessionFocusLabel() does.
    const auto carried = static_cast<SessionGrade::Focus>(career.lastFocus);
    switch (carried) {
        case SessionGrade::Focus::ReachCoverage:
            plan.focus = carried;
            plan.emphasis.reach = 1.0f;
            (void)formatInto(plan.title, sizeof(plan.title), "FOCUS: REACH");
            plan.directive =
                "widen your reach -- the least-trained zones will pull targets "
                "toward them; stretch into the cold corners";
            break;
        case SessionGrade::Focus::Symmetry:
            plan.focus = carried;
            plan.emphasis.symmetry = 1.0f;
            (void)formatInto(plan.title, sizeof(plan.title), "FOCUS: SYMMETRY");
            plan.directive =
                "even out your hands -- bring the off-hand into the work so both "
                "arms share the travel";
            break;
        case SessionGrade::Focus::Smoothness:
            plan.focus = carried;
            plan.emphasis.smoothness = 1.0f;
            (void)formatInto(plan.title, sizeof(plan.title), "FOCUS: SMOOTHNESS");
            plan.directive =
                "smooth your arcs -- one continuous motion per swing; let the "
                "saber draw the line without jerks";
            break;
        case SessionGrade::Focus::Balanced:
        default:
            plan.focus = SessionGrade::Focus::Balanced;
            (void)formatInto(plan.title, sizeof(plan.title), "FOCUS: FLOW");
            plan.directive =
                "well-rounded -- no single gap stands out; keep every pillar "
                "sharp and chase a cleaner grade";
            break;
    }
    return plan;
}

}  // namespace mdojo

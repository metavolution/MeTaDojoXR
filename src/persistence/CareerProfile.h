#pragma once

// Career profile — a small, cross-session progression aggregate. Distinct
// from the three per-run sidecars (CombatSummaryWriter.h / MovementSummaryWriter.h /
// AchievementsWriter.h): those each capture *this run*; this captures *every
// run*, closing the vision's core loop's last named beat literally --
// "...presentation and feedback -> session report, replay, and progression
// persistence" -- with an artifact that actually accumulates across sessions
// instead of resetting each run.
//
// Pure data + pure merge function here (testable headless, no file IO);
// CareerProfileWriter.h owns the JSON read/write side, the same split as
// SessionAchievements.h / AchievementsWriter.h.

#include <cstddef>
#include <cstdint>

#include "gameplay/GameSystem.h"
#include "movement/MovementCoverage.h"
#include "movement/SessionGrade.h"
#include "persistence/SessionAchievements.h"

namespace mdojo {

struct CareerProfile {
    uint32_t sessionsPlayed       = 0;
    double   totalPlaySeconds     = 0.0;
    uint32_t totalDeflectionsEver = 0;
    uint32_t totalDronesDestroyed = 0;
    uint32_t totalOffHandBlocks   = 0;
    uint32_t bestComboEver        = 0;
    uint32_t totalPromptsEver     = 0;  // movement nudges across every session (lower is better over time)
    // Movement / wellness progression -- the ranges of motion the whole project
    // exists to grow, now accumulated across a career the same way combat bests
    // are (vision: "expose ... underused ranges of motion" over time). Each best
    // is the highest that pillar's SessionGrade sub-score has ever reached; a
    // pillar an idle run could not assess never lowers a hard-won best (see the
    // merge). totalHoldsCompleted mirrors the combat totals for the wellness
    // pillar's own progression metric.
    float    bestReachCoverage01  = 0.0f;   // best reach-envelope coverage ever
    float    bestHandSymmetry01   = 0.0f;   // best (1 - travel asymmetry) ever
    float    bestFlowSmoothness01 = 0.0f;   // best gated swing smoothness ever
    uint8_t  bestSessionStars     = 0;      // best SessionGrade star tier ever (0..5)
    uint32_t totalHoldsCompleted  = 0;      // wellness stillness holds accumulated
    // The most recent session's weakest pillar (SessionGrade::Focus as uint8;
    // 0 = Balanced). Persisted so the NEXT run can open focused on it — the
    // cross-session carry-over that turns a per-run verdict into a training
    // thread. Untouched by replay runs (they never merge).
    uint8_t  lastFocus            = 0;
    // Bitmask over AchievementId -- "ever unlocked" across a career, distinct
    // from a single run's AchievementSet (which only knows about this run).
    uint32_t achievementsEverMask = 0;
};

inline uint32_t achievementBit(AchievementId id) {
    // See AchievementId's append-only contract (SessionAchievements.h) --
    // this reinterprets the enum's raw value as a bit position, so it must
    // never exceed the 32-bit mask width below. Update the reference id
    // below to whichever is newest whenever AchievementId gains an entry.
    static_assert(static_cast<uint8_t>(AchievementId::Guardian) < 32,
                  "AchievementId has grown past 32 entries; achievementsEverMask "
                  "(uint32_t) can no longer represent one bit per id");
    return 1u << static_cast<uint8_t>(id);
}

struct CareerMergeResult {
    CareerProfile profile;
    bool          newBestCombo = false;  // this run set a new career-best combo
    bool          newBestGrade = false;  // this run set a new career-best star tier
    // Achievement bits earned for the first time in a whole career by this
    // run (this run's bits minus everything already in the prior mask).
    // Result-only, like newBestCombo: never persisted, so career.json's
    // schema is untouched.
    uint32_t      firstUnlockedMask = 0;
};

// Pure, deterministic: folds one run's summaries into a prior career profile.
// Never mutates its inputs -- the caller decides where `prior` came from (a
// freshly-loaded file, or a default-constructed CareerProfile on a first
// run / after a corrupt file, both of which look identical to this
// function).
inline CareerMergeResult mergeSessionIntoCareer(const CareerProfile& prior,
                                                const SessionSummary& combat,
                                                const MovementSummary& movement,
                                                const AchievementSet& unlockedThisRun) {
    CareerMergeResult result;
    CareerProfile& out = result.profile;

    out.sessionsPlayed       = prior.sessionsPlayed + 1;
    out.totalPlaySeconds     = prior.totalPlaySeconds + combat.durationSeconds;
    out.totalDeflectionsEver = prior.totalDeflectionsEver + combat.deflections;
    out.totalDronesDestroyed = prior.totalDronesDestroyed + combat.dronesDestroyed;
    out.totalOffHandBlocks   = prior.totalOffHandBlocks + combat.offHandBlocks;
    out.totalPromptsEver     = prior.totalPromptsEver +
        movement.overheadPrompts + movement.lowGuardPrompts +
        movement.sidewaysPrompts + movement.offHandPrompts;

    out.bestComboEver = prior.bestComboEver;
    if (combat.bestCombo > prior.bestComboEver) {
        out.bestComboEver = combat.bestCombo;
        result.newBestCombo = true;
    }

    out.totalHoldsCompleted = prior.totalHoldsCompleted + combat.holdsCompleted;

    // Movement pillars: grade this run through the one shared scorer
    // (movement/SessionGrade.h) so career bests use the exact same thresholds
    // as the live grade and the report tool. Carry each prior best forward,
    // then raise only a pillar this run actually ASSESSED -- an unassessed
    // pillar reports a negative sub-score (< any stored best), so a static or
    // too-short session is fault-tolerantly skipped and can never deflate a
    // hard-won best.
    const SessionGrade grade = gradeSession(movement);
    out.bestReachCoverage01  = prior.bestReachCoverage01;
    out.bestHandSymmetry01   = prior.bestHandSymmetry01;
    out.bestFlowSmoothness01 = prior.bestFlowSmoothness01;
    if (grade.reachScore01      > out.bestReachCoverage01)  out.bestReachCoverage01  = grade.reachScore01;
    if (grade.symmetryScore01   > out.bestHandSymmetry01)   out.bestHandSymmetry01   = grade.symmetryScore01;
    if (grade.smoothnessScore01 > out.bestFlowSmoothness01) out.bestFlowSmoothness01 = grade.smoothnessScore01;

    out.bestSessionStars = prior.bestSessionStars;
    if (grade.stars > prior.bestSessionStars) {
        out.bestSessionStars = grade.stars;
        result.newBestGrade  = true;
    }

    // Carry this run's weakest pillar forward as next session's focus.
    out.lastFocus = static_cast<uint8_t>(grade.focus);

    out.achievementsEverMask = prior.achievementsEverMask;
    for (std::size_t i = 0; i < unlockedThisRun.count; ++i) {
        out.achievementsEverMask |= achievementBit(unlockedThisRun.ids[i]);
    }
    result.firstUnlockedMask = out.achievementsEverMask & ~prior.achievementsEverMask;

    return result;
}

}  // namespace mdojo

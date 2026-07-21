#pragma once

// End-of-run persistence: turn one finished session into its four JSON
// sidecars. This is the vision's "session report ... and progression
// persistence" step, extracted from DojoApp so the app loop ends with a
// single, named call instead of sixty lines of path/stamp/write plumbing.
//
// The four sidecars, and why each exists:
//   combat_last.json       raw combat truth   (SessionSummary, per-run)
//   movement_last.json     raw movement truth (MovementSummary, per-run)
//   achievements_last.json derived analytics  (AchievementSet, per-run)
//   career.json            rolling aggregate  (CareerProfile, cross-run)
//
// EDUCATIONAL NOTE — three persistence shapes live here, deliberately kept
// distinct rather than forced through one generic writer:
//   1. *Raw* summaries are stamped (frames/duration) then written: only the
//      app loop knows wall-clock and frame count, so stamping happens at
//      this boundary, never inside the gameplay system that produced the
//      struct (one-way data flow: gameplay truth never learns about time
//      bookkeeping).
//   2. The *derived* achievement set is written as-is: it was accumulated
//      live during the run (see gameplay/AchievementTracker.h for why
//      exit-time re-evaluation would drop non-monotonic achievements).
//   3. The *career* profile is the one sidecar that is READ before it is
//      written — load prior, merge this session in, write back. It is
//      keyed to the session directory (not the recording), so progression
//      persists even for hardware-less desktop-preview runs.
//
// Header-only and Vulkan-free, like the writers it composes, so the whole
// outcome path is testable headless (tests/session_outcome_contract.cpp).

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

#include "gameplay/GameSystem.h"
#include "movement/MovementCoverage.h"
#include "persistence/AchievementsWriter.h"
#include "persistence/CareerProfile.h"
#include "persistence/CareerProfileWriter.h"
#include "persistence/CombatSummaryWriter.h"
#include "persistence/MovementSummaryWriter.h"
#include "persistence/SessionAchievements.h"

namespace mdojo {

// Where a session-outcome sidecar lands: beside the recording when one
// exists (`<recording>.<suffix>`), or a rolling `<sessionDir>/<lastName>`
// otherwise — the one place that owns this convention, so the runtime side
// (here) and the read side (tools/report_session.py's *_sidecar_path) can
// never drift apart silently.
inline std::string sessionSidecarPath(const std::string& recordingPath,
                                      const std::string& sessionDir,
                                      const char* lastName, const char* suffix) {
    return recordingPath.empty() ? (sessionDir + "/" + lastName) : (recordingPath + suffix);
}

// Write one sidecar: create its parent directory, run the actual JSON
// encoder, and report success/failure the same way for all of them — a
// small universal component so a new summary type reuses this instead of
// copy-pasting the announce/fail logging again.
template <typename WriteFn>
bool writeSessionSidecar(const std::string& path, const char* kind, WriteFn&& write) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    if (write(path)) {
        std::printf("[mdojoxr] %s summary -> %s\n", kind, path.c_str());
        return true;
    }
    std::fprintf(stderr, "[mdojoxr] %s summary write failed: %s\n", kind, path.c_str());
    return false;
}

// Everything writeSessionOutcome needs from the finished run, gathered by
// the caller (DojoApp) at the moment the frame loop exits. Summaries are
// taken by value because this function stamps them (see note above) —
// callers keep their own copies untouched.
struct SessionOutcomeInput {
    SessionSummary  combat;
    MovementSummary movement;
    AchievementSet  achievements;   // the live-accumulated set, not a re-evaluation
    std::string     recordingPath;  // empty when this run made no .mdojoxr
    std::string     sessionDir;
    uint32_t        frames = 0;
    double          durationSeconds = 0.0;
    bool            replayRun = false;  // replay is read-only: never merge into career.json
};

struct SessionOutcomeResult {
    CareerMergeResult career;   // merged profile + "new personal best?" flags
    bool allWritesSucceeded = true;
};

// The app owns process lifetime, while this persistence boundary owns the
// durable-result truth. Keep the mapping explicit and pure so the app can
// finish every orderly shutdown step, then accurately report an incomplete
// session artifact to scripts and callers.
inline int sessionOutcomeExitCode(const SessionOutcomeResult& outcome) {
    return outcome.allWritesSucceeded ? 0 : 1;
}

// The single end-of-run persistence step. Fault-tolerant by design: a
// failed write is logged and reflected in allWritesSucceeded, but never
// aborts the remaining sidecars — losing the career update because the
// combat write failed would compound the damage.
inline SessionOutcomeResult writeSessionOutcome(SessionOutcomeInput in) {
    SessionOutcomeResult out{};
    bool& ok = out.allWritesSucceeded;

    // 1. Raw summaries: stamp with the loop's frame/time truth, then write.
    in.combat.frames            = in.frames;
    in.combat.durationSeconds   = in.durationSeconds;
    in.movement.frames          = in.frames;
    in.movement.durationSeconds = in.durationSeconds;

    ok &= writeSessionSidecar(
        sessionSidecarPath(in.recordingPath, in.sessionDir, "combat_last.json", ".combat.json"),
        "combat", [&](const std::string& p) { return writeCombatSummary(p, in.combat); });
    ok &= writeSessionSidecar(
        sessionSidecarPath(in.recordingPath, in.sessionDir, "movement_last.json", ".movement.json"),
        "movement", [&](const std::string& p) { return writeMovementSummary(p, in.movement); });

    // 2. Derived: persist the accumulated live set as-is.
    ok &= writeSessionSidecar(
        sessionSidecarPath(in.recordingPath, in.sessionDir,
                           "achievements_last.json", ".achievements.json"),
        "achievements",
        [&](const std::string& p) { return writeAchievements(p, in.achievements); });

    // 3. Rolling aggregate: read-merge-write against the session directory.
    // Replay runs re-derive gameplay from recorded truth, they are not new
    // play: merging one would inflate the career on every re-watch. Load the
    // prior profile anyway so the exit summary stays truthful, but skip both
    // the merge and the write (no personal-best flags can fire).
    const std::string careerPath = in.sessionDir + "/career.json";
    const CareerProfile prior = loadCareerProfile(careerPath);
    if (in.replayRun) {
        out.career.profile = prior;
        return out;
    }
    out.career = mergeSessionIntoCareer(prior, in.combat, in.movement, in.achievements);
    ok &= writeSessionSidecar(careerPath, "career",
        [&](const std::string& p) { return writeCareerProfile(p, out.career.profile); });

    return out;
}

}  // namespace mdojo

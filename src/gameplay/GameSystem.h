#pragma once

// GameSystem — the thin seam the app loop and render bridge talk to, so
// DojoApp::run() no longer knows which mode it is driving. Three implementations:
//   BasicGameSystem     (= SimpleDojoMode)   — free-play target + marksman drones
//   MeTaImmOrTaLSystem                        — campaign of combat levels
//   FlowGuideMode                             — non-combat movement-wellness flow
// All three expose the same read model: a CombatArena to draw (empty for
// FlowGuideMode — see gameplay/wellness/FlowGuideMode.h), the saber segment,
// an optional practice Target, and a HudModel for the overlay.
//
// gameplay-layer only. The concrete factory (makeGameSystem, which chooses a
// system from AppOptions) lives in GameSystemFactory.h to avoid this header
// depending on the app layer.

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "gameplay/ComboMeter.h"
#include "gameplay/Saber.h"
#include "gameplay/SaberController.h"
#include "gameplay/Target.h"
#include "gameplay/combat/CombatArena.h"
#include "movement/MovementCoverage.h"
#include "tracking/BodyPosture.h"
#include "tracking/TrackingFrame.h"

namespace mdojo {

// Presentation-facing snapshot of a system's session state. Pure data so the
// HUD builder stays headless and both systems can populate it uniformly.
struct HudModel {
    float    health     = 0.0f;
    float    maxHealth  = 100.0f;
    float    energy     = 0.0f;
    float    maxEnergy  = 100.0f;
    uint32_t score      = 0;
    uint32_t combo      = 0;
    uint32_t bestCombo  = 0;
    uint32_t deflections = 0;
    uint32_t hitsTaken   = 0;
    uint32_t offHandBlocks = 0;  // bolts stopped by a raised off-hand guard
    float    playerHitFlash01 = 0.0f;
    // Optional top-of-screen banner, e.g. "LEVEL 1  MARKSMAN" or "SURVIVAL".
    // Empty for the basic free-play mode. Fixed capacity keeps HudModel a POD.
    char     levelLabel[32] = {};
    // Optional live coaching cue from MovementCoverage (movement/
    // MovementCoverage.h), e.g. "TRY: SWING OVERHEAD". Empty when no region
    // of the reach envelope has gone unused long enough to nudge.
    char     movementPrompt[32] = {};
};

// End-of-run combat outcome — the truth-capture counterpart to the movement
// report (tools/report_session.py). Persisted as JSON at exit so a session's
// combat result survives into report/review without re-simulating. `frames`
// and `durationSeconds` are filled by the app loop; the rest by the system.
struct SessionSummary {
    char     mode[16]        = {};   // "basic" | "immortal"
    char     stage[32]       = {};   // level label, or "free-play"
    uint32_t frames          = 0;
    double   durationSeconds = 0.0;
    uint32_t score           = 0;
    uint32_t deflections     = 0;
    uint32_t dronesDestroyed = 0;
    uint32_t hitsTaken       = 0;
    uint32_t offHandBlocks   = 0;   // bolts stopped by a raised off-hand guard
    uint32_t bestCombo       = 0;
    float    hullRemaining   = 0.0f;
    bool     defeated        = false;  // hull reached zero
    // Progression depth (0 for endless free-play). stageSeconds is time spent in
    // the current/terminal stage — for a survival defeat, how long you lasted;
    // stagesCleared counts purist levels beaten this run (0..2).
    float    stageSeconds    = 0.0f;
    uint32_t stagesCleared   = 0;
    // Wellness-pillar progression (FlowGuideMode): deliberate stillness
    // holds honoured this run. Stays 0 in combat modes — additive, same
    // absent-tolerant reader contract as every summary growth before it.
    uint32_t holdsCompleted  = 0;
};

// ── Shared helpers for combat-arena-driven systems ───────────────────────
//
// SimpleDojoMode and MeTaImmOrTaLSystem are the arena's two real consumers
// (the same "generalize once genuinely shared, not speculatively" rule
// CombatArena.h itself follows) and independently converged on the same
// tracking→input, arena→HUD, and arena→summary shapes. Factored here, the
// seam header both already include, rather than a new file — one small
// vocabulary shared by both, not a third abstraction layer.

// Assemble one frame's CombatArena::Input from recorder truth + the caller's
// own SaberController reads. Both real consumers (SimpleDojoMode::update(),
// MeTaImmOrTaLSystem::update()) built this same six-field block by hand and
// had independently converged on identical code -- exactly the kind of
// silent-copy-paste risk that let one consumer's off-hand-guard wiring go
// completely untested until an explicit audit caught it (see
// docu/work-tmp/session-recheck-2026-07-08-offhand-guard-integration-audit.md).
// One shared assembler removes that divergence risk for every future
// combat-arena-driven mode, not just the two that exist today.
//
// Deliberately does NOT also call applyOffHandGuard() below -- that stays an
// explicit, separate line at each call site. Folding both into one call
// would hide the two-step order (build input, then arm the guard) the
// charter's "no clever abstractions that hide lifetime/order rules" warns
// against, for a two-line savings that isn't worth the opacity.
inline CombatArena::Input buildCombatInput(const SaberSegment& saber, bool saberValid,
                                           float deflectRadius, const TrackingFrame& tracking,
                                           double appTime, float dt) {
    CombatArena::Input in;
    in.head          = posePosition(tracking.headsetPose);
    in.saber         = saber;
    in.saberValid    = saberValid;
    in.deflectRadius = deflectRadius;
    in.appTime       = appTime;
    in.dt            = dt;
    return in;
}

// One physical off-hand-engagement gesture shared by combat and wellness:
// raise the tracked left controller into the same band MovementCoverage uses
// for its OffHandPassive coaching nudge. Both poses must be tracked: a missing
// controller or head simply reports "not engaged"; it never manufactures a
// relative posture from absent tracking.
inline bool offHandEngaged(const TrackingFrame& tracking) {
    return BodyPosture::offHandGuardRaised(tracking);
}

// Combat adapter for that shared gesture. The arena still owns collision and
// block truth; this function only maps tracked body state onto its input.
inline void applyOffHandGuard(CombatArena::Input& in, const TrackingFrame& tracking) {
    if (!tracking.leftControllerTracked) return;
    in.offHandGuardPosition = posePosition(tracking.leftControllerPose);
    in.offHandGuardActive = offHandEngaged(tracking);
}

// Populate every HudModel field a combat-arena-driven system reads straight
// off the arena (deflections, hitsTaken, offHandBlocks) plus its own
// hull/energy/score/combo state. Callers still own anything arena-independent:
// `levelLabel` (empty for free-play) and any mode-specific tuning of
// `playerHitFlash01`/`prompt`.
inline HudModel makeCombatHud(float health, float maxHealth, float energy, float maxEnergy,
                              uint32_t score, uint32_t combo, uint32_t bestCombo,
                              const CombatArena& arena, float playerHitFlash01,
                              MovementPromptId prompt) {
    HudModel h;
    h.health           = health;
    h.maxHealth        = maxHealth;
    h.energy           = energy;
    h.maxEnergy        = maxEnergy;
    h.score            = score;
    h.combo            = combo;
    h.bestCombo        = bestCombo;
    h.deflections      = arena.deflections();
    h.hitsTaken        = arena.hitsTaken();
    h.offHandBlocks    = arena.offHandBlocks();
    h.playerHitFlash01 = playerHitFlash01;
    std::snprintf(h.movementPrompt, sizeof(h.movementPrompt), "%s", movementPromptText(prompt));
    return h;  // levelLabel is left empty for the caller to fill or skip.
}

// Same idea for the end-of-run SessionSummary: every field a combat-arena-
// driven system reads straight off the arena, plus its own mode/stage labels,
// score, and hull. Callers still own the fields only their own policy can
// know: `defeated`, `stageSeconds`, `stagesCleared`.
inline SessionSummary makeCombatSummary(const char* mode, const char* stage, uint32_t score,
                                        const CombatArena& arena, uint32_t bestCombo,
                                        float hullRemaining) {
    SessionSummary s;
    std::snprintf(s.mode, sizeof(s.mode), "%s", mode);
    std::snprintf(s.stage, sizeof(s.stage), "%s", stage);
    s.score           = score;
    s.deflections     = arena.deflections();
    s.dronesDestroyed = arena.kills();
    s.hitsTaken       = arena.hitsTaken();
    s.offHandBlocks   = arena.offHandBlocks();
    s.bestCombo       = bestCombo;
    s.hullRemaining   = hullRemaining;
    return s;
}

// Cross-session adaptive tuning handed to a mode at construction (the factory
// sets it from the carried career focus — see training/TrainingFocus.h, wired
// at the composition root in DojoApp::run()). Each field is a per-pillar
// emphasis in [0,1]: 0 = neutral (no carry-over → the authored behaviour, so a
// first-ever run and every headless test default here), up to 1 = train this
// pillar hardest. A mode scales its OWN adaptive mechanic by (1 + gain *
// emphasis) — e.g. the reach-warp leans harder toward cold zones when the last
// session's weakest pillar was reach. Dependency-free POD, so gameplay/ stays
// free of any persistence/training include (one-way flow: the composition root
// translates the training-layer FocusEmphasis into this gameplay-layer value).
struct SessionTuning {
    float reachEmphasis      = 0.0f;
    float symmetryEmphasis   = 0.0f;
    float smoothnessEmphasis = 0.0f;
};

// Rules-side reward for the already-verified off-hand guard event. The arena
// remains the authority on whether a block happened; a combat mode merely
// turns that event into a small, focus-specific incentive. At neutral tuning
// this is exactly zero, preserving the authored score path. Fractional future
// emphasis values interpolate deterministically, while the clamp prevents a
// malformed configuration from turning one block into an unbounded reward.
inline uint32_t symmetryFocusBlockBonus(int offHandBlocks, float symmetryEmphasis) {
    if (offHandBlocks <= 0) return 0;
    constexpr float kMaxBonusPerBlock = 1.0f;
    const float emphasis = std::clamp(symmetryEmphasis, 0.0f, 1.0f);
    return static_cast<uint32_t>(
        static_cast<float>(offHandBlocks) * kMaxBonusPerBlock * emphasis + 0.5f);
}

// The base owns the substrate every mode was independently carrying: the
// saber (body), the combat arena (world), the combo meter (feedback), and
// the movement analytics (truth). All three concrete modes had converged on
// identical members, identical accessor overrides, and the identical
// per-frame update preamble — the same two-real-consumers rule that earned
// buildCombatInput() its place above, now applied to the class shape itself.
//
// EDUCATIONAL — the frame contract, in one paragraph: update() is a
// template method with a FIXED order — body first (the saber follows the
// grip pose), meters, then analytics, then the mode's own rules via tick().
// Analytics-before-rules is what keeps the one-way flow honest (a mode that
// reads m_movement during tick() always sees this frame's truth), and
// hoisting the preamble here means a future mode CANNOT forget to feed the
// analytics or the saber — it only writes tick(), and the substrate comes
// with the seam. Every substrate step is a pure function of (dt, tracking),
// so this ordering is also replay-deterministic by construction.
class GameSystem {
public:
    virtual ~GameSystem() = default;

    // Advance one frame from recorder truth. appTime is wall-clock seconds,
    // dt the simulated step, tracking the read-only pose/input frame.
    // Non-virtual on purpose (see the frame contract above); modes implement
    // tick() below.
    void update(double appTime, float dt, const TrackingFrame& tracking) {
        m_saber.update(dt, tracking);      // body: blade follows the grip
        m_flow.tick(dt);                   // feedback: combo decay
        m_movement.update(dt, tracking);   // analytics: regions/reach/flow/travel
        tick(appTime, dt, tracking);       // rules: the mode's own policy
    }

    // Read model for the render bridge. The substrate halves are answered
    // here once — a mode only overrides what is genuinely its own policy.
    const CombatArena&  arena() const { return m_arena; }
    const SaberSegment& saber() const { return m_saber.segment(); }
    bool                saberValid() const { return m_saber.valid(); }
    // Free-play practice target, or nullptr for systems that have none.
    // Named to avoid colliding with SimpleDojoMode's concrete `target()`
    // (which returns a reference the contract tests dereference directly).
    virtual const Target*       practiceTarget() const = 0;
    // Hit-flash animation for the practice target (0 when idle or absent).
    virtual float               targetFlash01() const { return 0.0f; }

    // Overlay snapshot.
    virtual HudModel hud() const = 0;

    // End-of-run combat outcome (frames/duration filled in by the app loop).
    virtual SessionSummary summary() const = 0;

    // End-of-run movement-coaching outcome (frames/duration filled in by the
    // app loop, matching summary()'s convention) — the movement-pillar
    // counterpart, so coaching history survives a run the same way combat
    // truth does. Non-virtual: the base owns the analytics, so this answer
    // can never diverge between modes.
    MovementSummary movementSummary() const { return m_movement.summary(); }

    // True once the run has reached a terminal state (e.g. survival hull loss),
    // letting the app loop end the session cleanly. Endless modes return false.
    virtual bool runComplete() const { return false; }

    // Seed this run's cross-session adaptive bias (see SessionTuning). Called
    // once by makeGameSystem() right after construction; left neutral when there
    // is no carry-over, so the authored/default path is completely unchanged.
    void setSessionTuning(const SessionTuning& tuning) {
        // The composition root supplies [0,1] emphasis today, but this public
        // seam is also used by contracts and future mode hosts. Normalising at
        // the ownership boundary keeps every consumer bounded without each
        // rule re-implementing defensive configuration handling.
        m_tuning.reachEmphasis = std::clamp(tuning.reachEmphasis, 0.0f, 1.0f);
        m_tuning.symmetryEmphasis = std::clamp(tuning.symmetryEmphasis, 0.0f, 1.0f);
        m_tuning.smoothnessEmphasis = std::clamp(tuning.smoothnessEmphasis, 0.0f, 1.0f);
    }

protected:
    // Read the carried adaptive bias — modes consult this when scaling their
    // own adaptive mechanic (e.g. SimpleDojoMode's reach-warp strength).
    const SessionTuning& tuning() const { return m_tuning; }

    // The mode's own per-frame rules, called after the substrate has
    // advanced (see update() above). Everything a mode needs is either a
    // parameter or a protected member below.
    virtual void tick(double appTime, float dt, const TrackingFrame& tracking) = 0;

    SaberController  m_saber;     // blade + energy, derived from the grip pose
    CombatArena      m_arena;     // drone/bolt substrate (stays empty for wellness)
    ComboMeter       m_flow;      // flow/combo streak feedback
    MovementCoverage m_movement;  // derived analytics over recorder truth
    SessionTuning    m_tuning;    // cross-session adaptive bias (neutral by default)
};

}  // namespace mdojo

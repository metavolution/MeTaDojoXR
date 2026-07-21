#pragma once

// FlowGuideMode — a movement-wellness "flow" session: the project vision's
// yoga/qi-gong/posture/meditation pillar (docu/project-vision.txt, Project
// Identity), which until now existed only as MovementCoverage's passive
// coaching nudges layered under combat. This is the first *active* wellness
// GameSystem: no drones, no damage, no failure state — the player
// deliberately guides the saber tip through a calm, repeating breath-paced
// sequence of reach stations (centre -> overhead -> centre -> low guard ->
// centre -> wide left -> centre -> wide right -> repeat), each one keyed to
// the exact reach-envelope bands MovementCoverage already watches passively,
// so the two systems describe the same regions from two angles (guided vs.
// passive) instead of inventing a second vocabulary.
//
// Deliberately reuses existing universal components rather than adding new
// render/gameplay surface:
//   - Target + its existing hit-flash render path double as the "next
//     station" marker (DojoGameplayDraw::drawGameplayTarget already knows
//     how to draw one — zero new render code).
//   - CombatArena is kept (empty, no drones ever added) purely to satisfy the
//     GameSystem::arena() read model every system exposes; updating it is a
//     no-op pass over zero entities.
//   - SaberController still derives the blade so players keep the same
//     saber-in-hand feel; the blade *tip* is what touches a station.
//   - ComboMeter becomes the "flow streak": station touches extend it, and a
//     slow, hesitant pace naturally lets the chain lapse — the meter reads as
//     continuity of motion, not a penalty.
//   - MovementCoverage keeps running unmodified underneath — and this mode is
//     the consumer FlowQuality's live accessor was built for: measured swing
//     smoothness paces the session (see kJerkySettleSeconds below). Analytics
//     suggests, this mode decides; FlowQuality itself is never written to.
//
// gameplay-layer only (glm + the shared components). Deterministic: given the
// same tracking, the same station index / cycle count reproduce (no RNG, no
// wall clock), so a replay reproduces the same session.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <glm/glm.hpp>

#include "gameplay/ComboMeter.h"
#include "gameplay/GameSystem.h"
#include "gameplay/SaberController.h"
#include "gameplay/Saber.h"
#include "gameplay/Target.h"
#include "gameplay/combat/CombatArena.h"
#include "movement/FlowQuality.h"
#include "movement/HandStep.h"
#include "movement/MovementCoverage.h"
#include "tracking/TrackingFrame.h"

namespace mdojo {

enum class FlowStation : uint8_t {
    Centre,
    Overhead,
    Low,
    WideLeft,
    WideRight,
};

class FlowGuideMode : public GameSystem {
public:
    static constexpr float kBladeRadius  = SaberController::kBladeRadius;
    static constexpr float kMaxHealth    = 100.0f;
    static constexpr float kMaxEnergy    = SaberController::kMaxEnergy;
    static constexpr float kFlashSeconds = 0.25f;
    // Station touch radius: gentler than the combat practice target (0.12 m)
    // — this mode never punishes an imprecise reach.
    static constexpr float kStationRadius = 0.16f;
    // Breath-pause pacing — the wellness rules leg over measured flow. When
    // the session's smoothness average (past FlowQuality's honesty gate,
    // kMinVerdictSeconds) sits below the same threshold the coaching layer
    // uses (MovementCoverage::kJerkySmoothnessThreshold), each station touch
    // inserts one deliberate pause of this length before the next touch can
    // register: jerky movers are paced down toward slow continuous arcs.
    // Smooth movers flow through unthrottled, and below the verdict gate the
    // mode behaves exactly as it did before this pacing existed — an early
    // session is never throttled on a verdict-from-nothing.
    static constexpr float kJerkySettleSeconds = 2.0f;
    // Stillness hold — the meditation/posture leg of the wellness pillar,
    // the counterpart to the reach cycle's motion: after every completed
    // breath cycle the guide asks for one deliberate hold — saber tip
    // resting at the Centre station, hand quiet — before the next cycle
    // begins. "Quiet" is FlowQuality's own kStillSpeedMps, so a hold the
    // guide accepts is exactly what the analytics score as stillness.
    // Breaking the hold (moving, or drifting off the station) restarts it —
    // that IS the exercise — but a tracking dropout only pauses it, and a
    // teleport-sized step re-anchors without judgement (a glitch is not the
    // player fidgeting): the shared HandStepTracker guards supply exactly
    // that pause-don't-penalise behavior.
    static constexpr float kHoldSeconds = 3.0f;

    // ── Cross-session focus response (gameplay/GameSystem.h SessionTuning) ────
    // The wellness session is the vision's designated movement trainer, so it
    // leans its OWN gentle mechanics toward the pillar the last session graded
    // weakest — never adding a failure state, only shaping emphasis:
    //   * reach      → ask for a fuller stretch into the extremity stations (a
    //                  slightly tighter touch radius on the non-Centre marks);
    //   * smoothness → open the session ALREADY breath-paced for deliberate
    //                  arcs, and lengthen each breath (the same settle mechanic
    //                  as kJerkySettleSeconds, seeded proactively rather than
    //                  only reacting to a live jerky verdict).
    //   * symmetry   → extremity stations become a gentle two-hand posture:
    //                  the tracked off-hand joins the existing engagement band
    //                  before a touch completes. Centre remains a rest point.
    // Every gain multiplies an emphasis that defaults to 0, so a neutral
    // session — the norm — behaves exactly as before.
    static constexpr float kReachRadiusTighten    = 0.35f;  // extremity shrink at full reach focus
    static constexpr float kMinStationRadius       = 0.10f;  // never tighter than this (still generous)
    static constexpr float kProactiveSettleSeconds = 0.8f;   // baseline breath opened by a smoothness focus
    static constexpr float kSettleEmphasisGain     = 0.5f;   // extra reactive-breath length at full focus
    static constexpr float kSymmetrySupportThreshold = 0.5f; // fractional tuning below this stays non-gating

    // Head-relative offsets for each station, chosen to land past
    // MovementCoverage's own reach-envelope thresholds (kOverheadBandM,
    // kLowBandM, kWideLateralM) so completing a station is, by construction,
    // also a fresh sweep through the region MovementCoverage watches.
    static glm::vec3 stationOffset(FlowStation s) {
        switch (s) {
            case FlowStation::Centre:    return glm::vec3( 0.00f, -0.25f, -0.35f);
            case FlowStation::Overhead:  return glm::vec3( 0.00f, +0.20f, -0.30f);
            case FlowStation::Low:       return glm::vec3( 0.00f, -0.45f, -0.30f);
            case FlowStation::WideLeft:  return glm::vec3(-0.40f, -0.25f, -0.30f);
            case FlowStation::WideRight: return glm::vec3(+0.40f, -0.25f, -0.30f);
        }
        return glm::vec3(0.0f);
    }

    static const char* stationLabel(FlowStation s) {
        switch (s) {
            case FlowStation::Centre:    return "CENTRE";
            case FlowStation::Overhead:  return "REACH OVERHEAD";
            case FlowStation::Low:       return "LOW GUARD";
            case FlowStation::WideLeft:  return "WIDE LEFT";
            case FlowStation::WideRight: return "WIDE RIGHT";
        }
        return "";
    }

    // One full breath cycle: extend, return to centre, extend, return... — a
    // qi-gong-style pattern rather than a bare round-robin of the four reach
    // directions, and it always ends on WideRight so the wrap back to index 0
    // (Centre) both starts the next cycle and completes this one.
    static constexpr std::array<FlowStation, 8> kSequence = {
        FlowStation::Centre, FlowStation::Overhead,
        FlowStation::Centre, FlowStation::Low,
        FlowStation::Centre, FlowStation::WideLeft,
        FlowStation::Centre, FlowStation::WideRight,
    };

    // ── GameSystem seam (substrate reads + movementSummary come from the
    //    base; only flow-session policy is answered here) ──────────────────
    const Target*       practiceTarget() const override { return &m_target; }
    float                targetFlash01() const override {
        return m_hitFlash > 0.0f ? m_hitFlash / kFlashSeconds : 0.0f;
    }

    HudModel hud() const override {
        HudModel h;
        h.health    = kMaxHealth;
        h.maxHealth = kMaxHealth;
        h.energy    = m_saber.energy();
        h.maxEnergy = kMaxEnergy;
        h.score     = m_touches;
        h.combo     = m_flow.value();
        h.bestCombo = m_flow.best();
        if (m_inHold) {
            std::snprintf(h.levelLabel, sizeof(h.levelLabel), "FLOW: HOLD STILL %d%%",
                          static_cast<int>(100.0f * m_holdProgress / kHoldSeconds));
        } else if (m_waitingForOffHand) {
            std::snprintf(h.levelLabel, sizeof(h.levelLabel), "FLOW: RAISE OFFHAND");
        } else if (m_settleRemaining > 0.0f) {
            // "BREATHE > <station>" (not "BREATHE, THEN") so the longest
            // station label still fits levelLabel's 32-char POD capacity.
            std::snprintf(h.levelLabel, sizeof(h.levelLabel), "FLOW: BREATHE > %s",
                          stationLabel(kSequence[m_stationIndex]));
        } else {
            std::snprintf(h.levelLabel, sizeof(h.levelLabel), "FLOW: %s",
                          stationLabel(kSequence[m_stationIndex]));
        }
        std::snprintf(h.movementPrompt, sizeof(h.movementPrompt), "%s",
                      movementPromptText(m_movement.activePrompt()));
        return h;
    }

    SessionSummary summary() const override {
        SessionSummary s;
        std::snprintf(s.mode, sizeof(s.mode), "wellness");
        std::snprintf(s.stage, sizeof(s.stage), "flow");
        s.score         = m_touches;
        s.bestCombo     = m_flow.best();
        s.hullRemaining = kMaxHealth;
        s.defeated      = false;              // wellness mode has no failure state
        s.stagesCleared = m_cyclesCompleted;   // full breath cycles completed
        s.holdsCompleted = m_holdsCompleted;   // stillness holds honoured
        return s;
    }

    // ── Concrete accessors for contract tests ────────────────────────────
    FlowStation currentStation() const { return kSequence[m_stationIndex]; }
    uint32_t    touches() const { return m_touches; }
    uint32_t    cyclesCompleted() const { return m_cyclesCompleted; }
    bool        settling() const { return m_settleRemaining > 0.0f; }
    bool        holding() const { return m_inHold; }
    uint32_t    holdsCompleted() const { return m_holdsCompleted; }
    float       holdProgressSeconds() const { return m_holdProgress; }

private:
    // Flow-session rules; the substrate has already advanced when the base
    // calls this — see GameSystem::update()'s frame contract.
    void tick(double /*appTime*/, float dt, const TrackingFrame& tracking) override {
        if (m_hitFlash > 0.0f) m_hitFlash -= dt;
        if (m_settleRemaining > 0.0f) m_settleRemaining -= dt;

        // Empty arena: no drones ever spawn, so this is a no-op pass over
        // zero entities — kept only to satisfy the shared GameSystem::arena()
        // read model every system exposes.
        CombatArena::Input in;
        in.saberValid = m_saber.valid();
        in.dt         = dt;
        m_arena.update(in);

        const glm::vec3 head = posePosition(tracking.headsetPose);
        m_target.position = head + stationOffset(kSequence[m_stationIndex]);
        m_target.alive    = true;

        if (m_inHold) {
            updateHold(dt, tracking);
            return;
        }
        m_holdSteps.invalidate();  // hold-speed continuity only spans a hold

        const FlowStation station = kSequence[m_stationIndex];
        const bool requiresOffHand = symmetrySupportRequired(station);
        const bool offHandReady = !requiresOffHand || offHandEngaged(tracking);
        m_waitingForOffHand = requiresOffHand && !offHandReady;

        if (m_settleRemaining <= 0.0f && offHandReady && m_saber.valid() &&
            segmentPointDistance(m_saber.segment(), m_target.position) <=
                effectiveStationRadius(station) + kBladeRadius) {
            ++m_touches;
            m_hitFlash = kFlashSeconds;
            m_flow.extend();
            if (++m_stationIndex >= kSequence.size()) {
                m_stationIndex = 0;
                ++m_cyclesCompleted;
                // Cycle complete: ask for the stillness hold before the next
                // one. Index 0 is Centre, so the hold marker is already the
                // station the player just returned to.
                m_inHold       = true;
                m_holdProgress = 0.0f;
            }
            // Measured-flow pacing (see kJerkySettleSeconds). A smoothness-
            // focused carry-over opens the session ALREADY breath-paced (the
            // proactive term); a live jerky verdict — never the absence of one
            // — earns the full, emphasis-lengthened breath. Neutral tuning
            // zeroes the proactive term and leaves the reactive path at its
            // original length, so a no-carry session paces exactly as before.
            float settle = kProactiveSettleSeconds * tuning().smoothnessEmphasis;
            const FlowQuality& flow = m_movement.flow();
            if (flow.flowSampleSeconds() >= FlowQuality::kMinVerdictSeconds &&
                flow.smoothness01() < MovementCoverage::kJerkySmoothnessThreshold) {
                settle = std::max(settle, effectiveSettleSeconds());
            }
            if (settle > 0.0f) m_settleRemaining = settle;
        }
    }

    // One frame of the stillness hold. Progress accrues only while the blade
    // rests on the Centre marker AND the hand moves below FlowQuality's
    // stillness speed; leaving or fidgeting restarts the hold, while the
    // anchor/dropout/teleport guards (movement/HandStep.h) merely pause it.
    void updateHold(float dt, const TrackingFrame& tracking) {
        // Same hitch clamp as the analytics layer: one slow frame must not
        // gift a chunk of hold progress (or manufacture a fidget speed).
        dt = dt > FlowQuality::kMaxFrameDt ? FlowQuality::kMaxFrameDt : dt;
        if (dt <= 0.0f) return;

        glm::vec3 step{0.0f};
        if (!m_holdSteps.step(m_saber.valid(),
                              posePosition(tracking.rightControllerPose), step)) {
            return;  // dropout / anchor / teleport: pause, don't penalise
        }

        const bool atRest =
            segmentPointDistance(m_saber.segment(), m_target.position) <=
                kStationRadius + kBladeRadius &&
            glm::length(step) / dt <= FlowQuality::kStillSpeedMps;
        if (!atRest) {  // the hold is broken, not the player: begin again
            m_holdProgress = 0.0f;
            return;
        }

        m_holdProgress += dt;
        if (m_holdProgress >= kHoldSeconds) {
            m_inHold       = false;
            m_holdProgress = 0.0f;
            ++m_holdsCompleted;
            m_hitFlash = kFlashSeconds;
            m_flow.extend();  // deliberate stillness extends the flow streak too
        }
    }

    // Station touch radius, tightened for the extremity stations when the
    // carried focus is reach — the Centre rest point always stays gentle. This
    // is never a failure (wellness has no fail state); it just asks for the
    // full stretch into the cold zone the last session under-trained. Neutral
    // reach emphasis returns kStationRadius unchanged.
    float effectiveStationRadius(FlowStation s) const {
        if (s == FlowStation::Centre) return kStationRadius;
        const float r = kStationRadius * (1.0f - kReachRadiusTighten * tuning().reachEmphasis);
        return r < kMinStationRadius ? kMinStationRadius : r;
    }

    // Symmetry focus asks for the off-hand only while the blade reaches away
    // from Centre. The gesture itself is shared with combat, keeping one body
    // vocabulary across modes instead of creating a wellness-only threshold.
    bool symmetrySupportRequired(FlowStation s) const {
        return s != FlowStation::Centre &&
            tuning().symmetryEmphasis >= kSymmetrySupportThreshold;
    }

    // Reactive breath length, lengthened when the carried focus is smoothness
    // (kJerkySettleSeconds at neutral emphasis).
    float effectiveSettleSeconds() const {
        return kJerkySettleSeconds * (1.0f + kSettleEmphasisGain * tuning().smoothnessEmphasis);
    }

    // Substrate members (m_saber/m_arena/m_flow/m_movement) live in the
    // GameSystem base; only flow-session state remains here.
    Target           m_target{stationOffset(FlowStation::Centre)};

    std::size_t m_stationIndex    = 0;
    uint32_t    m_touches         = 0;
    uint32_t    m_cyclesCompleted = 0;
    float       m_hitFlash        = 0.0f;
    float       m_settleRemaining = 0.0f;
    bool        m_waitingForOffHand = false;

    bool            m_inHold         = false;
    float           m_holdProgress   = 0.0f;
    uint32_t        m_holdsCompleted = 0;
    HandStepTracker m_holdSteps;
};

}  // namespace mdojo

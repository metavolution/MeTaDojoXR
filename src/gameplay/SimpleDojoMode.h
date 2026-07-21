#pragma once

// BasicGameSystem — the minimal free-play dojo loop.
//
// Kept as `SimpleDojoMode` (the name the contract tests and render bridge pin),
// but now re-expressed on the shared universal components: a CombatArena holds
// the drone/bolt substrate and a SaberController owns the blade + energy. This
// class keeps only what is *its own identity*: one practice target sphere, a
// fixed pair of marksman drones, hull integrity (HP), and a flow combo — all
// derived deterministically from recorder truth (the arena owns the LCG, so the
// same tracking replay reproduces the same session).
//
// The MeTaImmOrTaL combat levels drive the same CombatArena + SaberController,
// which is what makes those components genuinely universal (two real consumers)
// rather than a speculative abstraction.
//
// Consumes TrackingFrame (recorder truth, read-only), produces plain state for
// the render bridge. No renderer or persistence dependencies.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <glm/glm.hpp>

#include "gameplay/ComboMeter.h"
#include "gameplay/GameSystem.h"
#include "gameplay/SaberController.h"
#include "gameplay/Saber.h"
#include "gameplay/Target.h"
#include "gameplay/combat/CombatArena.h"
#include "movement/MovementCoverage.h"
#include "movement/ReachCoverage.h"
#include "tracking/TrackingFrame.h"

namespace mdojo {

class SimpleDojoMode : public GameSystem {
public:
    // Blade geometry lives in SaberController now; re-exported so existing
    // callers (render bridge, tests) keep the same SimpleDojoMode::k… names.
    static constexpr float kBladeRadius    = SaberController::kBladeRadius;
    static constexpr float kBladeLength    = SaberController::kBladeLength;
    static constexpr float kRespawnSeconds = 0.8f;
    static constexpr float kFlashSeconds   = 0.25f;
    // Flow combo is derived feedback (see ComboMeter): any clean hit/deflect
    // extends it; taking a bolt breaks it. Re-exported so the pinned contract
    // test keeps the SimpleDojoMode::kComboTimeoutSeconds name.
    static constexpr float kComboTimeoutSeconds = ComboMeter::kTimeoutSeconds;

    static constexpr float kMaxHealth  = 100.0f;
    static constexpr float kBoltDamage = 10.0f;
    static constexpr float kMaxEnergy  = SaberController::kMaxEnergy;

    // ── Analytics-driven target warping (vision: "turn those gaps into
    // actionable training, dojo, or combat prompts") ─────────────────────
    // On respawn, the authored spawn spot is pulled toward the least-visited
    // cell of the player's reach envelope (ReachCoverage::focusHint). The
    // pull is bounded three ways so the drill stays fair and deterministic:
    // never more than kWarpStrength of the way there, scaled by the hint's
    // warmup confidence, and clamped into the authored play box below.
    // Set kWarpStrength to 0 to switch adaptive placement off entirely.
    static constexpr float kWarpStrength = 0.45f;
    // How far from the head a warped target sits along the focus direction —
    // inside a comfortable saber reach (blade 1.0 m + arm), demanding motion
    // without demanding a step.
    static constexpr float kWarpReachM = 0.75f;
    // Cross-session gain: when the previous session's weakest pillar was reach
    // (SessionTuning::reachEmphasis → 1), the warp pulls this much harder toward
    // cold zones. Bounded so even full emphasis stays a fair drill: at 1.0 the
    // effective strength is 0.45·(1+0.6) = 0.72, still short of a full snap.
    static constexpr float kReachEmphasisGain = 0.6f;

    SimpleDojoMode() {
        // Free-play pacing: two marksman drones firing on their own timers
        // (no attack token), matching the original two-drone loop.
        m_arena.addDrone(DroneVariant::Marksman, glm::vec3( 1.7f, 1.7f, -3.4f), 0.0f);
        m_arena.addDrone(DroneVariant::Marksman, glm::vec3(-1.6f, 1.9f, -3.0f), 2.1f);
    }

    // ── GameSystem seam (substrate reads + movementSummary come from the
    //    base; only free-play policy is answered here) ─────────────────────
    const Target*       practiceTarget() const override { return &m_target; }
    float               targetFlash01() const override { return hitFlash01(); }

    HudModel hud() const override {
        // levelLabel stays empty (default-constructed) — free-play has no
        // level banner, so there is nothing mode-specific left to set here.
        return makeCombatHud(m_health, kMaxHealth, m_saber.energy(), kMaxEnergy,
                             m_score, m_flow.value(), m_flow.best(),
                             m_arena, playerHitFlash01(), m_movement.activePrompt());
    }

    SessionSummary summary() const override {
        SessionSummary s = makeCombatSummary("basic", "free-play", m_score, m_arena,
                                             m_flow.best(), m_health);
        s.defeated = m_health <= 0.0f;
        return s;  // free-play is endless; runComplete() stays false (default).
    }

    // ── Concrete accessors kept for the contract tests + render bridge ───
    const Target& target() const { return m_target; }
    // Live reach analytics (read-only) — lets a contract test drive scripted
    // tracking and assert both the dwell grid and the warped spawn behavior.
    // Forwards to MovementCoverage, which owns the analytics (one grid, one
    // owner); this mode only consumes its hint.
    const ReachCoverage& reach() const { return m_movement.reach(); }
    float hitFlash01() const { return m_hitFlash > 0.0f ? m_hitFlash / kFlashSeconds : 0.0f; }
    uint32_t score() const { return m_score; }
    const std::vector<Drone>& drones() const { return m_arena.drones(); }
    const std::array<Bolt, CombatArena::kMaxBolts>& bolts() const { return m_arena.bolts(); }
    uint32_t deflections() const { return m_arena.deflections(); }
    uint32_t hitsTaken() const { return m_arena.hitsTaken(); }
    uint32_t combo() const { return m_flow.value(); }
    uint32_t bestCombo() const { return m_flow.best(); }
    float health() const { return m_health; }
    float energy() const { return m_saber.energy(); }
    float playerHitFlash01() const {
        return m_playerHitFlash > 0.0f ? m_playerHitFlash / kFlashSeconds : 0.0f;
    }

private:
    // Free-play rules; the substrate (saber/meter/analytics) has already
    // advanced when the base calls this — see GameSystem::update()'s frame
    // contract.
    void tick(double appTime, float dt, const TrackingFrame& tracking) override {
        if (m_hitFlash > 0.0f) m_hitFlash -= dt;
        if (m_playerHitFlash > 0.0f) m_playerHitFlash -= dt;

        updateTarget(dt);

        CombatArena::Input in = buildCombatInput(
            m_saber.segment(), m_saber.valid(), m_saber.deflectRadius(), tracking, appTime, dt);
        applyOffHandGuard(in, tracking);
        applyCombat(m_arena.update(in));
    }

    // Turn the arena's per-frame combat outcome into score / combo / HP.
    // (Scoring is BasicGameSystem policy; the arena owns only the mechanics.)
    void applyCombat(const CombatArena::Events& ev) {
        if (ev.deflections > 0) m_flow.extend(static_cast<uint32_t>(ev.deflections));
        for (int k = 0; k < ev.deflectKills; ++k) {
            m_score += 2;
            m_flow.extend(2);
        }
        // A block is a clean defensive read, same flow credit as a deflection.
        // It normally has no score/kill because the bolt is absorbed; when the
        // carried focus is symmetry, the existing verified gesture earns one
        // small, bounded training bonus per block to invite off-hand use.
        if (ev.offHandBlocks > 0) {
            m_flow.extend(static_cast<uint32_t>(ev.offHandBlocks));
            m_score += symmetryFocusBlockBonus(ev.offHandBlocks, tuning().symmetryEmphasis);
        }
        if (ev.playerHits > 0) {
            m_health = glm::max(
                0.0f, m_health - kBoltDamage * static_cast<float>(ev.playerHits));
            m_playerHitFlash = kFlashSeconds;
            m_flow.breakChain();
        }
    }

    // Rules-side half of adaptive placement: ReachCoverage *suggests* (a
    // direction into the least-trained cell), this mode *decides* (blend it
    // with the authored ring and clamp to the play box). Deterministic —
    // hint and spot both derive from tracking + dt, so a replay reproduces
    // the identical spawn sequence.
    // Authored warp strength, scaled up when the carried session focus is reach
    // (SessionTuning::reachEmphasis). Neutral tuning leaves it at kWarpStrength,
    // so free-play with no career carry-over behaves exactly as before.
    float effectiveWarpStrength() const {
        return kWarpStrength * (1.0f + kReachEmphasisGain * tuning().reachEmphasis);
    }

    glm::vec3 warpedSpawnSpot(const glm::vec3& authored) const {
        const ReachFocusHint hint = m_movement.reach().focusHint();
        // One shared trust gate (movement/ReachCoverage.h) turns the hint into a
        // bias magnitude; 0 => no adaptation this respawn (cold/disabled hint).
        // The strength itself carries the cross-session reach emphasis.
        const float bias = reachBiasFactor(hint, effectiveWarpStrength());
        if (bias <= 0.0f) return authored;
        const glm::vec3 pull = hint.head + hint.direction * kWarpReachM;
        const glm::vec3 mixed = glm::mix(authored, pull, bias);
        // Authored play box: the spawn ring's envelope plus modest headroom
        // for high/low cells; keeps every target in front and in reach.
        return glm::clamp(mixed,
                          glm::vec3(-0.60f, 0.85f, -0.95f),
                          glm::vec3( 0.60f, 1.95f, -0.30f));
    }

    void updateTarget(float dt) {
        if (!m_target.alive) {
            m_target.respawnIn -= dt;
            if (m_target.respawnIn <= 0.0f) {
                m_spawnIndex = (m_spawnIndex + 1) % kSpawnSpots.size();
                m_target.position = warpedSpawnSpot(kSpawnSpots[m_spawnIndex]);
                m_target.alive = true;
            }
            return;
        }

        if (m_saber.valid() &&
            segmentPointDistance(m_saber.segment(), m_target.position) <=
                m_target.radius + kBladeRadius) {
            m_target.alive     = false;
            m_target.respawnIn = kRespawnSeconds;
            m_hitFlash         = kFlashSeconds;
            ++m_score;
            m_flow.extend();
        }
    }

    // Authored spawn ring inside the play reach (deterministic — replay of the
    // same tracking always produces the same session).
    static constexpr std::array<glm::vec3, 4> kSpawnSpots = {
        glm::vec3( 0.45f, 1.25f, -0.35f),
        glm::vec3(-0.40f, 1.30f, -0.40f),
        glm::vec3( 0.10f, 1.35f, -0.80f),
        glm::vec3( 0.35f, 1.15f, -0.55f),
    };

    // Substrate members (m_saber/m_arena/m_flow/m_movement) live in the
    // GameSystem base; only free-play-specific state remains here.
    Target          m_target{kSpawnSpots[0]};
    std::size_t     m_spawnIndex = 0;
    float           m_hitFlash   = 0.0f;
    uint32_t        m_score      = 0;
    float           m_playerHitFlash = 0.0f;
    float           m_health     = kMaxHealth;
};

// The retrofitted basic system is the second consumer of the universal combat
// components; expose it under the vision's name without breaking pinned callers.
using BasicGameSystem = SimpleDojoMode;

}  // namespace mdojo

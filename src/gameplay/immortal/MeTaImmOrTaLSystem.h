#pragma once

// MeTaImmOrTaLSystem — the new combat campaign, built as the second consumer of
// the universal CombatArena + SaberController components.
//
// It owns no bespoke drone/bolt/saber code: a LevelDirector seeds and escalates
// the arena per level (marksman deflection → buzzsaw intercept → endless mixed
// survival), the SaberController owns the blade + energy, and this class only
// holds campaign policy — score, combo, hull integrity, and the game-over gate.
//
// gameplay-layer only. Deterministic (arena owns the LCG; director placement is
// analytic), so a tracking replay reproduces the run.

#include <cstdint>
#include <cstdio>

#include <glm/glm.hpp>

#include "gameplay/ComboMeter.h"
#include "gameplay/GameSystem.h"
#include "gameplay/Saber.h"
#include "gameplay/SaberController.h"
#include "gameplay/Target.h"
#include "gameplay/combat/CombatArena.h"
#include "gameplay/immortal/LevelDirector.h"
#include "movement/MovementCoverage.h"
#include "tracking/TrackingFrame.h"

namespace mdojo {

class MeTaImmOrTaLSystem : public GameSystem {
public:
    static constexpr float kMaxHealth   = 100.0f;
    static constexpr float kBoltDamage  = 10.0f;
    static constexpr float kLungeDamage = 15.0f;  // intercepts hurt more
    static constexpr float kFlashSeconds = 0.25f;
    static constexpr float kComboTimeoutSeconds = ComboMeter::kTimeoutSeconds;
    // Cross-session gain: a reach-focused carry-over (SessionTuning::reachEmphasis
    // → 1) rotates the drone arc this much harder toward the starved azimuth. The
    // director's own kMaxReachShiftRad still clamps the result, so even full
    // emphasis can never swing a threat into the rear hemisphere.
    static constexpr float kReachEmphasisGain = 0.6f;

    explicit MeTaImmOrTaLSystem(ImmortalLevel start = ImmortalLevel::Marksman)
        : m_director(start) {}

    // ── GameSystem seam (substrate reads + movementSummary come from the
    //    base; only campaign policy is answered here) ──────────────────────
    const Target*       practiceTarget() const override { return nullptr; }

    HudModel hud() const override {
        const float flash01 = m_playerHitFlash > 0.0f ? m_playerHitFlash / kFlashSeconds : 0.0f;
        HudModel h = makeCombatHud(m_health, kMaxHealth, m_saber.energy(),
                                   SaberController::kMaxEnergy, m_score, m_flow.value(),
                                   m_flow.best(), m_arena, flash01, m_movement.activePrompt());
        std::snprintf(h.levelLabel, sizeof(h.levelLabel), "%s",
                      m_director.gameOver() ? "SURVIVAL ENDED" : m_director.levelName());
        return h;
    }

    SessionSummary summary() const override {
        SessionSummary s = makeCombatSummary("immortal", m_director.levelName(), m_score,
                                             m_arena, m_flow.best(), m_health);
        s.defeated      = m_director.gameOver();
        s.stageSeconds  = m_director.levelTime();      // time in the terminal stage
        s.stagesCleared = m_director.stagesCleared();  // purist levels beaten
        return s;
    }

    // Survival ends the run when the hull is gone; purist stages chain onward.
    bool runComplete() const override { return m_director.gameOver(); }

    // ── Extra reads (used by the level contract test) ────────────────────
    ImmortalLevel level() const { return m_director.level(); }
    bool     gameOver() const { return m_director.gameOver(); }
    float    health() const { return m_health; }
    uint32_t score() const { return m_score; }

private:
    // Campaign rules; the substrate has already advanced when the base
    // calls this — see GameSystem::update()'s frame contract.
    void tick(double appTime, float dt, const TrackingFrame& tracking) override {
        if (m_playerHitFlash > 0.0f) m_playerHitFlash -= dt;

        // Adaptive placement: on level entry, steer the drone arc toward the
        // player's least-trained reach azimuth (the base has already advanced
        // m_movement this frame), leaning harder when the carried session focus
        // is reach. A no-op until reach data warms up.
        const float reachBiasScale = 1.0f + kReachEmphasisGain * tuning().reachEmphasis;
        m_director.prepare(m_arena, m_movement.reach().focusHint(), reachBiasScale);

        CombatArena::Input in = buildCombatInput(
            m_saber.segment(), m_saber.valid(), m_saber.deflectRadius(), tracking, appTime, dt);
        applyOffHandGuard(in, tracking);

        // Once survival is over the arena freezes — nothing left to resolve.
        const CombatArena::Events ev =
            m_director.gameOver() ? CombatArena::Events{} : m_arena.update(in);

        applyCombat(ev);
        m_director.advance(dt, ev, m_health, m_arena);
    }

    void applyCombat(const CombatArena::Events& ev) {
        if (ev.deflections > 0) m_flow.extend(static_cast<uint32_t>(ev.deflections));
        for (int k = 0; k < ev.deflectKills; ++k) { m_score += 2; m_flow.extend(2); }
        for (int k = 0; k < ev.contactKills; ++k) { m_score += 3; m_flow.extend(2); }
        // A block is a clean defensive read, same flow credit as a deflection.
        // Symmetry-focused runs additionally reward this existing off-hand
        // gesture; neutral campaign scoring remains unchanged.
        if (ev.offHandBlocks > 0) {
            m_flow.extend(static_cast<uint32_t>(ev.offHandBlocks));
            m_score += symmetryFocusBlockBonus(ev.offHandBlocks, tuning().symmetryEmphasis);
        }
        if (ev.playerHits > 0) {
            // Charge each hit by its actual source, not the active level: Survival
            // mixes marksman + buzzsaw drones in the same frame, so a flat
            // per-level rate would mischarge a lunge hit as a (cheaper) bolt hit.
            const int lungeHits = ev.playerHitsLunge;
            const int boltHits  = ev.playerHits - lungeHits;
            m_health = glm::max(0.0f, m_health - kBoltDamage * static_cast<float>(boltHits)
                                                - kLungeDamage * static_cast<float>(lungeHits));
            m_playerHitFlash = kFlashSeconds;
            m_flow.breakChain();
        }
    }

    // Substrate members (m_saber/m_arena/m_flow/m_movement) live in the
    // GameSystem base; only campaign-specific state remains here.
    LevelDirector    m_director;
    float    m_health     = kMaxHealth;
    uint32_t m_score      = 0;
    float    m_playerHitFlash = 0.0f;
};

}  // namespace mdojo

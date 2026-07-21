#pragma once

// First-person saber controller — a universal gameplay component.
//
// Derives the blade segment from the right-controller grip pose, tracks the
// guard stance and saber energy ("mana"), and exposes the deflect envelope
// used by combat collision. Both BasicGameSystem (SimpleDojoMode) and
// MeTaImmOrTaLSystem drive one of these, so the saber feel (blade length,
// energy drain/regen, guard bonus) lives in exactly one place.
//
// gameplay-layer only: glm + the shared Saber geometry + recorder truth
// (TrackingFrame). No renderer, no persistence. Deterministic: given the same
// tracking, the same energy/guard state reproduces.

#include <glm/glm.hpp>

#include "gameplay/Saber.h"
#include "tracking/TrackingFrame.h"

namespace mdojo {

class SaberController {
public:
    static constexpr float kBladeRadius = 0.03f;
    // Matches the fitted saber GLB: 1.1 m model, blade from the emitter
    // (~0.28 m up the handle) to the tip, so hit truth equals what you see.
    static constexpr float kBladeLength = 1.08f;

    // Deflect envelope. A bolt sphere within this radius of the blade segment
    // counts as blocked; holding guard (grip) widens it — blocking is a stance,
    // not a precision move.
    static constexpr float kBoltRadius    = 0.03f;
    static constexpr float kDeflectAssist = 0.10f;  // forgiving deflect margin
    static constexpr float kGuardAssist   = 0.25f;  // extra margin while guarding

    // Hull energy model. Holding guard (grip) or exerting (trigger:
    // thrust/swing) drains energy; rest regenerates it. An empty cell loses the
    // guard deflect-assist.
    static constexpr float kMaxEnergy         = 100.0f;
    static constexpr float kGuardDrainPerSec  = 8.0f;
    static constexpr float kExertDrainPerSec  = 25.0f;
    static constexpr float kEnergyRegenPerSec = 20.0f;

    void update(float dt, const TrackingFrame& tracking) {
        m_saber = saberFromPose(tracking.rightControllerPose, kBladeLength);
        m_valid = tracking.rightControllerTracked != 0;

        const float drain =
            (tracking.rightController.grip > 0.5f ? kGuardDrainPerSec : 0.0f) +
            (tracking.rightController.trigger > 0.5f ? kExertDrainPerSec : 0.0f);
        if (drain > 0.0f) {
            m_energy = glm::max(0.0f, m_energy - drain * dt);
        } else {
            m_energy = glm::min(kMaxEnergy, m_energy + kEnergyRegenPerSec * dt);
        }

        // Guard needs a live grip and at least a sliver of energy.
        m_guarding = tracking.rightController.grip > 0.5f && m_energy > 1.0f;
    }

    const SaberSegment& segment() const { return m_saber; }
    bool  valid() const { return m_valid; }
    float energy() const { return m_energy; }
    bool  guarding() const { return m_guarding; }

    // Radius within which a bolt sphere counts as deflected by the blade.
    float deflectRadius() const {
        return kBladeRadius + kBoltRadius + kDeflectAssist +
               (m_guarding ? kGuardAssist : 0.0f);
    }

private:
    SaberSegment m_saber;
    bool  m_valid    = false;
    float m_energy   = kMaxEnergy;
    bool  m_guarding = false;
};

}  // namespace mdojo

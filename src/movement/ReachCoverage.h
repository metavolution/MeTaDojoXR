#pragma once

// ReachCoverage — live spatial reach analytics: WHERE around the body the
// saber hand has trained, and where it never goes. The in-runtime mirror of
// tools/reach_map.py (schema mdojoxr.reachMap.v1), and the first consumer of
// the vision's "analytics-driven target warping" layer: its focus hint tells
// a game mode which neglected region to pull the next target toward.
//
// Position in the one-way flow (vision §9):
//     Raw Capture -> [THIS: Derived Analytics] -> Rules/Training -> ...
// It reads recorder truth (TrackingFrame) only and owns no gameplay state;
// a mode reads focusHint() and applies its own placement policy. Analytics
// suggests, rules decide — the arrow never points backwards.
//
// MovementCoverage (same directory) answers "has a reach REGION gone unused
// lately?" with a HUD nudge; this answers the finer spatial question "which
// CELL of the envelope has the least lifetime dwell?" with a direction. Two
// consumers of the same truth at different granularity, kept separate so
// each stays small (charter: small focused classes).
//
// EDUCATIONAL — the grid, in one paragraph: every tracked frame we take the
// hand's offset from the head and rotate it by the inverse of the head's
// yaw, so "-Z" always means "where the player faces" even after they turn.
// The offset is then binned by azimuth (8 sectors of 45°) and elevation
// (4 bands: low / mid / high / overhead) and the frame's dt accumulates in
// that bin — a polar dwell-time histogram around the body, built from plain
// trigonometry. Cells and thresholds intentionally match tools/reach_map.py
// so the live hint and the post-session review describe the same space.
//
// Performance contract: fixed arrays, no allocations, a handful of
// transcendentals per frame (charter §6: no per-frame heap, bounded hot
// data). Deterministic: driven purely by dt + TrackingFrame, so a replay
// reproduces the identical hint sequence.

#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

#include "gameplay/Saber.h"       // posePosition
#include "tracking/TrackingFrame.h"

namespace mdojo {

// Where a mode should place its next training stimulus, and how sure the
// analytics is. `direction` is a unit vector in WORLD space (already rotated
// back out of the yaw-normalized grid frame), anchored at `head`.
struct ReachFocusHint {
    glm::vec3 direction{0.0f, 0.0f, -1.0f};  // world-space, unit length
    glm::vec3 head{0.0f};                    // world-space anchor (last head pos)
    float     confidence = 0.0f;             // 0 = ignore me, 1 = fully warmed up
    bool      valid      = false;
};

// The one place a reach hint's trust becomes a bias magnitude.
//
// Every adaptive consumer of the hint — SimpleDojoMode's target warp,
// the immortal LevelDirector's arc rotation, and any future one — must apply
// the SAME gate before it biases anything: ignore an invalid or not-yet-warmed
// hint, honour the mode's authored `strength` (0 disables adaptation outright),
// and fade the bias in with the hint's warmup `confidence`. Keeping that gate
// here means the fault-tolerance lives in one spot, the two warp geometries
// stay independent (they only share the scalar, not the placement math), and
// future carry-over tuning (e.g. TrainingFocus's per-pillar emphasis) has a
// single factor to scale: reachBiasFactor(hint, strength * emphasis.reach).
//
// Returns 0 when adaptation is off/untrusted, else strength * confidence,
// clamped to [0, strength] — defensive should confidence ever stray outside
// [0, 1]. Header-only, branch-light, no allocation (charter §6).
inline float reachBiasFactor(const ReachFocusHint& hint, float strength) {
    if (!hint.valid || strength <= 0.0f) return 0.0f;
    const float f = strength * hint.confidence;
    return f < 0.0f ? 0.0f : (f > strength ? strength : f);
}

class ReachCoverage {
public:
    // Grid shape — keep in sync with tools/reach_map.py (AZIMUTH_NAMES /
    // ELEVATION_EDGES_DEG) so runtime hints and review heatmaps agree.
    static constexpr int kSectors = 8;   // 45° each; sector 0 = facing
    static constexpr int kBands   = 4;   // low / mid / high / overhead
    // Offsets shorter than this are "hand at rest", not reach.
    static constexpr float kMinReachM = 0.15f;
    // dt clamp: a hitch/pause must not pour minutes into one cell.
    static constexpr float kMaxFrameDt = 0.1f;
    // Tracked time before the hint reaches full confidence. Early in a
    // session almost every cell is "dead" — biasing then would just be
    // noise, so confidence ramps linearly over this warmup.
    static constexpr float kWarmupSeconds = 20.0f;
    // A front-envelope cell with at least this much dwell is "visited";
    // the hint always points at the least-visited cell below it.
    static constexpr float kVisitedSeconds = 0.5f;
    // Front training envelope — the 5 forward sectors {L, FL, F, FR, R}.
    // Spawning a target behind the player is a neck hazard, not training;
    // the same reasoning makes only these cells count toward coverage.
    static constexpr int kEnvelopeSectors[5] = {6, 7, 0, 1, 2};
    static constexpr int kEnvelopeCells = 5 * kBands;  // 20

    // Advance one frame from recorder truth. Pauses (never penalises) when
    // head or saber hand is untracked — same rule as MovementCoverage.
    void update(float dt, const TrackingFrame& frame) {
        if (!frame.headsetTracked || !frame.rightControllerTracked) return;
        dt = dt < 0.0f ? 0.0f : (dt > kMaxFrameDt ? kMaxFrameDt : dt);
        if (dt <= 0.0f) return;

        const glm::vec3 head = posePosition(frame.headsetPose);
        const glm::vec3 hand = posePosition(frame.rightControllerPose);
        m_lastHead    = head;
        m_lastHeadYaw = yawOf(frame.headsetPose);
        m_trackedSeconds += dt;

        // Head-relative, then into the grid frame. R_y(+yaw) maps the facing
        // direction (sin yaw, 0, -cos yaw) onto -Z — verified numerically:
        // rotating by -yaw instead mirrors a turned head's "front" to
        // "behind" (latent with identity-orientation mock sources, real on
        // hardware).
        const glm::vec3 d = hand - head;
        const float c = std::cos(m_lastHeadYaw);
        const float s = std::sin(m_lastHeadYaw);
        const glm::vec3 local(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);

        const float r = glm::length(local);
        if (r < kMinReachM) return;

        // Azimuth: 0° = front (-Z), +90° = the player's right (+X).
        const float azimuthDeg = glm::degrees(std::atan2(local.x, -local.z));
        const int sector = static_cast<int>(
            std::fmod(azimuthDeg + 22.5f + 360.0f, 360.0f) / 45.0f) % kSectors;
        const float elevDeg = glm::degrees(std::asin(glm::clamp(local.y / r, -1.0f, 1.0f)));
        const int band = elevDeg < -15.0f ? 0 : elevDeg < 15.0f ? 1
                       : elevDeg < 45.0f ? 2 : 3;

        m_dwell[sector][band] += dt;
    }

    // The least-visited cell of the front training envelope, as a
    // world-space direction from the head. Invalid until anything tracked;
    // confidence ramps with observed time so consumers can fade the bias in.
    // Deterministic: ties break toward the earliest envelope cell.
    ReachFocusHint focusHint() const {
        ReachFocusHint hint;
        if (m_trackedSeconds <= 0.0f) return hint;

        // Front envelope only (kEnvelopeSectors — see the note at its
        // definition for why the back sectors are excluded).
        int bestSector = 0, bestBand = 1;
        float bestDwell = 1.0e9f;
        for (int si = 0; si < 5; ++si) {
            for (int b = 0; b < kBands; ++b) {
                const float dwell = m_dwell[kEnvelopeSectors[si]][b];
                if (dwell < bestDwell) {
                    bestDwell  = dwell;
                    bestSector = kEnvelopeSectors[si];
                    bestBand   = b;
                }
            }
        }
        if (bestDwell >= kVisitedSeconds) return hint;  // envelope well covered

        // Cell centroid direction in the grid frame, rotated back to world
        // with R_y(-yaw) — the exact inverse of update()'s R_y(+yaw).
        static constexpr float kBandCentreDeg[kBands] = {-35.0f, 0.0f, 30.0f, 60.0f};
        const float az = glm::radians(45.0f * static_cast<float>(bestSector));
        const float el = glm::radians(kBandCentreDeg[bestBand]);
        const glm::vec3 local(std::cos(el) * std::sin(az),
                              std::sin(el),
                              -std::cos(el) * std::cos(az));
        const float c = std::cos(m_lastHeadYaw);
        const float s = std::sin(m_lastHeadYaw);

        hint.direction  = glm::vec3(c * local.x - s * local.z,
                                    local.y,
                                    s * local.x + c * local.z);
        hint.head       = m_lastHead;
        hint.confidence = glm::clamp(m_trackedSeconds / kWarmupSeconds, 0.0f, 1.0f);
        hint.valid      = true;
        return hint;
    }

    float trackedSeconds() const { return m_trackedSeconds; }
    float dwellSeconds(int sector, int band) const { return m_dwell[sector][band]; }

    // Coverage queries over the same front envelope the hint searches —
    // grid knowledge stays with the grid, so the persistence layer never
    // re-derives which cells count. A cell is "covered" past
    // kVisitedSeconds of dwell, mirroring focusHint()'s visited test.
    int envelopeDeadCellCount() const {
        int dead = 0;
        for (int si = 0; si < 5; ++si) {
            for (int b = 0; b < kBands; ++b) {
                if (m_dwell[kEnvelopeSectors[si]][b] < kVisitedSeconds) ++dead;
            }
        }
        return dead;
    }
    float envelopeCoverage01() const {
        return static_cast<float>(kEnvelopeCells - envelopeDeadCellCount()) /
               static_cast<float>(kEnvelopeCells);
    }

private:
    // Yaw (heading) of a pose quaternion — the rotation of its forward
    // vector q*(0,0,-1) projected onto the ground plane. Roll/pitch are
    // ignored on purpose: tilting the head must not re-label "overhead".
    static float yawOf(const TrackingPose& pose) {
        const float x = pose.orientation[0], y = pose.orientation[1];
        const float z = pose.orientation[2], w = pose.orientation[3];
        const float fx = -(2.0f * (x * z + w * y));
        const float fz = -(1.0f - 2.0f * (x * x + y * y));
        if (std::fabs(fx) < 1.0e-9f && std::fabs(fz) < 1.0e-9f) return 0.0f;
        return std::atan2(fx, -fz);
    }

    float m_dwell[kSectors][kBands] = {};
    float m_trackedSeconds = 0.0f;
    float m_lastHeadYaw    = 0.0f;
    glm::vec3 m_lastHead{0.0f};
};

}  // namespace mdojo

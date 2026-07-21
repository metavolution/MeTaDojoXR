#pragma once

// Mouse/keyboard tracking source for --basic-game: synthesizes the same
// XRSample shape the mock and OpenXR sources produce, so the recorder,
// gameplay, and renderer run unchanged on played input.
//
// Body model: a standing player whose root WASD-walks on the floor plane.
// The mouse yaw/pitches the right-hand grip orientation around a fixed
// right-shoulder pivot (blade extends along grip -Z, same convention as
// Saber.h); holding LMB thrusts the grip outward along the aim for lunges.
// Deterministic: the same input sequence yields the same samples.

#include <cstdint>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "tracking/BodyPosture.h"
#include "tracking/DesktopInputState.h"
#include "xr/OpenXRSession.h"

namespace mdojo {

class DesktopTrackingSource {
public:
    static constexpr float kWalkSpeed   = 1.6f;   // m/s
    static constexpr float kMaxYawRad   = 1.9f;   // aimX = ±1 sweeps ±109°
    static constexpr float kMaxPitchRad = 1.2f;   // aimY = ±1 pitches ±69°
    // Ready stance: at centred aim the saber stands upright (blade ~52° up),
    // mouse-down lunges it level/forward, mouse-up raises it overhead.
    static constexpr float kNeutralPitchRad = 0.9f;
    static constexpr float kMaxTotalPitchRad = 1.45f;  // just past vertical
    // Guard stance (RMB held): blade held across the body to deflect bolts;
    // aim nudges the guard plane.
    static constexpr float kGuardYawRad   = 1.25f;
    static constexpr float kGuardPitchRad = 0.35f;
    static constexpr float kGuardReach    = 0.30f;
    static constexpr float kRestReach   = 0.35f;  // grip ahead of shoulder (m)
    static constexpr float kSwingReach  = 0.70f;  // with LMB held (m)
    static constexpr float kReachRate   = 8.0f;   // 1/s convergence to reach

    static constexpr glm::vec3 kHeadOffset{0.0f, 1.70f, 0.0f};
    static constexpr glm::vec3 kShoulderOffset{0.20f, 1.40f, 0.0f};
    static constexpr glm::vec3 kLeftHandOffset{-0.25f, 0.95f, -0.10f};
    // F-held desktop stance clears the shared tracker-owned threshold by a
    // small margin. It remains pose-only input: CombatArena is authoritative
    // for actual blocks.
    static constexpr float kOffHandGuardClearanceM = 0.05f;
    static constexpr glm::vec3 kLeftGuardOffset{
        -0.38f,
        kHeadOffset.y - BodyPosture::kOffHandGuardRaiseBandM + kOffHandGuardClearanceM,
        -0.40f};

    XRSample sample(const DesktopInputState& in, double t, float dt) {
        // Body: WASD moves the root on the floor plane, E/Q flies it
        // up/down (root stays at or above the floor).
        m_root.x += glm::clamp(in.moveX, -1.0f, 1.0f) * kWalkSpeed * dt;
        m_root.y += glm::clamp(in.moveY, -1.0f, 1.0f) * kWalkSpeed * dt;
        m_root.y  = glm::max(m_root.y, 0.0f);
        m_root.z -= glm::clamp(in.moveZ, -1.0f, 1.0f) * kWalkSpeed * dt;

        // Arm: mouse aims the grip; +aimX must point the blade towards +X
        // and +aimY upward, with -Z as the forward rest direction.
        const float aimYaw   = -glm::clamp(in.aimX, -1.0f, 1.0f) * kMaxYawRad;
        const float aimPitch = glm::clamp(
            kNeutralPitchRad + glm::clamp(in.aimY, -1.0f, 1.0f) * kMaxPitchRad,
            -kMaxPitchRad, kMaxTotalPitchRad);

        float yaw   = aimYaw;
        float pitch = aimPitch;
        float targetReach = in.swing ? kSwingReach : kRestReach;

        // RMB guard: blade held across the body; aim nudges the guard plane.
        const bool guarding = in.block && m_swingT < 0.0f;
        if (guarding) {
            yaw   = kGuardYawRad - glm::clamp(in.aimX, -1.0f, 1.0f) * 0.4f;
            pitch = kGuardPitchRad + glm::clamp(in.aimY, -1.0f, 1.0f) * 0.4f;
            targetReach = kGuardReach;
        }

        // MMB: scripted forward swing — a slightly randomized arc through
        // the aim direction, alternating sides. Deterministic given the
        // same input sequence (member LCG, no global randomness).
        if (in.autoSwing && !m_prevAutoSwing && m_swingT < 0.0f) {
            m_swingT   = 0.0f;
            m_swingDur = 0.32f + 0.16f * rand01();
            const float bias = (rand01() * 2.0f - 1.0f) * 0.3f;
            const float side = (rand01() < 0.5f) ? 1.0f : -1.0f;
            m_swingYaw0   = aimYaw + side * (0.9f + 0.3f * rand01()) + bias;
            m_swingYaw1   = aimYaw - side * (0.9f + 0.3f * rand01()) + bias;
            m_swingPitch0 = 1.1f + 0.25f * rand01();
            m_swingPitch1 = -0.2f + 0.35f * rand01();
        }
        m_prevAutoSwing = in.autoSwing;

        const bool swinging = m_swingT >= 0.0f;
        if (swinging) {
            m_swingT += dt;
            const float p = glm::clamp(m_swingT / m_swingDur, 0.0f, 1.0f);
            const float e = p * p * (3.0f - 2.0f * p);  // smoothstep
            yaw   = glm::mix(m_swingYaw0, m_swingYaw1, e);
            pitch = glm::mix(m_swingPitch0, m_swingPitch1, e);
            targetReach = kSwingReach;
            if (p >= 1.0f) m_swingT = -1.0f;
        }

        // The hand extends horizontally (yaw only) at chest height; pitch
        // tilts the blade about the grip, like a wrist, so the handle stays
        // in front of the chest instead of rising into the face.
        const glm::quat yawQ = glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f));
        const glm::quat grip = yawQ * glm::angleAxis(pitch, glm::vec3(1.0f, 0.0f, 0.0f));
        const glm::vec3 handDir = yawQ * glm::vec3(0.0f, 0.0f, -1.0f);

        // Reach converges exponentially so lunges feel weighted.
        m_reach += (targetReach - m_reach) * glm::clamp(kReachRate * dt, 0.0f, 1.0f);

        const glm::vec3 gripPos = m_root + kShoulderOffset + handDir * m_reach;

        XRSample s;
        s.timeNs = static_cast<int64_t>(t * 1.0e9);

        s.headTracked = true;
        const glm::vec3 head = m_root + kHeadOffset;
        s.head.position[0] = head.x;
        s.head.position[1] = head.y;
        s.head.position[2] = head.z;

        s.rightTracked = true;
        s.rightPose.position[0] = gripPos.x;
        s.rightPose.position[1] = gripPos.y;
        s.rightPose.position[2] = gripPos.z;
        s.rightPose.orientation[0] = grip.x;
        s.rightPose.orientation[1] = grip.y;
        s.rightPose.orientation[2] = grip.z;
        s.rightPose.orientation[3] = grip.w;
        s.rightState.trigger = (in.swing || swinging) ? 1.0f : 0.0f;
        s.rightState.grip    = guarding ? 1.0f : 0.0f;
        s.rightState.buttons = (in.swing ? ControllerButton::Primary : 0) |
                               (swinging ? ControllerButton::Secondary : 0);

        s.leftTracked = true;
        const glm::vec3 leftHand = m_root +
            (in.offHandGuard ? kLeftGuardOffset : kLeftHandOffset);
        s.leftPose.position[0] = leftHand.x;
        s.leftPose.position[1] = leftHand.y;
        s.leftPose.position[2] = leftHand.z;

        return s;
    }

    const glm::vec3& root() const { return m_root; }

private:
    float rand01() {
        m_rng = m_rng * 1664525u + 1013904223u;
        return static_cast<float>(m_rng >> 8) * (1.0f / 16777216.0f);
    }

    glm::vec3 m_root{0.0f};
    float     m_reach = kRestReach;

    // Scripted-swing state (MMB). m_swingT < 0 = idle.
    bool     m_prevAutoSwing = false;
    float    m_swingT   = -1.0f;
    float    m_swingDur = 0.4f;
    float    m_swingYaw0 = 0.0f, m_swingYaw1 = 0.0f;
    float    m_swingPitch0 = 0.0f, m_swingPitch1 = 0.0f;
    uint32_t m_rng = 0x51E9D3Au;
};

}  // namespace mdojo

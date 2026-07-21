#pragma once

// CombatArena — the shared drone/bolt substrate both game systems run on.
//
// This is the "generalize into smaller universal components" core: the arena
// owns a drone roster (marksman + buzzsaw variants with a small FSM), a bolt
// pool, and a deterministic LCG. Its update() runs drone motion, firing, the
// buzzsaw lunge, and all saber collisions, then returns a per-frame Events
// delta the owning system turns into score / combo / health. Spawning and
// win/lose policy stay OUT of the arena — BasicGameSystem seeds a fixed pair of
// marksman drones; MeTaImmOrTaLSystem's LevelDirector seeds per-level rosters.
//
// Mechanics mined from the Dojo-Combat-Level-Concepts guide:
//   §1.4 hover / orbit,  §2.4 reflect-to-destroy,  §2.5 attack-token pacing,
//   §3.1/§3.3 buzzsaw lunge + hold-blade contact kill.
//
// gameplay-layer only (glm + Saber). No renderer, no persistence. All
// randomness is a member LCG, so the same tracking replay reproduces the same
// session.

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "gameplay/Saber.h"
#include "gameplay/combat/CombatCue.h"

namespace mdojo {

enum class DroneVariant {
    Marksman,  // hovers, fires deflectable bolts (ranged defense)
    Buzzsaw,   // telegraphs then lunges; killed by holding the blade in its path
};

enum class DroneState {
    Idle,        // hovering near anchor
    Telegraph,   // charging / revving before an attack (the readable "tell")
    Lunging,     // buzzsaw ballistic commit toward the player
    Recovering,  // drifting back to anchor after a whiff
};

struct Drone {
    glm::vec3 anchor{0.0f};    // hover-path centre
    glm::vec3 position{0.0f};
    float     phase      = 0.0f;
    float     shootIn    = 1.5f;  // seconds to next bolt (marksman)
    float     respawnIn  = 0.0f;  // seconds until respawn when !alive
    bool      alive      = true;
    DroneVariant variant = DroneVariant::Marksman;
    DroneState   state   = DroneState::Idle;
    float     stateTimer = 0.0f;  // FSM dwell timer (telegraph / recover / lunge)
    glm::vec3 lungeVel{0.0f};     // committed buzzsaw velocity while Lunging
};

struct Bolt {
    glm::vec3 position{0.0f};
    glm::vec3 velocity{0.0f};
    float     life      = 0.0f;
    int       shooter   = -1;    // drone index, for deflect-back targeting
    bool      active    = false;
    bool      deflected = false;
};

class CombatArena {
public:
    static constexpr std::size_t kMaxBolts = 12;

    static constexpr float kDroneRadius         = 0.18f;
    static constexpr float kDroneRespawnSeconds = 2.5f;
    static constexpr float kBoltSpeed           = 5.0f;
    static constexpr float kBoltRadius          = 0.03f;
    static constexpr float kBoltLifeSeconds     = 6.0f;
    static constexpr float kDeflectHomingRate   = 6.0f;  // 1/s steer onto shooter
    static constexpr float kPlayerHitRadius     = 0.28f;
    static constexpr float kOffHandBlockRadius  = 0.30f;  // generous guard "catch" radius
    static constexpr float kPlayerCapsuleDrop   = 1.3f;  // head down to hips
    static constexpr float kShootMinSeconds     = 1.3f;
    static constexpr float kShootMaxSeconds     = 2.6f;
    static constexpr float kChestDrop           = 0.35f; // head down to chest aim
    static constexpr float kMarksmanTelegraph   = 0.45f; // charge (whine + glow) before firing

    // Buzzsaw (intercept) tuning — doc §3.1.
    static constexpr float kLungeSpeed          = 3.2f;
    static constexpr float kLungeTelegraph      = 0.5f;   // rev time before commit
    static constexpr float kLungeIdleMin        = 0.4f;   // hover before telegraph
    static constexpr float kLungeRecover        = 1.1f;   // drift back after whiff
    static constexpr float kLungeTimeout        = 1.5f;   // give up an overshoot
    static constexpr float kBuzzsawContactRadius = 0.30f; // any saber touch kills
    static constexpr float kBuzzsawReachRadius   = 0.28f; // reaches the player

    // Attack-token pacing (doc §2.5): at most one drone may telegraph/fire at a
    // time, and a cooldown gaps successive attackers. Basic play leaves this
    // off (every marksman fires on its own timer, matching the original loop).
    struct Config {
        bool  autoRespawn    = true;   // dead drones respawn in place at anchor
        bool  useAttackToken = false;  // gate attacks through a single token
        float tokenCooldown  = 0.6f;   // seconds between successive attackers
    };

    // Everything the arena needs from the player each frame.
    struct Input {
        glm::vec3    head{0.0f};
        SaberSegment saber;
        bool         saberValid    = false;
        float        deflectRadius = 0.16f;
        double       appTime       = 0.0;
        float        dt            = 0.0f;
        // Off-hand guard: true while the left hand is raised into the same
        // "engaged" band movement/MovementCoverage.h already watches for its
        // OffHandPassive coaching nudge (kOffHandRaiseBandM). Wiring that same
        // read into combat turns a previously purely-advisory signal into a
        // real, in-fiction two-handed brace against ranged fire: hold the off
        // hand up and it can stop a marksman bolt outright, no blade required.
        bool         offHandGuardActive   = false;
        glm::vec3    offHandGuardPosition{0.0f};  // left controller world position
    };

    // Per-frame outcome the owning system scores against.
    struct Events {
        int deflections  = 0;  // bolts turned by the blade this frame
        int deflectKills = 0;  // drones killed by a returned bolt
        int contactKills = 0;  // buzzsaw drones sliced on the blade
        int playerHits   = 0;  // bolt or lunge that reached the player (total)
        int playerHitsLunge = 0;  // subset of playerHits caused by a buzzsaw
                                   // lunge (vs. a marksman bolt) — the two hit
                                   // kinds carry different damage, and a level
                                   // (e.g. Survival) can mix both variants in
                                   // the same frame, so the source must be
                                   // distinguishable, not just counted.
        int offHandBlocks = 0;  // bolts stopped by a raised off-hand guard —
                                 // no damage, no score, distinct from a
                                 // saber deflection (the bolt is simply
                                 // absorbed, not turned back on its shooter).
    };

    void setConfig(const Config& c) { m_config = c; }
    const Config& config() const { return m_config; }

    Drone& addDrone(DroneVariant variant, const glm::vec3& anchor, float phase) {
        Drone d;
        d.variant  = variant;
        d.anchor   = anchor;
        d.position = anchor;
        d.phase    = phase;
        d.shootIn  = kShootMinSeconds;
        m_drones.push_back(d);
        return m_drones.back();
    }

    // Wipe roster + bolts + token. Called on level transitions; safe because it
    // also clears bolts, so no bolt keeps a now-stale shooter index.
    void reset() {
        m_drones.clear();
        for (Bolt& b : m_bolts) b.active = false;
        m_cues.clear();
        m_tokenHolder = -1;
        m_tokenTimer  = 0.0f;
    }

    Events update(const Input& in) {
        Events ev;
        m_cues.clear();  // cues live for exactly one frame; the app drains them
        const glm::vec3 head  = in.head;
        const glm::vec3 chest = head - glm::vec3(0.0f, kChestDrop, 0.0f);
        const float t  = static_cast<float>(in.appTime);
        const float dt = in.dt;

        if (m_tokenHolder < 0 && m_tokenTimer > 0.0f) {
            m_tokenTimer = glm::max(0.0f, m_tokenTimer - dt);
        }

        for (std::size_t i = 0; i < m_drones.size(); ++i) {
            Drone& d = m_drones[i];
            if (!d.alive) {
                if (m_config.autoRespawn) {
                    d.respawnIn -= dt;
                    if (d.respawnIn <= 0.0f) {
                        d.alive      = true;
                        d.shootIn    = kShootMinSeconds;
                        d.state      = DroneState::Idle;
                        d.stateTimer = 0.0f;
                    }
                }
                continue;
            }
            if (d.variant == DroneVariant::Marksman) {
                updateMarksman(i, d, t, dt, chest);
            } else {
                updateBuzzsaw(i, d, t, dt, head, in, ev);
            }
        }

        updateBolts(in, head, ev);
        return ev;
    }

    const std::vector<Drone>& drones() const { return m_drones; }
    const std::array<Bolt, kMaxBolts>& bolts() const { return m_bolts; }
    // Presentation signals emitted during the most recent update() (audio tells,
    // and later haptics/VFX). Valid until the next update() clears them.
    const std::vector<CombatCue>& cues() const { return m_cues; }
    uint32_t deflections() const { return m_deflections; }
    uint32_t hitsTaken() const { return m_hitsTaken; }
    uint32_t kills() const { return m_kills; }  // drones destroyed (deflect + contact)
    uint32_t offHandBlocks() const { return m_offHandBlocks; }  // bolts stopped by the off-hand guard

    std::size_t aliveDrones() const {
        std::size_t n = 0;
        for (const Drone& d : m_drones) n += d.alive ? 1u : 0u;
        return n;
    }

    // Charge level 0→1 while a drone is telegraphing (rises across its wind-up),
    // else 0. The render layer flares the drone by this so the *audio* tell has a
    // matching *visual* tell; both variants share one definition.
    static float chargeGlow01(const Drone& d) {
        if (d.state != DroneState::Telegraph) return 0.0f;
        const float dur =
            (d.variant == DroneVariant::Buzzsaw) ? kLungeTelegraph : kMarksmanTelegraph;
        return dur > 0.0f ? glm::clamp(d.stateTimer / dur, 0.0f, 1.0f) : 0.0f;
    }

private:
    void updateMarksman(std::size_t i, Drone& d, float t, float dt,
                        const glm::vec3& chest) {
        // Hover continues regardless of state (the drone bobs while it charges).
        d.position = d.anchor +
            glm::vec3(std::sin(t * 0.8f + d.phase) * 0.7f,
                      std::sin(t * 1.3f + d.phase * 2.0f) * 0.3f,
                      std::sin(t * 0.5f + d.phase) * 0.4f);

        // Two-beat cycle so ranged attacks are *readable*, not instant (§2.2):
        //   Idle  → count down, claim the token, then start charging
        //   Telegraph → charge (whine + glow) for kMarksmanTelegraph, then fire
        if (d.state == DroneState::Telegraph) {
            d.stateTimer += dt;
            if (d.stateTimer >= kMarksmanTelegraph) {
                spawnBolt(static_cast<int>(i), d.position, chest);
                d.shootIn = kShootMinSeconds +
                            rand01() * (kShootMaxSeconds - kShootMinSeconds);
                d.state = DroneState::Idle;
                d.stateTimer = 0.0f;
                releaseToken(static_cast<int>(i));
            }
            return;
        }

        d.shootIn -= dt;
        if (d.shootIn > 0.0f) return;

        // Attack-token gate: claim the token before charging (or bail if another
        // drone holds it or the inter-attacker cooldown is still running), so at
        // most one drone telegraphs at a time (§2.5).
        if (m_config.useAttackToken) {
            if (m_tokenHolder >= 0 && m_tokenHolder != static_cast<int>(i)) return;
            if (m_tokenHolder < 0) {
                if (m_tokenTimer > 0.0f) return;
                m_tokenHolder = static_cast<int>(i);
            }
        }

        d.state = DroneState::Telegraph;
        d.stateTimer = 0.0f;
        m_cues.push_back({CueId::MarksmanCharge, d.position});  // the charge whine
    }

    void updateBuzzsaw(std::size_t i, Drone& d, float t, float dt,
                       const glm::vec3& head, const Input& in, Events& ev) {
        switch (d.state) {
        case DroneState::Idle: {
            d.position = d.anchor +
                glm::vec3(std::sin(t * 0.6f + d.phase) * 0.25f, 0.0f,
                          std::sin(t * 0.9f + d.phase) * 0.25f);
            d.stateTimer += dt;
            const bool tokenOk = !m_config.useAttackToken ||
                                 (m_tokenHolder < 0 && m_tokenTimer <= 0.0f);
            if (d.stateTimer > kLungeIdleMin && tokenOk) {
                if (m_config.useAttackToken) m_tokenHolder = static_cast<int>(i);
                d.state = DroneState::Telegraph;
                d.stateTimer = 0.0f;
                // §3.2 attack tell: a spatialised "buzzsaw rev" on the telegraph
                // so the player hears the threat direction before it commits.
                m_cues.push_back({CueId::BuzzsawRev, d.position});
            }
            break;
        }
        case DroneState::Telegraph: {
            d.stateTimer += dt;
            if (d.stateTimer >= kLungeTelegraph) {
                const glm::vec3 to = head - d.position;
                const float len = glm::length(to);
                d.lungeVel = (len > 1.0e-4f ? to / len : glm::vec3(0, 0, -1)) * kLungeSpeed;
                d.state = DroneState::Lunging;
                d.stateTimer = 0.0f;
                m_cues.push_back({CueId::BuzzsawLunge, d.position});  // the commit whoosh
            }
            break;
        }
        case DroneState::Lunging: {
            d.position += d.lungeVel * dt;
            d.stateTimer += dt;
            // Any saber touch kills — hold the blade in the flight path (§3.3).
            if (in.saberValid &&
                segmentPointDistance(in.saber, d.position) <= kBuzzsawContactRadius) {
                killDrone(d);
                ++ev.contactKills;
                releaseToken(static_cast<int>(i));
                break;
            }
            if (glm::length(head - d.position) <= kBuzzsawReachRadius) {
                ++ev.playerHits;
                ++ev.playerHitsLunge;
                m_cues.push_back({CueId::PlayerHit, head});
                d.state = DroneState::Recovering;
                d.stateTimer = 0.0f;
                releaseToken(static_cast<int>(i));
                break;
            }
            if (d.stateTimer > kLungeTimeout) {
                d.state = DroneState::Recovering;
                d.stateTimer = 0.0f;
                releaseToken(static_cast<int>(i));
            }
            break;
        }
        case DroneState::Recovering: {
            d.stateTimer += dt;
            d.position = glm::mix(d.position, d.anchor,
                                  glm::clamp(4.0f * dt, 0.0f, 1.0f));
            if (d.stateTimer >= kLungeRecover) {
                d.state = DroneState::Idle;
                d.stateTimer = 0.0f;
            }
            break;
        }
        }
    }

    void updateBolts(const Input& in, const glm::vec3& head, Events& ev) {
        const float dt = in.dt;
        const SaberSegment player{head, head - glm::vec3(0.0f, kPlayerCapsuleDrop, 0.0f)};

        for (Bolt& b : m_bolts) {
            if (!b.active) continue;
            b.position += b.velocity * dt;
            b.life -= dt;
            if (b.life <= 0.0f) { b.active = false; continue; }

            if (!b.deflected && in.saberValid &&
                segmentPointDistance(in.saber, b.position) <= in.deflectRadius) {
                b.deflected = true;
                ++m_deflections;
                ++ev.deflections;
                m_cues.push_back({CueId::BoltDeflect, b.position});
                // Arcade deflection: straight back at the shooter.
                const Drone& shooter = m_drones[b.shooter];
                const glm::vec3 back = shooter.position - b.position;
                const float len = glm::length(back);
                b.velocity = (len > 1.0e-4f)
                    ? back / len * kBoltSpeed * 1.3f
                    : -b.velocity;
                continue;
            }

            if (b.deflected && b.shooter >= 0) {
                Drone& shooter = m_drones[b.shooter];
                if (shooter.alive) {
                    // Steer onto the (moving) shooter so a clean deflect is a
                    // satisfying kill, Vader-Immortal style.
                    const glm::vec3 to = shooter.position - b.position;
                    const float toLen = glm::length(to);
                    if (toLen > 1.0e-4f) {
                        const float speed = glm::length(b.velocity);
                        const float k = glm::clamp(kDeflectHomingRate * dt, 0.0f, 1.0f);
                        b.velocity = glm::normalize(
                            glm::mix(b.velocity / speed, to / toLen, k)) * speed;
                    }
                    if (toLen <= kDroneRadius + kBoltRadius) {
                        killDrone(shooter);
                        b.active = false;
                        ++ev.deflectKills;
                        continue;
                    }
                }
            }

            // A raised off-hand guard gets first say over an incoming bolt: it
            // absorbs the shot outright (no damage, no score) rather than
            // turning it back on its shooter like a saber deflection does.
            // Checked before the player-hit radius below so a well-timed guard
            // stops a bolt that would otherwise have connected.
            if (!b.deflected && in.offHandGuardActive &&
                glm::length(b.position - in.offHandGuardPosition) <= kOffHandBlockRadius) {
                b.active = false;
                ++m_offHandBlocks;
                ++ev.offHandBlocks;
                m_cues.push_back({CueId::OffHandBlock, b.position});
                continue;
            }

            if (!b.deflected &&
                segmentPointDistance(player, b.position) <= kPlayerHitRadius) {
                b.active = false;
                ++m_hitsTaken;
                ++ev.playerHits;
                m_cues.push_back({CueId::PlayerHit, b.position});
            }
        }
    }

    void spawnBolt(int shooter, const glm::vec3& from, const glm::vec3& at) {
        for (Bolt& b : m_bolts) {
            if (b.active) continue;
            const glm::vec3 spread((rand01() - 0.5f) * 0.24f,
                                   (rand01() - 0.5f) * 0.24f,
                                   (rand01() - 0.5f) * 0.24f);
            const glm::vec3 dir = at + spread - from;
            const float len = glm::length(dir);
            if (len < 1.0e-4f) return;
            b.position  = from;
            b.velocity  = dir / len * kBoltSpeed;
            b.life      = kBoltLifeSeconds;
            b.shooter   = shooter;
            b.active    = true;
            b.deflected = false;
            m_cues.push_back({CueId::BoltFire, from});
            return;
        }
    }

    void killDrone(Drone& d) {
        d.alive      = false;
        d.respawnIn  = kDroneRespawnSeconds;
        d.state      = DroneState::Idle;
        d.stateTimer = 0.0f;
        ++m_kills;  // the sole drone-destruction path (deflect-kill or contact-kill)
        m_cues.push_back({CueId::DroneDestroyed, d.position});
    }

    void releaseToken(int i) {
        if (m_tokenHolder == i) {
            m_tokenHolder = -1;
            m_tokenTimer  = m_config.tokenCooldown;
        }
    }

    float rand01() {
        m_rng = m_rng * 1664525u + 1013904223u;
        return static_cast<float>(m_rng >> 8) * (1.0f / 16777216.0f);
    }

    Config m_config{};
    std::vector<Drone> m_drones;
    std::array<Bolt, kMaxBolts> m_bolts{};
    std::vector<CombatCue> m_cues;  // presentation signals for the frame
    uint32_t m_deflections   = 0;
    uint32_t m_hitsTaken     = 0;
    uint32_t m_kills         = 0;
    uint32_t m_offHandBlocks = 0;
    int      m_tokenHolder = -1;    // drone index holding the attack token, -1 free
    float    m_tokenTimer  = 0.0f;  // inter-attacker cooldown remaining
    uint32_t m_rng         = 0xBADC0DEu;
};

}  // namespace mdojo

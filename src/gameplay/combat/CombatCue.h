#pragma once

// CombatCue — a presentation signal emitted by the arena, distinct from scoring.
//
// The arena produces two per-frame outputs with different consumers:
//   • Events  — scoring deltas (deflections, kills, hits) the owning *game
//               system* folds into score / combo / hull. Fixed POD, by value.
//   • Cues    — "something worth announcing happened *here*": a variable-length
//               list of (what, where) the *presentation* layer turns into sound
//               (and, later, haptics or VFX). Backend-free data — the arena has
//               no idea whether a cue becomes a buzzsaw rev or nothing at all.
//
// This is the same one-way discipline the renderer already follows: gameplay
// owns truth and merely *describes* what happened; consumers decide how to show
// it. Cues carry a world position so a stereo/HRTF mixer can place the sound —
// which is the whole point of the §3.2 attack tell: you hear which direction the
// next attack comes from without having to see it.

#include <glm/glm.hpp>

namespace mdojo {

enum class CueId {
    MarksmanCharge,  // §2.2 ranged telegraph — the "charge whine" before a shot
    BuzzsawRev,      // §3.2 melee telegraph — the readable "revving" warning
    BuzzsawLunge,    // the commit: the drone whooshes toward the player
    BoltFire,        // a marksman bolt leaves the barrel
    BoltDeflect,     // the saber turned a bolt
    DroneDestroyed,  // a drone died (deflect-kill or contact-kill)
    PlayerHit,       // a bolt or lunge reached the player
    OffHandBlock,    // a raised off-hand guard stopped a bolt (no damage, no kill)
};

struct CombatCue {
    CueId     id;
    glm::vec3 position{0.0f};  // world position of the event, for spatialization
};

}  // namespace mdojo

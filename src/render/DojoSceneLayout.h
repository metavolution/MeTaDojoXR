#pragma once

// Scene placement rules for the desktop dojo preview.
//
// These are authored presentation transforms. They deliberately live outside
// the app loop so asset-specific placement knowledge does not blur lifecycle,
// tracking, or gameplay ownership.

#include <cstddef>
#include <cstdint>
#include <string>

#include "assets/DojoAssetLibrary.h"
#include "render/DojoRenderState.h"

namespace mdojo {

// Shared vertical anchor. dojoRoomPlacement lifts the glb by kDojoRoomFloorLift;
// the interior deck the player stands on ends up at kDojoDeckY in world space.
//
// The deck height is MEASURED, not read from the asset AABB: room01-complete.glb's
// AABB is dominated by its huge space-backdrop plane (half-extent ~45 in Y), so
// aabbMin ≈ -38 — nowhere near the interior floor. There is no per-mesh "floor"
// bound exposed to isolate it. Expressing the deck relative to the shared lift is
// the robust compromise: re-placing the room (changing the lift) moves the hex
// floor overlay with it automatically, and the one measured offset is documented
// here rather than buried as a magic number in the overlay transform.
inline constexpr float kDojoRoomFloorLift = 2.24f;
inline constexpr float kDojoDeckY         = kDojoRoomFloorLift - 1.64f;  // ≈ 0.60

// ── Room envelope: the shared spatial spec every procedural piece reads ───
//
// The desktop preview composes several *procedural* environment pieces — the
// hex-tiled deck, the energy grout, the starfield, and (new) the LED light bars
// — plus an OPTIONAL room glb. To keep those pieces working whether or not a glb
// is loaded (fully procedural --basic-game vs. an authored hall), they must not
// hard-code positions; they read this envelope instead. It is the one place that
// answers "where is the floor / ceiling / how big is the play space", so a future
// fully-procedural room, or a per-asset override derived from a *trusted* bound,
// slots in by producing a different envelope — no piece changes.
struct DojoRoomEnvelope {
    float floorY   = kDojoDeckY;             // deck height (hex floor sits here)
    float ceilingY = kDojoDeckY + 4.0f;      // for ceiling / upper-wall LED bars
    float halfX    = 7.0f;                    // interior footprint half-width
    float halfZ    = 10.0f;                   // interior footprint half-depth
    float forwardZ = -2.0f;                   // footprint centre (matches the deck nudge)
};

// Per-room envelope selection. The glb AABB is backdrop-polluted (see kDojoDeckY)
// so envelopes are authored per asset. An empty path = the fully-procedural room
// (no glb): a clean box sized for the shell. A known glb returns dimensions tuned
// so the LED bars hug *its* interior walls. Unknown assets fall back to the
// authored default. New rooms slot in as another branch — no piece changes.
inline DojoRoomEnvelope dojoRoomEnvelope(const std::string& roomAssetPath) {
    DojoRoomEnvelope e;  // authored default
    if (roomAssetPath.empty()) {
        e.halfX = 6.0f;  e.halfZ = 9.0f;   e.ceilingY = kDojoDeckY + 4.6f;  // procedural box
    } else if (roomAssetPath.find("room01") != std::string::npos) {
        e.halfX = 7.5f;  e.halfZ = 11.0f;  e.ceilingY = kDojoDeckY + 4.2f;  // fit to room01
    }
    return e;
}

inline mgfx::math::mat4 dojoRoomPlacement() {
    using namespace mgfx;

    // room01-complete.glb is authored human-scale (about a 30m hall), but its
    // AABB includes a huge space backdrop. Keep native scale, lift the
    // interior floor to the shared deck anchor, and rotate so the hall extends
    // in front of the player.
    return glm::rotate(glm::translate(math::mat4(1.0f),
                                      math::vec3(0.0f, kDojoRoomFloorLift, 0.0f)),
                       glm::pi<float>(), math::vec3(0.0f, 1.0f, 0.0f));
}

// Placement for the procedural hex-tiled floor overlay (render/DojoHexFloor.h).
// dojoRoomPlacement lifts the glb interior floor to y≈0, so the overlay sits a
// hair above that ("one pixel higher") to tile the visible deck without
// z-fighting, nudged forward so the pattern covers the play space receding into
// the hall. Also serves as the whole floor when the room asset is missing.
inline mgfx::math::mat4 dojoHexFloorPlacement() {
    using namespace mgfx;
    // Anchored to the shared deck height (derived from the room's placement lift),
    // nudged forward so the tiling covers the play space receding into the hall.
    return glm::translate(math::mat4(1.0f), math::vec3(0.0f, kDojoDeckY, -2.0f));
}

// ── Starfield background (render/DojoStarfield.h) ────────────────────────
// Configurable static-or-drifting starfield. spinRadPerSec = 0 → a fixed field;
// a small positive value gives a slow "the station is rotating" drift. The spin
// is fed SIM time (deterministic under replay) so the visual goldens stay stable.
struct DojoStarfieldConfig {
    bool             enabled       = true;
    float            spinRadPerSec = 0.006f;                      // ~1 turn / 17 min
    mgfx::math::vec3 spinAxis      = mgfx::math::vec3(0.08f, 1.0f, 0.04f);
};

inline mgfx::math::mat4 dojoStarfieldTransform(float timeSeconds,
                                               const DojoStarfieldConfig& cfg) {
    using namespace mgfx;
    if (!cfg.enabled || cfg.spinRadPerSec == 0.0f) return math::mat4(1.0f);
    return glm::rotate(math::mat4(1.0f), timeSeconds * cfg.spinRadPerSec,
                       glm::normalize(cfg.spinAxis));
}

// Authored composition for the fixed desktop-preview camera (non-basic-game
// modes; --basic-game overrides with a head-following view every frame).
// Plain struct, not mgfx::Camera, so the layout contract test can validate
// composition invariants without pulling in the engine.
struct DojoPreviewCamera {
    mgfx::math::vec3 eye;
    mgfx::math::vec3 target;
    float fovYRad;
};

inline DojoPreviewCamera dojoPreviewCamera() {
    using namespace mgfx;
    // Standing eye height, pulled back and slightly raised so the frame reads
    // as "inside the hall": floor visible below, hall receding ahead, and the
    // mock-saber play space (target at ~(0.3, 1.0, 0)) centred in the shot.
    // Over-the-shoulder player view: close enough that the saber and target
    // dominate the frame (they ARE the game), far enough to keep floor and
    // hall context. Aimed at the centre of SimpleDojoMode's target spawn
    // ring (x∈[-0.40,0.45], y∈[1.15,1.35], z∈[-0.80,-0.35]) so every spawn
    // spot stays in frame; keeps the horizon high enough that foreground
    // floor doesn't dominate the shot.
    return DojoPreviewCamera{
        .eye     = math::vec3(0.0f, 1.50f, 1.6f),
        .target  = math::vec3(0.10f, 1.20f, -0.6f),
        .fovYRad = math::radians(55.0f),
    };
}

// ── Room material dressing ──────────────────────────────────────────────
//
// room01-complete.glb ships zero textures and near-gray base colors (asset
// gap diagnosed 2026-07-10), so the hall reads flat. The draw seam already
// forwards a per-object multiplicative `baseColorTint`
// (render/DojoMGFXBridge.h), so the cheapest charter-compliant dressing is
// an authored tint per source *material* — objects sharing a material stay
// coherent, and no mGFX or asset change is needed.
//
// Material index 0 is deliberately left at identity: the untouched material
// both anchors the palette against the asset's authored look and proves the
// default tint path stays bit-identical (visual-golden trust check).
inline mgfx::math::vec4 dojoRoomDressingTint(std::uint32_t materialIndex) {
    using namespace mgfx;
    // Purposeful, asset-aware palette for the textureless hall. room01-complete.glb
    // ships ZERO textures (asset gap, see docu/mgfx-head-issues.md), and several
    // materials have no base color at all → they default to white and blow out.
    // The worst offender is material 0, "outer space wallpapers": a giant
    // background plane (~33k×17k) that rendered as flat white — the washed-out
    // "sky" and the white voids the eye reads as *holes / missing parts* of the
    // room. Rather than a decorative warm-wood cycle (the reverted 2026-07-10
    // dressing that browned the floor), this maps each source material to what it
    // physically is, multiplicatively on its native base:
    //   0  outer space wallpapers → deep space  (kills the white voids/backdrop)
    //   3  Red Lights             → red strips   (were defaulting to white)
    //   else (Mat.002/004/006/Door/default) → identity: native gray structure.
    // The gray *hexagon-tiled* floor and a real starfield still require a textured
    // re-export — tinting can't add a pattern. This is the cheapest charter-
    // compliant win (one tint table, no mGFX or asset change) that makes the bare
    // asset read as an intentional "energy dojo in space" instead of a gray box.
    // Material→surface map, pinned empirically with a per-material debug-hue
    // probe (2026-07-11): 0 = "outer space wallpapers" wall screens (right
    // console), 1 = floor + hall structure, 3 = "Red Lights" strips, the rest
    // = gray trim/panels. Only the light strips need help — they have no base
    // color (default white) so they read as dull white; a red multiply restores
    // the accent. Everything else keeps its native gray (identity), and the
    // *sky* is handled by the atmosphere (DojoEnvironment), not here — the
    // washed-out background was the bright analytical sky, not a material.
    // The gray hexagon-tiled floor still needs a textured re-export (asset gap).
    switch (materialIndex) {
        case 3:  return math::vec4(1.00f, 0.13f, 0.10f, 1.0f);  // "Red Lights": red accent strips
        default: return math::vec4(1.0f);                        // native gray structure / screens
    }
}

// One-time, construction-only application (DojoScene ctor). SceneHandle is
// caller-owned after adopt; writing `baseColorTint` here keeps the per-frame
// draw path untouched — the bridge just forwards whatever is stored.
inline void applyDojoRoomDressing(mgfx::scene::SceneHandle& room) {
    for (auto& o : room.objects) {
        o.baseColorTint = dojoRoomDressingTint(o.materialIndex);
    }
}

inline mgfx::math::vec3 dojoSaberModelBladeAxis() {
    // Measured from the saber GLB's Cilindro_0 node matrix: the authored blade
    // leans in display pose and must be rotated onto grip -Z.
    return glm::normalize(mgfx::math::vec3(0.429f, 0.741f, -0.513f));
}

inline mgfx::math::mat4 dojoSaberHandleFit(const LoadedAsset& saber) {
    return (saber.valid && saber.hasBounds)
        ? saberModelFitToGrip(saber.aabbMin, saber.aabbMax, dojoSaberModelBladeAxis())
        : mgfx::math::mat4(1.0f);
}

}  // namespace mdojo

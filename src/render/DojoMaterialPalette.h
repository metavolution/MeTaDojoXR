#pragma once

// Central material palette for the desktop dojo preview.
//
// DojoApp owns lifecycle and frame orchestration; this render helper owns the
// small, stable set of presentation materials used by the current scene.

#include "mgfx/Engine.h"

namespace mdojo {

struct DojoMaterialPalette {
    mgfx::MaterialHandle floor;
    mgfx::MaterialHandle hexFloor;
    mgfx::MaterialHandle hexGlow;
    mgfx::MaterialHandle starfield;
    mgfx::MaterialHandle roomShell;
    mgfx::MaterialHandle fallbackHandle;
    mgfx::MaterialHandle offHandMarker;
    mgfx::MaterialHandle blade;
    mgfx::MaterialHandle target;
    mgfx::MaterialHandle targetHit;
    mgfx::MaterialHandle drone;
    mgfx::MaterialHandle bolt;
};

inline DojoMaterialPalette createDojoMaterialPalette(mgfx::Engine& engine) {
    using namespace mgfx;

    DojoMaterialPalette out{};

    pbr::Material floorMtl{};
    floorMtl.baseColorFactor = math::vec4(0.22f, 0.20f, 0.18f, 1.0f);
    floorMtl.metallic        = 0.0f;
    floorMtl.roughness       = 0.85f;
    out.floor = engine.materials()->createMaterial(floorMtl);

    pbr::Material cubeMtl{};
    cubeMtl.baseColorFactor = math::vec4(0.80f, 0.30f, 0.15f, 1.0f);
    cubeMtl.metallic        = 0.1f;
    cubeMtl.roughness       = 0.5f;
    out.fallbackHandle = engine.materials()->createMaterial(cubeMtl);

    // Left-controller proxy: a small unlit cyan cue, intentionally distinct
    // from the warm saber handle and combat targets. It is tracking feedback,
    // not an in-world gameplay object.
    pbr::Material handMarkerMtl{};
    handMarkerMtl.baseColorFactor  = math::vec4(0.12f, 0.75f, 1.0f, 1.0f);
    handMarkerMtl.unlit            = true;
    handMarkerMtl.emissiveFactor   = math::vec3(0.08f, 0.55f, 0.9f);
    handMarkerMtl.emissiveStrength = 1.5f;
    out.offHandMarker = engine.materials()->createMaterial(handMarkerMtl);

    // Procedural hex-floor overlay (render/DojoHexFloor.h): a WHITE base so the
    // per-vertex tile/grout colors baked into the mesh show through unmodulated
    // (albedo = COLOR_0 × baseColor). Non-metallic, medium-rough — a matte tiled
    // deck that takes the hall's directional key without specular hotspots.
    pbr::Material hexFloorMtl{};
    hexFloorMtl.baseColorFactor = math::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    hexFloorMtl.metallic        = 0.0f;
    hexFloorMtl.roughness       = 0.7f;
    out.hexFloor = engine.materials()->createMaterial(hexFloorMtl);

    // Starfield (render/DojoStarfield.h): UNLIT so each star renders at its baked
    // per-vertex brightness/tint regardless of the hall's lights (mesh.frag reads
    // Material.unlit → base-color-only). White base lets COLOR_0 through; the
    // bright stars (>1) bloom.
    pbr::Material starMtl{};
    starMtl.baseColorFactor = math::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    starMtl.unlit           = true;
    out.starfield = engine.materials()->createMaterial(starMtl);

    // Energy-grout glow (render/DojoHexFloor.h buildDojoHexGlow): UNLIT white base
    // so the bright seam color baked into COLOR_0 shows and blooms, independent of
    // the hall lights.
    pbr::Material glowMtl{};
    glowMtl.baseColorFactor = math::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    glowMtl.unlit           = true;
    out.hexGlow = engine.materials()->createMaterial(glowMtl);

    // Procedural room shell (render/DojoRoomShell.h): LIT cool-gray walls (white
    // base × the mesh's baked wall color) so the procedural hall shades like the
    // glb room did. Matte, non-metallic.
    pbr::Material shellMtl{};
    shellMtl.baseColorFactor = math::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    shellMtl.metallic        = 0.0f;
    shellMtl.roughness       = 0.85f;
    out.roomShell = engine.materials()->createMaterial(shellMtl);

    // Saber blade: white emissive core (charter: simplest approximation).
    pbr::Material bladeMtl{};
    bladeMtl.baseColorFactor  = math::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    bladeMtl.roughness        = 0.3f;
    bladeMtl.emissiveFactor   = math::vec3(0.9f, 0.95f, 1.0f);
    bladeMtl.emissiveStrength = 6.0f;
    out.blade = engine.materials()->createMaterial(bladeMtl);

    pbr::Material targetMtl{};
    targetMtl.baseColorFactor  = math::vec4(0.85f, 0.15f, 0.10f, 1.0f);
    targetMtl.roughness        = 0.4f;
    targetMtl.emissiveFactor   = math::vec3(0.6f, 0.08f, 0.05f);
    targetMtl.emissiveStrength = 1.5f;
    out.target = engine.materials()->createMaterial(targetMtl);

    pbr::Material targetHitMtl{};
    targetHitMtl.baseColorFactor  = math::vec4(1.0f, 0.75f, 0.20f, 1.0f);
    targetHitMtl.emissiveFactor   = math::vec3(1.0f, 0.65f, 0.15f);
    targetHitMtl.emissiveStrength = 8.0f;
    out.targetHit = engine.materials()->createMaterial(targetHitMtl);

    // Training drone: gunmetal shell with a faint red glow.
    pbr::Material droneMtl{};
    droneMtl.baseColorFactor  = math::vec4(0.25f, 0.26f, 0.30f, 1.0f);
    droneMtl.metallic         = 0.8f;
    droneMtl.roughness        = 0.35f;
    droneMtl.emissiveFactor   = math::vec3(0.8f, 0.10f, 0.05f);
    droneMtl.emissiveStrength = 1.2f;
    out.drone = engine.materials()->createMaterial(droneMtl);

    // Blaster bolt: hot red tracer. Emissive is deliberately kept in a range
    // where the *red channel* saturates but green/blue stay low, so the core
    // reads saturated red rather than clipping to white. At strength 10 the
    // effective emissive was (10, 1.5, 0.8) — well past the display range on
    // all three channels, so exposure+tonemap drove the core to white (the
    // drone, at strength 1.2, stayed in-gamut and read red). Strength 3 gives
    // (3.0, 0.45, 0.24): red still blooms hot, green/blue stay sub-unity, so
    // the tracer tonemaps to red-with-a-bright-core instead of white.
    pbr::Material boltMtl{};
    boltMtl.baseColorFactor  = math::vec4(1.0f, 0.25f, 0.15f, 1.0f);
    boltMtl.roughness        = 0.3f;
    boltMtl.emissiveFactor   = math::vec3(1.0f, 0.15f, 0.08f);
    boltMtl.emissiveStrength = 3.0f;
    out.bolt = engine.materials()->createMaterial(boltMtl);

    return out;
}

}  // namespace mdojo

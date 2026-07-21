#pragma once

// Everything the desktop dojo preview draws with, gathered in one place:
// the two glTF assets (hall + saber handle), their authored placements, the
// procedural fallback/primitive meshes, and the material palette. Extracted
// from DojoApp::run() so scene bring-up is one named constructor instead of
// forty lines of setup interleaved with lifecycle code — and so the frame
// loop's draw lambda can say what it means:
//
//     scene.drawEnvironment(draw);                       // static world
//     drawDojoGameplay(draw, scene.gameplayDraw(), ...); // dynamic combat
//
// FAULT TOLERANCE (charter: the game must still run when assets are
// missing): each asset degrades independently — no hall means a procedural
// floor plane (spatial grounding is what matters for training), no saber
// model means an orange grip cube (the emissive blade, the part that IS the
// game, is always procedural). Construction never fails; it only warns.
//
// Owns GPU resources (meshes, adopted scenes), so it is created after the
// Engine and must be destroyed before it — declare it inside run(), after
// `engine`. Non-copyable/non-movable: there is exactly one scene, and the
// draw-resource struct hands out pointers to members.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "assets/DojoAssetLibrary.h"
#include "mgfx/Engine.h"
#include "render/DojoGameplayDraw.h"
#include "render/DojoHexFloor.h"
#include "render/DojoLedBars.h"
#include "render/DojoMGFXBridge.h"
#include "render/DojoMaterialPalette.h"
#include "render/DojoRoomShell.h"
#include "render/DojoSceneLayout.h"
#include "render/DojoStarfield.h"

namespace mdojo {

// Runtime toggles/counts for the procedural visual kit, populated from AppOptions
// (--no-glow, --stars=N, --animated-dojo, …). The room glb vs. procedural-shell
// choice is NOT here — it is expressed by passing an empty roomAssetPath.
struct DojoVisualConfig {
    bool          hexGlow     = true;
    bool          ledBars     = true;
    bool          starfield   = true;
    std::uint32_t starCount   = 1500;
    std::uint32_t nebulaCount = 5;
    bool          animated    = false;   // pulse the glow + LED bars over sim time
};

namespace detail {
inline LoadedAsset loadRoomOrEmpty(DojoAssetLibrary& assets, mgfx::Engine& engine,
                                   const std::string& path) {
    if (path.empty()) return LoadedAsset{};  // --procedural-room: no glb
    return assets.load(engine, path);
}
inline StarfieldParams starfieldParamsFor(const DojoVisualConfig& v) {
    StarfieldParams sp;
    sp.starCount   = (v.starfield && v.starCount > 0) ? v.starCount : 1u;  // ≥1 verts
    sp.nebulaCount = v.starfield ? v.nebulaCount : 0u;
    return sp;
}
}  // namespace detail

class DojoScene {
public:
    DojoScene(mgfx::Engine& engine,
              const std::string& roomAssetPath,
              const std::string& saberAssetPath,
              const DojoVisualConfig& vis = {})
        : m_vis(vis),
          m_room(detail::loadRoomOrEmpty(m_assets, engine, roomAssetPath)),
          m_saber(m_assets.load(engine, saberAssetPath)),
          // The shared spatial spec every procedural piece reads (per-room; empty
          // path selects the procedural-box envelope).
          m_envelope(dojoRoomEnvelope(roomAssetPath)),
          // Placements are pure functions of the loaded bounds (authored in
          // DojoSceneLayout.h — presentation knowledge stays out of the loop).
          m_roomPlacement(dojoRoomPlacement()),
          m_saberHandleFit(dojoSaberHandleFit(m_saber)),
          // Procedural hex-tiled floor overlay (the glb ships no floor texture)
          // plus its glowing "energy grout" companion.
          m_hexFloor(buildDojoHexFloor(engine.context())),
          m_hexGlow(buildDojoHexGlow(engine.context())),
          // Retrofuturism LED light bars + procedural room shell, both placed from
          // the shared envelope so they read with or without a room glb.
          m_ledBars(buildDojoLedBars(engine.context(), m_envelope)),
          m_roomShell(buildDojoRoomShell(engine.context(), m_envelope)),
          // Procedural starfield background (the hall opens onto space).
          m_starfield(buildDojoStarfield(engine.context(), detail::starfieldParamsFor(vis))),
          m_cube(mgfx::vk::Mesh::makeCube(engine.context())),
          // Unit primitives, scaled per draw: one cylinder serves saber blade
          // AND blaster bolts; one sphere serves target AND drones.
          m_blade(mgfx::vk::Mesh::makeCylinder(engine.context(), 1.0f, 1.0f, 16)),
          m_sphere(mgfx::vk::Mesh::makeSphere(engine.context(), 1.0f)),
          m_materials(createDojoMaterialPalette(engine)) {
        if (m_room.valid) {
            // Construction-only presentation dressing for a geometry-only hall
            // (or the default textureless room); the draw path is unchanged.
            applyDojoRoomDressing(m_room.handle);
            if (m_room.textureCount == 0) {
                std::printf("[mdojoxr] room has no texture sources — procedural hex deck remains active");
                if (m_vis.ledBars) std::printf(", LEDs enabled");
                if (m_vis.starfield) std::printf(", starfield enabled");
                std::printf("\n");
            }
        } else {
            std::fprintf(stderr,
                         "[mdojoxr] no room glb — procedural shell + hex deck\n");
        }
        if (!m_saber.valid) {
            std::fprintf(stderr,
                         "[mdojoxr] saber handle unavailable — using procedural cube fallback\n");
        }
    }

    DojoScene(const DojoScene&) = delete;
    DojoScene& operator=(const DojoScene&) = delete;

    // The static world: the glTF hall at its authored placement, or the
    // bare floor plane when the asset failed to load.
    void drawEnvironment(mgfx::Drawable& draw, float timeSeconds) {
        // --animated-dojo: gently pulse the unlit emissive pieces over sim time
        // (deterministic under replay). Offset phases/rates so grout and bars
        // breathe independently. Identity (1.0) when static.
        float glowPulse = 1.0f, ledPulse = 1.0f;
        if (m_vis.animated) {
            glowPulse = 1.0f + 0.35f * std::sin(timeSeconds * 2.2f);
            ledPulse  = 1.0f + 0.28f * std::sin(timeSeconds * 1.3f + 1.1f);
        }
        const auto tint = [](float s) { return mgfx::math::vec4(s, s, s, 1.0f); };

        // Starfield first, far behind everything (unlit; the dark atmosphere sky
        // fills the gaps between stars). timeSeconds is SIM time so a drifting
        // field stays deterministic under replay.
        if (m_vis.starfield && m_starfieldCfg.enabled) {
            draw.draw(m_starfield, m_materials.starfield,
                      dojoStarfieldTransform(timeSeconds, m_starfieldCfg),
                      mgfx::math::vec4(1.0f), mgfx::pbr::RenderMode::Full,
                      /*featureFlags=*/0, /*doubleSided=*/true);
        }
        if (m_room.valid) {
            drawSceneHandle(draw, m_room.handle, m_roomPlacement);
        } else {
            // Fully-procedural room: lit gray shell (walls) from the envelope.
            draw.draw(m_roomShell, m_materials.roomShell, mgfx::math::mat4(1.0f),
                      mgfx::math::vec4(1.0f), mgfx::pbr::RenderMode::Full,
                      /*featureFlags=*/0, /*doubleSided=*/true);
        }
        // Procedural hex-tiled deck (double-sided; free of winding fragility). It
        // stands in as the whole floor when there is no room glb.
        draw.draw(m_hexFloor, m_materials.hexFloor, dojoHexFloorPlacement(),
                  mgfx::math::vec4(1.0f), mgfx::pbr::RenderMode::Full,
                  /*featureFlags=*/0, /*doubleSided=*/true);
        // Glowing energy grout: unlit bright seams a hair above the deck.
        if (m_vis.hexGlow) {
            draw.draw(m_hexGlow, m_materials.hexGlow, dojoHexFloorPlacement(),
                      tint(glowPulse), mgfx::pbr::RenderMode::Full,
                      /*featureFlags=*/0, /*doubleSided=*/true);
        }
        // Retrofuturism LED light bars (unlit, world-space from the envelope).
        if (m_vis.ledBars) {
            draw.draw(m_ledBars, m_materials.hexGlow, mgfx::math::mat4(1.0f),
                      tint(ledPulse), mgfx::pbr::RenderMode::Full,
                      /*featureFlags=*/0, /*doubleSided=*/true);
        }
    }

    // Pointer bundle for the gameplay draw helpers (render/DojoGameplayDraw.h).
    // Pointers into *this — valid exactly as long as the scene, which outlives
    // the frame loop by construction.
    DojoGameplayDrawResources gameplayDraw() {
        return DojoGameplayDrawResources{
            .saberAsset             = &m_saber,
            .saberHandleFit         = &m_saberHandleFit,
            .fallbackCube           = &m_cube,
            .bladeMesh              = &m_blade,
            .sphereMesh             = &m_sphere,
            .fallbackHandleMaterial = m_materials.fallbackHandle,
            .offHandMarkerMaterial  = m_materials.offHandMarker,
            .bladeMaterial          = m_materials.blade,
            .targetMaterial         = m_materials.target,
            .targetHitMaterial      = m_materials.targetHit,
            .droneMaterial          = m_materials.drone,
            .boltMaterial           = m_materials.bolt,
        };
    }

private:
    DojoAssetLibrary m_assets;
    DojoVisualConfig m_vis;
    LoadedAsset m_room;
    LoadedAsset m_saber;
    DojoRoomEnvelope m_envelope;
    mgfx::math::mat4 m_roomPlacement;
    mgfx::math::mat4 m_saberHandleFit;
    mgfx::vk::Mesh m_hexFloor;
    mgfx::vk::Mesh m_hexGlow;
    mgfx::vk::Mesh m_ledBars;
    mgfx::vk::Mesh m_roomShell;
    mgfx::vk::Mesh m_starfield;
    DojoStarfieldConfig m_starfieldCfg{};
    mgfx::vk::Mesh m_cube;
    mgfx::vk::Mesh m_blade;
    mgfx::vk::Mesh m_sphere;
    DojoMaterialPalette m_materials;
};

}  // namespace mdojo

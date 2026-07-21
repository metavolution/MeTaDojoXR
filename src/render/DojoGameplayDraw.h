#pragma once

// Presentation-only draw helpers for the current combat state.
//
// Gameplay owns truth (a `GameSystem`: its `CombatArena`, saber segment, and
// optional practice `Target`); this file only translates that state into mGFX
// draw submissions. Retargeting these helpers onto the CombatArena + GameSystem
// seam (instead of the concrete SimpleDojoMode) is what lets both game systems
// render through one narrow path, and keeps `DojoApp::run` free of per-feature
// draw detail.

#include "assets/DojoAssetLibrary.h"
#include "gameplay/GameSystem.h"
#include "gameplay/SaberController.h"
#include "mgfx/Engine.h"
#include "render/DojoMGFXBridge.h"
#include "render/DojoRenderState.h"
#include "tracking/TrackingFrame.h"

namespace mdojo {

struct DojoGameplayDrawResources {
    const LoadedAsset* saberAsset = nullptr;
    const mgfx::math::mat4* saberHandleFit = nullptr;

    mgfx::vk::Mesh* fallbackCube = nullptr;
    mgfx::vk::Mesh* bladeMesh = nullptr;
    mgfx::vk::Mesh* sphereMesh = nullptr;

    mgfx::MaterialHandle fallbackHandleMaterial{};
    mgfx::MaterialHandle offHandMarkerMaterial{};
    mgfx::MaterialHandle bladeMaterial{};
    mgfx::MaterialHandle targetMaterial{};
    mgfx::MaterialHandle targetHitMaterial{};
    mgfx::MaterialHandle droneMaterial{};
    mgfx::MaterialHandle boltMaterial{};
};

inline void drawGameplaySaber(mgfx::Drawable& draw,
                              const DojoGameplayDrawResources& r,
                              const SaberSegment& saber,
                              bool saberValid,
                              const TrackingFrame& tracking) {
    if (!saberValid || !r.bladeMesh) return;

    const mgfx::math::mat4 gripModel = gripPoseModel(tracking.rightControllerPose);
    if (r.saberAsset && r.saberAsset->valid && r.saberHandleFit) {
        drawSceneHandle(draw, r.saberAsset->handle, gripModel * *r.saberHandleFit);
    } else if (r.fallbackCube) {
        draw.draw(*r.fallbackCube, r.fallbackHandleMaterial, fallbackSaberHandleModel(gripModel));
    }

    // Glow starts at the emitter, not the grip, so the handle stays visually
    // clean; hit truth remains the full gameplay segment.
    constexpr float kEmitterOffset = 0.28f;
    const glm::vec3 bladeDir = (saber.tip - saber.base) / SaberController::kBladeLength;
    const SaberSegment glow{saber.base + bladeDir * kEmitterOffset, saber.tip};
    draw.draw(*r.bladeMesh, r.bladeMaterial,
              saberBladeModel(glow, SaberController::kBladeRadius));
}

inline void drawGameplayTarget(mgfx::Drawable& draw,
                               const DojoGameplayDrawResources& r,
                               const Target* target,
                               float hitFlash01) {
    if (!r.sphereMesh || !target) return;  // combat levels have no practice target

    const TargetDrawState targetDraw = targetDrawState(*target, hitFlash01);
    if (targetDraw.visible) {
        draw.draw(*r.sphereMesh,
                  targetDraw.flashing ? r.targetHitMaterial : r.targetMaterial,
                  targetDraw.model);
    }
}

inline void drawTrackedOffHand(mgfx::Drawable& draw,
                               const DojoGameplayDrawResources& r,
                               const TrackingFrame& tracking) {
    if (!r.fallbackCube || tracking.leftControllerTracked == 0) return;
    draw.draw(*r.fallbackCube, r.offHandMarkerMaterial,
              trackedHandMarkerModel(tracking.leftControllerPose));
}

inline void drawGameplayDronesAndBolts(mgfx::Drawable& draw,
                                       const DojoGameplayDrawResources& r,
                                       const CombatArena& arena) {
    if (!r.sphereMesh || !r.bladeMesh) return;

    for (const Drone& d : arena.drones()) {
        if (!d.alive) continue;
        // Buzzsaw drones read as a hotter, slightly larger melee threat; the
        // marksman shell keeps the neutral palette tint. One material, tinted.
        const bool buzz = d.variant == DroneVariant::Buzzsaw;
        const float scale = CombatArena::kDroneRadius * (buzz ? 1.15f : 1.0f);
        mgfx::math::vec4 tint = buzz
            ? mgfx::math::vec4(1.4f, 0.7f, 0.5f, 1.0f)
            : mgfx::math::vec4(1.0f);
        // Charge tell: flare toward hot white as the drone winds up an attack,
        // the visual companion to the charge whine / buzzsaw rev.
        const float glow = CombatArena::chargeGlow01(d);
        if (glow > 0.0f) {
            const mgfx::math::vec4 hot(2.6f, 2.3f, 1.7f, 1.0f);
            tint = glm::mix(tint, hot, glow);
        }
        glm::mat4 m = glm::translate(mgfx::math::mat4(1.0f), d.position);
        m = glm::scale(m, mgfx::math::vec3(scale));
        draw.draw(*r.sphereMesh, r.droneMaterial, m, tint);
    }

    for (const Bolt& b : arena.bolts()) {
        if (!b.active) continue;
        const float speed = glm::length(b.velocity);
        if (speed < 1.0e-4f) continue;
        const glm::vec3 dir = b.velocity / speed;
        const SaberSegment tracer{b.position - dir * 0.30f, b.position};
        draw.draw(*r.bladeMesh, r.boltMaterial, saberBladeModel(tracer, 0.022f));
    }
}

// Draw a whole game system through the GameSystem seam: works for both the
// basic free-play mode (with a practice target) and the MeTaImmOrTaL levels
// (target == nullptr).
inline void drawDojoGameplay(mgfx::Drawable& draw,
                             const DojoGameplayDrawResources& resources,
                             const GameSystem& game,
                             const TrackingFrame& tracking) {
    drawGameplaySaber(draw, resources, game.saber(), game.saberValid(), tracking);
    drawTrackedOffHand(draw, resources, tracking);
    drawGameplayTarget(draw, resources, game.practiceTarget(), game.targetFlash01());
    drawGameplayDronesAndBolts(draw, resources, game.arena());
}

}  // namespace mdojo

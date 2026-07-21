#pragma once

// Stable desktop-preview environment setup.
//
// This is presentation state, not gameplay or recorder truth: atmosphere and
// lights can evolve without changing the tracking/gameplay/persistence layers.

#include "mgfx/Engine.h"

namespace mdojo {

inline void applyDojoEnvironment(mgfx::Engine& engine) {
    using namespace mgfx;

    // Space sky: the hall is an orbital dojo, so the background should read as
    // dark space, not the washed-out near-white it was at worldRadiance=1.0
    // (that bright analytical sky is what showed through the hall's structural
    // gaps and read as white "holes"/missing parts). Keep a faint cool gradient
    // so the horizon still separates from pure black, and lean on the two
    // directionals below for the hall's actual lighting — dropping the ambient
    // worldRadiance darkens the sky far more than the direct-lit interior.
    pbr::Atmosphere atmo{};
    atmo.horizonTint   = math::vec3(0.10f, 0.11f, 0.17f);
    atmo.zenithTint    = math::vec3(0.02f, 0.03f, 0.07f);
    atmo.worldRadiance = 0.30f;
    engine.setAtmosphere(atmo);

    // Grazing warm key: a near-vertical key flattens the untextured gray
    // room into one tone; raking it across the hall makes wall/floor/trim
    // separate by shading instead of texture (the GLB ships no textures).
    pbr::LightSourceRegistry lights{};
    lights.slots[0].kind                = pbr::LightKind::Directional;
    lights.slots[0].positionOrDirection = math::vec3(0.55f, -0.55f, -0.65f);
    lights.slots[0].color               = math::vec3(1.0f, 0.94f, 0.82f);
    lights.slots[0].radiance            = 3.2f;

    // Cool fill from behind-left keeps shadowed faces readable and gives the
    // "energy dojo" blue cast the vision's aesthetic asks for (simply).
    lights.slots[1].kind                = pbr::LightKind::Directional;
    lights.slots[1].positionOrDirection = math::vec3(-0.6f, -0.35f, 0.7f);
    lights.slots[1].color               = math::vec3(0.45f, 0.58f, 1.0f);
    lights.slots[1].radiance            = 1.4f;

    lights.activeCount = 2;
    engine.setLights(lights);
}

}  // namespace mdojo

#pragma once

// The dojo practice target: a single sphere the player cuts with the blade.
// Extracted from SimpleDojoMode so the render seam (DojoRenderState) and the
// GameSystem seam can depend on it without pulling in the whole game class.
// This is free-play (BasicGameSystem) content; the MeTaImmOrTaL combat levels
// do not use it.

#include <glm/glm.hpp>

namespace mdojo {

struct Target {
    glm::vec3 position{0.0f};
    float     radius     = 0.12f;
    bool      alive      = true;
    float     respawnIn  = 0.0f;   // seconds until respawn when !alive
};

}  // namespace mdojo

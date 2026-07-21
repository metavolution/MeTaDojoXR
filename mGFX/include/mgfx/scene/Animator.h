#pragma once

#include "mgfx/scene/Scene.h"
#include <cstdint>

namespace mgfx::scene {

class Animator {
public:
    // Update the given scene's joint matrices based on the specified animation time.
    // If animationIndex is out of bounds, this does nothing.
    static void evaluate(Scene& scene, std::size_t animationIndex, float timeInSeconds);

    // Evaluate and smoothly blend two animations. blendFactor = 0.0 means 100% animA, 1.0 means 100% animB.
    static void evaluateBlended(Scene& scene, std::size_t animIndexA, float timeA, std::size_t animIndexB, float timeB, float blendFactor);
};

} // namespace mgfx::scene

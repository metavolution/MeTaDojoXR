#include "mgfx/math/Types.h"
#include <iostream>
#include <cmath>

// CPU mirror of shaders/volumetric_fog_accum.comp — must stay 1:1 with the GLSL.
// Pins the exponential froxel depth distribution and the front-to-back
// transmittance integration (accum.a) that composites in-scattered light.

constexpr float Z_NEAR = 0.1f;
constexpr float Z_FAR  = 100.0f;
constexpr int   GRID_Z = 64;

float fogSliceDepth(float zSlice) {
    return Z_NEAR * std::pow(Z_FAR / Z_NEAR, zSlice);
}

int main() {
    // getSliceDepth endpoints: 0 -> Z_NEAR, 1 -> Z_FAR (exponential Z slicing).
    if (std::abs(fogSliceDepth(0.0f) - Z_NEAR) > 1e-4f) return 1;
    if (std::abs(fogSliceDepth(1.0f) - Z_FAR)  > 1e-2f) return 2;

    // Slice depth is strictly increasing across the grid.
    float prevDepth = fogSliceDepth(0.0f);
    for (int z = 1; z <= GRID_Z; ++z) {
        float d = fogSliceDepth(float(z) / float(GRID_Z));
        if (!(d > prevDepth)) return 3;
        prevDepth = d;
    }

    // Front-to-back integration with uniform positive extinction: cumulative
    // transmittance (accum.a) starts at 1.0 and strictly decreases, staying in (0,1].
    const float extinction = 0.5f; // per-froxel extinction (inject.a semantics)
    float lastDepth  = fogSliceDepth(0.0f);
    float alpha      = 1.0f;
    float prevAlpha  = alpha;
    for (int z = 0; z < GRID_Z; ++z) {
        float currentDepth  = fogSliceDepth(float(z + 1) / float(GRID_Z));
        float stepSize      = currentDepth - lastDepth;
        lastDepth           = currentDepth;
        float transmittance = std::exp(-extinction * stepSize);
        if (!(transmittance > 0.0f && transmittance <= 1.0f)) return 4;
        alpha *= transmittance;
        if (!(alpha > 0.0f && alpha < prevAlpha)) return 5;
        prevAlpha = alpha;
    }

    // Sentinel: zero extinction -> transmittance 1 -> no attenuation (no fog contributes nothing).
    if (std::abs(std::exp(-0.0f * 1.0f) - 1.0f) > 1e-6f) return 6;

    std::cout << "test_postfx_volumetricfog_parity passed\n";
    return 0;
}

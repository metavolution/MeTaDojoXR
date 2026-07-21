#include "mgfx/math/Types.h"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

// CPU mirror of shaders/light_cull.comp — must stay 1:1 with the GLSL.
// Pins the deterministic clustered-grid math shared by Phase-78 clustered forward
// lighting and Phase-81 volumetric fog: cluster-index linearization, the exponential
// view-space Z-slice distribution, the sphere-vs-AABB test, and the light-kind
// sentinel dispatch. GPU-only plumbing (invProj unprojection of corners, atomics,
// index-buffer allocation) is out of scope.

using mgfx::math::vec3;

constexpr std::uint32_t GRID_X = 16;
constexpr std::uint32_t GRID_Y = 9;
constexpr std::uint32_t GRID_Z = 24;

std::uint32_t lcClusterIndex(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return x + y * GRID_X + z * GRID_X * GRID_Y;
}

// sliceNear when called with z; sliceFar is the same call with z+1 (see GLSL).
float lcSliceDepth(std::uint32_t z, float zNear, float zFar) {
    return zNear * std::pow(zFar / zNear, static_cast<float>(z) / static_cast<float>(GRID_Z));
}

bool lcTestSphereAABB(vec3 center, float radius, vec3 aabbMin, vec3 aabbMax) {
    vec3 p = glm::clamp(center, aabbMin, aabbMax);
    vec3 v = center - p;
    return glm::dot(v, v) <= (radius * radius);
}

// Per-light visibility predicate: kind<0 skip, kind==0 directional always visible,
// else range-sphere test with radius<=0 falling back to 1000.
bool lcLightVisible(int kind, vec3 viewPos, float range, vec3 aabbMin, vec3 aabbMax) {
    if (kind < 0) return false;
    if (kind == 0) return true;
    float radius = range;
    if (radius <= 0.0f) radius = 1000.0f;
    return lcTestSphereAABB(viewPos, radius, aabbMin, aabbMax);
}

int main() {
    const std::uint32_t total = GRID_X * GRID_Y * GRID_Z; // 3456

    // -- linearization is a bijection onto [0, total) --
    if (lcClusterIndex(0, 0, 0) != 0) return 1;
    if (lcClusterIndex(GRID_X - 1, GRID_Y - 1, GRID_Z - 1) != total - 1) return 2;
    {
        std::vector<char> seen(total, 0);
        for (std::uint32_t z = 0; z < GRID_Z; ++z)
            for (std::uint32_t y = 0; y < GRID_Y; ++y)
                for (std::uint32_t x = 0; x < GRID_X; ++x) {
                    std::uint32_t idx = lcClusterIndex(x, y, z);
                    if (idx >= total) return 3;
                    if (seen[idx]) return 4; // collision
                    seen[idx] = 1;
                }
        for (std::uint32_t i = 0; i < total; ++i)
            if (!seen[i]) return 5; // gap
    }

    // -- exponential Z-slice distribution: endpoints exact, strictly monotonic --
    {
        const float zNear = 0.1f, zFar = 1000.0f;
        if (std::abs(lcSliceDepth(0, zNear, zFar) - zNear) > 1e-4f) return 6;
        if (std::abs(lcSliceDepth(GRID_Z, zNear, zFar) - zFar) > 1e-1f) return 7; // rel tol at 1000
        float prev = lcSliceDepth(0, zNear, zFar);
        for (std::uint32_t z = 1; z <= GRID_Z; ++z) {
            float d = lcSliceDepth(z, zNear, zFar);
            if (!(d > prev)) return 8; // strictly increasing
            prev = d;
        }
    }

    // -- sphere vs AABB (unit box centred at origin) --
    {
        vec3 mn(-1.0f), mx(1.0f);
        if (!lcTestSphereAABB(vec3(0.0f), 0.01f, mn, mx)) return 9;         // centre inside
        if (lcTestSphereAABB(vec3(2.0f, 0.0f, 0.0f), 0.5f, mn, mx)) return 10; // gap 1.0 > r
        if (!lcTestSphereAABB(vec3(2.0f, 0.0f, 0.0f), 1.5f, mn, mx)) return 11; // gap 1.0 < r
    }

    // -- light-kind sentinel dispatch --
    {
        vec3 mn(-1.0f), mx(1.0f);
        if (lcLightVisible(-1, vec3(0.0f), 5.0f, mn, mx)) return 12;         // kind<0 skipped
        if (!lcLightVisible(0, vec3(1e6f), 0.0f, mn, mx)) return 13;         // directional always
        if (!lcLightVisible(1, vec3(500.0f, 0.0f, 0.0f), 0.0f, mn, mx)) return 14; // range<=0 -> 1000, in
        if (lcLightVisible(1, vec3(2000.0f, 0.0f, 0.0f), 0.0f, mn, mx)) return 15;  // range<=0 -> 1000, out
        if (lcLightVisible(2, vec3(10.0f, 0.0f, 0.0f), 2.0f, mn, mx)) return 16;    // finite range, out
        if (!lcLightVisible(2, vec3(2.0f, 0.0f, 0.0f), 2.0f, mn, mx)) return 17;    // finite range, in
    }

    std::cout << "test_postfx_lightcull_parity passed\n";
    return 0;
}

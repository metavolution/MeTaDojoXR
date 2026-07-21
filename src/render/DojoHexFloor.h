#pragma once

// Procedural hexagon-tiled floor overlay for the desktop dojo preview.
//
// room01-complete.glb ships ZERO textures, so its floor is a flat gray material
// with no tile pattern (asset gap, see docu/mgfx-head-issues.md). Rather than
// depend on a textured re-export, this builds a self-contained hex-tiled floor
// MESH and DojoScene draws it a hair above the glb floor (dojoHexFloorPlacement)
// so it composites over whatever the asset's floor does — "one pixel higher".
//
// No texture, no shader change: each cell is a flat gray tile (center + inner
// ring carry COLOR_0 = tileColor) bordered by a thin dark ring (outer rim carries
// COLOR_0 = groutColor). Neighbouring cells share the seam color, so the field
// reads as a continuous grouted hex floor. mesh.vert already folds COLOR_0 into
// the albedo (vColor = inColor * baseColor * instanceTint), and the paired
// material uses a white base so the vertex colors show through and get lit.
//
// Winding matches Mesh::makePlane (outward-CCW seen from +Y) so the top face is
// front-facing under MeshPass's VK_CULL_MODE_BACK_BIT.

#include <cmath>
#include <cstdint>
#include <vector>

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Mesh.h"

namespace mdojo {

struct HexFloorParams {
    float areaHalfX = 16.0f;   // XZ half-extent covered, world units
    float areaHalfZ = 20.0f;
    float hexRadius = 0.72f;   // flat-top hex circumradius (~1.25 m tiles); tile scale knob
    float tileInset = 0.84f;   // inner-ring radius as a fraction of hexRadius
    float valueVariation = 0.14f;  // ± per-tile brightness spread (deterministic; 0 = uniform)
    mgfx::math::vec4 tileColor  = mgfx::math::vec4(0.52f, 0.55f, 0.63f, 1.0f);
    mgfx::math::vec4 groutColor = mgfx::math::vec4(0.11f, 0.12f, 0.16f, 1.0f);

    // ── Energy-grout glow (buildDojoHexGlow; drawn UNLIT above the deck) ──
    // A second thin mesh tracing each tile's outline in a bright color (>1 so it
    // blooms) for an "energy dojo" grid read. Independent per tile (no shared
    // edges) so there is no coincident-quad z-fighting.
    float glowRadiusFrac = 0.90f;  // where the glow ring sits, fraction of hexRadius
    float glowWidth      = 0.035f; // half-width of the glow line, world units
    float glowLift       = 0.02f;  // height above the deck tiles (anti-z-fight)
    mgfx::math::vec4 glowColor = mgfx::math::vec4(0.18f, 1.45f, 1.90f, 1.0f);  // unlit cyan, blooms
};

namespace detail {
// Deterministic per-cell hash → [0, 1). Stable across runs (goldens depend on it).
inline float hexCellHash01(int q, int r) {
    std::uint32_t x = static_cast<std::uint32_t>(q) * 73856093u
                    ^ static_cast<std::uint32_t>(r) * 19349663u;
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}
}  // namespace detail

inline mgfx::vk::Mesh buildDojoHexFloor(mgfx::vk::Context& ctx,
                                        const HexFloorParams& p = {}) {
    using namespace mgfx;

    std::vector<vk::Vertex> verts;
    std::vector<std::uint32_t> idx;

    const float R      = p.hexRadius;
    const float rIn    = R * p.tileInset;
    const float colStep = 1.5f * R;                 // flat-top column spacing
    const float rowStep = std::sqrt(3.0f) * R;      // row spacing

    // Flat-top hex: rim vertices at 0,60,…,300 degrees.
    float cosA[6], sinA[6];
    for (int k = 0; k < 6; ++k) {
        const float a = static_cast<float>(k) * (3.14159265358979323846f / 3.0f);
        cosA[k] = std::cos(a);
        sinA[k] = std::sin(a);
    }

    const int qMax = static_cast<int>(p.areaHalfX / colStep) + 1;
    const int rMax = static_cast<int>(p.areaHalfZ / rowStep) + 1;

    const math::vec3 up(0.0f, 1.0f, 0.0f);
    const math::vec4 tan(1.0f, 0.0f, 0.0f, 1.0f);
    auto push = [&](float x, float z, const math::vec4& c) -> std::uint32_t {
        vk::Vertex v{};
        v.position = math::vec3(x, 0.0f, z);
        v.normal   = up;
        v.uv       = math::vec2(0.0f, 0.0f);
        v.color    = c;
        v.tangent  = tan;
        const auto id = static_cast<std::uint32_t>(verts.size());
        verts.push_back(v);
        return id;
    };

    for (int q = -qMax; q <= qMax; ++q) {
        for (int r = -rMax; r <= rMax; ++r) {
            const float cx = colStep * static_cast<float>(q);
            const float cz = rowStep * (static_cast<float>(r) + 0.5f * static_cast<float>(q & 1));
            if (std::fabs(cx) > p.areaHalfX + R || std::fabs(cz) > p.areaHalfZ + R) continue;

            // Per-tile brightness variation so the deck reads as individual
            // tiles, not one flat sheet. Deterministic hash of the cell coords.
            const float mul = 1.0f + p.valueVariation * (2.0f * detail::hexCellHash01(q, r) - 1.0f);
            const math::vec4 tileCol(p.tileColor.x * mul, p.tileColor.y * mul,
                                     p.tileColor.z * mul, 1.0f);

            const std::uint32_t c = push(cx, cz, tileCol);
            std::uint32_t inner[6], outer[6];
            for (int k = 0; k < 6; ++k) {
                inner[k] = push(cx + rIn * cosA[k], cz + rIn * sinA[k], tileCol);
                outer[k] = push(cx + R   * cosA[k], cz + R   * sinA[k], p.groutColor);
            }
            for (int k = 0; k < 6; ++k) {
                const int k1 = (k + 1) % 6;
                // Flat tile interior (all tileColor). +Y-facing winding.
                idx.push_back(c);        idx.push_back(inner[k1]); idx.push_back(inner[k]);
                // Grout border ring (tileColor → groutColor).
                idx.push_back(inner[k]); idx.push_back(outer[k1]); idx.push_back(outer[k]);
                idx.push_back(inner[k]); idx.push_back(inner[k1]); idx.push_back(outer[k1]);
            }
        }
    }

    return vk::Mesh(ctx, verts, idx);
}

// Companion "energy grout" mesh: a thin glowing outline traced just inside each
// tile, drawn UNLIT and slightly above the deck so the seams read as light. Same
// cell layout as buildDojoHexFloor. Per-tile (independent) rings — no shared
// edges — so overlapping coincident quads never z-fight.
inline mgfx::vk::Mesh buildDojoHexGlow(mgfx::vk::Context& ctx,
                                       const HexFloorParams& p = {}) {
    using namespace mgfx;

    std::vector<vk::Vertex> verts;
    std::vector<std::uint32_t> idx;

    const float R       = p.hexRadius;
    const float rGlow   = R * p.glowRadiusFrac;
    const float colStep = 1.5f * R;
    const float rowStep = std::sqrt(3.0f) * R;

    float cosA[6], sinA[6];
    for (int k = 0; k < 6; ++k) {
        const float a = static_cast<float>(k) * (3.14159265358979323846f / 3.0f);
        cosA[k] = std::cos(a);
        sinA[k] = std::sin(a);
    }

    const int qMax = static_cast<int>(p.areaHalfX / colStep) + 1;
    const int rMax = static_cast<int>(p.areaHalfZ / rowStep) + 1;

    const math::vec3 up(0.0f, 1.0f, 0.0f);
    const math::vec4 tan(1.0f, 0.0f, 0.0f, 1.0f);
    auto push = [&](float x, float z) -> std::uint32_t {
        vk::Vertex v{};
        v.position = math::vec3(x, p.glowLift, z);
        v.normal   = up;
        v.uv       = math::vec2(0.0f, 0.0f);
        v.color    = p.glowColor;
        v.tangent  = tan;
        const auto id = static_cast<std::uint32_t>(verts.size());
        verts.push_back(v);
        return id;
    };

    for (int q = -qMax; q <= qMax; ++q) {
        for (int r = -rMax; r <= rMax; ++r) {
            const float cx = colStep * static_cast<float>(q);
            const float cz = rowStep * (static_cast<float>(r) + 0.5f * static_cast<float>(q & 1));
            if (std::fabs(cx) > p.areaHalfX + R || std::fabs(cz) > p.areaHalfZ + R) continue;

            for (int k = 0; k < 6; ++k) {
                const int k1 = (k + 1) % 6;
                const float ax = cx + rGlow * cosA[k],  az = cz + rGlow * sinA[k];
                const float bx = cx + rGlow * cosA[k1], bz = cz + rGlow * sinA[k1];
                float ex = bx - ax, ez = bz - az;
                const float len = std::sqrt(ex * ex + ez * ez);
                if (len < 1.0e-5f) continue;
                ex /= len; ez /= len;
                const float px = -ez * p.glowWidth, pz = ex * p.glowWidth;  // in-plane perpendicular

                const std::uint32_t v0 = push(ax - px, az - pz);
                const std::uint32_t v1 = push(ax + px, az + pz);
                const std::uint32_t v2 = push(bx + px, bz + pz);
                const std::uint32_t v3 = push(bx - px, bz - pz);
                idx.push_back(v0); idx.push_back(v1); idx.push_back(v2);
                idx.push_back(v0); idx.push_back(v2); idx.push_back(v3);
            }
        }
    }

    return vk::Mesh(ctx, verts, idx);
}

}  // namespace mdojo

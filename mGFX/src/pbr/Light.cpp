// Light.cpp — pack the LightSourceRegistry into 16 std140 GPULightBlock records
//
// Pack rules (mirrored on the GPU side via shaders/lib/lights.glsl):
//
//   positionKind
//     Directional: xyz = -normalize(direction) so the shader reads L directly
//                  (glTF KHR_lights_punctual "direction" points away from the light;
//                   we invert once here so every sample path just does dot(N, L)).
//     Point/Spot/Area: xyz = world-space position.
//     w = LightKind cast to float (-1=None, 0=Dir, 1=Pt, 2=Spot, 3=Rect, 4=Disk).
//
//   colorRadiance
//     xyz = color × radiance (linear-space, HDR pre-multiplied).
//     w   = falloffExponent (2.0 = physical inverse-square; mirrored in auxiliary.z).
//
//   spotParams
//     xyz = normalize(spotDirection).  Filled for all kinds so the field is
//           never degenerate; the shader conditions on kind before using it.
//     w   = cos(innerConeRadians)  → smooth-step lower bound for the cone.
//
//   auxiliary
//     x = cos(outerConeRadians)  → smooth-step upper bound for the cone.
//     y = rangeMeters            → 0 disables distance cutoff.
//     z = falloffExponent        → same value as colorRadiance.w for locality.
//     w = width (AreaRect: x-extent; AreaDisk: diameter; others: 0).
//
//   areaRight
//     xyz = rightVector  (area-light orthonormal frame, world space).
//     w   = height (AreaRect: y-extent; AreaDisk: unused; others: 0).
//
//   areaUp
//     xyz = upVector  (area-light orthonormal frame, world space).
//     w   = shadow-atlas tile index (float-encoded int, -1 = no tile).
//           pack() pre-fills kInvalidShadowAtlasIndexF here.
//           Engine::setLights() overwrites it after assignShadowAtlasTiles().
//
// Design note — one pack() authority (P9):
//   GPULightBlock is the single CPU/GPU representation. There is no
//   intermediate struct. Engine::setLights() copies the packed array
//   directly into the LightsBlock UBO, only patching areaUp.w for
//   the atlas index (which is only known at Engine level).

#include "mgfx/pbr/Light.h"

#include <cmath>

#include <glm/geometric.hpp>

namespace mgfx::pbr {

namespace {

GPULightBlock packOne(const LightDescriptor& d) {
    GPULightBlock g{};

    // ── positionKind ─────────────────────────────────────────────────────────
    switch (d.kind) {
        case LightKind::None:
            g.positionKind = math::vec4(0.f, 0.f, 0.f,
                                         static_cast<float>(LightKind::None));
            break;

        case LightKind::Directional: {
            // Invert so the shader reads L = positionKind.xyz without extra math.
            const math::vec3 toLight = -glm::normalize(d.positionOrDirection);
            g.positionKind = math::vec4(toLight,
                                         static_cast<float>(LightKind::Directional));
            break;
        }

        default:  // Point / Spot / AreaRect / AreaDisk
            g.positionKind = math::vec4(d.positionOrDirection,
                                         static_cast<float>(d.kind));
            break;
    }

    // ── colorRadiance ────────────────────────────────────────────────────────
    g.colorRadiance = math::vec4(d.color * d.radiance, d.falloffExponent);

    // ── spotParams ───────────────────────────────────────────────────────────
    // Normalize spotDirection once here; the shader does only a dot().
    // Written for all kinds so the field is never NaN if the shader
    // speculatively evaluates it for a non-spot light (uniform branches).
    g.spotParams = math::vec4(glm::normalize(d.spotDirection),
                               std::cos(d.innerConeRadians));

    // ── auxiliary ────────────────────────────────────────────────────────────
    g.auxiliary = math::vec4(std::cos(d.outerConeRadians),
                              d.rangeMeters,
                              d.falloffExponent,
                              d.width);

    // ── areaRight / areaUp ───────────────────────────────────────────────────
    // Orthonormal frame for area lights (AreaRect / AreaDisk).
    // Punctual lights (Dir/Pt/Spot) ignore these, but we fill from the
    // descriptor so a runtime kind-switch never reads stale garbage.
    // areaUp.w = atlas sentinel; Engine::setLights() overwrites post-assignment.
    g.areaRight = math::vec4(d.rightVector, d.height);
    g.areaUp    = math::vec4(d.upVector, kInvalidShadowAtlasIndexF);

    return g;
}

}  // namespace

std::array<GPULightBlock, kMaxLightSlots> LightSourceRegistry::pack() const {
    std::array<GPULightBlock, kMaxLightSlots> out{};
    for (std::size_t i = 0; i < kMaxLightSlots; ++i) {
        out[i] = packOne(slots[i]);
    }
    return out;
}

std::uint32_t LightSourceRegistry::merge(std::span<const LightDescriptor> src) noexcept {
    std::uint32_t inserted = 0;
    std::size_t srcIdx = 0;
    for (std::size_t i = 0; i < kMaxLightSlots && srcIdx < src.size(); ++i) {
        if (slots[i].kind != LightKind::None) continue;
        // Skip lights that came in as None — nothing to render, would just
        // burn a slot. Keep walking the source instead.
        while (srcIdx < src.size() && src[srcIdx].kind == LightKind::None) ++srcIdx;
        if (srcIdx >= src.size()) break;
        slots[i] = src[srcIdx++];
        ++inserted;
    }
    activeCount += inserted;
    if (activeCount > kMaxLightSlots) activeCount = kMaxLightSlots;
    return inserted;
}

}  // namespace mgfx::pbr

// mgfx/vk/Instance.h — per-instance vertex data for instanced draws.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// The mesh pipeline always reads from TWO vertex bindings:
//
//   binding 0 — per-vertex   (position/normal/uv/color/tangent — 64 B stride)
//   binding 1 — per-instance (model matrix + tint + pbr override — 96 B stride)
//
// Non-instanced draws still go through binding 1 — they just bind a 1-entry
// identity buffer. That keeps the shader code path single and means
// `Drawable::draw` and `Drawable::drawInstanced` are the same kernel modulo
// `instanceCount` and which binding-1 buffer is bound. There is no "is this
// instanced?" branch anywhere.
//
// `pbrOverride.x` and `.y` follow the sentinel-disciplined "negative means
// inherit from the material" convention used elsewhere in mGFX:
//
//     metallic_used  = (over.x >= 0) ? over.x : material.metallic
//     roughness_used = (over.y >= 0) ? over.y : material.roughness
//
// `over.z` and `.w` are reserved for the next two cheap per-instance
// channels (emissive scale + custom shader id) — left out of the shader
// today on purpose.
//
// We do NOT pack a material index here yet — bindless texturing comes in a
// later phase and will get its own slot. For now: one material per
// drawInstanced call, varied at the lobe level via pbrOverride.
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <cstddef>

#include "mgfx/math/Types.h"

namespace mgfx::vk {

struct InstanceData {
    math::mat4 model         = math::mat4(1.0f);                    // 64 B
    math::vec4 baseColorTint = math::vec4(1.0f);                    // 16 B
    math::vec4 pbrOverride   = math::vec4(-1.0f, -1.0f, 0.0f, 0.0f);// 16 B (x=metallic, y=roughness, zw reserved)
};

static_assert(sizeof(InstanceData) == 96,
              "InstanceData layout drift — instance vertex binding stride depends on this");
static_assert(offsetof(InstanceData, model)         ==  0, "");
static_assert(offsetof(InstanceData, baseColorTint) == 64, "");
static_assert(offsetof(InstanceData, pbrOverride)   == 80, "");

inline constexpr InstanceData kIdentityInstance{};

}  // namespace mgfx::vk

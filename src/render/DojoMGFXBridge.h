#pragma once

// The one seam where mDojoXR data becomes mGFX draw calls.
// Gameplay/tracking code never touches Drawable directly; it produces
// plain transforms and this bridge submits them.

#include <span>

#include "mgfx/Engine.h"
#include "mgfx/scene/SceneHandle.h"

namespace mdojo {

// Canonical SceneHandle replay (shape documented in mgfx/scene/SceneHandle.h).
inline void drawSceneHandle(mgfx::Drawable& d,
                            const mgfx::scene::SceneHandle& h,
                            const mgfx::math::mat4& placement) {
    using namespace mgfx;
    for (const auto& o : h.objects) {
        const auto& mesh = *h.meshes[o.meshIndex];
        const auto  mat  =  h.materials[o.materialIndex];
        const math::mat4 M = placement * o.transform;
        const std::uint32_t flags = o.hasSkinning ? pbr::kFeatureFlagSkinning : 0;

        if (!o.instances.empty()) {
            if (o.translucent) {
                d.drawTranslucentInstanced(mesh, mat,
                    std::span<const vk::InstanceData>(o.instances),
                    M, o.baseColorTint, pbr::RenderMode::Full, flags);
            } else {
                d.drawInstanced(mesh, mat,
                    std::span<const vk::InstanceData>(o.instances),
                    M, o.baseColorTint, pbr::RenderMode::Full, flags);
            }
        } else if (o.translucent) {
            d.drawTranslucent(mesh, mat, M, o.baseColorTint, pbr::RenderMode::Full, flags);
        } else {
            d.draw(mesh, mat, M, o.baseColorTint, pbr::RenderMode::Full, flags);
        }
    }
}

}  // namespace mdojo

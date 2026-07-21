#pragma once
//
// mgfx/scene/SceneHandle.h — RAII container for an adopted scene's GPU resources.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// `Engine::adopt(const Scene&) → SceneHandle` is the single transactional
// bridge from a CPU-side `scene::Scene` (produced by any
// `IAssetFormatLoader`) to live engine resources. The handle owns:
//
//   * one `vk::Image` per `scene::TextureSource`         (GPU texture upload)
//   * one `MaterialHandle` per `scene::MaterialDef`      (engine material slot)
//   * one `vk::Mesh` per `scene::MeshData`               (vertex + index buffers)
//   * a flat `objects` list — one per draw, with a pre-baked world transform
//     and indices into the above arrays
//
// Destroying the handle releases the textures + meshes and correctly releases
// the engine's material handles from the MaterialLibrary via `releaseMaterial`.
//
// `lights` is **not** auto-applied. mGFX's `LightSourceRegistry` is a
// fixed 16-slot snapshot owned by the caller; merging scene-authored
// lights with caller-authored ones is a policy the caller must make
// explicitly. The handle exposes the lights as a separate vector for
// the caller to copy into their registry slots before
// `Engine::setLights(reg)`.
//
// `atmosphereAuthored` is propagated from `Scene::atmosphereAuthored`;
// the caller decides whether to call `Engine::setAtmosphere(handle.atmosphere)`.
//
// Replay shape (the canonical caller pattern):
//
//     SceneHandle scn = engine.adopt(loadedScene);
//     // ... merge scn.lights into your LightSourceRegistry, setLights ...
//     engine.runFrame(cam, [&](Drawable& d){
//         for (const auto& o : scn.objects) {
//             auto& mesh = *scn.meshes[o.meshIndex];
//             auto  mat  =  scn.materials[o.materialIndex];
//             if (o.translucent) d.drawTranslucent(mesh, mat, o.transform, o.baseColorTint);
//             else               d.draw           (mesh, mat, o.transform, o.baseColorTint);
//         }
//     });
//
// Thread-safety: SceneHandle construction (inside `adopt`) is single-threaded
// (issues GPU uploads via the shared command pool). Once returned, the
// handle is read-only — the caller can hand it across threads freely.
// ───────────────────────────────────────────────────────────────────────────

#include <cstdint>
#include <memory>
#include <vector>

#include "mgfx/math/Types.h"
#include "mgfx/pbr/Atmosphere.h"
#include "mgfx/pbr/Light.h"
#include "mgfx/vk/Instance.h"
#include "mgfx/MaterialLibrary.h"

namespace mgfx::vk { class Image; class Mesh; class Buffer; }

namespace mgfx {

// Pre-declared in Engine.h; opaque material slot index.
using MaterialHandle = std::uint32_t;

namespace scene {

struct SceneHandle {
    // ─── Owned GPU resources ─────────────────────────────────────────────
    std::shared_ptr<std::vector<std::shared_ptr<vk::Image>>> textures;   // one per Scene::textures
    std::vector<MaterialHandle>             materials;  // one per Scene::materials
    std::vector<std::unique_ptr<vk::Mesh>>  meshes;     // one per Scene::meshes

    // ─── Per-draw entries ────────────────────────────────────────────────
    // One `Object` per `Scene::objects` entry whose mesh + material indices
    // both resolved successfully. Caller iterates this list to issue draws.
    struct Object {
        std::uint32_t meshIndex;       // → meshes[]
        std::uint32_t materialIndex;   // → materials[]
        math::mat4    transform;       // world-space (pre-baked by loader)
        math::vec4    baseColorTint = math::vec4(1.0f);
        bool          translucent   = false;   // true iff material's alphaMode == Blend
        bool          hasSkinning   = false;   // true if this object uses skinning

        // EXT_mesh_gpu_instancing: when non-empty, the caller should call
        // `Drawable::drawInstanced(mesh, mat, instances, transform, tint)`.
        // `transform` is the groupModel; each entry is one per-instance
        // world matrix (relative to groupModel) already packed as
        // vk::InstanceData so the caller can pass `instances.data()` /
        // `instances.size()` directly with no further translation.
        std::vector<vk::InstanceData> instances;
    };
    std::vector<Object> objects;

    mgfx::MaterialLibrary* m_matLib = nullptr;

    SceneHandle() {
        textures = std::make_shared<std::vector<std::shared_ptr<vk::Image>>>();
    }
    ~SceneHandle() {
        if (m_matLib) {
            for (auto h : materials) {
                m_matLib->releaseMaterial(h);
            }
        }
    }
    SceneHandle(SceneHandle&& other) noexcept
        : textures(std::move(other.textures))
        , materials(std::move(other.materials))
        , meshes(std::move(other.meshes))
        , objects(std::move(other.objects))
        , m_matLib(other.m_matLib)
        , lights(std::move(other.lights))
        , atmosphere(std::move(other.atmosphere))
        , atmosphereAuthored(other.atmosphereAuthored)
        , failedTextureDecodes(other.failedTextureDecodes) {
        other.m_matLib = nullptr;
    }
    SceneHandle& operator=(SceneHandle&& other) noexcept {
        if (this != &other) {
            if (m_matLib) {
                for (auto h : materials) {
                    m_matLib->releaseMaterial(h);
                }
            }
            textures = std::move(other.textures);
            materials = std::move(other.materials);
            meshes = std::move(other.meshes);
            objects = std::move(other.objects);
            lights = std::move(other.lights);
            atmosphere = std::move(other.atmosphere);
            atmosphereAuthored = other.atmosphereAuthored;
            failedTextureDecodes = other.failedTextureDecodes;
            m_matLib = other.m_matLib;
            other.m_matLib = nullptr;
        }
        return *this;
    }

    // ─── Caller-managed inputs (copied through from Scene) ───────────────
    std::vector<pbr::LightDescriptor> lights;     // not auto-applied; see header notes
    pbr::Atmosphere                   atmosphere{};
    bool                              atmosphereAuthored = false;

    // Diagnostics
    std::uint32_t failedTextureDecodes = 0;

    // Skinning
    std::uint32_t jointOffset = 0;
    std::uint32_t numJoints = 0;
};

}  // namespace scene
}  // namespace mgfx

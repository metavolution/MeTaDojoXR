// mgfx/src/Engine_Scene.cpp — Engine::adopt(scene::Scene&) bridge.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// One TU sibling of `Engine.cpp` whose only job is the loader→engine seam.
// Splitting it out keeps `Engine.cpp` focused on render-pass orchestration
// and makes the asset bridge testable / replaceable in isolation.
//
// What `adopt(scene)` does, in order:
//
//   1. Decode + upload every Scene::texture as a vk::Image (sRGB tag from
//      the loader's TextureSource hint, sampler intent from wrap/filter
//      enums). Embedded URIs (`embedded://N`) are decoded from the
//      EmbeddedImageStore in-memory bytes; filesystem URIs are stbi_load'd.
//      Failed decodes silently fall back to a 1×1 white pixel so the
//      pipeline stays single-path.
//
//   2. Translate every Scene::material from `scene::MaterialDef` into the
//      engine's `pbr::Material` and call `createMaterial`. All 17 texture
//      slots (5 standard PBR + 12 KHR extension, including anisotropy) are wired via a full
//      `MaterialTextureInputs` struct; null slots fall back to the engine's
//      sentinel-discipline 1×1 neutral stubs so mesh.frag's unconditional
//      sampler path stays single-path regardless of which textures an asset
//      actually authors.
//
//   3. Move every Scene::mesh into a vk::Mesh — `scene::Vertex` is byte-
//      identical to `vk::Vertex` (both 64 B, same offsets), enforced by
//      static_asserts in both headers, so a `reinterpret_cast` is safe.
//
//   4. Build the per-draw `Object` list. Objects with broken indices
//      (negative, out-of-range, or pointing at a mesh that failed to
//      upload) are silently dropped — the loader's BoundaryDropLogger
//      already named the loss.
//
//   5. Propagate lights + atmosphere onto the handle for the caller to
//      apply explicitly. We deliberately do NOT mutate the engine's
//      LightSourceRegistry from here — `adopt` is a one-way GPU-resource
//      transaction; light registry policy is the caller's call.
//
// Idempotency: every call returns disjoint resources. Two scenes share
// nothing across handles. The engine's material slab grows on each call
// (handles are not freed today; that's the engine-wide policy until a
// future "release material" Phase ships).
// ───────────────────────────────────────────────────────────────────────────

#include "mgfx/Engine.h"
#include "mgfx/scene/Scene.h"
#include "mgfx/scene/SceneHandle.h"
#include "mgfx/scene/TextureDecode.h"
#include "mgfx/scene/AssetValidation.h"
#include "mgfx/vk/Image.h"
#include "mgfx/vk/Mesh.h"

#include <stdexcept>
#include <bit>

namespace mgfx {

namespace {

// Map scene-level wrap/filter enums to Vulkan sampler enums.
VkSamplerAddressMode toVkWrap(scene::TextureSource::Wrap w) noexcept {
    switch (w) {
        case scene::TextureSource::Wrap::ClampToEdge:  return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case scene::TextureSource::Wrap::MirrorRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case scene::TextureSource::Wrap::Repeat:       /* fallthrough */
        default:                                        return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}
VkFilter toVkFilter(scene::TextureSource::Filter f) noexcept {
    return f == scene::TextureSource::Filter::Nearest
        ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
}

// Decode + upload one texture. Always returns a non-null vk::Image; on
// decode failure the image holds the 1×1 white fallback bytes. The
// `failedDecodes` accumulator is bumped so callers can report how many
// textures degraded silently.
// We don't use uploadOneTexture directly anymore. We'll do it async.

// ─── Per-slot translation registry ────────────────────────────────────────
// One row per material texture slot, capturing the three pointer-to-member
// references that bind the asset, render, and engine views together:
//
//   sceneField — `scene::MaterialDef::*` TextureIndex (loader output;
//                 `kNoTexture` = identity/no-texture sentinel)
//   pbrField   — `pbr::Material::*` TextureId (host-side surface model;
//                 `kNoTexture` (= 0) is the identity sentinel, so non-zero
//                 ids are the scene index +1 — see translateMaterial below)
//   engineField — `MaterialTextureInputs::*` `const vk::Image*` (engine
//                 descriptor wiring; nullptr → 1×1 neutral stub takes over)
//
// Adding a new texture slot is one row here, plus an `Implemented` row in
// `pbr::kMaterialTextureSlots` (RenderSchema.h), plus the corresponding
// sampler decl in mesh.frag and `wires[]` row in `Engine.cpp`. The
// `static_assert` in `Engine.cpp` then enforces table-count parity.
//
// Sister tables: see GLTFLoader.cpp's `kKhrTextureSlots[]` and
// RenderSchema.h's `kMaterialTextureSlots[]`. Three layers, one idiom:
// "every slot is a row".
struct MaterialTextureSlot {
    scene::TextureIndex     scene::MaterialDef::*    sceneField;
    pbr::TextureId          pbr::Material::*         pbrField;
    const vk::Image*        MaterialTextureInputs::* engineField;
};

// Row order mirrors `Engine.cpp::createMaterial`'s `wires[]` table so the
// loader, the translation, and the descriptor write inventory all read
// in the same slot sequence — the most common reader navigation path.
inline constexpr MaterialTextureSlot kMaterialTextureSlots[] = {
    // ─── 5 standard PBR slots — same order as wires[] above ─────────────
    {&scene::MaterialDef::baseColor,               &pbr::Material::baseColorTex,            &MaterialTextureInputs::albedo},
    {&scene::MaterialDef::normal,                  &pbr::Material::normalTex,               &MaterialTextureInputs::normal},
    {&scene::MaterialDef::metallicRoughness,       &pbr::Material::metallicRoughnessTex,    &MaterialTextureInputs::mrao},
    {&scene::MaterialDef::emissive,                &pbr::Material::emissiveTex,             &MaterialTextureInputs::emissive},
    {&scene::MaterialDef::occlusion,               &pbr::Material::occlusionTex,            &MaterialTextureInputs::occlusion},
    // ─── 9 KHR extension slots — same order as wires[] above ────────────
    {&scene::MaterialDef::transmissionTex,         &pbr::Material::transmissionTex,         &MaterialTextureInputs::transmission},
    {&scene::MaterialDef::specularTex,             &pbr::Material::specularTex,             &MaterialTextureInputs::specular},
    {&scene::MaterialDef::specularColorTex,        &pbr::Material::specularColorTex,        &MaterialTextureInputs::specularColor},
    {&scene::MaterialDef::thicknessTex,            &pbr::Material::thicknessTex,            &MaterialTextureInputs::thickness},
    {&scene::MaterialDef::iridescenceTex,          &pbr::Material::iridescenceTex,          &MaterialTextureInputs::iridescence},
    {&scene::MaterialDef::iridescenceThicknessTex, &pbr::Material::iridescenceThicknessTex, &MaterialTextureInputs::iridescenceThickness},
    {&scene::MaterialDef::sheenColorTex,           &pbr::Material::sheenColorTex,           &MaterialTextureInputs::sheenColor},
    {&scene::MaterialDef::sheenRoughnessTex,       &pbr::Material::sheenRoughnessTex,       &MaterialTextureInputs::sheenRoughness},
    {&scene::MaterialDef::clearcoatTex,            &pbr::Material::clearcoatTex,            &MaterialTextureInputs::clearcoat},
    {&scene::MaterialDef::clearcoatRoughnessTex,   &pbr::Material::clearcoatRoughnessTex,   &MaterialTextureInputs::clearcoatRoughness},
    {&scene::MaterialDef::clearcoatNormalTex,      &pbr::Material::clearcoatNormalTex,      &MaterialTextureInputs::clearcoatNormal},
    {&scene::MaterialDef::anisotropyTex,           &pbr::Material::anisotropyTex,           &MaterialTextureInputs::anisotropy},
};

// Translate scene::MaterialDef → pbr::Material. Factor fields are a near-
// 1:1 copy (no semantic translation, just a field assignment). The two
// non-trivial bits are:
//
//   * Alpha mode + cutoff sentinel — `pbr::kAlphaCutoffDisabled` (-1) must
//     stay set unless the source declares `Mask`, otherwise mesh.frag's
//     `discard` fires on every fragment regardless of texel alpha.
//
//   * Texture-index shift — `scene::kNoTexture` (= -1) is the loader's
//     "identity" sentinel; `pbr::kNoTexture` (= 0) is the host's. Real
//     scene indices are non-negative and valid; we add 1 so scene index
//     0 maps to pbr id 1, leaving pbr id 0 free as the no-texture sentinel.
pbr::Material translateMaterial(const scene::MaterialDef& md) {
    pbr::Material pm;
    pm.baseColorFactor   = md.baseColorFactor;
    pm.metallic          = md.metallicFactor;
    pm.roughness         = md.roughnessFactor;
    pm.normalScale       = md.normalScale;
    pm.occlusionStrength = md.occlusionStrength;
    pm.emissiveFactor    = md.emissiveFactor;
    pm.emissiveStrength  = md.emissiveStrength;

    switch (md.alphaMode) {
        case scene::AlphaMode::Opaque:
            pm.alphaMode   = pbr::AlphaMode::Opaque;
            // pm.alphaCutoff stays at kAlphaCutoffDisabled (-1)
            break;
        case scene::AlphaMode::Mask:
            pm.alphaMode   = pbr::AlphaMode::Mask;
            pm.alphaCutoff = md.alphaCutoff;
            break;
        case scene::AlphaMode::Blend:
            pm.alphaMode   = pbr::AlphaMode::Blend;
            // pm.alphaCutoff stays at kAlphaCutoffDisabled (-1) — Blend mode
            // doesn't discard; the host alpha-blend over does the work.
            break;
    }

    pm.unlit                    = md.unlit;
    pm.doubleSided              = md.doubleSided;
    pm.ior                      = md.ior;
    pm.transmissionFactor       = md.transmission;
    pm.thicknessFactor          = md.thickness;
    pm.clearcoatFactor          = md.clearcoat;
    pm.clearcoatRoughnessFactor = md.clearcoatRoughness;

    pm.iridescenceFactor       = md.iridescenceFactor;
    pm.iridescenceIor          = md.iridescenceIor;
    pm.iridescenceThicknessMin = md.iridescenceThicknessMin;
    pm.iridescenceThicknessMax = md.iridescenceThicknessMax;

    pm.specularWeight       = md.specularWeight;
    pm.specularColorFactor  = md.specularColorFactor;
    pm.sheenColorFactor     = md.sheenColorFactor;
    pm.sheenRoughnessFactor = md.sheenRoughnessFactor;
    pm.anisotropyStrength   = md.anisotropyStrength;
    pm.anisotropyRotation   = md.anisotropyRotation;
    pm.attenuationDistance  = md.attenuationDistance;
    pm.attenuationColor     = md.attenuationColor;

    // Texture-index propagation. Walk the per-slot registry (top of TU);
    // for every row, copy `md.*sceneField` into `pm.*pbrField` with the
    // +1 shift. Compile-time-known table → the loop unrolls to the same
    // 13 conditional moves the explicit code emitted previously.
    for (const auto& slot : kMaterialTextureSlots) {
        const scene::TextureIndex src = md.*slot.sceneField;
        if (src != scene::kNoTexture && src >= 0) {
            pm.*slot.pbrField = static_cast<pbr::TextureId>(src + 1);
        }
    }

    return pm;
}

}  // anonymous namespace

scene::SceneHandle Engine::adopt(const scene::Scene& s) {
    const auto report = scene::validateScene(s);
    if (report.hasErrors()) {
        throw std::invalid_argument("Engine::adopt: invalid scene provided");
    }

    scene::SceneHandle h;

    // ─── 1. Texture upload (Asynchronous) ───────────────────────────────
    // Pre-allocate the textures array with nullptrs. They will be populated asynchronously.
    h.textures->resize(s.textures.size(), nullptr);
    
    // We need a shared structure to track material dependencies for when textures finish loading.
    struct TextureDependency {
        struct MatDep {
            MaterialHandle matHandle;
            std::size_t    defIndex;
        };
        std::vector<MatDep> dependentMaterials;
    };
    auto dependencies = std::make_shared<std::vector<TextureDependency>>(s.textures.size());

    // ─── 2. Material translation + creation ─────────────────────────────
    // Full 11-slot wire-up (seam #7 closed). Every MaterialDef TextureIndex
    // (5 standard + 6 KHR extension) is resolved to a vk::Image* and passed
    // through MaterialTextureInputs to createMaterial. Initially, these are all nullptr,
    // so the sentinel 1x1 stubs are bound.
    auto resolveTex = [&h](scene::TextureIndex idx) -> const vk::Image* {
        if (idx == scene::kNoTexture || idx < 0) return nullptr;
        const auto u = static_cast<std::size_t>(idx);
        if (u >= h.textures->size() || !(*h.textures)[u]) return nullptr;
        return (*h.textures)[u].get();
    };
    h.materials.reserve(s.materials.size());
    for (std::size_t i = 0; i < s.materials.size(); ++i) {
        const auto& md = s.materials[i];
        const pbr::Material pm = translateMaterial(md);
        
        MaterialTextureInputs tex;
        for (const auto& slot : kMaterialTextureSlots) {
            tex.*slot.engineField = resolveTex(md.*slot.sceneField);
        }
        MaterialHandle matHandle = materials()->createMaterial(pm, tex);
        h.materials.push_back(matHandle);

        // Record dependencies
        for (const auto& slot : kMaterialTextureSlots) {
            scene::TextureIndex idx = md.*slot.sceneField;
            if (idx != scene::kNoTexture && idx >= 0 && static_cast<std::size_t>(idx) < s.textures.size()) {
                (*dependencies)[idx].dependentMaterials.push_back({matHandle, i});
            }
        }
    }

    auto sharedMaterials = std::make_shared<std::vector<scene::MaterialDef>>(s.materials);

    // Now spawn the background tasks to load the textures.
    for (std::size_t i = 0; i < s.textures.size(); ++i) {
        scene::TextureSource ts = s.textures[i];
        
        m_taskGraph->enqueue([this, ts, i, deps = dependencies, texVec = h.textures, sharedMats = sharedMaterials]() {
            auto decoded = scene::decodeImage(ts.uri);
            if (!decoded.ok) {
                // Ignore failure counting in async for now, or use atomics.
                if (ts.role == scene::TextureSource::Role::Normal) {
                    decoded.pixels[0] = 128; decoded.pixels[1] = 128; decoded.pixels[2] = 255; decoded.pixels[3] = 255;
                }
            }

            vk::Image::CreateInfo info;
            info.width      = decoded.width;
            info.height     = decoded.height;
            info.format     = ts.sRGB ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
            info.usage      = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            info.aspect     = VK_IMAGE_ASPECT_COLOR_BIT;
            info.magFilter  = toVkFilter(ts.mag);
            info.minFilter  = toVkFilter(ts.min);
            info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            info.addressU   = toVkWrap(ts.wrapU);
            info.addressV   = toVkWrap(ts.wrapV);
            info.addressW   = toVkWrap(ts.wrapU);
            const bool isNormalMap = ts.role == scene::TextureSource::Role::Normal;
            info.maxAnisotropy = (!isNormalMap && m_ctx->device().supportsAnisotropy()) ? 8.0f : 0.0f;
            // AsyncUploader currently doesn't generate mips automatically via blit.
            // For now, we will disable mip generation in the async path unless we
            // implement blitting in AsyncUploader or on acquire.
            info.generateMips = false; 

            auto image = std::make_shared<vk::Image>(*m_ctx, info);
            
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(decoded.width) * static_cast<VkDeviceSize>(decoded.height) * 4u;
            
            // Upload asynchronously using AsyncUploader
            m_asyncUploader->uploadImage(image->handle(), {info.width, info.height, 1}, info.format, 0, 1, 0, 1, decoded.pixels.get(), bytes);

            // Wait for the transfer to complete. flushAndWait() submits and waits
            // under the uploader's own lock: with concurrent upload workers, a
            // fence returned by submit() can be reset/reused by a wrapped batch
            // while this thread still waits on it (intermittent startup crash).
            m_asyncUploader->flushAndWait();

            // Assign the image to the handle safely.
            (*texVec)[i] = image;

            // Enqueue acquire and descriptor updates to the main thread (or do it immediately if thread-safe).
            // vkUpdateDescriptorSets is thread-safe! We can update the materials right here.
            for (const auto& dep : (*deps)[i].dependentMaterials) {
                const auto& md = (*sharedMats)[dep.defIndex];
                MaterialTextureInputs tex;
                for (const auto& slot : kMaterialTextureSlots) {
                    scene::TextureIndex tIdx = md.*slot.sceneField;
                    if (tIdx == scene::kNoTexture || tIdx < 0) {
                        tex.*slot.engineField = nullptr;
                    } else {
                        const auto u = static_cast<std::size_t>(tIdx);
                        tex.*slot.engineField = (u < texVec->size() && (*texVec)[u]) ? (*texVec)[u].get() : nullptr;
                    }
                }
                m_materialLibrary->updateMaterialTextures(dep.matHandle, tex);
            }

            enqueueAcquire(image);

            scene::releaseEmbeddedSourceIfAny(ts.uri);
        });
    }

    // ─── 3. Mesh upload ─────────────────────────────────────────────────
    // scene::Vertex is byte-identical to vk::Vertex (static_asserts on
    // both sides). reinterpret_cast is the canonical way to bridge them
    // without a per-vertex copy.
    static_assert(sizeof(scene::Vertex) == sizeof(vk::Vertex),
                  "scene::Vertex and vk::Vertex must remain layout-identical");
    auto sharedMeshes = std::make_shared<std::vector<scene::MeshData>>(s.meshes);
    h.meshes.reserve(s.meshes.size());
    for (std::size_t i = 0; i < s.meshes.size(); ++i) {
        const auto& mdat = (*sharedMeshes)[i];
        if (mdat.vertices.empty() || mdat.indices.empty()) {
            // Keep index alignment so `SceneObject::mesh` resolves to the
            // right slot — but mark the slot null so step 4 can drop the
            // referencing objects.
            h.meshes.push_back(nullptr);
            continue;
        }
        const auto* verts = reinterpret_cast<const vk::Vertex*>(mdat.vertices.data());
        std::vector<vk::MeshChunk> vkChunks;
        vkChunks.reserve(mdat.chunks.size());
        for (const auto& sc : mdat.chunks) {
            vkChunks.push_back({sc.firstIndex, sc.indexCount, sc.bounds});
        }
        auto mesh = std::make_unique<vk::Mesh>(
            *m_ctx,
            verts,             static_cast<std::uint32_t>(mdat.vertices.size()),
            mdat.indices.data(), static_cast<std::uint32_t>(mdat.indices.size()),
            true /* async */, std::move(vkChunks));

        auto meshPtr = mesh.get();
        h.meshes.push_back(std::move(mesh));

        m_taskGraph->enqueue([this, i, sharedMeshes, meshPtr]() {
            const auto& meshData = (*sharedMeshes)[i];
            const auto* vData = reinterpret_cast<const vk::Vertex*>(meshData.vertices.data());
            std::size_t vboBytes = meshData.vertices.size() * sizeof(vk::Vertex);
            std::size_t iboBytes = meshData.indices.size() * sizeof(std::uint32_t);

            m_asyncUploader->uploadBuffer(meshPtr->vertexBuffer(), 0, vboBytes, vData);
            m_asyncUploader->uploadBuffer(meshPtr->indexBuffer(), 0, iboBytes, meshData.indices.data());

            // See the texture path above: submit + wait must stay under the
            // uploader's lock so a wrapped batch can't reset our fence mid-wait.
            m_asyncUploader->flushAndWait();

            enqueueAcquireBuffer(meshPtr->vertexBuffer(), vboBytes);
            enqueueAcquireBuffer(meshPtr->indexBuffer(), iboBytes);
        });
    }

    // ─── 4. Object list with index validity check ───────────────────────
    h.objects.reserve(s.objects.size());
    for (const auto& o : s.objects) {
        if (o.mesh == scene::kInvalidIndex || o.material == scene::kInvalidIndex) continue;
        if (o.mesh < 0 || o.material < 0) continue;
        const auto mi = static_cast<std::size_t>(o.mesh);
        const auto ai = static_cast<std::size_t>(o.material);
        if (mi >= h.meshes.size() || !h.meshes[mi] || ai >= h.materials.size()) continue;

        scene::SceneHandle::Object obj;
        obj.meshIndex     = static_cast<std::uint32_t>(mi);
        obj.materialIndex = static_cast<std::uint32_t>(ai);
        obj.transform     = o.transform;
        // Translucent if the source MaterialDef said BLEND. Keep this
        // derived from the material at adopt-time so caller-side draw
        // dispatch needs no extra lookup table.
        if (ai < s.materials.size() &&
            s.materials[ai].alphaMode == scene::AlphaMode::Blend) {
            obj.translucent = true;
        }

        // EXT_mesh_gpu_instancing: pack each per-instance mat4 into a fresh
        // vk::InstanceData. The render side consumes the InstanceData
        // directly via Drawable::drawInstanced; we only need to fill .model.
        // baseColorTint and pbrOverride keep their identity defaults (-1
        // means "inherit from material").
        obj.hasSkinning = o.hasSkinning;
        if (!o.instanceTransforms.empty()) {
            obj.instances.reserve(o.instanceTransforms.size());
            for (std::size_t i = 0; i < o.instanceTransforms.size(); ++i) {
                vk::InstanceData id;
                id.model = o.instanceTransforms[i];
                if (o.hasSkinning) {
                    id.pbrOverride.z = std::bit_cast<float>(o.jointOffset + static_cast<std::uint32_t>(i) * o.numJoints);
                }
                obj.instances.push_back(id);
            }
        } else if (o.hasSkinning) {
            // Single-instance draw with skinning needs an InstanceData to pass the offset
            vk::InstanceData id;
            id.model = o.transform;
            id.pbrOverride.z = std::bit_cast<float>(o.jointOffset);
            obj.instances.push_back(id);
        }

        h.objects.push_back(std::move(obj));
    }

    // ─── 5. Lights + atmosphere passthrough (caller applies explicitly) ─
    h.lights             = s.lights;
    h.atmosphere         = s.atmosphere;
    h.atmosphereAuthored = s.atmosphereAuthored;

    h.m_matLib = materials();

    // ─── 6. Joint matrices SSBO ─────────────────────────────────────────
    if (!s.jointMatrices.empty()) {
        const std::uint32_t numMatrices = static_cast<std::uint32_t>(s.jointMatrices.size());
        const std::uint32_t offset = m_jointAllocOffset;
        m_jointAllocOffset += numMatrices;
        h.jointOffset = offset;
        h.numJoints = numMatrices;

        m_masterJointMatrices.insert(
            m_masterJointMatrices.end(),
            s.jointMatrices.begin(),
            s.jointMatrices.end());
        
        // Since we copied the initial pose to the global buffer, the offsets
        // built into obj.instances above are relative to 0. We need to shift
        // them by the global offset!
        for (auto& obj : h.objects) {
            if (obj.hasSkinning) {
                for (auto& inst : obj.instances) {
                    std::uint32_t localOff = std::bit_cast<std::uint32_t>(inst.pbrOverride.z);
                    inst.pbrOverride.z = std::bit_cast<float>(localOff + offset);
                }
            }
        }
    }

    // Block until all async uploads and descriptor updates complete to prevent modifying
    // descriptor sets while command buffers are in flight.
    m_taskGraph->waitAll();

    return h;
}

} // namespace mgfx

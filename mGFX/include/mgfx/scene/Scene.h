#pragma once
//
// mgfx/scene/Scene.h — canonical CPU-side asset output type.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// A `Scene` is what every IAssetFormatLoader produces and what `Engine`
// adopts. It is *render-API-agnostic* (no Vulkan handles, no MaterialHandle,
// no TextureId) — those live in the engine, populated when `engine.adopt(s)`
// uploads the scene's bytes to the GPU.
//
// Why a flat list of objects instead of a node tree?
//   The legacy GLTFLoader walks the glTF node tree and *bakes* world-space
//   transforms into a flat list of (mesh, material, world-transform) tuples
//   (`appendNodeMeshes`). USDLoader does the same via UsdGeomXformCache. By
//   the time a Scene reaches the renderer, the tree is gone; what we have
//   is a draw list. We preserve that invariant: Scene == draw list.
//
// Indexing convention:
//   * `Scene::meshes[i]`     — pure CPU vertex/index data, one per primitive
//   * `Scene::materials[i]`  — one per UsdShade material / glTF material
//   * `Scene::textures[i]`   — TextureSource (path or embedded URI) +
//                              sampler hints; deduped by source URI/path
//   * `Scene::objects[i]`    — one per draw call (transform + mesh + material)
//   * `Scene::lights[i]`     — KHR_lights_punctual / UsdLux extracts
//
// Materials reference textures by *index*, not pointer, so the whole Scene
// is trivially copyable, hashable, and serialisable. The render side
// resolves indices into vk::Image / pbr::MaterialHandle at adopt time.
//
// Sentinels: both equal -1; names differ by use site, not value.
//   kNoTexture    — TextureIndex fields in SceneMaterial: "slot unbound"
//   kInvalidIndex — MeshIndex / MaterialIndex in SceneObject: "absent"
//   MaterialIndex / MeshIndex == 0 is a valid index, not a sentinel.
// ───────────────────────────────────────────────────────────────────────────

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "mgfx/math/Types.h"
#include "mgfx/pbr/Light.h"
#include "mgfx/pbr/Atmosphere.h"

namespace mgfx::scene {

// ─── Vertex layout (mirror of vk::Vertex, no Vulkan dependency) ──────────
// Loaders are pure: they produce host data and never touch Vulkan. This
// struct is byte-identical to vk::Vertex (64-byte stride, same offsets);
// engine.adopt() casts straight into the existing vk::Mesh constructor.
// The byte-equivalence is enforced via a static_assert in Engine adoption
// code (single point of coupling — see src/Engine_Scene.cpp).
struct Vertex {
    math::vec3 position;                              // local space
    math::vec3 normal;                                // local space
    math::vec2 uv;                                    // 0..1
    math::vec4 color   = math::vec4(1.0f);            // COLOR_0 (default white)
    math::vec4 tangent = math::vec4(1, 0, 0, 1);      // glTF tangent: xyz + handedness
    math::uvec4 joints = math::uvec4(0);              // JOINTS_0
    math::vec4  weights = math::vec4(0.0f);           // WEIGHTS_0
};
static_assert(sizeof(Vertex) == 96, "scene::Vertex must remain 96 bytes (matches vk::Vertex)");
static_assert(offsetof(Vertex, position) ==  0, "");
static_assert(offsetof(Vertex, normal)   == 12, "");
static_assert(offsetof(Vertex, uv)       == 24, "");
static_assert(offsetof(Vertex, color)    == 32, "");
static_assert(offsetof(Vertex, tangent)  == 48, "");
static_assert(offsetof(Vertex, joints)   == 64, "");
static_assert(offsetof(Vertex, weights)  == 80, "");


// ─── Index types (just typedefs, not strong types — kept simple) ─────────
using MeshIndex      = std::int32_t;
using MaterialIndex  = std::int32_t;
using TextureIndex   = std::int32_t;
// Both sentinels are -1. Two names exist for readability at each use site:
//   kInvalidIndex — SceneObject.mesh / .material: "no entry assigned"
//   kNoTexture    — SceneMaterial texture slots:   "slot unbound / identity"
// Do not collapse them into one name; the intent differs even though the
// value does not.
inline constexpr std::int32_t kInvalidIndex = -1;
inline constexpr std::int32_t kNoTexture    = -1;

// ─── Alpha mode (glTF + USD agree on these three names) ──────────────────
enum class AlphaMode : std::int32_t {
    Opaque = 0,
    Mask   = 1,
    Blend  = 2,
};

// ─── Texture source ───────────────────────────────────────────────────────
// Either an on-disk path (USDZ-extracted, GLTF sidecar) or an embedded
// URI minted by EmbeddedImageStore for GLB-internal images. The render
// side hands the bytes to stbi_load(_from_memory) at upload time.
struct TextureSource {
    enum class Role : std::int32_t {
        Color = 0,        // colour texture; sRGB decides upload format
        LinearColor = 1,  // linear RGB data that is still colour-like
        ScalarData = 2,   // packed factors / masks
        Normal = 3,       // tangent-space normal map
        Anisotropy = 4,   // KHR anisotropy direction + strength map
    };

    std::string uri;   // either filesystem path or "embedded://N"
    std::string mimeType = "image/png";   // hint for stbi
    bool sRGB = true;                     // baseColor/emissive=true; MR/normal/occ=false
    Role role = Role::Color;              // sampler/mip/fallback policy, not colour space

    // Sampler intent — translated to VkSampler at upload time. Kept here
    // (not on Material) because two materials may share the same image with
    // the same sampler intent (texture cache key includes sampler hash).
    enum class Wrap : std::int32_t  { Repeat = 0, ClampToEdge = 1, MirrorRepeat = 2 };
    enum class Filter : std::int32_t { Linear = 0, Nearest = 1 };
    Wrap   wrapU = Wrap::Repeat;
    Wrap   wrapV = Wrap::Repeat;
    Filter mag   = Filter::Linear;
    Filter min   = Filter::Linear;
};

// ─── Material definition (CPU-side, render-API-agnostic) ─────────────────
// Mirrors mgfx::pbr::Material's *factor* fields exactly, but uses
// TextureIndex (into Scene::textures) instead of GPU TextureId. Translation
// to the render-side material happens in Engine::adopt(scene).
struct MaterialDef {
    std::string name;

    // PBR factors (linear). Defaults match pbr::Material identity.
    math::vec4 baseColorFactor = math::vec4(1.0f);
    float       metallicFactor  = 1.0f;
    float       roughnessFactor = 1.0f;
    math::vec3 emissiveFactor  = math::vec3(0.0f);
    float       emissiveStrength = 1.0f;
    float       normalScale     = 1.0f;
    float       occlusionStrength = 1.0f;

    // 5 standard PBR texture slots (kNoTexture = identity).
    TextureIndex baseColor          = kNoTexture;
    TextureIndex metallicRoughness  = kNoTexture;   // glTF: G=R, B=M
    TextureIndex normal             = kNoTexture;
    TextureIndex occlusion          = kNoTexture;
    TextureIndex emissive           = kNoTexture;

    // 11 KHR extension texture slots — wired to the engine's extended bindings.
    // sRGB encoding is per glTF KHR spec (color tints are sRGB; scalar /
    // factor / normal channels are linear). The TextureSource emitted by
    // the loader carries the right `sRGB` flag per slot.
    //   transmissionTex:         linear, R = transmissionFactor multiplier
    //   specularTex:             linear, A = specularFactor multiplier
    //   specularColorTex:        sRGB,   RGB = specularColorFactor tint
    //   thicknessTex:            linear, G = thicknessFactor multiplier
    //   iridescenceTex:          linear, R = iridescenceFactor multiplier
    //   iridescenceThicknessTex: linear, G = thickness in [thicknessMin,thicknessMax]
    //   sheenColorTex:           sRGB,   RGB = sheenColorFactor tint
    //   sheenRoughnessTex:       linear, A = sheenRoughnessFactor multiplier
    //   clearcoatTex:            linear, R = clearcoatFactor multiplier
    //   clearcoatRoughnessTex:   linear, G = clearcoatRoughnessFactor multiplier
    //   clearcoatNormalTex:      linear, RGB tangent-space normal (shared TBN)
    TextureIndex transmissionTex         = kNoTexture;
    TextureIndex specularTex             = kNoTexture;
    TextureIndex specularColorTex        = kNoTexture;
    TextureIndex thicknessTex            = kNoTexture;
    TextureIndex iridescenceTex          = kNoTexture;
    TextureIndex iridescenceThicknessTex = kNoTexture;
    TextureIndex sheenColorTex           = kNoTexture;
    TextureIndex sheenRoughnessTex       = kNoTexture;
    TextureIndex clearcoatTex            = kNoTexture;
    TextureIndex clearcoatRoughnessTex   = kNoTexture;
    TextureIndex clearcoatNormalTex      = kNoTexture;
    //   anisotropyTex:           linear, R=direction-X, G=direction-Y,
    //                            B=strength multiplier (KHR_materials_anisotropy)
    TextureIndex anisotropyTex           = kNoTexture;

    // Alpha discipline (glTF spec wording):
    AlphaMode alphaMode    = AlphaMode::Opaque;
    float     alphaCutoff  = 0.5f;     // only used when alphaMode == Mask

    // Surface flags
    bool doubleSided = false;
    bool unlit       = false;          // KHR_materials_unlit / UsdPreviewSurface useSpecular=0

    // KHR_materials_ior / _transmission / _clearcoat sentinels (off by default)
    float ior              = 1.5f;     // 1.5 = identity dielectric
    float transmission     = 0.0f;
    float thickness        = 0.0f;
    float clearcoat        = 0.0f;
    float clearcoatRoughness = 0.03f;

    // KHR_materials_iridescence — defaults match `pbr::kIridescence*Identity`
    // in MaterialPack.h. `factor = 0` is the identity bypass (the lobe
    // contributes nothing, so the IOR + thickness range never matter for
    // the gradient-only "no iridescence" case). The thickness defaults
    // mirror the glTF spec sample range (100..400 nm) used when the
    // asset omits explicit min/max but still sets `iridescenceFactor`.
    float iridescenceFactor       = 0.0f;
    float iridescenceIor          = 1.3f;
    float iridescenceThicknessMin = 100.0f;  // nm — glTF spec default
    float iridescenceThicknessMax = 400.0f;  // nm — glTF spec default

    // KHR_materials_specular — default 1.0/white = full dielectric F0 contribution
    float       specularWeight      = 1.0f;
    math::vec3 specularColorFactor = math::vec3(1.0f);

    // KHR_materials_sheen — default off: sheenColorFactor=(0,0,0) means no lobe
    math::vec3 sheenColorFactor     = math::vec3(0.0f);
    float       sheenRoughnessFactor = 0.0f;

    // KHR_materials_anisotropy — 0 = isotropic; rotation in radians
    float anisotropyStrength = 0.0f;
    float anisotropyRotation = 0.0f;

    // KHR_materials_volume — attenuation (`thickness` above is the shared field)
    // attenuationDistance proxy for ∞ mirrors pbr::kAttenuationDistanceInf
    float       attenuationDistance = 1e20f;
    math::vec3 attenuationColor    = math::vec3(1.0f);  // clear (no tint)

    // Boundary-drop pointer: name of the source format ("GLTF" / "USD") for
    // logger context. Set by the loader, not the user.
    std::string sourceFormat;
};

// ─── Mesh data (CPU-side) ────────────────────────────────────────────────
// Vertex layout matches vk::Vertex bit-for-bit (64 B stride). The render
// side moves these straight into a vk::Mesh via the existing constructor.
struct MeshChunk {
    std::uint32_t firstIndex = 0;
    std::uint32_t indexCount = 0;
    math::BoundingSphere bounds;
};

struct MeshData {
    std::string name;
    std::vector<Vertex>         vertices;
    std::vector<std::uint32_t>  indices;
    std::vector<MeshChunk>      chunks;
};

// ─── Scene object (one draw call) ────────────────────────────────────────
struct SceneObject {
    std::string  name;
    math::mat4   transform = math::mat4(1.0f);   // world-space (pre-baked)
    MeshIndex    mesh      = kInvalidIndex;
    MaterialIndex material = kInvalidIndex;

    // Free-form metadata (USD `dojo:*` attrs, glTF `extras` flatten).
    // Loader-provided keys are documented per-loader; the engine only reads
    // a small whitelist (e.g. "mgfx:tag", "mgfx:visible").
    std::unordered_map<std::string, std::string> metadata;

    // EXT_mesh_gpu_instancing (KHR_mesh_gpu_instancing): per-instance
    // world-space transforms. Empty → single-instance draw (`transform`
    // above is the world matrix). Non-empty → instanced draw, where
    // `transform` is the *node's* world matrix (used as the groupModel
    // for the engine's instanced kernel) and each entry here is the
    // per-instance world matrix relative to that group. The render side
    // (Engine::adopt) routes non-empty entries to drawInstanced.
    // EXT_mesh_gpu_instancing: per-instance world-space transforms.
    std::vector<math::mat4> instanceTransforms;

    // Skinning (Phase 7)
    bool hasSkinning = false;
    std::uint32_t jointOffset = 0; // Index into Scene::jointMatrices
    std::uint32_t numJoints = 0;
    std::int32_t skinIndex = -1;
};

// ─── Scene Graph & Skinning (Phase 7) ────────────────────────────────────
struct Node {
    std::string name;
    std::int32_t parent = -1;
    std::vector<std::int32_t> children;

    math::vec3 translation = math::vec3(0.0f);
    math::quat rotation = math::quat(1.0f, 0.0f, 0.0f, 0.0f); // (w, x, y, z)
    math::vec3 scale = math::vec3(1.0f);
    math::mat4 matrix = math::mat4(1.0f);
    bool useMatrix = false;

    math::mat4 globalTransform = math::mat4(1.0f);
};

struct Skin {
    std::string name;
    std::vector<std::int32_t> joints; // indices into scene.nodes
    std::vector<math::mat4> inverseBindMatrices;
};

// ─── Animation (Phase 7) ─────────────────────────────────────────────────
enum class Interpolation : std::int32_t { Linear, Step, CubicSpline };
enum class TargetPath : std::int32_t { Translation, Rotation, Scale, Weights };

struct AnimationSampler {
    std::vector<float> input;       // time in seconds
    std::vector<float> output;      // flattened values (vec3, quat, or scalars)
    Interpolation interpolation = Interpolation::Linear;
};

struct AnimationChannel {
    std::int32_t samplerIndex = -1;
    std::int32_t targetNode = -1;
    TargetPath targetPath = TargetPath::Translation;
};

struct Animation {
    std::string name;
    std::vector<AnimationSampler> samplers;
    std::vector<AnimationChannel> channels;
};

// ─── The aggregate ───────────────────────────────────────────────────────
struct Scene {
    std::string sourcePath;          // file path the loader was handed
    std::string sourceFormat;        // "GLTF" / "GLB" / "USD" / "USDZ" / "PROCEDURAL"

    std::vector<MeshData>          meshes;
    std::vector<MaterialDef>       materials;
    std::vector<TextureSource>     textures;
    std::vector<SceneObject>       objects;
    std::vector<pbr::LightDescriptor> lights;

    std::vector<Animation>         animations;
    std::vector<Node>              nodes;
    std::vector<std::int32_t>      rootNodes;
    std::vector<Skin>              skins;

    // Skinning (Phase 7): evaluated joint matrices ready for SSBO upload.
    std::vector<math::mat4>        jointMatrices;

    // Optional — not every format authors atmosphere. Loaders that do
    // (e.g. a mGFX-native sidecar) stamp it; consumers ignore the default.
    pbr::Atmosphere atmosphere{};
    bool atmosphereAuthored = false;

    // Asset-wide metadata (e.g. axis convention, asset.generator).
    std::unordered_map<std::string, std::string> metadata;

    // Lightweight stats — useful for the boundary-drop summary line.
    std::size_t triangleCount() const noexcept {
        std::size_t n = 0;
        for (const auto& m : meshes) n += m.indices.size() / 3;
        return n;
    }
};

}  // namespace mgfx::scene

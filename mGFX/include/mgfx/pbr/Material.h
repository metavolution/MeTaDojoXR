#pragma once
//
// mgfx/pbr/Material.h — host-side universal PBR material
//
// ─────────────────────────────────────────────────────────────────────────────
// MENTAL MODEL — what a Material *is*
// ─────────────────────────────────────────────────────────────────────────────
//
// A Material is a description of a surface, expressed as the parameters
// the BRDF expects. Authoring tools (DCC apps, glTF/USD pipelines) emit a
// dozen-ish floats and a handful of textures per surface; the BRDF
// (Cook-Torrance + KHR extensions) expects exactly those values.
//
// Storing them in one struct serves three purposes:
//   1. **Single source of truth.** GLTF, USD, and runtime-authored
//      materials all converge on this type. Loaders translate; the
//      renderer never special-cases a format.
//   2. **Sentinel discipline.** Default values are the no-op identity
//      values from MaterialPack.h. A bare `Material{}` packs to GPU data
//      that produces a plain, fully-rough white dielectric — the same
//      result you'd get from a stripped-down Cook-Torrance pipeline.
//   3. **One pack site.** `pack(material)` (in MaterialPack.cpp) is the
//      only place that knows the GPU layout. Every shader-visible field
//      gets its identity from this header.
//
// Note: textures are referenced by ID (handle into the texture array, not
// pointer). The Material is value-typed and trivially copyable so it can
// be passed across threads, persisted, hashed for caching, etc. Backends
// resolve texture IDs against their bindless tables at submission time.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// References:
//   glTF 2.0 specification + KHR_materials_*
//   USD UsdPreviewSurface (functionally equivalent surface model)
//   "Physically Based Shading at Disney", Burley 2012
//
#include <cstdint>

#include "../math/Types.h"
#include "MaterialPack.h"  // for sentinel constants used as defaults

namespace mgfx::pbr {

enum class AlphaMode : std::uint8_t {
    Opaque = 0,  // alpha is ignored
    Mask   = 1,  // alpha < cutoff → discard
    Blend  = 2,  // alpha-blended with framebuffer (back-to-front)
};

// Texture references. Zero is the "no texture" sentinel — backends bind a
// 1×1 white texel at slot 0 so the shader can multiply unconditionally.
using TextureId = std::uint32_t;
inline constexpr TextureId kNoTexture = 0;

struct Material {
    // ─── Core surface ────────────────────────────────────────────────
    math::vec4 baseColorFactor   = math::vec4(1.0f);   // linear sRGB · alpha
    float       metallic          = 0.0f;
    float       roughness         = 1.0f;              // perceptual; squared in BRDF
    float       normalScale       = kNormalScaleIdentity;
    float       occlusionStrength = kOcclusionStrengthIdentity;

    // ─── Emission (KHR_materials_emissive_strength) ──────────────────
    math::vec3 emissiveFactor   = math::vec3(0.0f);
    float       emissiveStrength = kEmissiveStrengthIdentity;

    // ─── Alpha + lit/unlit ───────────────────────────────────────────
    AlphaMode alphaMode   = AlphaMode::Opaque;
    float     alphaCutoff = kAlphaCutoffDisabled;
    bool      unlit       = false;
    bool      doubleSided = false;   // raster state; preserved outside PackedMaterialUBO

    // ─── KHR_materials_specular ──────────────────────────────────────
    math::vec3 specularColorFactor = math::vec3(1.0f);
    float       specularWeight      = kSpecularWeightIdentity;

    // ─── KHR_materials_ior ───────────────────────────────────────────
    float ior = kIorIdentity;

    // ─── KHR_materials_clearcoat ─────────────────────────────────────
    float clearcoatFactor          = kClearcoatIdentity;
    float clearcoatRoughnessFactor = kClearcoatRoughnessIdentity;
    float clearcoatNormalScale     = kClearcoatNormalScaleId;

    // ─── KHR_materials_sheen ─────────────────────────────────────────
    math::vec3 sheenColorFactor    = kSheenColorIdentity;
    float       sheenRoughnessFactor = kSheenRoughnessIdentity;

    // ─── KHR_materials_anisotropy ────────────────────────────────────
    float anisotropyStrength = kAnisotropyStrengthIdentity;
    float anisotropyRotation = kAnisotropyRotationIdentity;

    // ─── KHR_materials_iridescence ───────────────────────────────────
    float iridescenceFactor       = kIridescenceFactorIdentity;
    float iridescenceIor           = kIridescenceIorIdentity;
    float iridescenceThicknessMin = kIridescenceThicknessMin;  // nm
    float iridescenceThicknessMax = kIridescenceThicknessMax;  // nm

    // ─── KHR_materials_transmission + KHR_materials_volume ───────────
    float       transmissionFactor    = kTransmissionIdentity;
    float       thicknessFactor        = kThicknessIdentity;
    float       attenuationDistance    = kAttenuationDistanceInf;
    math::vec3 attenuationColor       = kAttenuationColorClear;

    // ─── Phase 21.0: Parallax Occlusion Mapping ──────────────────────
    float parallaxHeightScale = kParallaxHeightIdentity;

    // ─── Textures (bindless IDs) ─────────────────────────────────────
    TextureId baseColorTex          = kNoTexture;  // sRGB
    TextureId metallicRoughnessTex  = kNoTexture;  // linear, GB channels
    TextureId normalTex             = kNoTexture;  // linear, two-channel preferred
    TextureId occlusionTex          = kNoTexture;  // linear, R channel
    TextureId emissiveTex           = kNoTexture;  // sRGB
    TextureId specularTex           = kNoTexture;  // linear, A channel = specularWeight
    TextureId specularColorTex      = kNoTexture;  // linear sRGB, RGB = specularColorFactor
    TextureId clearcoatTex          = kNoTexture;  // linear, R = clearcoatFactor multiplier
    TextureId clearcoatRoughnessTex = kNoTexture;  // linear, G = clearcoatRoughnessFactor multiplier
    TextureId clearcoatNormalTex    = kNoTexture;  // linear, RGB tangent-space normal map (clearcoat-lobe perturbation in shared TBN)
    TextureId sheenColorTex         = kNoTexture;  // linear sRGB
    TextureId sheenRoughnessTex     = kNoTexture;  // linear, A channel
    TextureId transmissionTex       = kNoTexture;  // linear, R channel
    TextureId thicknessTex          = kNoTexture;  // linear, G channel
    TextureId iridescenceTex        = kNoTexture;  // linear, R channel
    TextureId iridescenceThicknessTex = kNoTexture;// linear, G channel
    TextureId anisotropyTex           = kNoTexture; // linear, R=direction-X, G=direction-Y, B=strength multiplier (KHR_materials_anisotropy)
    TextureId heightTex               = kNoTexture; // linear, R channel (Parallax Occlusion Mapping)
};

}  // namespace mgfx::pbr

#pragma once
//
// mgfx/pbr/MaterialPack.h — sentinel-disciplined Material → GPU packing
//
// ─────────────────────────────────────────────────────────────────────────────
// MENTAL MODEL — the sentinel discipline
// ─────────────────────────────────────────────────────────────────────────────
//
// In an uber-shader that has to handle every PBR feature, the obvious way
// to add a new lobe is `if (hasClearcoat) { ... }`. Don't do that. Per-
// fragment branches in a uber-shader cause **warp divergence** on GPUs:
// neighbouring threads serialize through both sides, and your specular
// pass costs ~1.5× what it should.
//
// The sentinel discipline replaces every "is this feature on?" branch with
// **identity arithmetic**. We pack a "no-op" value (e.g. clearcoat = 0.0)
// that, when fed through the shader's unconditional math, contributes zero
// to the output. The shader does the same work for every fragment; the
// per-material data does the gating.
//
// That gives us three guarantees:
//   1. Zero warp divergence — every shader path runs the full lobe stack.
//   2. Legacy / pre-extension assets light identically — they get sentinels.
//   3. The CPU invariant `pack(Material{}) == identity()` is locally
//      checkable and forms the basis of our regression test.
//
// Adding a new KHR extension to mGFX is mechanical:
//   1. Add a `kFooIdentity` constant below.
//   2. Add a slot in `PackedMaterialUBO` (mind the std140 layout — every
//      vec3 rounds up to vec4 alignment in a UBO).
//   3. Write the one-line "pack" assignment in MaterialPack.cpp.
//   4. Add a row in the contract table at the bottom of this file.
//
// ─────────────────────────────────────────────────────────────────────────────
// std140 LAYOUT NOTES
// ─────────────────────────────────────────────────────────────────────────────
//
// The Vulkan UBO layout we pack into is std140. Two rules to remember:
//   * a vec3 is aligned and *padded* to vec4 (16 bytes) — never trust a
//     packed three-tuple,
//   * an array stride rounds up to 16 bytes per element.
//
// We sidestep the vec3-vs-vec4 trap by packing pairs of features into the
// xyzw of a single vec4 wherever they fit. Memory is the same; the layout
// is grep-able from the contract table.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// References:
//   "Real Shading in Unreal Engine 4", Karis 2013      — Cook-Torrance, F0=0.04
//   glTF 2.0 + KHR_materials_* extensions               — sentinel semantics
//   docu/rendering-materials-lighting-explained.md      — original engine notes
//
#include "../math/Types.h"

namespace mgfx::pbr {

struct Material;  // forward — defined in Material.h

// ─────────────────────────────────────────────────────────────────────────────
// Sentinel constants. Each is the "no-op" identity value that, when packed
// into the UBO and read by the shader, produces exactly the contribution a
// pre-extension Cook-Torrance pipeline would have produced.
// ─────────────────────────────────────────────────────────────────────────────

// alphaCutoff sentinel. Negative is nonsensical per glTF spec; the shader
// treats any value < 0 as "alpha mode is not MASK" and skips the discard.
inline constexpr float kAlphaCutoffDisabled = -1.0f;

// "unmodified" defaults for KHR-extension scalars
inline constexpr float kEmissiveStrengthIdentity  = 1.0f;
inline constexpr float kNormalScaleIdentity       = 1.0f;
inline constexpr float kOcclusionStrengthIdentity = 1.0f;
inline constexpr float kUnlitFlagOff              = 0.0f;
inline constexpr float kUnlitFlagOn               = 1.0f;

// Specular workflow (KHR_materials_specular)
inline constexpr float kSpecularWeightIdentity    = 1.0f;

// Clearcoat (KHR_materials_clearcoat)
inline constexpr float kClearcoatIdentity          = 0.0f;
inline constexpr float kClearcoatRoughnessIdentity = 0.0f;
inline constexpr float kClearcoatNormalScaleId    = 1.0f;

// IOR (KHR_materials_ior). 1.5 reproduces the canonical dielectric F0=0.04
// when fed through the Schlick mapping in the shader, so it's the identity.
inline constexpr float kIorIdentity                = 1.5f;

// Sheen (KHR_materials_sheen)
inline constexpr math::vec3 kSheenColorIdentity    = math::vec3(0.0f);
inline constexpr float kSheenRoughnessIdentity     = 0.0f;

// Anisotropy (KHR_materials_anisotropy)
inline constexpr float kAnisotropyStrengthIdentity = 0.0f;
inline constexpr float kAnisotropyRotationIdentity = 0.0f;

// Iridescence (KHR_materials_iridescence)
inline constexpr float kIridescenceFactorIdentity  = 0.0f;
inline constexpr float kIridescenceIorIdentity     = 1.3f;     // air ≈ thin-film
inline constexpr float kIridescenceThicknessMin    = 100.0f;   // nm
inline constexpr float kIridescenceThicknessMax    = 400.0f;   // nm

// Transmission / Volume (KHR_materials_transmission, KHR_materials_volume)
inline constexpr float kTransmissionIdentity       = 0.0f;
inline constexpr float kThicknessIdentity          = 0.0f;
inline constexpr float kAttenuationDistanceInf     = 1.0e20f;  // ≈ ∞ in float
inline constexpr math::vec3 kAttenuationColorClear = math::vec3(1.0f);

// Phase 21.0 — Parallax Occlusion Mapping
inline constexpr float kParallaxHeightIdentity     = 0.0f;

// ─────────────────────────────────────────────────────────────────────────────
// PackedMaterialUBO — exactly the std140 layout the fragment shader sees.
//
// Every vec4 packs related fields together so the shader can read them in
// one fetch. The contract table at the bottom tells you what each xyzw
// component means; the shader-side declaration must match this layout
// member-for-member.
// ─────────────────────────────────────────────────────────────────────────────
struct PackedMaterialUBO {
    math::vec4 baseColorFactor;        // xyz = albedo (linear), w = alpha
    math::vec4 mraoUnlit;              // x=metallic, y=roughness, z=occlusion, w=unlit
    math::vec4 emissive;               // xyz=color (linear), w=emissiveStrength
    math::vec4 normalAlphaIor;         // x=normalScale, y=alphaCutoff, z=ior, w=specularWeight
    math::vec4 specularColorClearcoat; // xyz=specularColor (tint), w=clearcoat
    math::vec4 ccSheenAniso;           // x=clearcoatRoughness, y=anisoStrength, z=anisoRotation, w=clearcoatNormalScale
    math::vec4 sheenColorRoughness;    // xyz=sheenColor (linear), w=sheenRoughness
    math::vec4 iridescence;            // x=factor, y=ior, z=thicknessMin nm, w=thicknessMax nm
    math::vec4 transmissionVolume;     // x=transmission, y=thickness, z=attenuationDistance, w=reserved
    math::vec4 attenuationColor;       // xyz=attenuation color (linear), w=parallaxHeightScale
};

static_assert(sizeof(PackedMaterialUBO) == 10 * 16,
              "PackedMaterialUBO must remain 10 vec4s for std140 stride safety");

// ─────────────────────────────────────────────────────────────────────────────
// Pack a host-side Material into the GPU UBO layout. Pure function: no
// renderer state, no logging. Easy to test, easy to reason about, easy to
// run on a worker thread to fill a staging buffer.
// ─────────────────────────────────────────────────────────────────────────────
PackedMaterialUBO pack(const Material& m);

// Reference value of the packing of a default-constructed Material. Used
// by the regression test to assert that `pack(Material{}) == identity()`.
PackedMaterialUBO identity();

// ─────────────────────────────────────────────────────────────────────────────
// SENTINEL CONTRACT TABLE
// ─────────────────────────────────────────────────────────────────────────────
//
//  UBO field                           | Value         | Meaning
// -------------------------------------+---------------+-------------------------
//  baseColorFactor.xyz                 | (1,1,1)       | white albedo (no tint)
//  baseColorFactor.w                   | 1.0           | fully opaque
//  mraoUnlit.x       (metallic)        | 0.0           | dielectric
//  mraoUnlit.y       (roughness)       | 1.0           | fully rough
//  mraoUnlit.z       (occlusionStr)    | 1.0           | full AO effect
//                                      | 0.0           | AO disabled
//  mraoUnlit.w       (unlit)           | 0.0           | full BRDF path
//                                      | 1.0           | unlit (albedo+emissive)
//  emissive.xyz                        | (0,0,0)       | no emission
//  emissive.w        (strength)        | 1.0           | no HDR boost
//                                      | >1.0          | KHR_materials_emissive_strength
//  normalAlphaIor.x  (normalScale)     | 1.0           | unscaled bumps
//  normalAlphaIor.y  (alphaCutoff)     | -1.0          | not in MASK mode (no discard)
//                                      | [0,1]         | MASK threshold
//  normalAlphaIor.z  (ior)             | 1.5           | dielectric F0=0.04
//  normalAlphaIor.w  (specularWeight)  | 1.0           | full F0 contribution
//  specularColorClearcoat.xyz          | (1,1,1)       | white specular tint
//  specularColorClearcoat.w (clearcoat)| 0.0           | no clearcoat lobe
//  ccSheenAniso.x  (clearcoatRough)    | 0.0           | mirror-smooth coat
//  ccSheenAniso.y  (anisoStrength)     | 0.0           | no anisotropy
//  ccSheenAniso.z  (anisoRotation)     | 0.0           | aligned to tangent
//  ccSheenAniso.w  (clearcoatNormScl)  | 1.0           | unscaled coat normal
//  sheenColorRoughness.xyz             | (0,0,0)       | no sheen lobe
//  sheenColorRoughness.w               | 0.0           | smooth sheen
//  iridescence.x   (factor)            | 0.0           | no thin-film
//  iridescence.y   (ior)               | 1.3           | thin-film IOR
//  iridescence.z   (thicknessMin nm)   | 100           | spec default
//  iridescence.w   (thicknessMax nm)   | 400           | spec default
//  transmissionVolume.x                | 0.0           | opaque
//  transmissionVolume.y (thickness)    | 0.0           | thin/no volume
//  transmissionVolume.z (attDist)      | ~∞ (1e20)     | no Beer-Lambert decay
//  attenuationColor.xyz                | (1,1,1)       | clear (no tint)
//  attenuationColor.w   (parallaxHeight) | 0.0         | no POM displacement
// ─────────────────────────────────────────────────────────────────────────────

}  // namespace mgfx::pbr

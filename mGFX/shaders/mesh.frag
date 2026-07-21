// shaders/mesh.frag — Phase 1.8 fragment shader (full PBR path).
//
// Implements Cook-Torrance specular (D_GGX + Smith-correlated visibility +
// Schlick Fresnel) plus the same KHR extensions the host BRDF library
// covers in mgfx::pbr::*: clearcoat, sheen (Charlie + Ashikhmin), iridescence,
// anisotropy (Burley aniso-GGX, KHR_materials_anisotropy), and IBL fallback to the analytical sky from
// AtmosphereBlock when no HDR env map is provided.
//
// Render-mode ladder (`pc.renderMode`):
//   1 = DiffuseOnly       (flat N·L + ambient, return early)
//   2 = Unlit             (base color only)
//   0 = Full              (full Cook-Torrance + KHR)

#version 460

// Build variants (see mGFX/CMakeLists.txt shader loop + vk::shaderVariantPath):
// each `//!variant` line asks the build to compile an extra .spv with the given
// -D defines. The base (no-define) compile still produces mesh.frag.spv. The
// HDR-only tier drops the normal G-buffer output.
//!variant MGFX_MESH_WRITE_NORMAL_GBUFFER=0

#define M_PI 3.14159265359
#define EPS  1e-4

#ifndef MGFX_MESH_WRITE_NORMAL_GBUFFER
#define MGFX_MESH_WRITE_NORMAL_GBUFFER 1
#endif

layout(location = 0) in vec3  vWorldPos;
layout(location = 1) in vec3  vWorldNormal;
layout(location = 2) in vec2  vUV;
layout(location = 3) in vec4  vColor;
layout(location = 4) in vec4  vTangent;
layout(location = 5) in float vViewSpaceDist;   // gl_Position.w from the vertex shader
layout(location = 6) in vec4  vPbrOverride;     // x=metallic, y=roughness; -1=inherit
layout(location = 7) in vec4  vClipPos;
layout(location = 8) in vec4  vPrevClipPos;

layout(set = 0, binding = 0, std140) uniform AtmosphereBlock {
    vec4 horizonTint;       // rgb=tint, a=worldRadiance
    vec4 zenithTint;        // rgb=tint, a=pulsePhase
    vec4 atmosControl;      // x=worldRadiance dup, y=pulsePhase dup,
                             // z=rippleIntensity, w=thermalDistortion
    vec4 groundTint;        // rgb=tint, a=reserved (Phase 3.7+ schema slice)
} atmos;

// Canonical analytical-sky gradient — 5-arg `sampleAnalyticalSky` mirrors
// `mgfx::pbr::sampleAtmosphere` (gradient branch). Re-declared inline below
// as a 1-arg wrapper that pulls the tints + worldRadiance from the
// AtmosphereBlock UBO so existing call sites stay terse.
#include "lib/atmosphere.glsl"
#include "lib/brdf.glsl"

vec3 safeNormalizeOr(vec3 v, vec3 fallback) {
    if (any(isnan(v)) || any(isinf(v))) return fallback;
    float len2 = dot(v, v);
    return (len2 > EPS * EPS) ? v * inversesqrt(len2) : fallback;
}

vec3 sanitizeHdr(vec3 c) {
    if (any(isnan(c)) || any(isinf(c))) return vec3(0.0);
    return clamp(c, vec3(0.0), vec3(65504.0));
}

float normalDerivativeVariance(vec3 n) {
    vec3 dx = dFdx(n);
    vec3 dy = dFdy(n);
    if (any(isnan(dx)) || any(isinf(dx)) || any(isnan(dy)) || any(isinf(dy))) {
        return 0.0;
    }
    return clamp(max(dot(dx, dx), dot(dy, dy)), 0.0, 1.0);
}

float roughnessWithNormalAA(float perceptualRoughness, float normalVariance) {
    float r = clamp(perceptualRoughness, 0.04, 1.0);
    // Specular aliasing happens in alpha = roughness^2 space. Fold a bounded
    // normal-derivative variance term into alpha, then convert back to the
    // perceptual roughness convention used by the rest of the shader.
    float alpha = r * r;
    float aaAlpha = clamp(alpha + clamp(normalVariance, 0.0, 1.0) * 0.20, alpha, 1.0);
    return clamp(sqrt(aaAlpha), r, 1.0);
}

// Lagarde 2014 "Moving Frostbite to PBR" §4.10.2 — derive a specular-occlusion
// factor from the baked AO so ambient SPECULAR is darkened in cavities the same
// way ambient diffuse already is. Rougher surfaces and grazing views recover
// more occlusion; a head-on smooth mirror keeps its full reflection. Identity
// (== 1.0) when ao == 1.0, so an untextured surface (white AO stub) is
// unaffected — this only bites once real occlusion maps arrive.
float specularOcclusion(float NoV, float ao, float perceptualRoughness) {
    return clamp(pow(max(NoV + ao, 0.0), exp2(-16.0 * perceptualRoughness - 1.0))
                 - 1.0 + ao, 0.0, 1.0);
}

vec3 orthogonalTangent(vec3 n) {
    // Pick the axis least likely to be parallel to the normal, then build a
    // tangent in the surface plane. This keeps normal-mapped assets stable
    // even when the loader had to supply a default tangent.
    vec3 axis = (abs(n.z) < 0.999) ? vec3(0.0, 0.0, 1.0)
                                  : vec3(0.0, 1.0, 0.0);
    return safeNormalizeOr(cross(axis, n), vec3(1.0, 0.0, 0.0));
}

#define MAX_LIGHTS 16
struct GPULight {
    vec4 positionKind;      // xyz=pos|dir, w=kind (-1 None, 0 Dir, 1 Pt, 2 Spot, 3 Rect, 4 Disk)
    vec4 colorRadiance;     // rgb=color, a=radiance
    vec4 spotParams;        // xyz=spotDir, w=cos(innerCone)
    vec4 auxiliary;         // x=cos(outerCone), y=range, z=falloffExp, w=areaWidth
    vec4 areaRight;         // xyz=area right, w=areaHeight
    vec4 areaUp;            // xyz=area up,    w=padding
};
layout(std430, set = 0, binding = 1) readonly buffer LightsBlock {
    uint     activeCount;
    uint     _pad0;
    uint     _pad1;
    uint     _pad2;
    GPULight lights[];
} lightsData;

struct Cluster {
    uint offset;
    uint count;
};

layout(std430, set = 0, binding = 9) readonly buffer ClusterGrid {
    Cluster clusters[];
} clusterGrid;

layout(std430, set = 0, binding = 10) readonly buffer ClusterIndices {
    uint globalIndexCount;
    uint indices[];
} clusterIndices;

layout(set = 0, binding = 2, std140) uniform ViewBlock {
    mat4 viewProjection;
    mat4 lightSpaceMatrices[3];   // PSSM cascades 0..2 (Phase 3.1)
    mat4 shadowLightMatrices[4];  // multi-light atlas (Phase 3.2)
    vec4 cascadeSplits;           // xyz=far view-space distances; w=reserved
    vec4 eyePosWorld;
    vec4 shadowAtlasParams;       // x=tileSizeNorm (=0.5); yzw=reserved
    mat4 invViewProjection;       // Phase 3.6 — SSR world-pos reconstruct
    vec4 volParams;
    vec4 volTint;
    vec4 sunDirParam;
    vec4 sunColorScatter;
    vec4 weatherParams;           // x=wetness, y=rainIntensity, z=snowIntensity, w=cloudCoverage
    vec4 windParams;              // xyz=wind vector, w=time
    mat4 prevViewProjection;      // Phase 8 TAA
    vec4 jitterParams;            // Phase 8 TAA xy=jitter, zw=prevJitter
} view;

layout(set = 1, binding = 0, std140) uniform MaterialScalars {
    vec4 baseColorFactor;        // xyz=albedo, w=alpha
    vec4 mraoUnlit;              // x=metallic, y=roughness, z=occlusion, w=unlit
    vec4 emissive;               // xyz=color, w=emissiveStrength
    vec4 normalAlphaIor;         // x=normalScale, y=alphaCutoff, z=ior, w=specularWeight
    vec4 specularColorClearcoat; // xyz=specularColor, w=clearcoat
    vec4 ccSheenAniso;           // x=ccRoughness, y=anisoStrength, z=anisoRotation, w=ccNormalScale
    vec4 sheenColorRoughness;    // xyz=sheenColor, w=sheenRoughness
    vec4 iridescence;            // x=factor, y=ior, z=thickMin, w=thickMax
    vec4 transmissionVolume;     // x=transmission, y=thickness, z=attenDist, w=reserved
    vec4 attenuationColor;       // xyz=color, w=reserved
} mat_;

// All 17 material texture bindings (set=1, binding=1..17) are live.
// When a scene material doesn't author a slot, the host engine (createMaterial
// in Engine.cpp) binds a 1×1 neutral stub so each texture() call collapses
// to the identity multiplier for that slot. Stub types per RenderSchema.h:
//   m_whiteAlbedo (sRGB white)  — albedo, emissive, sheenColor
//   m_whiteLinear (linear 1.0) — MR, occlusion, transmission, thickness,
//                                 specular, specularColor, iridescence,
//                                 iridescenceThickness, sheenRoughness,
//                                 clearcoat, clearcoatRoughness
//   m_neutralNormal ((0,0,1))  — normal, clearcoatNormal
//   m_anisotropyNeutral        — anisotropy (R=1,G≈0.502,B=1):
//                                 dir=(1,~0)→ rotation≈0; strength×1.0
//   binding 1 — albedo (sRGB; multiplied into baseColorFactor)
//   binding 2 — normal (UNORM tangent-space; perturbs vWorldNormal via TBN)
//   binding 3 — MR     (UNORM; .g = roughness, .b = metallic — glTF spec)
//   binding 4 — emissive (sRGB; multiplied into emissiveFactor)
//   binding 5 — occlusion (UNORM; .r = AO, attenuates ambient term)
layout(set = 1, binding = 1) uniform sampler2D albedoSampler;
layout(set = 1, binding = 2) uniform sampler2D normalSampler;
layout(set = 1, binding = 3) uniform sampler2D metallicRoughnessSampler;
layout(set = 1, binding = 4) uniform sampler2D emissiveSampler;
layout(set = 1, binding = 5) uniform sampler2D occlusionSampler;
//   binding 6 — transmission (UNORM; .r multiplies transmissionFactor —
//                KHR_materials_transmission spec. Stub = m_whiteLinear,
//                R=1 → identity bypass)
layout(set = 1, binding = 6) uniform sampler2D transmissionSampler;
//   binding 7 — specular (UNORM; .a multiplies specularWeight —
//                KHR_materials_specular spec. Stub = m_whiteLinear,
//                A=1 → identity bypass)
layout(set = 1, binding = 7) uniform sampler2D specularSampler;
//   binding 8 — specularColor (linear sRGB; .rgb multiplies
//                specularColorFactor — KHR_materials_specular spec.
//                Stub = m_whiteLinear, RGB=(1,1,1) → identity tint)
layout(set = 1, binding = 8) uniform sampler2D specularColorSampler;
//   binding 9 — thickness (UNORM; .g multiplies thicknessFactor —
//                KHR_materials_volume spec. Stub = m_whiteLinear,
//                G=1 → identity bypass)
layout(set = 1, binding = 9) uniform sampler2D thicknessSampler;
//   binding 10 — iridescence (UNORM; .r multiplies iridescenceFactor —
//                KHR_materials_iridescence spec. Stub = m_whiteLinear,
//                R=1 → identity bypass)
//   binding 11 — iridescenceThickness (UNORM; .g lerps thicknessMin..Max —
//                KHR_materials_iridescence spec. Stub = m_whiteLinear,
//                G=1 → mix() returns thicknessMax, matching the prior
//                scalar-only behaviour bit-identical for unauthored slots)
layout(set = 1, binding = 10) uniform sampler2D iridescenceSampler;
layout(set = 1, binding = 11) uniform sampler2D iridescenceThicknessSampler;
//   binding 12 — sheenColor (sRGB; .rgb multiplies sheenColorFactor —
//                KHR_materials_sheen spec. Stub = m_whiteAlbedo (sRGB white),
//                RGB=(1,1,1) → identity tint)
//   binding 13 — sheenRoughness (UNORM; .a multiplies sheenRoughnessFactor —
//                KHR_materials_sheen spec uses the alpha channel so it can
//                be packed into the sheenColor texture by authoring tools.
//                Stub = m_whiteLinear, A=1 → identity bypass)
layout(set = 1, binding = 12) uniform sampler2D sheenColorSampler;
layout(set = 1, binding = 13) uniform sampler2D sheenRoughnessSampler;
//   binding 14 — clearcoat (UNORM; .r multiplies clearcoatFactor —
//                KHR_materials_clearcoat spec. Stub = m_whiteLinear, R=1 → identity)
//   binding 15 — clearcoatRoughness (UNORM; .g multiplies clearcoatRoughnessFactor —
//                G channel matches the KHR spec channel assignment. Stub = m_whiteLinear,
//                G=1 → identity bypass)
//   binding 16 — clearcoatNormal (UNORM; RGB tangent-space normal map sampled
//                in the SAME TBN as the base normal — per KHR spec the clearcoat
//                normal does not need a second tangent frame. Stub = m_neutralNormal,
//                unpacks to (0,0,1) → Ncc = TBN·(0,0,1) = N → identity bypass)
layout(set = 1, binding = 14) uniform sampler2D clearcoatSampler;
layout(set = 1, binding = 15) uniform sampler2D clearcoatRoughnessSampler;
layout(set = 1, binding = 16) uniform sampler2D clearcoatNormalSampler;
//   binding 17 — anisotropy (UNORM; R,G = 2D direction vector (×2−1);
//                B = strength multiplier on anisotropyStrength.
//                Stub = m_anisotropyNeutral (255,128,255,255):
//                R=1, G≈0.502 → dir=(1,~0.004) → atan2≈0 rad; B=1 → ×1.0.
//                NOT m_whiteLinear: R=G=1 → atan2(1,1)=π/4 (45° spurious).
layout(set = 1, binding = 17) uniform sampler2D anisotropySampler;
//   binding 18 — height (UNORM; .r provides height for Parallax Occlusion Mapping).
//                Stub = m_blackLinear (R=0 → flat).
layout(set = 1, binding = 18) uniform sampler2D heightSampler;

// Phase 3.1: 3-cascade shadow map array for the first directional light.
// Same descriptor type as the Phase 2.0 single shadow — Vulkan widens the
// binding's `descriptorCount` to 3, and the GLSL declaration becomes a
// fixed-size sampler array. Stub callers (cube/spheres demos) write the
// same 1×1 image view into all three slots; sampleShadow's
// out-of-frustum branch returns 1.0 (lit) so no real shadowing happens
// when matrices are identity.
layout(set = 0, binding = 3) uniform sampler2D shadowMaps[3];

// Phase 3.2: single 2D shadow atlas image, packed 2×2. mesh.frag sub-rects
// each light into its quadrant via an NDC→atlas-UV tile transform. Stub
// callers bind the same 1×1 white texture they bind into shadowMaps[]
// (the per-light atlas index defaults to -1 = "no atlas sample" so the
// stub texel is never touched).
layout(set = 0, binding = 7) uniform sampler2D shadowAtlas;
layout(set = 0, binding = 12) uniform sampler2D inContactShadowMask;

// Phase 3.7+ — captured opaque-scene sampler (§7.4 refraction). The host
// engine vkCmdCopyImage's the post-opaque HDR target into this image
// between the opaque and translucent passes. Translucent fragments with
// `mat_.normalAlphaIor.z > 1.001` AND the `kRenderFlagRefraction` bit set
// sample this at a UV displaced by the surface's projected world normal,
// then mix the refracted background into the output (replacing the
// alpha-blend over). Opaque draws never read this — the bit is unset on
// opaque and the existing render-mode dispatch returns early before the
// refraction branch runs. CLAMP_TO_EDGE on the host sampler so a
// distorted UV that lands off-screen reads the nearest valid scene pixel.
layout(set = 0, binding = 4) uniform sampler2D opaqueSceneMap;

// Phase 3.7+ — real prefiltered cubemap IBL.
//   binding 5 = irradiance cube (diffuse term; integrated cosine-weighted
//                 over the analytical atmosphere; single mip)
//   binding 6 = radiance cube   (specular term; GGX-prefiltered per mip;
//                 sample at LOD = roughness * (mipLevels-1))
// When `quality.envIBLEnabled` is off, the host binds a 1×1×6 black stub
// at both slots and packs `atmos.atmosControl.z = 0`. mesh.frag's
// `envIBLActive` gate then routes ambient through the analytical-sky
// fallback (`sampleAnalyticalSky`), which keeps the Basic/Standard tiers
// bit-identical with the pre-Phase-3.7+ path — flipping `envIBL` on never
// changes a scene that authored `envIBLEnabled = false`.
layout(set = 0, binding = 5) uniform samplerCube envIrradianceMap;
layout(set = 0, binding = 6) uniform samplerCube envRadianceMap;

layout(push_constant, std430) uniform Push {
    mat4 modelMatrix;
    vec4 baseColor;
    uint renderMode;
    uint shadowCascadeIdx;        // shadow pipeline only — matrix index
    uint shadowMatrixSpace;       // shadow pipeline only — 0=cascade, 1=atlas
    uint featureFlags;
} pc;

layout(location = 0) out vec4 outColor;
// Phase 3.6 — normal G-buffer for the screen-space-reflections post pass.
// World-space (not view-space) so post.frag can stay independent of the
// engine's view UBO and rotate into view via `view.invViewProjection`.
// `.a` carries an SSR-eligibility mask: 1.0 = this fragment is a candidate
// for SSR (opaque, non-discarded); 0.0 = not eligible (sky, discarded
// alpha-test fragment). The host compiles this shader twice from the same
// source: default writes HDR+normal, MGFX_MESH_WRITE_NORMAL_GBUFFER=0 writes
// HDR only for tiers with no post normal consumers.
#if MGFX_MESH_WRITE_NORMAL_GBUFFER
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec2 outVelocity;
#endif

void writeNormalGBuffer(vec3 n, float roughnessOrMask) {
#if MGFX_MESH_WRITE_NORMAL_GBUFFER
    outNormal = vec4(n, roughnessOrMask);
    
    // TAA Phase 8 - Output Velocity
    vec2 currentNdc = vClipPos.xy / max(vClipPos.w, EPS) - view.jitterParams.xy;
    vec2 prevNdc    = vPrevClipPos.xy / max(vPrevClipPos.w, EPS) - view.jitterParams.zw;
    outVelocity = (currentNdc - prevNdc) * 0.5;
#endif
}

// Phase 3.7+ — Vogel-disc PCF helpers.
//
// `vogelDisk(i, N)` returns the i-th sample on a unit disc (radius ≤ 1)
// distributed by the golden-angle spiral. Compared to a Halton or
// Hammersley disc, Vogel reaches "close enough to uniform" with the
// fewest taps — it's the canonical low-tap-count disc in shipping
// engines (Frostbite, Ubisoft Anvil, the Witcher 3 dev talks). Per-
// fragment rotation `r` (radians) breaks the visible spiral pattern so
// neighbouring fragments don't share a sample direction, eliminating
// the mid-frequency banding the unrotated grid produces.
vec2 vogelDisk(int i, int N, float r) {
    const float GOLDEN = 2.39996323;     // 2π · (3 - √5) / 2 — golden angle
    float radius = sqrt((float(i) + 0.5) / float(N));
    float angle  = float(i) * GOLDEN + r;
    return vec2(radius * cos(angle), radius * sin(angle));
}

// Interleaved-Gradient-Noise rotation per fragment. Cheap (3 muls + a
// fract) and produces a visually-pleasing dither pattern without any
// per-fragment texture sample.  Author: Jorge Jimenez (CoD: AW 2014).
float pcfRotation() {
    const vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(gl_FragCoord.xy, magic.xy))) * 6.2831853;
}

// Tap count + radius (in texels) for each `ShadowFilterMode`. Values
// chosen so the visual hand-off between modes is smooth — radius scales
// roughly with sqrt(taps) so the per-tap density stays comparable.
struct PCFConfig { int taps; float texelRadius; };
PCFConfig pcfConfig(int filterMode) {
    if (filterMode <= 0) return PCFConfig(1, 0.0);
    if (filterMode == 1) return PCFConfig(9,  1.5);    // PCF9
    if (filterMode == 2) return PCFConfig(13, 2.5);    // PCF13
    return PCFConfig(21, 3.5);                          // PCF21
}

// PCSS (Percentage-Closer Soft Shadows, filterMode 4) — contact-hardening.
//
// Two-pass approach:
//   Pass 1 (blocker search): sample a Vogel disc of radius kPCSSLightWidth
//     texels around the receiver; average the depth of samples that are
//     *closer to the light* (potential occluders). If no occluder found
//     the fragment is unshadowed — early-out 1.0.
//   Pass 2 (adaptive PCF): penumbra radius (texels) =
//     clamp((receiverDepth − avgBlockerDepth) × kPCSSLightWidth, 1, kPCSSMaxRadius)
//     Multiply form instead of divide so avgBlocker→0 at near-plane can't
//     blow up. The kPCSSFilterTaps Vogel PCF then runs at that adaptive radius,
//     producing tight contact shadows and wide soft distant-caster penumbrae.
const int   kPCSSBlockerTaps = 16;
const int   kPCSSFilterTaps  = 21;
const float kPCSSLightWidth  = 32.0;   // texels per depth unit; tune for shadow-map density
const float kPCSSMaxRadius   = 28.0;   // hard cap — prevents grazing-angle kernel explosion
// Physical light radius (metres) used as PCSS fallback when auxiliary.w == 0.
// Represents a small LED-style emitter — just enough to avoid perfectly hard edges.
const float kPointLightDefaultRadius = 0.04;

// Blocker search for the cascade shadow maps (full [0,1]² UV space clamped).
float pcssBlockerSearch(sampler2D sm, vec2 uv, float receiver, float searchTx) {
    vec2  txSz = 1.0 / vec2(textureSize(sm, 0));
    float rot  = pcfRotation();
    float sum  = 0.0;
    int   cnt  = 0;
    for (int i = 0; i < kPCSSBlockerTaps; ++i) {
        vec2  s = clamp(uv + vogelDisk(i, kPCSSBlockerTaps, rot) * searchTx * txSz,
                        vec2(0.0), vec2(1.0));
        float d = texture(sm, s).r;
        if (d < receiver) { sum += d; ++cnt; }
    }
    return cnt > 0 ? sum / float(cnt) : -1.0;
}

// Blocker search for the atlas — clamps to [lo, hi] so samples never bleed
// across tile boundaries into a neighbouring light's quadrant.
float pcssBlockerSearchAtlas(vec2 atlasUV, float receiver, float searchTx,
                              vec2 lo, vec2 hi) {
    vec2  txSz = 1.0 / vec2(textureSize(shadowAtlas, 0));
    float rot  = pcfRotation();
    float sum  = 0.0;
    int   cnt  = 0;
    for (int i = 0; i < kPCSSBlockerTaps; ++i) {
        vec2  s = clamp(atlasUV + vogelDisk(i, kPCSSBlockerTaps, rot) * searchTx * txSz,
                        lo, hi);
        float d = texture(shadowAtlas, s).r;
        if (d < receiver) { sum += d; ++cnt; }
    }
    return cnt > 0 ? sum / float(cnt) : -1.0;
}

// Read the host-packed shadow filter mode out of view.shadowAtlasParams.y.
// Cast back to int via a tolerant rounding so float quantization doesn't
// silently demote PCF21 → PCF13.
int currentShadowFilterMode() {
    return clamp(int(view.shadowAtlasParams.y + 0.5), 0, 4);
}

// Vogel-disc PCF shadow sample for a SPECIFIC cascade. Returns 1.0 = fully
// lit, 0.0 = fully shadowed. Out-of-frustum coords fall through to lit,
// which is what we want at the boundary of every cascade — the next-larger
// cascade picks up the slack via the `pickCascade` selector below.
float sampleShadowCascade(vec3 worldPos, int cascade, float nDotL) {
    vec4 lightSpacePos = view.lightSpaceMatrices[cascade] * vec4(worldPos, 1.0);
    vec3 ndc = lightSpacePos.xyz / max(lightSpacePos.w, EPS);
    vec2 uv  = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 ||
        uv.y < 0.0 || uv.y > 1.0 ||
        ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    // Per-cascade bias: larger cascades cover more world per texel, so
    // they need a proportionally larger bias to avoid acne. The 1.5×
    // step matches the log-uniform split scaling.
    //
    // Slope scaling: a surface oblique to the light (small N·L) spans a larger
    // depth range across a single shadow texel, so a fixed bias that is fine
    // head-on lets it self-shadow (acne) at grazing light angles. Scale the
    // constant up to ~3× as N·L → 0 while leaving face-on surfaces (N·L → 1)
    // at the original minimal bias — killing grazing acne WITHOUT adding
    // peter-panning where the small bias already worked.
    const float biasBase = 0.0015;
    float slope = clamp(1.0 - nDotL, 0.0, 1.0);
    float bias  = biasBase * (1.0 + 1.5 * float(cascade)) * (1.0 + 2.0 * slope);
    float currentDepth = ndc.z - bias;

    if (currentShadowFilterMode() == 4) {
        float avgBlocker = pcssBlockerSearch(shadowMaps[cascade], uv, currentDepth,
                                             kPCSSLightWidth);
        if (avgBlocker < 0.0) return 1.0;
        float penumbraTx = clamp((currentDepth - avgBlocker) * kPCSSLightWidth,
                                  1.0, kPCSSMaxRadius);
        vec2  txSz = 1.0 / vec2(textureSize(shadowMaps[cascade], 0));
        float rot  = pcfRotation();
        float sum  = 0.0;
        for (int i = 0; i < kPCSSFilterTaps; ++i) {
            vec2 off = vogelDisk(i, kPCSSFilterTaps, rot) * penumbraTx * txSz;
            vec2 s   = clamp(uv + off, vec2(0.0), vec2(1.0));
            sum += currentDepth <= texture(shadowMaps[cascade], s).r ? 1.0 : 0.0;
        }
        return sum / float(kPCSSFilterTaps);
    }

    PCFConfig cfg = pcfConfig(currentShadowFilterMode());
    if (cfg.taps == 1) {
        // Hard 1-tap path. No rotation, no kernel, single texel compare.
        return currentDepth <= texture(shadowMaps[cascade], uv).r ? 1.0 : 0.0;
    }

    vec2 texelSize = 1.0 / vec2(textureSize(shadowMaps[cascade], 0));
    float rot = pcfRotation();
    float sum = 0.0;
    for (int i = 0; i < cfg.taps; ++i) {
        vec2 off = vogelDisk(i, cfg.taps, rot) * cfg.texelRadius * texelSize;
        vec2 s   = clamp(uv + off, vec2(0.0), vec2(1.0));
        float sd = texture(shadowMaps[cascade], s).r;
        sum += currentDepth <= sd ? 1.0 : 0.0;
    }
    return sum / float(cfg.taps);
}

// PSSM cascade selector. `viewDist` is the view-space distance forwarded
// from the vertex shader (gl_Position.w). Falls through cascades 0..1; if
// the fragment is past split[1] we land on cascade 2. There's no fade
// band yet — mesh appears to "snap" between cascades — but the per-cascade
// bias scaling above keeps the snap invisible at typical roughness.
int pickCascade(float viewDist) {
    if (viewDist < view.cascadeSplits.x) return 0;
    if (viewDist < view.cascadeSplits.y) return 1;
    return 2;
}

float sampleShadow(vec3 worldPos, float viewDist, vec2 screenUv, float nDotL) {
    float sscs = texture(inContactShadowMask, screenUv).r;
    int c = pickCascade(viewDist);
    return min(sscs, sampleShadowCascade(worldPos, c, nDotL));
}

// Sample the multi-light shadow atlas for a SPECIFIC tile. `tile` selects
// one of the four quadrants:
//   0 → top-left   (atlas UV [0..0.5]×[0..0.5])
//   1 → top-right  (atlas UV [0.5..1]×[0..0.5])
//   2 → bot-left   (atlas UV [0..0.5]×[0.5..1])
//   3 → bot-right  (atlas UV [0.5..1]×[0.5..1])
// Returns 1.0 = fully lit, 0.0 = fully shadowed; out-of-frustum coords
// fall through to lit so a tiny sliver outside the light's authored
// frustum doesn't punch a black hole. 3×3 PCF for soft edges.
float sampleShadowAtlasTile(vec3 worldPos, int tile, float physLightRadius, float nDotL) {
    if (tile < 0 || tile > 3) return 1.0;
    vec4 lightSpacePos = view.shadowLightMatrices[tile] * vec4(worldPos, 1.0);
    vec3 ndc = lightSpacePos.xyz / max(lightSpacePos.w, EPS);
    vec2 tileUV = ndc.xy * 0.5 + 0.5;   // [0..1] tile-local
    if (tileUV.x < 0.0 || tileUV.x > 1.0 ||
        tileUV.y < 0.0 || tileUV.y > 1.0 ||
        ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    // Atlas-space UV: tile origin + scaled tile-local UV.
    float tx = float(tile & 1);
    float ty = float((tile >> 1) & 1);
    vec2  tileSize = vec2(view.shadowAtlasParams.x);  // 0.5 for 2×2
    vec2  atlasOrigin = vec2(tx, ty) * tileSize;
    vec2  atlasUV     = atlasOrigin + tileUV * tileSize;

    // Slope-scaled bias — mirrors sampleShadowCascade's grazing-acne fix
    // (slice 3). Atlas tiles are single-frustum, so there's no per-cascade
    // term; only the N·L slope factor. A surface oblique to the light
    // (small N·L) spans a larger depth range per texel, so scale the base
    // up to 3× as N·L → 0 while leaving face-on surfaces (N·L → 1) at the
    // original minimal bias — killing grazing acne WITHOUT adding
    // peter-panning where the small bias already worked.
    const float biasBase = 0.0020;     // slightly larger than cascade base
    float slope          = clamp(1.0 - nDotL, 0.0, 1.0);
    float bias           = biasBase * (1.0 + 2.0 * slope);
    float currentDepth   = ndc.z - bias;

    // Vogel-disc PCF inside the tile: clamp the sample neighborhood to
    // tile bounds so a fragment near the edge of one light's tile doesn't
    // bleed into its neighbour.
    vec2 atlasMin = atlasOrigin;
    vec2 atlasMax = atlasOrigin + tileSize;
    vec2 texelSize = 1.0 / vec2(textureSize(shadowAtlas, 0));

    if (currentShadowFilterMode() == 4) {
        // Convert the light's physical radius to shadow-map texels.
        // atlasHalfTexels is the tile half-extent in texels (atlas / 4 since
        // the atlas is a 2×2 grid). A physically larger emitter covers a wider
        // fraction of the tile at unit depth, producing softer contact shadows.
        float atlasHalfTexels = float(textureSize(shadowAtlas, 0).x) * 0.25;
        float lightWidthTx    = clamp(physLightRadius * atlasHalfTexels, 1.0, kPCSSMaxRadius);
        float avgBlocker = pcssBlockerSearchAtlas(atlasUV, currentDepth,
                                                   lightWidthTx, atlasMin, atlasMax);
        if (avgBlocker < 0.0) return 1.0;
        float penumbraTx = clamp((currentDepth - avgBlocker) * lightWidthTx,
                                  1.0, kPCSSMaxRadius);
        float rot = pcfRotation();
        float sum = 0.0;
        for (int i = 0; i < kPCSSFilterTaps; ++i) {
            vec2 off = vogelDisk(i, kPCSSFilterTaps, rot) * penumbraTx * texelSize;
            vec2 uv_ = clamp(atlasUV + off, atlasMin, atlasMax);
            sum += currentDepth <= texture(shadowAtlas, uv_).r ? 1.0 : 0.0;
        }
        return sum / float(kPCSSFilterTaps);
    }

    PCFConfig cfg = pcfConfig(currentShadowFilterMode());
    if (cfg.taps == 1) {
        return currentDepth <= texture(shadowAtlas, atlasUV).r ? 1.0 : 0.0;
    }
    float rot = pcfRotation();
    float sum = 0.0;
    for (int i = 0; i < cfg.taps; ++i) {
        vec2 off = vogelDisk(i, cfg.taps, rot) * cfg.texelRadius * texelSize;
        vec2 uv  = clamp(atlasUV + off, atlasMin, atlasMax);
        float sd = texture(shadowAtlas, uv).r;
        sum += currentDepth <= sd ? 1.0 : 0.0;
    }
    return sum / float(cfg.taps);
}

// Atmospheric IBL fallback: 1-arg wrapper that forwards to the canonical
// 5-arg `sampleAnalyticalSky` from `lib/atmosphere.glsl`, pulling the
// three tints + worldRadiance from the AtmosphereBlock UBO. Bit-equal
// to host `pbr::sampleAtmosphere` (gradient branch only — celestial
// augments stay host-side; the validator's `missing-sky-celestial-fence`
// pin enforces that.)
#include "lib/clouds.glsl"

vec3 sampleAnalyticalSky(vec3 dirWorld) {
    vec3 sky = sampleAnalyticalSky(dirWorld,
                                atmos.horizonTint.rgb,
                                atmos.zenithTint.rgb,
                                atmos.groundTint.rgb,
                                atmos.horizonTint.a);
    return applyProceduralClouds(sky, dirWorld, view.windParams.w, view.weatherParams.w, view.sunDirParam.xyz);
}

// Per-light contribution (directional / point / spot).
vec3 evaluateLight(GPULight light, vec3 N, vec3 Ncc, vec3 V, vec3 worldPos,
                    vec3 albedo, vec3 F0,
                    float metallic, float roughness,
                    float ccFactor, float ccRoughness,
                    vec3 sheenColor, float sheenRoughness,
                    float iridFactor, float iridIor, float iridThickness,
                    vec3 T, vec3 B, float anisoStr, float anisoRot) {
    int kind = int(light.positionKind.w);
    if (kind < 0) return vec3(0.0);

    vec3  L;
    float attenuation = 1.0;

    if (kind == 0) {
        // Directional. positionKind.xyz is "toward the light" (CPU-inverted).
        L = normalize(light.positionKind.xyz);
    } else {
        // Point or spot — positionKind.xyz is world position.
        vec3 toLight = light.positionKind.xyz - worldPos;
        float dist   = length(toLight);
        L = toLight / max(dist, EPS);

        // Inverse-power falloff with optional range cutoff.
        float falloff = pow(max(dist, EPS), max(light.auxiliary.z, EPS));
        attenuation /= (1.0 + falloff);
        if (light.auxiliary.y > 0.0) {
            // Smooth cutoff between 0.8·range and range.
            float r = light.auxiliary.y;
            attenuation *= 1.0 - smoothstep(r * 0.8, r, dist);
        }
        if (kind == 2) {
            // Spot cone (cos cached on CPU).
            float cosAngle = dot(-L, normalize(light.spotParams.xyz));
            float cosOuter = light.auxiliary.x;
            float cosInner = light.spotParams.w;
            attenuation   *= smoothstep(cosOuter, cosInner, cosAngle);
        }
    }

    if (attenuation <= 0.0) return vec3(0.0);
    vec3 radiance = light.colorRadiance.rgb * light.colorRadiance.a * attenuation;
    return evaluateBRDF(N, Ncc, V, L, albedo, F0, metallic, roughness,
                         ccFactor, ccRoughness, sheenColor, sheenRoughness,
                         iridFactor, iridIor, iridThickness,
                         T, B, anisoStr, anisoRot)
            * radiance;
}

void main() {
    // Phase 4.opt — TBN normal mapping. Build the tangent-bitangent-normal
    // basis from the geometric normal + the per-vertex tangent (handedness
    // in `vTangent.w`, mirrors the glTF convention). The neutral-stub
    // tangent-space normal is (0,0,1), so unauthored slots produce
    // perturbed = geometric — bit-identical bypass of the no-normal-map
    // case. `mat_.normalAlphaIor.x` is `normalScale` (glTF spec): scales
    // the perturbation magnitude (clamped >= 0 to avoid sign flips).
    vec3 Ng = safeNormalizeOr(vWorldNormal, vec3(0.0, 1.0, 0.0));
    if (!gl_FrontFacing) Ng = -Ng;
    vec3 T  = safeNormalizeOr(vTangent.xyz, orthogonalTangent(Ng));
    // Re-orthogonalize against Ng (Gram-Schmidt) so meshes whose tangents
    // drifted out of orthogonal during interpolation still produce a valid
    // basis. If an asset has no tangent, or the default tangent is parallel
    // to the normal, rebuild the tangent deterministically in the surface
    // plane instead of normalizing a zero vector.
    T       = T - Ng * dot(Ng, T);
    T       = safeNormalizeOr(T, orthogonalTangent(Ng));
    float tangentSign = (abs(vTangent.w) > EPS) ? sign(vTangent.w) : 1.0;
    vec3 B  = safeNormalizeOr(cross(Ng, T), orthogonalTangent(T)) * tangentSign;
    mat3 TBN = mat3(T, B, Ng);

    // ─── Phase 21.0: Parallax Occlusion Mapping (POM) ─────────────────────
    vec2 currentUV = vUV;
    float parallaxHeightScale = mat_.attenuationColor.w;
    if (parallaxHeightScale > 0.0) {
        vec3 viewDirWS = safeNormalizeOr(view.eyePosWorld.xyz - vWorldPos, Ng);
        vec3 viewDirTS = vec3(dot(viewDirWS, T), dot(viewDirWS, B), dot(viewDirWS, Ng));
        viewDirTS = normalize(viewDirTS);
        
        float minLayers = 8.0;
        float maxLayers = 32.0;
        float numLayers = mix(maxLayers, minLayers, abs(viewDirTS.z));
        float layerDepth = 1.0 / numLayers;
        float currentLayerDepth = 0.0;
        
        vec2 p = viewDirTS.xy * parallaxHeightScale / max(abs(viewDirTS.z), EPS);
        vec2 deltaUV = p / numLayers;
        
        vec2 uv = currentUV;
        // Assume height map stores 1=high, 0=low. Raymarching needs depth.
        float currentDepthMapValue = 1.0 - texture(heightSampler, uv).r;
        
        int stepIdx = 0;
        while(currentLayerDepth < currentDepthMapValue && stepIdx < 64) {
            uv -= deltaUV;
            currentDepthMapValue = 1.0 - texture(heightSampler, uv).r;
            currentLayerDepth += layerDepth;
            stepIdx++;
        }
        
        vec2 prevTexCoords = uv + deltaUV;
        float afterDepth  = currentDepthMapValue - currentLayerDepth;
        float beforeDepth = (1.0 - texture(heightSampler, prevTexCoords).r) - currentLayerDepth + layerDepth;
        
        float weight = afterDepth / (afterDepth - beforeDepth);
        currentUV = mix(uv, prevTexCoords, clamp(weight, 0.0, 1.0));
    }

    vec3 nT = texture(normalSampler, currentUV).xyz * 2.0 - 1.0;
    float normalScale = max(mat_.normalAlphaIor.x, 0.0);
    nT.xy *= normalScale;
    vec3 N  = safeNormalizeOr(TBN * nT, Ng);
    // KHR_materials_clearcoat — sample the coat's own tangent-space normal in
    // the SAME TBN as the base normal (per KHR spec; no second tangent frame
    // needed). `mat_.ccSheenAniso.w` carries clearcoatNormalScale (clamped >=0
    // to avoid sign flips). Neutral-normal stub = (0.5,0.5,1) UNORM → ccnT
    // unpacks to (0,0,1) → Ncc = TBN·(0,0,1) = Ng (the geometric surface
    // normal). This matches the KHR_materials_clearcoat spec: "When a
    // clearcoatNormalTexture is not given, no normal mapping is applied to
    // the clear coat layer, even if normal mapping is applied to the base
    // material." The pre-slice clearcoat path used the base-perturbed `N`
    // for the clearcoat lobe (non-compliant); aligning to spec is the
    // correctness improvement this slice intentionally lands.
    vec3 ccnT = texture(clearcoatNormalSampler, currentUV).xyz * 2.0 - 1.0;
    float ccNormalScale = max(mat_.ccSheenAniso.w, 0.0);
    ccnT.xy *= ccNormalScale;
    vec3 Ncc = safeNormalizeOr(TBN * ccnT, Ng);

    // --- Weather: Rain Ripples ---
    float rainIntensity = clamp(view.weatherParams.y, 0.0, 1.0);
    if (rainIntensity > 0.0 && Ng.y > 0.1) {
        float time = view.windParams.w;
        vec2 rippleUV = vWorldPos.xz * 6.0;
        vec2 cell = floor(rippleUV);
        float r1 = fract(sin(dot(cell, vec2(12.9898, 78.233))) * 43758.5453);
        float r2 = fract(sin(dot(cell, vec2(39.346, 11.135))) * 43758.5453);
        
        vec2 localPos = fract(rippleUV) - vec2(0.5) + vec2(r1, r2) * 0.4 - 0.2;
        float dist = length(localPos);
        
        float rippleTime = fract(time * 2.0 + r1);
        float rippleRing = smoothstep(0.0, 0.05, abs(dist - rippleTime * 0.3));
        float rippleStrength = (1.0 - rippleRing) * (1.0 - rippleTime) * rainIntensity;
        
        if (dist > 0.0) {
            vec3 rippleWorld = normalize(vec3(localPos.x * 4.0, 1.0, localPos.y * 4.0));
            float blend = rippleStrength * clamp((Ng.y - 0.1) * 2.0, 0.0, 1.0);
            N = normalize(mix(N, rippleWorld, blend));
            Ncc = normalize(mix(Ncc, rippleWorld, blend));
        }
    }

    vec3 V  = safeNormalizeOr(view.eyePosWorld.xyz - vWorldPos, Ng);
    float normalAaVariance = normalDerivativeVariance(N);
    float clearcoatNormalAaVariance = normalDerivativeVariance(Ncc);

    // ─── Material unpack ───────────────────────────────────────────────────
    vec4  sampled       = texture(albedoSampler, currentUV);
    vec3  baseAlbedo    = sampled.rgb * mat_.baseColorFactor.rgb * vColor.rgb;
    float baseAlpha     = sampled.a   * mat_.baseColorFactor.a   * vColor.a;

    float alphaCutoff   = mat_.normalAlphaIor.y;     // -1 = disabled
    if (alphaCutoff >= 0.0 && baseAlpha < alphaCutoff) {
        discard;
    }

    // Phase 4.opt — sample the metallic-roughness texture (.g=roughness,
    // .b=metallic per glTF spec) and the occlusion texture (.r=AO).
    // Stub-bound slots return identity (white) so the multiplies below are
    // bit-identical with the no-texture authored case.
    vec4  mrSample      = texture(metallicRoughnessSampler, currentUV);
    float occlusionTex  = texture(occlusionSampler, currentUV).r;

    // Sentinel-disciplined per-instance override: negative components mean
    // "inherit from material UBO". Lets one drawInstanced call vary metallic
    // and roughness per cell without authoring N material UBOs. The MR
    // texture sample is folded in *after* the override resolution so a
    // textured material with a per-instance override still wins — the
    // override is the operator-side intent, the texture is the asset-side.
    float metallic       = clamp((vPbrOverride.x >= 0.0) ? vPbrOverride.x : mat_.mraoUnlit.x * mrSample.b,
                                 0.0, 1.0);
    float roughness      = clamp((vPbrOverride.y >= 0.0) ? vPbrOverride.y : mat_.mraoUnlit.y * mrSample.g, 0.04, 1.0);
    roughness = roughnessWithNormalAA(roughness, normalAaVariance);

    // Weather wetness override
    float wetness = clamp(view.weatherParams.x, 0.0, 1.0);
    if (wetness > 0.0) {
        // Darken albedo and decrease roughness (make it wet and glossy)
        baseAlbedo = mix(baseAlbedo, baseAlbedo * 0.3, wetness);
        roughness  = mix(roughness, mix(0.04, 0.1, roughness), wetness);
    }

    // Weather Snow Accumulation
    float snowIntensity = clamp(view.weatherParams.z, 0.0, 1.0);
    if (snowIntensity > 0.0) {
        float upFactor = clamp(N.y, 0.0, 1.0);
        float snowMask = clamp((upFactor - 0.3) * 2.0, 0.0, 1.0) * snowIntensity;
        if (snowMask > 0.0) {
            baseAlbedo = mix(baseAlbedo, vec3(0.85, 0.90, 0.95), snowMask);
            roughness  = mix(roughness, 0.6, snowMask);
            metallic   = mix(metallic, 0.0, snowMask);
            N = normalize(mix(N, vec3(0.0, 1.0, 0.0), snowMask * 0.8));
            Ncc = normalize(mix(Ncc, vec3(0.0, 1.0, 0.0), snowMask * 0.8));
            // Re-evaluate AA variance for the flattened snow normal
            normalAaVariance = mix(normalAaVariance, 0.0, snowMask);
            clearcoatNormalAaVariance = mix(clearcoatNormalAaVariance, 0.0, snowMask);
        }
    }
    // Occlusion combines the per-material strength scalar with the texture
    // sample. `occlusionStrength` (mraoUnlit.z) is mix(1.0, sampled.r, strength)
    // per glTF spec — so strength=0 ignores the texture, strength=1 uses it
    // fully.
    float occlusion      = mix(1.0, occlusionTex, clamp(mat_.mraoUnlit.z, 0.0, 1.0));
    bool  unlit          = mat_.mraoUnlit.w >= 0.5;

    // Phase 4.opt — emissive texture multiplies into the factor. White stub
    // = identity multiply for unauthored slots.
    vec3  emissiveTex    = texture(emissiveSampler, currentUV).rgb;
    vec3  emissiveColor  = mat_.emissive.rgb * emissiveTex;
    float emissiveStr    = max(mat_.emissive.w, 0.0);

    float ior            = max(mat_.normalAlphaIor.z, 1.0001);
    // KHR_materials_specular — UBO factors modulated by per-texel maps.
    // specularSampler.a multiplies the specular weight (dielectric f0 mix);
    // specularColorSampler.rgb tints the dielectric reflectance. White stubs
    // (A=1, RGB=1) at unauthored slots reproduce the prior scalar-only
    // behaviour bit-identical: factor*1 = factor; rgb*1 = rgb.
    float specTexel      = texture(specularSampler,      currentUV).a;
    vec3  specColorTexel = texture(specularColorSampler, currentUV).rgb;
    float specWeight     = clamp(mat_.normalAlphaIor.w * specTexel, 0.0, 1.0);
    vec3  specColor      = clamp(mat_.specularColorClearcoat.rgb * specColorTexel,
                                 vec3(0.0), vec3(1.0));
    // KHR_materials_clearcoat — scalar UBO + per-texel modulation.
    // Texture .r at binding 14 multiplies clearcoatFactor; UBO sentinel 0.0
    // still collapses the lobe (ccFactor=0 → the clearcoat `if` is skipped).
    // Texture .g at binding 15 multiplies clearcoatRoughnessFactor — G channel
    // per glTF spec. Both stubs are m_whiteLinear (all channels=1 UNORM) so the
    // scalar-only path is bit-identical: factor*1=factor, roughness*1=roughness.
    float ccFactor    = clamp(mat_.specularColorClearcoat.w * texture(clearcoatSampler, currentUV).r,
                              0.0, 1.0);
    float ccRoughness = clamp(mat_.ccSheenAniso.x     * texture(clearcoatRoughnessSampler, currentUV).g,
                              0.04, 1.0);
    ccRoughness = roughnessWithNormalAA(ccRoughness, clearcoatNormalAaVariance);
    // KHR_materials_sheen — scalar UBO + per-texel modulation.
    // Texture .rgb at binding 12 multiplies the colour factor; (0,0,0) UBO
    // sentinel still collapses the lobe regardless of texel value (the
    // BRDF kernel gates on `max(sheenColor) > 0`). Texture .a at binding 13
    // multiplies the roughness factor — alpha-channel placement matches the
    // spec so authoring tools can pack colour+roughness into a single image.
    // White stubs (sRGB (1,1,1) and linear A=1) reproduce the prior
    // scalar-only behaviour bit-identical: factor*1 = factor.
    vec3  sheenColorTexel = texture(sheenColorSampler,     currentUV).rgb;
    float sheenRoughTexel = texture(sheenRoughnessSampler, currentUV).a;
    vec3  sheenColor      = clamp(mat_.sheenColorRoughness.rgb * sheenColorTexel,
                                  vec3(0.0), vec3(1.0));
    float sheenRough      = clamp(mat_.sheenColorRoughness.w * sheenRoughTexel,
                                  0.04, 1.0);

    // KHR_materials_iridescence — scalar UBO + per-texel modulation.
    // Texture .r at binding 10 multiplies the factor (UBO sentinel 0 still
    // collapses the lobe regardless of texel value). Texture .g at binding
    // 11 lerps between mat_.iridescence.z (thicknessMin) and .w (thicknessMax).
    // Stub = m_whiteLinear (R=1, G=1) reproduces the prior scalar-only
    // behaviour bit-identical: factor*1 = factor; mix(min, max, 1) = max.
    float iridTexel       = texture(iridescenceSampler, currentUV).r;
    float iridThickTexel  = texture(iridescenceThicknessSampler, currentUV).g;
    float iridFactor    = clamp(mat_.iridescence.x * iridTexel,
                                0.0, 1.0);                         // 0 = no thin-film (sentinel off)
    float iridIor       = max(mat_.iridescence.y, 1.0001);          // thin-film IOR (default 1.3)
    float iridThickness = mix(mat_.iridescence.z,                   // thicknessMin nm (100 default)
                              mat_.iridescence.w,                   // thicknessMax nm (400 default)
                              iridThickTexel);

    // KHR_materials_anisotropy — scalars from ccSheenAniso.yz (packed by
    // MaterialPack.cpp alongside clearcoatRoughness and clearcoatNormalScale),
    // modulated by the per-texel direction + strength map at binding 17.
    //   B  multiplies anisotropyStrength  (neutral stub B=1 → identity).
    //   R,G decode a 2D direction; atan2(G*2-1, R*2-1) is added to anisoRot.
    //   Neutral stub (R=1, G≈0.502) → atan2(~0, 1)≈0 → zero offset (identity).
    // At sentinel (anisoStr = 0), anisoStr*B = 0 → evaluateBRDF still skips the
    // anisotropic path (the if(anisoStr>0) guard holds after the multiply).
    // T and B are already in world space from the TBN decomposition above.
    float anisoStr = mat_.ccSheenAniso.y;   // [0, 1]: 0 = isotropic
    float anisoRot = mat_.ccSheenAniso.z;   // radians: grain direction in tangent plane
    {
        vec3 anisoTex = texture(anisotropySampler, currentUV).rgb;
        anisoStr = clamp(anisoStr * anisoTex.b, 0.0, 0.99);
        anisoRot = anisoRot + atan(anisoTex.g * 2.0 - 1.0, anisoTex.r * 2.0 - 1.0);
    }

    vec3 F0 = computeF0(baseAlbedo, metallic, ior, specColor, specWeight);

    // ─── Render-mode ladder ────────────────────────────────────────────────
    if (pc.renderMode == 1u) {
        // DiffuseOnly flat path: pure N·L + tiny ambient.
        float NdotL = max(dot(N, normalize(vec3(0.4, 1.0, 0.5))), 0.0);
        vec3 lit = baseAlbedo * (vec3(0.06) + NdotL);
        outColor = vec4(sanitizeHdr(lit), baseAlpha);
        // DiffuseOnly is a debug/baseline path — emit normal but mark fully
        // rough so SSR's roughness-fade collapses the contribution to 0.
        writeNormalGBuffer(N, 1.0);
        return;
    } else if (pc.renderMode == 2u) {
        // Unlit path: base color only.
        outColor = vec4(sanitizeHdr(baseAlbedo), baseAlpha);
        writeNormalGBuffer(N, 1.0);
        return;
    }

    // ─── Ambient: real prefiltered cube IBL with analytical-sky fallback ──
    // `atmosControl.z`  — env-IBL gate: 1.0 when bindings 5/6 hold real
    //                      baked cubes, 0.0 when they hold the 1×1 stub.
    // `atmosControl.w`  — radiance LOD ceiling (kEnvRadianceMips - 1).
    // Both packed by `Engine::packAtmosphere`. The LOD-from-roughness
    // mapping is the canonical Karis split-sum recipe: mip 0 is a perfect
    // mirror, the smallest mip is full-rough.
    float envIBLActive = atmos.atmosControl.z;
    float envMaxLod    = atmos.atmosControl.w;
    vec3  envIrr;
    vec3  envRad;
    vec3  ambSpecular;
    vec3  ambDiffuse;
    if (envIBLActive > 0.5) {
        envIrr = texture(envIrradianceMap, N).rgb;
        envRad = textureLod(envRadianceMap, reflect(-V, N),
                             roughness * envMaxLod).rgb;
        // Karis split-sum AB factors. `NoV` is clamped above 0 so back-
        // facing TBN edges don't flip the Fresnel-bias term negative.
        float NoV_amb = max(dot(N, V), EPS);
        vec2  AB      = envBRDFTerms_LutFree(NoV_amb, roughness);
        vec3  FssEss  = envBRDF_LutFree(NoV_amb, roughness, F0);

        // Fdez-Aguera 2019 multi-scatter compensation (JCGT 8(1)). Single-
        // scatter GGX integration ignores the energy that bounces multiple
        // times across the microfacet surface; the geometric-series sum
        // re-injects it. Without this term, rough metals (metallic = 1,
        // roughness > ~0.5) lose ~30% of their ambient brightness — the
        // textbook "metallic darkening" artifact of vanilla split-sum IBL.
        // The magic constant 1/21 is the closed-form average of Schlick
        // Fresnel weighted by sin·cos·dθ over the upper hemisphere.
        //
        // Ess  = AB.x + AB.y               total single-scatter throughput
        // Ems  = 1 - Ess                   missing energy
        // Favg = F0 + (1 - F0)/21          hemisphere-average Fresnel
        // Fms  = FssEss·Favg / (1 - Ems·Favg)   geometric MS sum
        // kD   = albedo·(1 - FssEss - Fms·Ems)·(1 - metallic)
        // ambient = envRad·FssEss + envIrr·(kD + Fms·Ems)
        float Ess   = AB.x + AB.y;
        float Ems   = 1.0 - Ess;
        vec3  Favg  = F0 + (1.0 - F0) * (1.0 / 21.0);
        vec3  Fms   = FssEss * Favg / max(1.0 - Ems * Favg, vec3(EPS));
        vec3  kD    = baseAlbedo * (1.0 - FssEss - Fms * Ems)
                                  * (1.0 - metallic);

        ambSpecular = envRad * FssEss;
        // Multi-scatter Fms·Ems re-applies even at metallic = 1 because
        // re-bounced energy still re-fresnels through F0 — that's the
        // contribution the legacy `(1-metallic)·albedo·envIrr` formula
        // unconditionally drops to zero for metals.
        ambDiffuse  = (kD + Fms * Ems) * envIrr * occlusion;
    } else {
        // Analytical-sky fallback. The 1-arg `sampleAnalyticalSky` wrapper
        // already applies `worldRadiance` via the canonical 5-arg overload
        // (lib/atmosphere.glsl: `* worldRadiance` on the return), so the
        // call sites here MUST NOT re-multiply by `atmos.horizonTint.a` —
        // doing so produces `worldRadiance²` ambient brightness, which is
        // invisible at the default `worldRadiance = 1.0` but breaks the
        // cross-tier baseline contract for any other value (Basic/Standard
        // would diverge from the High/Ultra IBL-active branch, whose
        // prefiltered cubes encode worldRadiance exactly once via the host
        // `pbr::sampleAtmosphere` bake). Specular form is intentionally
        // the legacy `F0 * (1-roughness)` approximation, and the diffuse
        // term is the legacy `albedo·(1-metallic)` form: this branch is
        // the P1-sentinel bypass for `quality.envIBLEnabled = false`. The
        // split-sum + Fdez-Aguera upgrade ships only on the `envIBLActive`
        // branch above. Validator pin `redundant-worldradiance-mul` keeps
        // the call sites honest.
        envIrr = sampleAnalyticalSky(N);
        envRad = sampleAnalyticalSky(reflect(-V, N));
        ambSpecular = envRad * F0 * (1.0 - roughness);
        ambDiffuse  = envIrr * baseAlbedo * (1.0 - metallic) * occlusion;
    }
    // ─── Ambient-specular occlusion — energy that must NOT be there ────────
    // Mirror of the diffuse `occlusion` term for the specular lobe, plus a
    // horizon fade. Both are identity on the current untextured scene (AO = 1,
    // N == geometric normal) and only activate with real occlusion/normal maps.
    //  (1) Specular occlusion: apply the baked AO to ambient specular too, not
    //      just diffuse, so reflections don't glow inside occluded cavities.
    //  (2) Horizon occlusion: a reflection vector bent below the geometric
    //      surface (grazing views on high-frequency normal maps) samples the
    //      env for directions the surface itself blocks — fade it out using the
    //      geometric vertex normal as the true horizon (Frostbite / McAuley).
    {
        float NoV_occ = max(dot(N, V), EPS);
        ambSpecular *= specularOcclusion(NoV_occ, occlusion, roughness);
        vec3  Rspec   = reflect(-V, N);
        float horizon = clamp(1.0 + dot(Rspec, normalize(vWorldNormal)), 0.0, 1.0);
        ambSpecular  *= horizon * horizon;
    }
    vec3 ambient = ambDiffuse + ambSpecular;

    // ─── Direct lights ────────────────────────────────────────────────────
    // Two shadow paths fold in here:
    //   * cascade  — slot 0 if directional, sampled via sampleShadow()
    //   * atlas    — any slot whose `areaUp.w >= 0` claims an atlas tile;
    //                 sampled via sampleShadowAtlasTile(...). Slot 0 may
    //                 *also* claim a tile if the host wants belt-and-braces
    //                 (e.g. an ortho-fit "everything beyond the cascades"
    //                 — currently unused, but the shader path is uniform).
    // `kFeatureFlagNoShadows` short-circuits both.
    bool noShadows = (pc.featureFlags & 1u) != 0u;
    vec3 direct = vec3(0.0);
    if (lightsData.activeCount > 0u) {
        vec2 ndc = vClipPos.xy / max(vClipPos.w, EPS);
        vec2 uv = ndc * 0.5 + 0.5;
        uint gx = clamp(uint(uv.x * 16.0), 0u, 15u);
        uint gy = clamp(uint(uv.y * 9.0), 0u, 8u);
        float sliceZ = log(max(vViewSpaceDist, 0.1) / 0.1) * (24.0 / log(1000.0 / 0.1));
        uint gz = clamp(uint(sliceZ), 0u, 23u);
        uint clusterIdx = gx + gy * 16u + gz * 16u * 9u;

        uint offset = clusterGrid.clusters[clusterIdx].offset;
        uint count = clusterGrid.clusters[clusterIdx].count;

        for (uint k = 0u; k < count; ++k) {
            uint i = clusterIndices.indices[offset + k];
            vec3 lobe = evaluateLight(lightsData.lights[i], N, Ncc, V, vWorldPos,
                                       baseAlbedo, F0, metallic, roughness,
                                       ccFactor, ccRoughness,
                                       sheenColor, sheenRough,
                                       iridFactor, iridIor, iridThickness,
                                       T, B, anisoStr, anisoRot);
            if (!noShadows) {
                // Cascade shadow for the first directional light only.
                if (i == 0u && int(lightsData.lights[0].positionKind.w) == 0) {
                    // positionKind.xyz is "toward the light" (CPU-inverted), so
                    // N·L drives the slope-scaled shadow bias directly.
                    float shadowNoL = max(dot(N, normalize(lightsData.lights[0].positionKind.xyz)), 0.0);
                    lobe *= sampleShadow(vWorldPos, vViewSpaceDist, uv, shadowNoL);
                }
                // Atlas shadow for any light that claimed a tile. The
                // per-light tile index is packed into `areaUp.w` (float;
                // <0 = no tile). Multiplicative — a light that claims both
                // cascade + atlas (rare) gets both attenuations stacked.
                float atlasIdxF = lightsData.lights[i].areaUp.w;
                if (atlasIdxF >= 0.0) {
                    // auxiliary.w = areaWidth (physical emitter radius in metres).
                    // Fall back to kPointLightDefaultRadius for pure point lights.
                    float physR = max(lightsData.lights[i].auxiliary.w, kPointLightDefaultRadius);
                    // Per-light N·L for the slope-scaled atlas bias — derived
                    // exactly as evaluateLight() does: directional lights carry a
                    // CPU-inverted "toward light" dir in positionKind.xyz; point/
                    // spot lights carry a world position, so L points fragment→light.
                    vec4 pk = lightsData.lights[i].positionKind;
                    vec3 Latlas = (int(pk.w) == 0)
                        ? normalize(pk.xyz)
                        : normalize(pk.xyz - vWorldPos);
                    float atlasNoL = max(dot(N, Latlas), 0.0);
                    lobe *= sampleShadowAtlasTile(vWorldPos, int(atlasIdxF), physR, atlasNoL);
                }
            }
            direct += lobe;
        }
    } else {
        // Legacy 3-light fallback: warm key + cool fill + soft top.
        GPULight key   = GPULight(vec4(normalize(vec3( 0.4,  0.9,  0.5)), 0.0),
                                   vec4(1.0, 0.96, 0.88, 2.5),
                                   vec4(0,0,0,1), vec4(0,0,0,0),
                                   vec4(0,0,0,0), vec4(0,0,0,0));
        GPULight fill  = GPULight(vec4(normalize(vec3(-0.4,  0.3, -0.6)), 0.0),
                                   vec4(0.55, 0.62, 0.85, 0.6),
                                   vec4(0,0,0,1), vec4(0,0,0,0),
                                   vec4(0,0,0,0), vec4(0,0,0,0));
        GPULight top   = GPULight(vec4(vec3( 0.0,  1.0,  0.0), 0.0),
                                   vec4(1.0, 1.0, 1.0, 0.4),
                                   vec4(0,0,0,1), vec4(0,0,0,0),
                                   vec4(0,0,0,0), vec4(0,0,0,0));
        direct += evaluateLight(key,  N, Ncc, V, vWorldPos, baseAlbedo, F0, metallic, roughness, ccFactor, ccRoughness, sheenColor, sheenRough, iridFactor, iridIor, iridThickness, T, B, anisoStr, anisoRot);
        direct += evaluateLight(fill, N, Ncc, V, vWorldPos, baseAlbedo, F0, metallic, roughness, ccFactor, ccRoughness, sheenColor, sheenRough, iridFactor, iridIor, iridThickness, T, B, anisoStr, anisoRot);
        direct += evaluateLight(top,  N, Ncc, V, vWorldPos, baseAlbedo, F0, metallic, roughness, ccFactor, ccRoughness, sheenColor, sheenRough, iridFactor, iridIor, iridThickness, T, B, anisoStr, anisoRot);
    }

    // ─── Compose ──────────────────────────────────────────────────────────
    vec3 emissive = emissiveColor * emissiveStr;
    vec3 finalColor;
    if (unlit) {
        finalColor = baseAlbedo + emissive;
    } else {
        finalColor = ambient + direct + emissive;
    }

    // Phase 3.7+ — IoR refraction (§7.4). Translucent draws set
    // `kRenderFlagRefraction` (bit 7 = 128u) when the host engine has
    // `quality.refractionEnabled = true`. The refraction sample is
    // additionally gated on `material.normalAlphaIor.z > 1.001` (legacy
    // surfaces with ior == 1 keep their alpha-blend path) and
    // `transmissionVolume.x > 0` (zero-transmission surfaces aren't
    // physically transmissive).
    //
    // Algorithm — thin-slab approximation: project the world normal into
    // clip space as a direction (w=0), normalise to a unit screen-space
    // displacement direction, scale by (ior - 1) × thickness, then sample
    // the captured opaque scene at the displaced UV. The result is mixed
    // into `finalColor` weighted by the per-material `transmission` factor
    // and tinted by `attenuationColor` (Beer-Lambert simplification for a
    // unit-length path through the medium). Setting `baseAlpha = 1.0`
    // before the host alpha-blend `over` ensures the destination is fully
    // overwritten — we've already composited the background contribution.
    //
    // Cost: 1 mat4×vec4 mul + 1 length() + 1 textureSize + 1 texture()
    // tap, all branched out for non-refracting surfaces. Sub-microsecond
    // per fragment on the demo asset set.
    {
        bool wantRefr = (pc.featureFlags & 128u) != 0u;
        float surfaceIor    = mat_.normalAlphaIor.z;
        // KHR_materials_transmission: per-texel mask in R channel multiplies
        // the scalar `transmissionFactor` (`m_whiteLinear` stub → R=1 →
        // bit-identical bypass when no texture is bound).
        float transmissionTexel = texture(transmissionSampler, currentUV).r;
        float transmission  = clamp(mat_.transmissionVolume.x * transmissionTexel,
                                     0.0, 1.0);
        if (wantRefr && surfaceIor > 1.001 && transmission > 0.0) {
            vec4 nClip = view.viewProjection * vec4(N, 0.0);
            vec2 dispDir = nClip.xy;
            float dispLen = length(dispDir);
            if (dispLen > 1e-4) dispDir /= dispLen;
            // `transmissionVolume.y` is the per-material thickness in
            // metres (GLTF KHR_materials_volume). 0.05 fallback keeps
            // legacy materials authored without thickness reading as
            // "thin glass" rather than a no-op.
            // KHR_materials_volume: per-texel thickness mask in G channel
            // multiplies the scalar `thicknessFactor` (`m_whiteLinear` stub
            // → G=1 → bit-identical bypass when no texture is bound).
            float thicknessTexel = texture(thicknessSampler, currentUV).g;
            float thickness = max(mat_.transmissionVolume.y * thicknessTexel,
                                   0.05);
            float disp      = (surfaceIor - 1.0) * thickness * 0.05;
            vec2 fragUV     = gl_FragCoord.xy
                             / vec2(textureSize(opaqueSceneMap, 0));
            vec2 distortedUV = clamp(fragUV + dispDir * disp,
                                       vec2(0.0), vec2(1.0));
            vec3 refracted  = texture(opaqueSceneMap, distortedUV).rgb;
            // Per-material attenuation tint. `attenuationColor.xyz`
            // defaults to white (vec3(1)), so legacy glass without an
            // authored colour reads as neutral refraction.
            refracted      *= mat_.attenuationColor.xyz;
            finalColor      = mix(finalColor, refracted, transmission);
            baseAlpha       = 1.0;
        }
    }

    outColor = vec4(sanitizeHdr(finalColor), baseAlpha);
    // Phase 3.6 — world-space normal G-buffer for SSR. .a packs the
    // *effective* roughness so post.frag can fade reflections without a
    // second material lookup. unlit surfaces emit roughness=1.0 (rough
    // matte → SSR contribution collapses to 0 via roughness-fade). Discard
    // paths above (`alphaCutoff`) skip this write entirely; the attachment
    // keeps its clear value, and post.frag's `length(normal) < 0.5` guard
    // treats those texels as "no SSR".
    writeNormalGBuffer(N, unlit ? 1.0 : roughness);
}

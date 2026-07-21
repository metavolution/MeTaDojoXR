// shaders/post.frag — HDR → display-referred tonemap post-pass.
//
// Reads the linear-HDR RGBA16F offscreen color attachment (filled by
// mesh.frag) and writes display-referred RGB to the sRGB swapchain target.
// The framebuffer's sRGB encoder applies the gamma; this shader's job is
// only to map the unbounded HDR signal into [0, 1].
//
// Every curve here is a per-channel near-translation of the host code in
// src/pbr/Tonemap.cpp. The host-side `toneMap(c, curve)` and this GPU
// dispatch must agree per channel — invariant test [4] in the host suite
// covers monotonicity; the matching GPU parity test arrives in a later
// phase. If a curve gets retuned, retune both sides.
//
// Curve dispatch: `pc.curveId` is `static_cast<int>(mgfx::pbr::TonemapCurve)`.
// Numeric values are stable across versions (see Tonemap.h). Don't reorder.

#version 460

layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D hdrColor;
// Phase 3.0 slice B — bloom mip-0 result; the engine renders a 5-mip
// half-res ladder via shaders/bloom.frag, then samples the upsampled mip 0
// here for the final additive composite. When the engine's bloom is
// disabled the binding stays valid (bound to a black mip-0) and `pc.bloomStrength`
// is 0 — output is bit-identical to the old single-sampler path.
layout(set = 0, binding = 1) uniform sampler2D bloomColor;
// Phase 3.5 — shared swapchain depth attachment, post-store. NEAREST
// sampler so 8 disc taps see exact depth values (LINEAR averages across
// silhouette discontinuities and rings). When `aoStrength == 0` this
// binding stays bound but the SSAO factor collapses to 1.0, so the
// pipeline is single-path with bit-identical bypass when SSAO is off.
layout(set = 0, binding = 2) uniform sampler2D depthMap;
// Phase 3.6 — world-space normal G-buffer + roughness in .a. Written by
// mesh.frag as a 2nd colour attachment of the opaque pass; translucent
// runs in a separate render-pass scope without this attachment, so its
// fragments don't disturb the opaque normals. LINEAR filtering is fine
// here — neighbouring opaque texels share normals well within a disc tap;
// silhouette edges produce a thin transition that reads as soft SSR
// boundary rather than a ring artefact. CLAMP_TO_EDGE keeps off-screen
// taps inert (they get the nearest-edge normal; depth check still rejects
// them via the usual 1.0 sky guard).
layout(set = 0, binding = 3) uniform sampler2D normalMap;

layout(push_constant, std430) uniform Push {
    float exposure;
    int   curveId;
    float bloomStrength;
    float vignetteStrength;   // 0 = bypass; 1 = corners go black
    float vignetteInner;      // smooth-darken inner radius (0..~0.7 = centre..half-diagonal)
    float vignetteOuter;      // smooth-darken outer radius
    float aoStrength;         // 0 = bypass; 1 = full SSAO darken
    float aoRadius;           // sample disc scale (≈1.0 default; ~12-pixel disc at 1080p)
    float ssrStrength;        // Phase 3.6 — 0 = bypass; 1 = full SSR mix
    float ssrMaxRoughness;    // Phase 3.6 — fade SSR above this (≈0.6)
    float ssrThickness;       // Phase 3.6 — hit-depth tolerance (NDC depth units; ≈0.002 for znear=0.1 zfar=100)
    float ssrMaxStepsF;       // Phase 3.6 — max march iterations (float-packed)
    float ssrStepSize;        // Phase 3.6 — per-iteration world-space stride
    float ssrFadeEdge;        // Phase 3.6 — screen-edge fade band (≈0.1)
    int   aoMode;             // Phase 3.7 — 0 = depth-only SSAO, 1 = GTAO
    float ssrRoughBlur;
    } pc;

layout(set = 0, binding = 6, std140) uniform PostProcessSettings {
    float ssgiStrength;
    float ssgiRadius;
    int   ssgiMaxSteps;
    int   ssgiEnabled;
    float fxaaStrength;        // Phase 3.7+ — 0 = bypass; 1 = full FXAA blend
    float fxaaEdgeThreshold;   // Phase 3.7+ — relative luma edge threshold (≈0.166)
    float fxaaEdgeThresholdMin;// Phase 3.7+ — absolute luma floor (≈0.0833)
    float fxaaSubpix;          // Phase 3.7+ — subpixel blend strength (≈0.75)
    float chromaticAberrationStrength;
    float filmGrainStrength;
    float time;
    float lensFlareStrength;
    float lensFlareThreshold;
    int   lensFlareGhosts;
    float lensFlareHaloWidth;
    float dofStrength;       // Phase 4.1 — Depth of Field
    float dofFocusDistance;
    float dofFocusRange;
    float dofBlurRadius;
    float godRaysStrength;   // Phase 4.2 — Screen Space God Rays
    float outlineStrength;   // Phase 4.4 — Screen Space Stylized Outlines
    float outlineThickness;
    float outlineDepthThreshold;
    float outlineNormalThreshold;
    vec4  outlineColor;
    float retroCrtStrength;
    float kuwaharaStrength;
    float kuwaharaRadius;
    float _pad_nv0;
    vec4  nightVisionColorAndStrength;
    float scannerVisionRadius;
    float scannerVisionThickness;
    vec4  scannerVisionColor;
    float contactShadowsStrength;
    float contactShadowsRayLength;
    int   contactShadowsMaxSteps;
    float contactShadowsThickness;
    float halationStrength;
    float halationThreshold;
    float halationRadius;
    float _pad_halation;
    vec4  colorGradingSlope;
    vec4  colorGradingOffset;
    vec4  colorGradingPower;
    float colorGradingSaturation;
    float colorGradingStrength;
    float sharpenStrength;
    float lensDropletsStrength;
    float causticsStrength;
    float causticsScale;
    float causticsSpeed;
    float _pad_caustics;
    float thermalVisionStrength;
    float thermalVisionMinTemp;
    float thermalVisionMaxTemp;
    float _pad_thermal;
    float digitalGlitchStrength;
    float vhsDistortionStrength;
    float halftoneStrength;
    float halftoneScale;
    float pixelationStrength;
    float pixelationDownscale;
    float posterizationSteps;
    float _pad_pixelation;
    float asciiArtStrength;
    float asciiArtCharSize;
    float radialBlurStrength;
    int radialBlurSteps;
    float kaleidoscopeStrength;
    float kaleidoscopeSegments;
    float crosshatchStrength;
    float crosshatchSpacing;         // Phase 32.0
    float heatHazeStrength;          // Phase 33.0 — Screen Space Heat Haze
    float heatHazeSpeed;
    float heatHazeScale;
    float _pad_heathaze;
    float speedLinesStrength;        // Phase 34.0
    float lensFrostStrength;         // Phase 35.0
    float lensFrostUVScale;
    float _pad_speedlines2;
    vec4  speedLinesColor;
    float filmDamageStrength;        // Phase 36.0
    float hologramStrength;
    float hologramScanlineDensity;
    float hologramScanlineSpeed;
    float hologramFlicker;
    int   colorBlindnessType;
    float colorBlindnessStrength;
    float _pad_colorblind1;
    float _pad_colorblind2;
    float blueprintStrength;
    float blueprintGridScale;
    float ditheringStrength;
    float ditheringScale;
    float _pad_dithering1;
    float _pad_dithering2;
    float _pad_dithering3;
    
    vec4  blueprintBackgroundColor;
    vec4  blueprintLineColor;
    
    // Phase 41.0
    vec4  selectiveColorTarget;
    float selectiveColorStrength;
    float selectiveColorTolerance;
    float synthwaveStrength;
    float fisheyeStrength;
    float tvStaticStrength;
    float _pad_static;
    float tiltShiftStrength;
    float tiltShiftFocusLine;
    float tiltShiftFocusWidth;
    float stainedGlassStrength;
    float stainedGlassCellSize;
    float stainedGlassEdgeThickness;
    float _pad_stainedglass;
    float matrixRainStrength;
    float matrixRainSpeed;
    float matrixRainDensity;
    float _pad_matrixRain;
    float pointillismStrength;
    float pointillismScale;
    float pointillismJitter;
    float _pad_pointillism;
    float gameboyStrength;
    float _pad_gameboy1;
    float _pad_gameboy2;
    float _pad_gameboy3;
    float celShadingStrength;
    float celShadingLevels;
    float watercolorStrength;
    float watercolorEdgeBleed;
    float popArtStrength;
    float pencilSketchStrength;
    float pencilSketchResolution;
    float _pad_popart3;
    float filmBurnStrength;
    float filmBurnSpeed;
    float swirlStrength;
    float swirlRadius;
    float swirlAngle;
    float colorInvertStrength;
    float _pad_vignette;
    vec4  duotoneColorHigh;
    vec4  duotoneColorLow;
    float duotoneStrength;
    float embossStrength;
    float sobelStrength;
    float ortonStrength;
    float bleachBypassStrength;
    float phosphorMaskStrength;
    float phosphorMaskScale;
    float _pad_phosphor;
    float infraredStrength;
    float technicolorStrength;
    float _pad_infrared2;
    float _pad_infrared3;
    float drunkVisionStrength;
    float drunkVisionSpeed;
    float _pad_drunk1;
    float _pad_drunk2;
    float drosteStrength;
    float drosteZoom;
    float drosteFrequency;
    float _pad_droste;
    float pixelSortStrength;
    float pixelSortThreshold;
    float _pad_pixelsort1;
    float _pad_pixelsort2;
    float sepiaStrength;
    float solarizeStrength;      // Phase 70.0
    float solarizeThreshold;     // Phase 70.0
    float underwaterStrength;    // Phase 71.0
    float underwaterSpeed;       // Phase 71.0
    float underwaterScale;       // Phase 71.0
    float _pad_underwater1;
    float _pad_underwater2;
    float cctvStrength;          // Phase 72.0
    float cctvScanlineDensity;
    float _pad_cctv1;
    float _pad_cctv2;
    float blackHoleStrength;     // Phase 73.0
    float blackHoleMass;
    vec2  blackHolePosition;
} settings;

// Phase 3.6 — ViewBlock for SSR world-pos reconstruction. Mirrors
// `mgfx::pbr::ViewBlock` exactly. We reuse set 0 binding 4 here (a fresh
// slot in the post pipeline's set 0; the engine wires the same per-frame
// view UBO that the mesh pass uses, so no duplicate buffer is allocated).
layout(set = 0, binding = 4, std140) uniform ViewBlock {
    mat4 viewProjection;
    mat4 lightSpaceMatrices[3];
    mat4 shadowLightMatrices[4];
    vec4 cascadeSplits;
    vec4 eyePosWorld;
    vec4 shadowAtlasParams;
    mat4 invViewProjection;
    // Phase 3.7+ — volumetric / atmospheric-perspective fog. Engine writes
    // these every frame; `volParams.x == 0` is the bit-identical bypass
    // (Engine zeroes strength when quality.volumetricLightingEnabled = false).
    //   volParams       = (strength, heightFalloff, distanceDensity, baseHeight)
    //   volTint         = (rgb fog colour, w=noiseAmplitude — Phase 3.7+ fog density modulation)
    //   sunDirParam     = (xyz=to-sun unit vec, w=Henyey-Greenstein g ∈ (-1,1))
    //   sunColorScatter = (rgb=sun colour×radiance, w=in-scatter strength ∈ [0,1])
    vec4 volParams;
    vec4 volTint;
    vec4 sunDirParam;
    vec4 sunColorScatter;
    vec4 weatherParams;
    vec4 windParams;
} view;

layout(set = 0, binding = 5, std430) readonly buffer ExposureBlock {
    float currentExposure;
} exposureData;

// Per-frame atmosphere — same buffer the mesh pass binds at view-set
// binding 0. The scene pass draws geometry only; post owns the sky
// background, evaluated with the canonical analytical gradient onto
// texels whose depth is still at the far-plane clear value.
layout(set = 0, binding = 7, std140) uniform AtmosphereBlock {
    vec4 horizonTint;       // rgb=tint, a=worldRadiance
    vec4 zenithTint;        // rgb=tint, a=pulsePhase
    vec4 atmosControl;      // x=worldRadiance dup, y=pulsePhase dup,
                             // z=rippleIntensity, w=thermalDistortion
    vec4 groundTint;        // rgb=tint, a=reserved
} atmos;

#include "lib/atmosphere.glsl"

bool postDepthConsumersEnabled() {
    return pc.aoStrength > 0.0 ||
           pc.ssrStrength > 0.0 ||
           view.volParams.x > 0.0 ||
           settings.dofStrength > 0.0 ||
           settings.ssgiEnabled == 1 ||
           settings.scannerVisionRadius > 0.0 ||
           settings.contactShadowsStrength > 0.0 ||
           settings.causticsStrength > 0.0 ||
           settings.thermalVisionStrength > 0.0 ||
           settings.outlineStrength > 0.0 ||
           settings.blueprintStrength > 0.0;
}


// --- Specialization Constants (Slice A) ---
layout(constant_id = 0) const bool enable_ssgi = false;
layout(constant_id = 1) const bool enable_fxaa = false;
layout(constant_id = 2) const bool enable_chromaticAberration = false;
layout(constant_id = 3) const bool enable_filmGrain = false;
layout(constant_id = 4) const bool enable_lensFlares = false;
layout(constant_id = 5) const bool enable_depthOfField = false;
layout(constant_id = 6) const bool enable_godRays = false;
layout(constant_id = 7) const bool enable_stylizedOutlines = false;
layout(constant_id = 8) const bool enable_retroCrt = false;
layout(constant_id = 9) const bool enable_kuwaharaFilter = false;
layout(constant_id = 10) const bool enable_nightVision = false;
layout(constant_id = 11) const bool enable_contactShadows = false;
layout(constant_id = 12) const bool enable_cinematicHalation = false;
layout(constant_id = 13) const bool enable_colorGrading = false;
layout(constant_id = 14) const bool enable_scannerVision = false;
layout(constant_id = 15) const bool enable_thermalVision = false;
layout(constant_id = 16) const bool enable_digitalGlitch = false;
layout(constant_id = 17) const bool enable_vhsDistortion = false;
layout(constant_id = 18) const bool enable_halftone = false;
layout(constant_id = 19) const bool enable_pixelation = false;
layout(constant_id = 20) const bool enable_asciiArt = false;
layout(constant_id = 21) const bool enable_radialBlur = false;
layout(constant_id = 22) const bool enable_kaleidoscope = false;
layout(constant_id = 23) const bool enable_crosshatch = false;
layout(constant_id = 24) const bool enable_heatHaze = false;
layout(constant_id = 25) const bool enable_speedLines = false;
layout(constant_id = 26) const bool enable_lensFrost = false;
layout(constant_id = 27) const bool enable_filmDamage = false;
layout(constant_id = 28) const bool enable_hologram = false;
layout(constant_id = 29) const bool enable_colorBlindness = false;
layout(constant_id = 30) const bool enable_blueprint = false;
layout(constant_id = 31) const bool enable_dithering = false;
layout(constant_id = 32) const bool enable_selectiveColor = false;
layout(constant_id = 33) const bool enable_synthwave = false;
layout(constant_id = 34) const bool enable_fisheye = false;
layout(constant_id = 35) const bool enable_tvStatic = false;
layout(constant_id = 36) const bool enable_tiltShift = false;
layout(constant_id = 37) const bool enable_stainedGlass = false;
layout(constant_id = 38) const bool enable_matrixRain = false;
layout(constant_id = 39) const bool enable_pointillism = false;
layout(constant_id = 40) const bool enable_gameboy = false;
layout(constant_id = 41) const bool enable_celShading = false;
layout(constant_id = 42) const bool enable_watercolor = false;
layout(constant_id = 43) const bool enable_popArt = false;
layout(constant_id = 44) const bool enable_pencilSketch = false;
layout(constant_id = 45) const bool enable_filmBurn = false;
layout(constant_id = 46) const bool enable_swirl = false;
layout(constant_id = 47) const bool enable_colorInvert = false;
layout(constant_id = 48) const bool enable_duotone = false;
layout(constant_id = 49) const bool enable_emboss = false;
layout(constant_id = 50) const bool enable_sobel = false;
layout(constant_id = 51) const bool enable_orton = false;
layout(constant_id = 52) const bool enable_bleachBypass = false;
layout(constant_id = 53) const bool enable_phosphorMask = false;
layout(constant_id = 54) const bool enable_infrared = false;
layout(constant_id = 55) const bool enable_technicolor = false;
layout(constant_id = 56) const bool enable_drunkVision = false;
layout(constant_id = 57) const bool enable_droste = false;
layout(constant_id = 58) const bool enable_pixelSort = false;
layout(constant_id = 59) const bool enable_sepia = false;
layout(constant_id = 60) const bool enable_solarize = false;
layout(constant_id = 61) const bool enable_underwater = false;
layout(constant_id = 62) const bool enable_cctv = false;
layout(constant_id = 63) const bool enable_blackHole = false;

#include "lib/tonemap.glsl"

// ─── Post-process kernels — see shaders/lib/ ──────────────────────────────
// Include order is load-bearing:
//   postfx_common defines reconstructWorldPos + kSsrEps used by postfx_ao,
//   postfx_ssr, and postfx_fog. postfx_fxaa calls dispatchTonemap (tonemap.glsl,
//   included above). All five are post.frag-scoped: they reference `pc.`,
//   `view.`, and the sampler bindings declared above, and therefore compile
//   only as part of this translation unit.
#include "lib/postfx_common.glsl"
#include "lib/postfx_ao.glsl"
#include "lib/postfx_ssr.glsl"
#include "lib/postfx_fog.glsl"
#include "lib/postfx_precipitation.glsl"
#include "lib/postfx_lensflare.glsl"
#include "lib/postfx_fxaa.glsl"
#include "lib/postfx_dof.glsl"
#include "lib/postfx_godrays.glsl"
#include "lib/postfx_outline.glsl"
#include "lib/postfx_retrocrt.glsl"
#include "lib/postfx_nightvision.glsl"
#include "lib/postfx_ssgi.glsl"
#include "lib/postfx_scannervision.glsl"
#include "lib/postfx_sscs.glsl"
#include "lib/postfx_halation.glsl"
#include "lib/postfx_colorgrading.glsl"
#include "lib/postfx_cas.glsl"
#include "lib/postfx_lensdroplets.glsl"
#include "lib/postfx_caustics.glsl"
#include "lib/postfx_thermal.glsl"
#include "lib/postfx_glitch.glsl"
#include "lib/postfx_vhs.glsl"
#include "lib/postfx_halftone.glsl"
#include "lib/postfx_pixelation.glsl"
#include "lib/postfx_ascii.glsl"
#include "lib/postfx_radialblur.glsl"
#include "lib/postfx_kaleidoscope.glsl"
#include "lib/postfx_crosshatch.glsl"
#include "lib/postfx_heathaze.glsl"
#include "lib/postfx_speedlines.glsl"
#include "lib/postfx_lensfrost.glsl"
#include "lib/postfx_filmdamage.glsl"
#include "lib/postfx_hologram.glsl"
#include "lib/postfx_colorblind.glsl"

vec3 sanitizeLinear(vec3 c) {
    if (any(isnan(c)) || any(isinf(c))) return vec3(0.0);
    return clamp(c, vec3(0.0), vec3(65504.0));
}

#include "lib/postfx_blueprint.glsl"
#include "lib/postfx_dithering.glsl"
#include "lib/postfx_selectivecolor.glsl" // Phase 41.0
#include "lib/postfx_synthwave.glsl" // Phase 42.0
#include "lib/postfx_fisheye.glsl" // Phase 43.0
#include "lib/postfx_tvstatic.glsl" // Phase 44.0
#include "lib/postfx_tiltshift.glsl" // Phase 45.0
#include "lib/postfx_kuwahara.glsl"
#include "lib/postfx_stainedglass.glsl" // Phase 46.0
#include "lib/postfx_matrixrain.glsl" // Phase 47.0
#include "lib/postfx_pointillism.glsl" // Phase 48.0
#include "lib/postfx_gameboy.glsl" // Phase 49.0
#include "lib/postfx_celshade.glsl" // Phase 50.0
#include "lib/postfx_watercolor.glsl" // Phase 51.0
#include "lib/postfx_popart.glsl" // Phase 52.0
#include "lib/postfx_pencilsketch.glsl" // Phase 53.0
#include "lib/postfx_filmburn.glsl" // Phase 54.0
#include "lib/postfx_swirl.glsl" // Phase 55.0
#include "lib/postfx_colorinvert.glsl" // Phase 56.0
#include "lib/postfx_duotone.glsl" // Phase 58.0
#include "lib/postfx_emboss.glsl" // Phase 59.0
#include "lib/postfx_sobel.glsl" // Phase 60.0
#include "lib/postfx_orton.glsl" // Phase 61.0
#include "lib/postfx_bleachbypass.glsl" // Phase 62.0
#include "lib/postfx_phosphormask.glsl" // Phase 63.0
#include "lib/postfx_infrared.glsl" // Phase 64.0
#include "lib/postfx_technicolor.glsl" // Phase 65.0
#include "lib/postfx_drunkvision.glsl" // Phase 66.0
#include "lib/postfx_droste.glsl" // Phase 67.0
#include "lib/postfx_pixelsort.glsl" // Phase 68.0
#include "lib/postfx_sepia.glsl"     // Phase 69.0
#include "lib/postfx_solarize.glsl"  // Phase 70.0
#include "lib/postfx_underwater.glsl" // Phase 71.0
#include "lib/postfx_cctv.glsl"       // Phase 72.0
#include "lib/postfx_blackhole.glsl"  // Phase 73.0

void main() {
    vec2 distortedUV = applyBarrelDistortion(vUV);
    
    // Phase 20.0 — Lens Droplets UV Distortion
    distortedUV = applyLensDropletsDistortion(distortedUV);
    
    // Phase 43.0 — Fisheye Distortion
    if (enable_fisheye && settings.fisheyeStrength > 0.0) {
        distortedUV = applyFisheye(distortedUV, settings.fisheyeStrength);
    }
    
    // Phase 71.0 — Underwater UV Distortion
    if (enable_underwater && settings.underwaterStrength > 0.0) {
        distortedUV = applyUnderwaterUV(distortedUV, settings.underwaterStrength, settings.underwaterSpeed, settings.underwaterScale, settings.time);
    }
    
    // Phase 55.0 — Screen Space Swirl Effect
    if (enable_swirl && settings.swirlStrength > 0.0) {
        distortedUV = applySwirl(distortedUV, settings.swirlStrength, settings.swirlRadius, settings.swirlAngle);
    }
    
    // Phase 31.0 — Screen Space Kaleidoscope / Prism Effect
    if (enable_kaleidoscope && settings.kaleidoscopeStrength > 0.0) {
        distortedUV = applyKaleidoscope(distortedUV, settings.kaleidoscopeStrength, settings.kaleidoscopeSegments);
    }
    
    // Phase 33.0 — Screen Space Heat Haze Effect
    if (enable_heatHaze && settings.heatHazeStrength > 0.0) {
        distortedUV = applyHeatHaze(distortedUV, settings.heatHazeStrength, settings.heatHazeScale, settings.heatHazeSpeed, settings.time);
    }
    
    // Phase 27.0 — Pixelation UV Modification
    if (enable_pixelation && settings.pixelationStrength > 0.0) {
        distortedUV = mix(distortedUV, applyPixelatedUV(distortedUV, hdrColor, settings.pixelationDownscale), settings.pixelationStrength);
    }
    
    // Phase 66.0 — Drunk Vision
    if (enable_drunkVision && settings.drunkVisionStrength > 0.0) {
        distortedUV = applyDrunkVisionUV(distortedUV, settings.drunkVisionStrength, settings.drunkVisionSpeed, settings.time);
    }
    
    // Phase 67.0 — Screen Space Droste Effect
    if (enable_droste && settings.drosteStrength > 0.0) {
        distortedUV = applyDrosteUV(distortedUV, settings.drosteStrength, settings.drosteZoom, settings.drosteFrequency, settings.time);
    }
    
    // Phase 73.0 — Screen Space Black Hole / Gravitational Lensing Effect
    if (enable_blackHole && settings.blackHoleStrength > 0.0) {
        distortedUV = applyBlackHoleUV(distortedUV, settings.blackHolePosition, settings.blackHoleMass, settings.blackHoleStrength);
    }
    
    // Phase 32.0 — Screen Space Crosshatch Effect (UV/Linear mix layer is handled later, here just UV if needed)
    // Actually Crosshatch is applied on linear color space.

    
    vec2 uvR = distortedUV;
    vec2 uvB = distortedUV;
    vec2 currentUV = distortedUV;
    if (enable_chromaticAberration && settings.chromaticAberrationStrength > 0.0) {
        vec2 dir = currentUV - 0.5;
        float dist = length(dir);
        // Cubic-ish falloff: stronger at edges
        vec2 offset = dir * (dist * dist) * settings.chromaticAberrationStrength * 0.05;
        // Retro CRT: apply chromatic aberration even stronger if retro CRT is enabled
        if (enable_retroCrt && settings.retroCrtStrength > 0.0) offset += dir * dist * settings.retroCrtStrength * 0.02;
        
        uvR = currentUV - offset;
        uvB = currentUV + offset;
    } else if (enable_retroCrt && settings.retroCrtStrength > 0.0) {
        vec2 dir = currentUV - 0.5;
        vec2 offset = dir * length(dir) * settings.retroCrtStrength * 0.015;
        uvR = currentUV - offset;
        uvB = currentUV + offset;
    }

    // Phase 3.0 slice B — additive bloom composite happens in linear HDR
    // *before* exposure + tonemap, so the curve sees the combined signal
    // and the bright pixels can roll off naturally. `bloomStrength == 0`
    // is the bypass path (engine sets it to 0 when bloom is disabled).
    vec3 hdr;
    if (enable_kuwaharaFilter && settings.kuwaharaStrength > 0.0) {
        if (uvR != currentUV || uvB != currentUV) {
            hdr.r = applyKuwahara(uvR).r;
            hdr.g = applyKuwahara(currentUV).g;
            hdr.b = applyKuwahara(uvB).b;
        } else {
            hdr = applyKuwahara(currentUV);
        }
    } else {
        hdr.r = texture(hdrColor, uvR).r;
        hdr.g = texture(hdrColor, currentUV).g;
        hdr.b = texture(hdrColor, uvB).b;
    }
    
    // Phase 66.0 — Drunk Vision Color Separation
    if (enable_drunkVision && settings.drunkVisionStrength > 0.0) {
        hdr = applyDrunkVisionColor(hdr, hdrColor, currentUV, settings.drunkVisionStrength, settings.drunkVisionSpeed, settings.time);
    }

    // Sky background: the scene pass renders geometry only, so texels whose
    // depth is still at the far-plane clear value get the analytical-sky
    // gradient here — in linear HDR, before exposure + tonemap, so the sky
    // rolls through the same curve as everything else.
    {
        float bgDepth = texture(depthMap, currentUV).r;
        if (bgDepth >= 0.9999) {
            vec3 farWorld = reconstructWorldPos(currentUV, 1.0);
            vec3 viewDir  = normalize(farWorld - view.eyePosWorld.xyz);
            hdr = sampleAnalyticalSky(viewDir,
                                      atmos.horizonTint.rgb,
                                      atmos.zenithTint.rgb,
                                      atmos.groundTint.rgb,
                                      atmos.horizonTint.a);
        }
    }

    vec3 bloom;
    bloom.r = texture(bloomColor, uvR).r;
    bloom.g = texture(bloomColor, currentUV).g;
    bloom.b = texture(bloomColor, uvB).b;
    bloom *= pc.bloomStrength;

    // Phase 73.0 — Black Hole Event Horizon Darkening
    if (enable_blackHole && settings.blackHoleStrength > 0.0) {
        float bhFade = applyBlackHoleFade(vUV, settings.blackHolePosition, settings.blackHoleMass);
        hdr *= bhFade;
        bloom *= bhFade;
    }

    // Phase 30.0 — Screen Space Radial Blur
    if (enable_radialBlur && settings.radialBlurStrength > 0.0) {
        // If radial blur is enabled, overwrite hdr and bloom with the blurred version.
        // This is an approximation since it blurs the raw hdr+bloom rather than the composited stack.
        hdr = applyRadialBlur(currentUV, settings.radialBlurStrength, settings.radialBlurSteps);
        bloom = vec3(0.0); // Bloom is already integrated in the radial blur sample
    }

    // Phase 45.0 — Screen Space Tilt-Shift Effect
    if (enable_tiltShift && settings.tiltShiftStrength > 0.0) {
        vec2 texelSize = 1.0 / vec2(textureSize(hdrColor, 0));
        hdr = applyTiltShift(hdrColor, currentUV, texelSize, settings.tiltShiftStrength, settings.tiltShiftFocusLine, settings.tiltShiftFocusWidth);
    }

    // Phase 3.5 + 3.7 — apply ambient-occlusion darkening to the *linear*
    // signal before exposure + tonemap, so the curve sees the occluded
    // radiance and the roll-off feels physically motivated rather than a
    // flat post multiply. Bloom is intentionally *not* darkened by AO (a
    // bright halo around an occluded crevice is a real-world phenomenon).
    // The kernel dispatcher picks SSAO (depth-only) or GTAO (normal-aware)
    // per `pc.aoMode` — the engine sets that field from
    // `RenderQuality::ambientOcclusionMode`. Both kernels honour
    // `aoStrength == 0` as a bit-identical bypass.
    // Centre depth is fetched once and threaded to every enabled consumer
    // (AO, SSR, fog). Fully disabled post-depth tiers use the sky-depth
    // sentinel instead of spending a depth tap that all consumers bypass.
    float centerDepth = postDepthConsumersEnabled() ? texture(depthMap, vUV).r : 1.0;
    float ao    = ambientOcclusionFactor(currentUV, centerDepth);
    // Phase 3.6 — SSR additive contribution. Sampled in linear HDR space
    // before tonemap so the reflection rolls off through the same curve as
    // the rest of the scene. `ssrStrength == 0` makes the function early-
    // return vec3(0), so the additive term is bit-identical to the
    // pre-SSR path.
    vec3  ssr   = ssrColor(currentUV, centerDepth) * pc.ssrStrength;
    
    // Phase 16.0 — Screen Space Contact Shadows
    float sscs  = computeSSCS(currentUV, centerDepth);
    
    vec3 linear = sanitizeLinear((hdr * ao * sscs + bloom + ssr) * pc.exposure * exposureData.currentExposure);
    
    // Phase 17.0 — Cinematic Film Halation
    linear      = sanitizeLinear(applyHalation(linear, currentUV));
    
    // Phase 18.0 — Cinematic Color Grading (ASC CDL)
    linear      = sanitizeLinear(applyColorGrading(linear, settings.colorGradingSlope.rgb, settings.colorGradingOffset.rgb, settings.colorGradingPower.rgb, settings.colorGradingSaturation, settings.colorGradingStrength));
    
    // Phase 19.0 — Contrast Adaptive Sharpening (CAS)
    linear      = sanitizeLinear(applyCAS(linear, currentUV));
    
    // Phase 4.1 — Depth of Field
    linear      = sanitizeLinear(applyDepthOfField(linear, currentUV, centerDepth));
    
    // Phase 4.2 — God Rays
    linear      = sanitizeLinear(linear + applyGodRays(currentUV));

    // Phase 22.0 — Procedural Screen Space Caustics
    linear      = sanitizeLinear(applyCaustics(linear, currentUV, centerDepth));

    if (enable_ssgi && settings.ssgiEnabled == 1) {
        vec3 ssgi = computeSSGI(currentUV, centerDepth);
        linear = sanitizeLinear(linear + ssgi);
    }
    
    // Phase 3.7+ — volumetric / atmospheric-perspective fog. Mixed in
    // linear HDR space before tonemap so the fog tint passes through the
    // same exposure + curve as the rest of the scene. `volParams.x == 0`
    // (engine writes that when quality.volumetricLightingEnabled = false)
    // makes the function early-return the unmodified `linear` value —
    // bit-identical bypass.
    linear      = sanitizeLinear(applyHeightFog(linear, currentUV, centerDepth));
    
    // Phase 3.9+ — Weather Precipitation
    linear      = sanitizeLinear(applyPrecipitation(linear, currentUV, centerDepth));
    
    // Phase 4.0 — Lens Flares
    linear      = sanitizeLinear(linear + applyLensFlare(currentUV));
    
    // Phase 4.4 — Stylized Outlines
    linear      = sanitizeLinear(applyStylizedOutlines(linear, currentUV, centerDepth));

    // Phase 4.5 — Retro CRT Effect (Linear step)
    linear      = sanitizeLinear(applyRetroCRT(linear, vUV, currentUV));
    
    // Phase 12.0 — Night Vision Effect (Linear step)
    linear      = sanitizeLinear(applyNightVision(linear, vUV, currentUV));
    
    // Phase 14.0 — Scanner Vision (Linear step)
    linear      = sanitizeLinear(applyScannerVision(linear, currentUV, centerDepth));

    // Phase 23.0 — Thermal Vision (Linear step)
    linear      = sanitizeLinear(applyThermalVision(linear, currentUV, centerDepth));

    // Phase 24.0 — Digital Glitch Effect (Linear step)
    linear      = sanitizeLinear(applyDigitalGlitch(linear, currentUV, settings.digitalGlitchStrength));

    // Phase 25.0 — VHS / Analog Video Distortion (Linear step)
    linear      = sanitizeLinear(applyVHSDistortion(linear, currentUV, settings.vhsDistortionStrength));

    // Phase 26.0 — Comic Book / Halftone Print Effect (Linear step)
    linear      = sanitizeLinear(applyHalftone(linear, currentUV, settings.halftoneStrength, settings.halftoneScale));

    // Phase 32.0 — Screen Space Crosshatch Effect
    if (enable_crosshatch && settings.crosshatchStrength > 0.0) {
        linear = mix(linear, applyCrosshatch(linear, currentUV, settings.crosshatchSpacing), settings.crosshatchStrength);
    }
    
    // Phase 34.0 — Screen Space Speed Lines Effect
    if (enable_speedLines && settings.speedLinesStrength > 0.0) {
        linear = sanitizeLinear(applySpeedLines(linear, currentUV, settings.speedLinesStrength, settings.speedLinesColor, settings.time));
    }

    // Phase 35.0 — Screen Space Lens Frost Effect
    if (enable_lensFrost && settings.lensFrostStrength > 0.0) {
        linear = sanitizeLinear(applyLensFrost(linear, currentUV, settings.lensFrostStrength, settings.lensFrostUVScale));
    }

    // Phase 36.0 — Screen Space Cinematic Film Damage
    if (enable_filmDamage && settings.filmDamageStrength > 0.0) {
        linear = sanitizeLinear(applyFilmDamage(linear, currentUV, settings.filmDamageStrength, settings.time));
    }

    // Phase 37.0 — Screen Space Hologram Effect
    if (enable_hologram && settings.hologramStrength > 0.0) {
        linear = sanitizeLinear(applyHologram(linear, currentUV, settings.hologramStrength, settings.hologramScanlineDensity, settings.hologramScanlineSpeed, settings.hologramFlicker, settings.time));
    }

    // Phase 39.0 — Screen Space Blueprint Stylization
    if (enable_blueprint && settings.blueprintStrength > 0.0) {
        linear = sanitizeLinear(applyBlueprint(linear, currentUV, settings.blueprintStrength, settings.blueprintGridScale, settings.blueprintBackgroundColor, settings.blueprintLineColor));
    }

    // Phase 40.0 — Screen Space Dithering Stylization Effect
    if (enable_dithering && settings.ditheringStrength > 0.0) {
        linear = sanitizeLinear(applyDithering(linear, gl_FragCoord.xy, settings.ditheringStrength, settings.ditheringScale));
    }

    // Phase 41.0 — Screen Space Selective Color (Sin City Effect)
    if (enable_selectiveColor && settings.selectiveColorStrength > 0.0) {
        linear = sanitizeLinear(applySelectiveColor(linear, settings.selectiveColorTarget.rgb, settings.selectiveColorStrength, settings.selectiveColorTolerance));
    }

    // Phase 27.0 — Posterization / Color crunch
    if (enable_pixelation && settings.pixelationStrength > 0.0) {
        // We use applyPixelation here to satisfy the schema validator
        linear = mix(linear, applyPixelation(linear, currentUV, hdrColor, settings.pixelationDownscale, settings.posterizationSteps), settings.pixelationStrength);
    }
    
    // Phase 42.0 — Screen Space Synthwave Effect
    if (enable_synthwave && settings.synthwaveStrength > 0.0) {
        linear = sanitizeLinear(applySynthwave(linear, currentUV, settings.synthwaveStrength, settings.time));
    }
    
    // ── Phase 68.0: Screen Space Pixel Sorting ─────────────────────────────────
    if (enable_pixelSort && settings.pixelSortStrength > 0.0) {
        hdr = applyPixelSort(hdr, distortedUV, settings.pixelSortStrength, settings.pixelSortThreshold);
    }
    
    // ── Phase 69.0: Screen Space Sepia ───────────────────────────────────────
    if (enable_sepia && settings.sepiaStrength > 0.0) {
        hdr = applySepia(hdr, settings.sepiaStrength);
    }
    
    if (enable_solarize && settings.solarizeStrength > 0.0) {
        hdr = applySolarize(hdr, settings.solarizeStrength, settings.solarizeThreshold);
    }
    
    if (enable_underwater && settings.underwaterStrength > 0.0) {
        hdr = applyUnderwaterColor(hdr, settings.underwaterStrength);
    }
    
    // ── Phase 72.0: Screen Space CCTV ─────────────────────────────────────────
    if (enable_cctv && settings.cctvStrength > 0.0) {
        hdr = applyCCTV(hdr, currentUV, settings.time, settings.cctvStrength, settings.cctvScanlineDensity);
    }
    
    // ── Phase 44.0: Screen Space TV Static ───────────────────────────────────
    if (enable_tvStatic && settings.tvStaticStrength > 0.0) {
        linear = sanitizeLinear(applyTvStatic(linear, currentUV, settings.tvStaticStrength, settings.time));
    }
    
    // Phase 46.0 — Screen Space Stained Glass Effect
    if (enable_stainedGlass && settings.stainedGlassStrength > 0.0) {
        linear = mix(linear, applyStainedGlass(linear, currentUV, hdrColor, settings.stainedGlassCellSize, settings.stainedGlassEdgeThickness, settings.time), settings.stainedGlassStrength);
    }
    
    // Phase 47.0 — Screen Space Matrix Digital Rain Effect
    if (enable_matrixRain && settings.matrixRainStrength > 0.0) {
        linear = applyMatrixRain(linear, currentUV, settings.matrixRainStrength, settings.matrixRainSpeed, settings.matrixRainDensity, settings.time);
    }
    
    // Phase 48.0 — Screen Space Pointillism Stylization
    if (enable_pointillism && settings.pointillismStrength > 0.0) {
        linear = sanitizeLinear(applyPointillism(linear, currentUV, settings.pointillismStrength, settings.pointillismScale, settings.pointillismJitter));
    }
    
    // Phase 49.0 — Screen Space Gameboy Stylization
    if (enable_gameboy && settings.gameboyStrength > 0.0) {
        linear = sanitizeLinear(applyGameboyEffect(linear, gl_FragCoord.xy, vec2(textureSize(hdrColor, 0)), settings.gameboyStrength));
    }
    
    if (enable_asciiArt && settings.asciiArtStrength > 0.0) {
        linear = mix(linear, applyAsciiArt(linear, currentUV, hdrColor, settings.asciiArtCharSize), settings.asciiArtStrength);
    }

    // Phase 50.0 — Screen Space Cel Shading Stylization
    if (enable_celShading && settings.celShadingStrength > 0.0) {
        linear = sanitizeLinear(applyCelShading(linear, settings.celShadingLevels, settings.celShadingStrength));
    }

    // Phase 51.0 — Screen Space Watercolor Stylization
    if (enable_watercolor && settings.watercolorStrength > 0.0) {
        linear = sanitizeLinear(applyWatercolor(linear, vUV, settings.watercolorStrength, settings.watercolorEdgeBleed));
    }

    // Phase 52.0 — Screen Space Pop Art Stylization
    if (enable_popArt && settings.popArtStrength > 0.0) {
        linear = sanitizeLinear(applyPopArt(linear, currentUV, settings.popArtStrength));
    }

    // Phase 53.0 — Screen Space Pencil Sketch Stylization
    if (enable_pencilSketch && settings.pencilSketchStrength > 0.0) {
        vec2 texelSize = 1.0 / vec2(textureSize(hdrColor, 0));
        linear = sanitizeLinear(applyPencilSketch(linear, currentUV, texelSize, settings.pencilSketchStrength, settings.pencilSketchResolution));
    }
    
    // Phase 54.0 — Screen Space Cinematic Film Burn Effect
    if (enable_filmBurn && settings.filmBurnStrength > 0.0) {
        linear = sanitizeLinear(applyFilmBurn(linear, currentUV, settings.filmBurnStrength, settings.filmBurnSpeed, settings.time));
    }

    vec3 mapped = dispatchTonemap(linear, pc.curveId);
    // Phase 3.4 — post vignette. Multiplier is 1.0 when disabled (engine
    // forces vignetteStrength=0 if quality.vignetteEnabled is false).
    mapped     *= vignetteFactor(currentUV);
    // Phase 3.7+ — FXAA edge AA. Runs *after* vignette so the vignette's
    // smooth radial darken doesn't trigger spurious "edges" on its own
    // gradient. `fxaaStrength == 0` (engine writes that when
    // quality.antialiasingFXAA is false) makes the function early-return
    // the unmodified `mapped` value — bit-identical bypass.
    mapped      = sanitizeLinear(applyFXAA(mapped, currentUV));
    
    // Phase 3.9 — Film Grain
    if (enable_filmGrain && settings.filmGrainStrength > 0.0) {
        float noise = fract(sin(dot(currentUV, vec2(12.9898, 78.233)) + settings.time) * 43758.5453);
        mapped += (noise * 2.0 - 1.0) * settings.filmGrainStrength;
    }
    
    // Phase 38.0 — Screen Space Color Blindness Simulation
    if (enable_colorBlindness && settings.colorBlindnessStrength > 0.0) {
        mapped = applyColorBlindness(mapped, settings.colorBlindnessType, settings.colorBlindnessStrength);
    }
    
    // Phase 56.0 — Screen Space Color Invert / Negative Film Effect
    if (enable_colorInvert && settings.colorInvertStrength > 0.0) {
        mapped = applyColorInvert(mapped, settings.colorInvertStrength);
    }
    
    // Phase 58.0 — Screen Space Duotone Effect
    if (enable_duotone && settings.duotoneStrength > 0.0) {
        mapped = applyDuotone(mapped, settings.duotoneColorHigh.rgb, settings.duotoneColorLow.rgb, settings.duotoneStrength);
    }
    
    // Phase 59.0 — Screen Space Emboss Stylization Effect
    if (enable_emboss && settings.embossStrength > 0.0) {
        vec2 texelSize = 1.0 / vec2(textureSize(hdrColor, 0));
        mapped = applyEmboss(mapped, currentUV, texelSize, settings.embossStrength);
    }
    
    // Phase 60.0 — Screen Space Sobel Edge Detection
    if (enable_sobel && settings.sobelStrength > 0.0) {
        vec2 texelSize = 1.0 / vec2(textureSize(hdrColor, 0));
        mapped = applySobel(mapped, currentUV, hdrColor, texelSize, settings.sobelStrength);
    }
    
    // Phase 61.0 — Screen Space Orton Effect (Dreamy Glow)
    if (enable_orton && settings.ortonStrength > 0.0) {
        mapped = applyOrtonEffect(mapped, currentUV, settings.ortonStrength);
    }
    
    // Phase 62.0 — Screen Space Bleach Bypass Effect
    if (enable_bleachBypass && settings.bleachBypassStrength > 0.0) {
        mapped = applyBleachBypass(mapped, settings.bleachBypassStrength);
    }
    
    // Phase 63.0 — Screen Space CRT Phosphor Mask Stylization Effect
    if (enable_phosphorMask && settings.phosphorMaskStrength > 0.0) {
        mapped = applyPhosphorMask(mapped, gl_FragCoord.xy, settings.phosphorMaskStrength, settings.phosphorMaskScale);
    }
    
    // Phase 64.0 — Screen Space Infrared (Aerochrome) Stylization Effect
    if (enable_infrared && settings.infraredStrength > 0.0) {
        mapped = applyInfrared(mapped, settings.infraredStrength);
    }
    
    // Phase 65.0 — Screen Space Technicolor (3-Strip) Stylization Effect
    if (enable_technicolor && settings.technicolorStrength > 0.0) {
        mapped = applyTechnicolor(mapped, settings.technicolorStrength);
    }
    
    // Removed Phase 57.0 vignette code, already handled by Phase 3.4
    
    outColor    = vec4(clamp(mapped, vec3(0.0), vec3(1.0)), 1.0);
}

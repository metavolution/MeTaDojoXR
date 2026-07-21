// shaders/lib/postfx_fxaa.glsl — FXAA-Lite anti-aliasing for the mGFX
// HDR post-process pass (Phase 3.7+).
//
// ALGORITHM — luma-based edge-detect + single-sample subpixel blend:
//   1. Sample N/S/E/W neighbours' HDR, tonemap each → 4 LDR samples.
//   2. Compute Rec.709 luma for centre + 4 neighbours.
//   3. Edge contrast = lumaMax − lumaMin. Bypass if below both thresholds.
//   4. Detect edge axis via 1D Laplacian (larger magnitude perpendicular to
//      the edge → that axis is "across" the edge; offset along the *other*).
//   5. Pick the steeper neighbour on the perpendicular axis.
//   6. Sample at half-texel offset toward that neighbour, blend.
//   7. Optional sub-pixel blend toward the four-neighbour average, gated
//      by `fxaaSubpix` (authors trade sharpness vs smoothness).
//
// This is FXAA-Lite — FXAA 3.11 minus the edge-traversal end-point search.
// Catches the vast majority of perceptible geometry-edge aliasing for ~1/3
// the cost of the full algorithm.
//
// Quality tradeoffs:
//   * Doesn't help shader/specular aliasing (TAA's domain).
//   * Runs in display-referred luma (post-tonemap) so the perceptual edge
//     model is correct — HDR detectors miss tonemapped-detail edges.
//   * Neighbours re-evaluate hdr→tonemap without bloom/AO/SSR/fog; this is
//     the industry-standard "FXAA on tonemapped" approximation — error is
//     sub-percent vs centre-neighbour luma deltas.
//
// Cost: 4 cross-pattern taps + 1 edge-direction tap = 5 extra texture fetches
// + 5 tonemap evaluations per fragment. Sub-millisecond at 1080p. `fxaaStrength
// == 0` early-returns the unmodified input — bit-identical bypass.
//
// SCOPE — post.frag-scoped. References:
//   sampler2D hdrColor (binding 0)
//   settings.fxaaStrength, settings.fxaaEdgeThreshold, settings.fxaaEdgeThresholdMin,
//   settings.fxaaSubpix, pc.exposure, pc.curveId  (Push constant)
//   dispatchTonemap() (lib/tonemap.glsl — must be included before this file)
//
// USAGE — include after lib/tonemap.glsl and postfx_common.glsl:
//   #include "lib/postfx_fxaa.glsl"

#ifndef MGFX_SHADERS_LIB_POSTFX_FXAA_GLSL
#define MGFX_SHADERS_LIB_POSTFX_FXAA_GLSL

// Rec.709 luma coefficients: Y = 0.299R + 0.587G + 0.114B.
// Perceptually weighted — green dominates because the eye is most sensitive
// to it; this is why FXAA on luma catches real visible edges well.
const vec3 kLumaCoef = vec3(0.299, 0.587, 0.114);

// Tonemap a neighbour HDR sample. Re-evaluates the full curve so the
// luma delta reflects what the eye actually sees at the display output.
// Bloom/AO/SSR/fog are omitted: sub-percent effect on the luma delta,
// and the tap cost would triple the kernel.
vec3 fxaaSampleLDR(vec2 uv) {
    return dispatchTonemap(texture(hdrColor, uv).rgb * pc.exposure, pc.curveId);
}

vec3 applyFXAA(vec3 centerMapped, vec2 uv) {
    if (settings.fxaaStrength <= 0.0) return centerMapped;

    vec2 texel = 1.0 / vec2(textureSize(hdrColor, 0));

    // Cross-pattern neighbours in tonemapped (display-referred) space.
    vec3 ldrN = fxaaSampleLDR(uv + vec2(0.0,      -texel.y));
    vec3 ldrS = fxaaSampleLDR(uv + vec2(0.0,       texel.y));
    vec3 ldrE = fxaaSampleLDR(uv + vec2( texel.x,  0.0));
    vec3 ldrW = fxaaSampleLDR(uv + vec2(-texel.x,  0.0));

    float lumaC = dot(centerMapped, kLumaCoef);
    float lumaN = dot(ldrN, kLumaCoef);
    float lumaS = dot(ldrS, kLumaCoef);
    float lumaE = dot(ldrE, kLumaCoef);
    float lumaW = dot(ldrW, kLumaCoef);

    float lumaMin = min(lumaC, min(min(lumaN, lumaS), min(lumaE, lumaW)));
    float lumaMax = max(lumaC, max(max(lumaN, lumaS), max(lumaE, lumaW)));
    float range   = lumaMax - lumaMin;

    // Bypass when luma range is below both thresholds:
    //   relative — catches faint edges in bright regions
    //   absolute floor — avoids smoothing sub-perceptible noise in dark areas
    float thresh = max(settings.fxaaEdgeThresholdMin, lumaMax * settings.fxaaEdgeThreshold);
    if (range < thresh) return centerMapped;

    // Edge-axis detection via 1D Laplacian. A horizontal edge produces a
    // larger second derivative in the *vertical* direction (lumaN/S diverge
    // from lumaC). We offset *along* the detected edge — sampling at half-texel
    // toward the steeper perpendicular neighbour averages the two pixels
    // straddling the geometry boundary.
    float horizLap = abs(lumaW + lumaE - 2.0 * lumaC);
    float vertLap  = abs(lumaN + lumaS - 2.0 * lumaC);
    bool  isHoriz  = vertLap >= horizLap;

    float lumaA, lumaB;
    vec2  axisOff;
    if (isHoriz) {
        lumaA   = lumaN;
        lumaB   = lumaS;
        axisOff = vec2(0.0, texel.y);
    } else {
        lumaA   = lumaW;
        lumaB   = lumaE;
        axisOff = vec2(texel.x, 0.0);
    }
    float subpixA = abs(lumaA - lumaC);
    float subpixB = abs(lumaB - lumaC);
    vec2  offset  = (subpixA > subpixB) ? -axisOff * 0.5 : axisOff * 0.5;

    vec3 edgeBlend = fxaaSampleLDR(uv + offset);

    // Sub-pixel blend: how far the centre's luma is from the 4-neighbour
    // average. Higher = the centre is a sub-pixel outlier (single bright
    // feature against darker surround). Smoothstep'd + scaled by `fxaaSubpix`
    // so authors dial softness independently of the edge thresholds.
    // `range` is always positive here (bypassed above if 0).
    float lumaAvg  = 0.25 * (lumaN + lumaS + lumaE + lumaW);
    float subBlend = clamp(abs(lumaAvg - lumaC) / max(range, 1e-5), 0.0, 1.0);
    subBlend       = subBlend * subBlend * (3.0 - 2.0 * subBlend);  // smoothstep
    subBlend      *= clamp(settings.fxaaSubpix, 0.0, 1.0);

    vec3 neighbourAvg = 0.25 * (ldrN + ldrS + ldrE + ldrW);
    vec3 fxaaResult   = mix(edgeBlend, neighbourAvg, subBlend);
    return mix(centerMapped, fxaaResult, clamp(settings.fxaaStrength, 0.0, 1.0));
}

#endif // MGFX_SHADERS_LIB_POSTFX_FXAA_GLSL

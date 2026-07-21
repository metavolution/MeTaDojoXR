// shaders/lib/tonemap.glsl — HDR→display tonemap curves for the mGFX pipeline.
//
// Contains `saturate3` (clamp-to-[0,1] per channel) plus six named curves
// and the `dispatchTonemap` switch that maps mgfx::pbr::TonemapCurve IDs to
// them. Curve IDs are stable across engine versions — do not reorder the
// switch arms.
//
// MIRROR — every curve here is the per-channel GPU translation of the host
// implementation in src/pbr/Tonemap.cpp. If a curve is retuned, retune both
// sides. The invariant test [4] in the host suite covers monotonicity; a
// GPU parity test arrives in a later phase.
//
// SCOPE — display-space, post-tonemap only. These functions map unbounded
// linear-HDR tristimulus values to [0,1] display-referred RGB. Do not apply
// them inside the PBR evaluation loop.
//
// USAGE
//   #include "lib/tonemap.glsl"
// The glslc -I flag in CMakeLists.txt covers this file automatically.

#ifndef MGFX_SHADERS_LIB_TONEMAP_GLSL
#define MGFX_SHADERS_LIB_TONEMAP_GLSL

// Clamp-to-01 per channel. Used by every curve that needs it and by the
// SSR/GTAO helpers in post.frag (hoisted here so all consumers share one def).
vec3 saturate3(vec3 c) { return clamp(c, vec3(0.0), vec3(1.0)); }

vec3 tonemapLinear(vec3 c)   { return saturate3(c); }
vec3 tonemapReinhard(vec3 c) { return c / (1.0 + c); }

// Hejl 2007 — bakes sRGB gamma into the curve. The sRGB framebuffer will
// encode again, so we un-do the bake (pow 2.2) before writing. Visual result
// equals the host curve while all curves share the same write path.
vec3 tonemapHejl(vec3 c) {
    vec3 x   = max(vec3(0.0), c - 0.004);
    vec3 num = x * (6.2 * x + vec3(0.5));
    vec3 den = x * (6.2 * x + vec3(1.7)) + vec3(0.06);
    vec3 encoded = num / den;
    return pow(encoded, vec3(2.2));
}

// Uncharted 2 (Hable 2010) — S-curve with configurable toe/shoulder.
// The white-point normalisation (÷ ws) keeps peak whites at 1.0.
vec3 tonemapU2(vec3 c) {
    const float A = 0.15, B = 0.50, C = 0.10, D = 0.20, E = 0.02, F = 0.30;
    const float W = 11.2;
    vec3 x = 2.0 * c;
    vec3 num = x * (A * x + vec3(C * B)) + vec3(D * E);
    vec3 den = x * (A * x + vec3(B))     + vec3(D * F);
    vec3 mapped = num / den - vec3(E / F);
    float wNum  = W * (A * W + C * B) + D * E;
    float wDen  = W * (A * W + B)     + D * F;
    float ws    = wNum / wDen - E / F;
    return mapped / vec3(ws);
}

// ACES filmic (Hill 2017 fitted approximation).
vec3 tonemapACES(vec3 c) {
    const float a = 2.51, b = 0.03, k = 2.43, l = 0.59, m = 0.14;
    vec3 num = c * (a * c + vec3(b));
    vec3 den = c * (k * c + vec3(l)) + vec3(m);
    return saturate3(num / den);
}

// AGX (Sobotka 2022) — log-sigmoid curve designed to avoid hue and
// saturation shifts on bright chromatic highlights. Polynomial fit to the
// Blender reference LUT. Magic numbers — do not re-tune unless re-fitting
// against the Sobotka source with matched log bounds.
vec3 tonemapAGX(vec3 c) {
    const float minLog  = -12.47393;
    const float maxLog  =   4.026069;
    const float invSpan = 1.0 / (maxLog - minLog);

    vec3 lg;
    lg.x = (clamp(log2(max(c.x, 1.0e-12)), minLog, maxLog) - minLog) * invSpan;
    lg.y = (clamp(log2(max(c.y, 1.0e-12)), minLog, maxLog) - minLog) * invSpan;
    lg.z = (clamp(log2(max(c.z, 1.0e-12)), minLog, maxLog) - minLog) * invSpan;

    vec3 v2 = lg * lg;
    vec3 v4 = v2 * v2;
    vec3 r =
          15.5    * v4 * v2
        - 40.14   * v4 * lg
        + 31.96   * v4
        -  6.868  * v2 * lg
        +  0.4298 * v2
        +  0.1191 * lg
        -  0.00232;
    return saturate3(r);
}

// Dispatch mgfx::pbr::TonemapCurve IDs → curve function.
// `pc.curveId` is uniform across the draw; the driver can select a single
// arm at pipeline-specialisation time rather than predicting branches.
// Stable IDs: 0=Linear 1=Reinhard 2=Hejl 3=U2 4=ACES 5=AGX.
vec3 dispatchTonemap(vec3 c, int id) {
    switch (id) {
        case 0: return tonemapLinear(c);
        case 1: return tonemapReinhard(c);
        case 2: return tonemapHejl(c);
        case 3: return tonemapU2(c);
        case 5: return tonemapAGX(c);
        default: return tonemapACES(c);   // 4 = ACES, also the safe default
    }
}

#endif  // MGFX_SHADERS_LIB_TONEMAP_GLSL

// Tonemap.cpp — host-side reference for the tonemap curve library
//
// Each curve is a near-translation of a publicly-documented filmic
// tonemapper. The GPU equivalent in shaders/lib/tonemap.glsl must match
// this code per channel; the parity test in tests/test_pbr_invariants.cpp
// flags any drift.

#include "mgfx/pbr/Tonemap.h"

#include <algorithm>
#include <cmath>

namespace mgfx::pbr {

namespace {

inline math::vec3 clamp01(const math::vec3& c) {
    return math::vec3(math::saturate(c.x), math::saturate(c.y), math::saturate(c.z));
}

}  // namespace

// ─── Linear: straight clamp. Reference for tests. ───────────────────────────
math::vec3 toneMapLinear(const math::vec3& c) {
    return clamp01(c);
}

// ─── Reinhard (1979): c / (1 + c). Smoothest, slightly milky. ──────────────
math::vec3 toneMapReinhard(const math::vec3& c) {
    return math::vec3(c.x / (1.0f + c.x),
                      c.y / (1.0f + c.y),
                      c.z / (1.0f + c.z));
}

// ─── Hejl 2007: (c · (6.2c + 0.5)) / (c · (6.2c + 1.7) + 0.06)
// Includes baked sRGB gamma — output is already display-encoded. We don't
// re-encode in the framebuffer when this curve is selected.
math::vec3 toneMapHejl(const math::vec3& c) {
    const math::vec3 x = math::vec3(std::max(0.0f, c.x - 0.004f),
                                     std::max(0.0f, c.y - 0.004f),
                                     std::max(0.0f, c.z - 0.004f));
    const math::vec3 num = x * (6.2f * x + math::vec3(0.5f));
    const math::vec3 den = x * (6.2f * x + math::vec3(1.7f)) + math::vec3(0.06f);
    return math::vec3(num.x / den.x, num.y / den.y, num.z / den.z);
}

// ─── Uncharted 2 (Hable 2010): full filmic curve with separate toe/shoulder.
// Constants A..F are the "U2" presets Hable shipped publicly. W is the
// white point we normalise against.
math::vec3 toneMapUncharted2(const math::vec3& c) {
    constexpr float A = 0.15f, B = 0.50f, C = 0.10f, D = 0.20f, E = 0.02f, F = 0.30f;
    constexpr float W = 11.2f;
    auto curve = [&](math::vec3 x) {
        return math::vec3(((x.x * (A * x.x + C * B) + D * E) / (x.x * (A * x.x + B) + D * F)) - E / F,
                          ((x.y * (A * x.y + C * B) + D * E) / (x.y * (A * x.y + B) + D * F)) - E / F,
                          ((x.z * (A * x.z + C * B) + D * E) / (x.z * (A * x.z + B) + D * F)) - E / F);
    };
    const math::vec3 mapped = curve(2.0f * c);
    const math::vec3 whiteScale =
        math::vec3(1.0f) /
        math::vec3(((W * (A * W + C * B) + D * E) / (W * (A * W + B) + D * F)) - E / F);
    return mapped * whiteScale;
}

// ─── ACES Filmic (Narkowicz 2015 fit): ((c·(2.51c+0.03)) / (c·(2.43c+0.59)+0.14)).
// Industry default; close to the full RRT+ODT for SDR.
math::vec3 toneMapACES(const math::vec3& c) {
    constexpr float a = 2.51f, b = 0.03f, k = 2.43f, l = 0.59f, m = 0.14f;
    const math::vec3 num = c * (a * c + math::vec3(b));
    const math::vec3 den = c * (k * c + math::vec3(l)) + math::vec3(m);
    return clamp01(math::vec3(num.x / den.x, num.y / den.y, num.z / den.z));
}

// ─── AGX (Sobotka 2022): saturation-safe, handles bright neon FX without
// degenerating to white. Full AGX uses a 3D LUT; we ship the analytical
// approximation that the Blender folks fit (close enough for serious-game
// use; the GPU shader can swap to LUT later for parity with Blender).
math::vec3 toneMapAGX(const math::vec3& c) {
    // Step 1: log encoding to a "perceptual" working space.
    // log2(x) clamped to a usable range; Sobotka recommends [-12.47393, 4.026069].
    constexpr float minLog = -12.47393f;
    constexpr float maxLog =   4.026069f;
    constexpr float invSpan = 1.0f / (maxLog - minLog);
    auto encode = [&](float x) {
        const float lg = std::log2(std::max(x, 1.0e-12f));
        const float clamped = std::min(maxLog, std::max(minLog, lg));
        return (clamped - minLog) * invSpan;  // 0..1
    };

    math::vec3 lg = math::vec3(encode(c.x), encode(c.y), encode(c.z));

    // Step 2: sigmoid contrast curve. Coefficients from the Blender fit
    // to AGX's reference LUT. Magic numbers; don't re-tune unless you've
    // re-fit against the Sobotka reference.
    auto sigmoid = [&](float v) {
        const float v2 = v * v;
        const float v4 = v2 * v2;
        return 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v +
               0.4298f * v2 + 0.1191f * v - 0.00232f;
    };

    return clamp01(math::vec3(sigmoid(lg.x), sigmoid(lg.y), sigmoid(lg.z)));
}

// ─── Dispatch by enum ID ────────────────────────────────────────────────────
math::vec3 toneMap(const math::vec3& c, TonemapCurve curve) {
    switch (curve) {
        case TonemapCurve::Linear:     return toneMapLinear(c);
        case TonemapCurve::Reinhard:   return toneMapReinhard(c);
        case TonemapCurve::Hejl:       return toneMapHejl(c);
        case TonemapCurve::Uncharted2: return toneMapUncharted2(c);
        case TonemapCurve::ACES:       return toneMapACES(c);
        case TonemapCurve::AGX:        return toneMapAGX(c);
    }
    return toneMapACES(c);  // safe default
}

}  // namespace mgfx::pbr

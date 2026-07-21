// shaders/lib_compile_probe.frag — build-time syntax probe for shaders/lib/.
//
// PURPOSE — force glslc to compile every canonical lib/*.glsl as part of
// the build graph. lib/*.glsl files are include-only (no entry point), so
// without this probe a typo or signature drift in (e.g.) brdf.glsl that
// mesh.frag does not happen to call would slip past the build and surface
// only when a future shader tries to use it. The probe references one
// public symbol from each lib, so a missing identifier or wrong arg list
// fails here at `cmake --build`, not at first end-user shader compile.
//
// SCOPE — additive-only; no bindings, no UBO contracts, no push constants.
// This shader is never bound to a Vulkan pipeline. It exists only to
// participate in the glslc compile graph. The values it computes are
// discarded by the optimizer; what matters is that every referenced
// identifier resolves to a defined function in the lib graph.
//
// MAINTENANCE — when a new file lands under shaders/lib/, consider whether
// it belongs in this probe:
//
//   Fully-decoupled libs (no sampler/UBO/push-constant dependencies) — ADD
//   them here with one identifier reference. Examples: atmosphere.glsl,
//   brdf.glsl, tonemap.glsl.
//
//   Post.frag-scoped libs (reference pc.*, view.*, or sampler bindings) — do
//   NOT add them here; they compile as part of the shader that includes them
//   (e.g. postfx_common/ao/ssr/fog/fxaa.glsl all compile via post.frag).
//   Adding them here would require re-declaring all their external dependencies
//   and would give a false sense of standalone correctness.
//
// Keep the probe trivially cheap; do not add real rendering logic.

#version 460

#include "lib/atmosphere.glsl"
#include "lib/brdf.glsl"
#include "lib/tonemap.glsl"

layout(location = 0) out vec4 outColor;

void main() {
    vec3 sky = sampleAnalyticalSky(
        vec3(0.0, 1.0, 0.0),
        vec3(1.0), vec3(1.0), vec3(1.0),
        1.0);

    vec3 brdf = evaluateBRDF(
        vec3(0.0, 0.0, 1.0),   // N
        vec3(0.0, 0.0, 1.0),   // Ncc (clearcoat normal — neutral stub)
        vec3(0.0, 0.0, 1.0),   // V
        vec3(0.0, 0.0, 1.0),   // L
        vec3(0.5),             // albedo
        vec3(0.04),            // F0
        0.0, 0.5,              // metallic, roughness
        0.0, 0.5,              // ccFactor, ccRoughness
        vec3(0.0), 0.5,        // sheenColor, sheenRoughness
        0.0, 1.3, 100.0,       // iridFactor, iridIor, iridThickness
        vec3(1.0, 0.0, 0.0),   // T
        vec3(0.0, 1.0, 0.0),   // B
        0.0, 0.0);             // anisoStr, anisoRot

    vec3 tm = dispatchTonemap(vec3(0.5), 4);  // 4 = ACES

    outColor = vec4(sky + brdf + tm, 1.0);
}

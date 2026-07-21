// shaders/text.frag — SDF-ish glyph fragment shader (Phase 2.4 scaffold).
//
// Samples an R8 glyph atlas at `vUV`. The atlas is treated as a coverage
// field — values near 1.0 are inside the glyph, values near 0.0 are
// outside. We expand that into a smoothstep edge using fwidth so the same
// pipeline handles bitmap fonts (binary 0/1) and true distance fields
// (smooth gradient) alike.
//
// Push constants:
//   gammaPow — final alpha is raised to this power, lets the engine
//              compensate for sRGB framebuffer encoding without a
//              separate non-sRGB target. 1.0 disables.
//
// Engine integration (the atlas + drawText API) is deferred; this file is
// here so the shader-contract validator and the build pipeline already
// agree on its shape.

#version 460

layout(location = 0) in vec2 vUV;
layout(location = 1) in vec4 vColor;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D glyphAtlas;

layout(push_constant, std430) uniform Push {
    float gammaPow;
    float _pad0;
    float _pad1;
    float _pad2;
} pc;

void main() {
    float coverage = texture(glyphAtlas, vUV).r;
    // Anti-alias the edge using screen-space derivatives — this works for
    // both binary bitmap fonts and proper SDFs.
    float w  = fwidth(coverage);
    float a  = smoothstep(0.5 - w, 0.5 + w, coverage);
    if (pc.gammaPow != 1.0) a = pow(a, pc.gammaPow);
    outColor = vec4(vColor.rgb, vColor.a * a);
}

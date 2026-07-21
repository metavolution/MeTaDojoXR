// shaders/text.vert — quad-per-glyph vertex shader (Phase 2.4 scaffold).
//
// Per-instance attribute layout (binding 1, 96 B stride — same as the
// canonical InstanceData so the engine can reuse its arena):
//
//   loc 5..8  vec4 model0..3   — 2D screen-NDC affine transform packed as
//                                  the same mat4 the mesh path uses;
//                                  shadow/main pipelines ignore z.
//   loc 9     vec4 baseColorTint — repurposed as the glyph color (RGBA).
//   loc 10    vec4 pbrOverride   — repurposed as (atlasUMin, atlasVMin,
//                                                  atlasUMax, atlasVMax).
//
// Per-vertex (binding 0): position.xy is read as the glyph quad's
// {0,0}..{1,1} corner identity. All other vertex attributes are unused.
//
// Engine integration is deferred to the next slice; this stage compiles
// so the shader-contract validator can lock the binding shape.

#version 460

layout(location = 0) in vec3 inPosition;     // .xy = quad corner [0,1]²

layout(location = 5) in vec4 inInstModel0;
layout(location = 6) in vec4 inInstModel1;
layout(location = 7) in vec4 inInstModel2;
layout(location = 8) in vec4 inInstModel3;
layout(location = 9) in vec4 inInstColor;
layout(location = 10) in vec4 inInstAtlasUv;  // (uMin, vMin, uMax, vMax)

layout(location = 0) out vec2 vUV;
layout(location = 1) out vec4 vColor;

void main() {
    mat4 M = mat4(inInstModel0, inInstModel1, inInstModel2, inInstModel3);
    vec4 ndc = M * vec4(inPosition.xy, 0.0, 1.0);
    gl_Position = ndc;
    // Bilinear UV between the glyph's atlas extents.
    vUV = mix(inInstAtlasUv.xy, inInstAtlasUv.zw, inPosition.xy);
    vColor = inInstColor;
}

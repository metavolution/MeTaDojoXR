// shaders/shadow.vert — depth-only vertex shader for the shadow map pass.
//
// Phase 3.1 + 3.2: cascaded shadow mapping AND multi-light shadow atlas.
// The engine renders the shadow pipeline once per "shadow source":
//   - cascades (kNumShadowCascades=3 invocations, space=0):
//       reads `view.lightSpaceMatrices[pc.shadowCascadeIdx]`
//       writes into the corresponding cascade depth image
//   - atlas tiles (up to kMaxShadowedLights=4 invocations, space=1):
//       reads `view.shadowLightMatrices[pc.shadowCascadeIdx]`
//       writes into the corresponding 1024² quadrant of the shadow atlas
//
// Same vertex/instance bindings as mesh.vert (binding 0 = per-vertex
// position+..., binding 1 = per-instance model+...), but only the attributes
// needed for depth and alpha-mask clipping are consumed. The GPU still strides
// past the unused attributes; declaring only consumed inputs silences the
// "attribute at location N not consumed" pipeline-creation warning.

#version 460

// Per-vertex (binding 0).
layout(location = 0) in vec3 inPosition;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;

// Per-instance (binding 1).
layout(location = 5) in vec4 inInstModel0;
layout(location = 6) in vec4 inInstModel1;
layout(location = 7) in vec4 inInstModel2;
layout(location = 8) in vec4 inInstModel3;
layout(location = 9) in vec4 inInstBaseColorTint;
layout(location = 10) in vec4 inInstPbrOverride;
layout(location = 11) in uvec4 inJoints;
layout(location = 12) in vec4 inWeights;

layout(set = 0, binding = 8, std430) readonly buffer JointBuffer {
    mat4 jointMatrices[];
};

layout(set = 0, binding = 2, std140) uniform ViewBlock {
    mat4 viewProjection;
    mat4 lightSpaceMatrices[3];
    mat4 shadowLightMatrices[4];
    vec4 cascadeSplits;
    vec4 eyePosWorld;
    vec4 shadowAtlasParams;
    mat4 invViewProjection;
    vec4 volParams;
    vec4 volTint;
    vec4 sunDirParam;
    vec4 sunColorScatter;
    vec4 weatherParams;
    vec4 windParams;
} view;

layout(push_constant, std430) uniform Push {
    mat4 modelMatrix;
    vec4 baseColor;
    uint renderMode;
    uint shadowCascadeIdx;        // shadow pipeline only — matrix index
    uint shadowMatrixSpace;       // shadow pipeline only — 0=cascade, 1=atlas
    uint featureFlags;
} pc;

layout(location = 0) out vec2 vUV;
layout(location = 1) out vec4 vColor;

void main() {
    mat4 instModel = mat4(inInstModel0, inInstModel1, inInstModel2, inInstModel3);
    mat4 model     = pc.modelMatrix * instModel;

    vec4 localPos = vec4(inPosition, 1.0);

    // Mirrors mesh.vert's skin block (see there for the full rationale) so
    // an animated caster's shadow tracks its actual pose instead of casting
    // a frozen bind-pose silhouette.
    if ((pc.featureFlags & 512u) != 0u) {
        uint jointOffset = floatBitsToUint(inInstPbrOverride.z);
        mat4 skinMat =
            inWeights.x * jointMatrices[jointOffset + inJoints.x] +
            inWeights.y * jointMatrices[jointOffset + inJoints.y] +
            inWeights.z * jointMatrices[jointOffset + inJoints.z] +
            inWeights.w * jointMatrices[jointOffset + inJoints.w];
        localPos = skinMat * localPos;
    }

    vec4 worldPos  = model * localPos;

    // Procedural Wind Foliage Sway (Phase 4.4+)
    if ((pc.featureFlags & 256u) != 0u) {
        float time = view.windParams.w;
        vec3 windVec = view.windParams.xyz;
        float speed = length(windVec);
        if (speed > 0.001) {
            vec3 dir = windVec / speed;
            float pivot = max(inPosition.y, 0.0);
            float phase = worldPos.x * 0.5 + worldPos.z * 0.5 + time * speed;
            float sway = sin(phase) * 0.1 * pivot * speed;
            worldPos.xyz += dir * sway;
            worldPos.y += cos(phase * 2.5) * 0.02 * pivot * speed;
        }
    }

    vUV            = inUV;
    vColor         = inColor * pc.baseColor * inInstBaseColorTint;

    // Clamp on the GPU side too — a malformed push (idx out of bounds for
    // the selected space) would otherwise read garbage on hardware that
    // doesn't enforce robust buffer access for UBO arrays.
    if (pc.shadowMatrixSpace == 1u) {
        uint idx = min(pc.shadowCascadeIdx, 3u);
        gl_Position = view.shadowLightMatrices[idx] * worldPos;
    } else {
        uint idx = min(pc.shadowCascadeIdx, 2u);
        gl_Position = view.lightSpaceMatrices[idx] * worldPos;
    }
}

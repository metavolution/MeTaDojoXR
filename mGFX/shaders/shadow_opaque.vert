// shaders/shadow_opaque.vert - position-only vertex shader for opaque shadow casters.
//
// Fully opaque casters cannot alpha-discard, so the fast path needs only
// position plus instance/group transforms. Masked cutout casters use
// shadow.vert, which additionally forwards UV and tint alpha to shadow.frag.

#version 460

layout(location = 0) in vec3 inPosition;

layout(location = 5) in vec4 inInstModel0;
layout(location = 6) in vec4 inInstModel1;
layout(location = 7) in vec4 inInstModel2;
layout(location = 8) in vec4 inInstModel3;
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
    uint shadowCascadeIdx;
    uint shadowMatrixSpace;
    uint featureFlags;
} pc;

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

    if (pc.shadowMatrixSpace == 1u) {
        uint idx = min(pc.shadowCascadeIdx, 3u);
        gl_Position = view.shadowLightMatrices[idx] * worldPos;
    } else {
        uint idx = min(pc.shadowCascadeIdx, 2u);
        gl_Position = view.lightSpaceMatrices[idx] * worldPos;
    }
}

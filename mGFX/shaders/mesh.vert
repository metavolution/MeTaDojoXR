// shaders/mesh.vert — Phase 2.6 vertex shader (now always-instanced).
//
// CANONICAL ABI (matches mgfx::pbr::RenderSchema + mgfx::vk::InstanceData):
//
// Per-vertex   binding 0, 64 B stride (mgfx::vk::Vertex):
//   loc 0  vec3 position
//   loc 1  vec3 normal
//   loc 2  vec2 uv
//   loc 3  vec4 color           (COLOR_0; default white)
//   loc 4  vec4 tangent         (xyz=tangent, w=handedness)
//
// Per-instance binding 1, 96 B stride (mgfx::vk::InstanceData):
//   loc 5..8  mat4 model           (4× vec4 — GLSL spec)
//   loc 9     vec4 baseColorTint
//   loc 10    vec4 pbrOverride     (x=metallic, y=roughness; -1 = inherit;
//                                   z=jointOffset bit-cast uint, skinned draws only)
//   loc 11    uvec4 joints         (JOINTS_0, per-vertex — binding 0)
//   loc 12    vec4  weights        (WEIGHTS_0, per-vertex — binding 0)
//
// Push constants (mgfx::pbr::MeshPushConstantBlock, 96 B):
//   mat4   modelMatrix          (group/parent transform; multiplied into instance.model)
//   vec4   baseColor            (per-draw tint; multiplied into instance.baseColorTint)
//   uint   renderMode           (mode enum)
//   uint   shadowCascadeIdx
//   uint   shadowMatrixSpace
//   uint   featureFlags         (bit 7=refraction, bit 8=windSway, bit 9=skinning)
//
// Set 0 binding 2: ViewBlock UBO (mgfx::pbr::ViewBlock, 624 B):
//   mat4 viewProjection
//   mat4 lightSpaceMatrices[3]   (per-cascade — Phase 3.1 PSSM)
//   mat4 shadowLightMatrices[4]  (per atlas tile — Phase 3.2)
//   vec4 cascadeSplits           (xyz = far view-space distances)
//   vec4 eyePosWorld
//   vec4 shadowAtlasParams       (x = tileSizeNorm, yzw reserved)
//   mat4 invViewProjection       (Phase 3.6 SSR — depth → world-pos reconstruct)
//
// Outputs (varyings) the fragment shader expects:
//   loc 0 vec3  vWorldPos
//   loc 1 vec3  vWorldNormal
//   loc 2 vec2  vUV
//   loc 3 vec4  vColor             COLOR_0 × pc.baseColor × instance.baseColorTint
//   loc 4 vec4  vTangent
//   loc 5 float vViewSpaceDist     gl_Position.w — frag picks cascade from this
//   loc 6 vec4  vPbrOverride       per-instance metallic/roughness override

#version 460

#define EPS 1e-4

// Per-vertex inputs (binding 0)
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;
layout(location = 4) in vec4 inTangent;

// Per-instance inputs (binding 1)
layout(location = 5)  in vec4 inInstModel0;
layout(location = 6)  in vec4 inInstModel1;
layout(location = 7)  in vec4 inInstModel2;
layout(location = 8)  in vec4 inInstModel3;
layout(location = 9)  in vec4 inInstBaseColorTint;
layout(location = 10) in vec4 inInstPbrOverride;
layout(location = 11) in uvec4 inJoints;
layout(location = 12) in vec4  inWeights;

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
    mat4 prevViewProjection;
    vec4 jitterParams;
} view;

layout(push_constant, std430) uniform Push {
    mat4 modelMatrix;
    vec4 baseColor;
    uint renderMode;
    uint shadowCascadeIdx;        // shadow pipeline only — matrix index
    uint shadowMatrixSpace;       // shadow pipeline only — 0=cascade, 1=atlas
    uint featureFlags;
} pc;

layout(location = 0) out vec3  vWorldPos;
layout(location = 1) out vec3  vWorldNormal;
layout(location = 2) out vec2  vUV;
layout(location = 3) out vec4  vColor;
layout(location = 4) out vec4  vTangent;
layout(location = 5) out float vViewSpaceDist;
layout(location = 6) out vec4  vPbrOverride;
layout(location = 7) out vec4  vClipPos;
layout(location = 8) out vec4  vPrevClipPos;

void main() {
    mat4 instModel = mat4(inInstModel0, inInstModel1, inInstModel2, inInstModel3);
    mat4 model     = pc.modelMatrix * instModel;

    vec4 localPos = vec4(inPosition, 1.0);
    vec3 localNormal = inNormal;
    vec3 localTangent = inTangent.xyz;

    // Compute skinning (Phase 76): the host packs the per-instance joint
    // palette offset into inInstPbrOverride.z (bit-cast uint; see
    // Engine_Scene.cpp) whenever the draw's hasSkinning flag is set, which
    // MeshPass mirrors into featureFlags bit 9 (kFeatureFlagSkinning).
    // Per-vertex-per-instance evaluation here (rather than a compute
    // pre-pass into a shared buffer) is what lets each instance play back
    // a distinct pose. Sentinel discipline: bit off -> block skipped
    // entirely, zero cost, untouched rest-pose geometry.
    if ((pc.featureFlags & 512u) != 0u) {
        uint jointOffset = floatBitsToUint(inInstPbrOverride.z);
        mat4 skinMat =
            inWeights.x * jointMatrices[jointOffset + inJoints.x] +
            inWeights.y * jointMatrices[jointOffset + inJoints.y] +
            inWeights.z * jointMatrices[jointOffset + inJoints.z] +
            inWeights.w * jointMatrices[jointOffset + inJoints.w];

        localPos     = skinMat * localPos;
        localNormal  = mat3(skinMat) * localNormal;
        localTangent = mat3(skinMat) * localTangent;
    }

    vec4 worldPos    = model * localPos;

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

    vWorldPos        = worldPos.xyz;
    mat3 linearModel = mat3(model);
    // Normals are covectors: inverse-transpose keeps them perpendicular to
    // the surface under non-uniform scale. Singular transforms are invalid
    // for rendering, but the fallback prevents NaNs from poisoning a frame.
    mat3 normalModel = (abs(determinant(linearModel)) > EPS)
        ? transpose(inverse(linearModel))
        : linearModel;
    vWorldNormal     = normalModel * localNormal;
    vTangent         = vec4(linearModel * localTangent, inTangent.w);
    vUV              = inUV;
    vColor           = inColor * pc.baseColor * inInstBaseColorTint;
    vPbrOverride     = inInstPbrOverride;
    gl_Position      = view.viewProjection * worldPos;
    // gl_Position.w under a perspective projection equals the view-space
    // distance along the camera-forward axis — exactly the quantity the
    vViewSpaceDist   = gl_Position.w;
    
    // TAA Motion Vectors
    vClipPos = gl_Position;
    
    // For a fully correct motion vector on dynamic skinned meshes we would need 
    // prevJointMatrices. For now, we compute prevClipPos using prevViewProjection 
    // against the current frame's worldPos (which covers camera motion perfectly, 
    // but not object/skinning motion).
    vPrevClipPos = view.prevViewProjection * worldPos;
}

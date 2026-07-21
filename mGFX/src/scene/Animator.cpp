#include "mgfx/scene/Animator.h"
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/quaternion.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>
#include <algorithm>

namespace mgfx::scene {

static float getInterpolationFactor(float t, float tMin, float tMax) {
    if (tMax <= tMin) return 0.0f;
    return std::clamp((t - tMin) / (tMax - tMin), 0.0f, 1.0f);
}

static void evaluateChannel(const AnimationChannel& channel,
                            const AnimationSampler& sampler,
                            float time,
                            std::vector<math::vec3>& translations,
                            std::vector<math::quat>& rotations,
                            std::vector<math::vec3>& scales) {
    if (sampler.input.empty() || sampler.output.empty()) return;

    // Boundary conditions
    if (time <= sampler.input.front()) {
        time = sampler.input.front();
    }
    if (time >= sampler.input.back()) {
        time = sampler.input.back();
    }

    // Find keyframes
    std::size_t k = 0;
    for (std::size_t i = 0; i < sampler.input.size() - 1; ++i) {
        if (time >= sampler.input[i] && time <= sampler.input[i + 1]) {
            k = i;
            break;
        }
    }

    float tMin = sampler.input[k];
    float tMax = sampler.input[k + 1];
    float t = getInterpolationFactor(time, tMin, tMax);

    auto target = channel.targetNode;
    if (target < 0 || target >= static_cast<int>(translations.size())) return;

    if (channel.targetPath == TargetPath::Translation) {
        math::vec3 v0(sampler.output[k * 3], sampler.output[k * 3 + 1], sampler.output[k * 3 + 2]);
        math::vec3 v1(sampler.output[(k + 1) * 3], sampler.output[(k + 1) * 3 + 1], sampler.output[(k + 1) * 3 + 2]);
        
        math::vec3 res = v0;
        if (sampler.interpolation == Interpolation::Linear) {
            res = glm::mix(v0, v1, t);
        } else if (sampler.interpolation == Interpolation::Step) {
            res = v0;
        } // CubicSpline not fully implemented yet, fallback to Step
        translations[target] = res;
    } 
    else if (channel.targetPath == TargetPath::Rotation) {
        math::quat q0(sampler.output[k * 4 + 3], sampler.output[k * 4], sampler.output[k * 4 + 1], sampler.output[k * 4 + 2]);
        math::quat q1(sampler.output[(k + 1) * 4 + 3], sampler.output[(k + 1) * 4], sampler.output[(k + 1) * 4 + 1], sampler.output[(k + 1) * 4 + 2]);
        q0 = glm::normalize(q0);
        q1 = glm::normalize(q1);

        math::quat res = q0;
        if (sampler.interpolation == Interpolation::Linear) {
            res = glm::slerp(q0, q1, t);
        } else if (sampler.interpolation == Interpolation::Step) {
            res = q0;
        } // CubicSpline not fully implemented
        rotations[target] = res;
    }
    else if (channel.targetPath == TargetPath::Scale) {
        math::vec3 v0(sampler.output[k * 3], sampler.output[k * 3 + 1], sampler.output[k * 3 + 2]);
        math::vec3 v1(sampler.output[(k + 1) * 3], sampler.output[(k + 1) * 3 + 1], sampler.output[(k + 1) * 3 + 2]);
        
        math::vec3 res = v0;
        if (sampler.interpolation == Interpolation::Linear) {
            res = glm::mix(v0, v1, t);
        } else if (sampler.interpolation == Interpolation::Step) {
            res = v0;
        } // CubicSpline not fully implemented
        scales[target] = res;
    }
}

static void computeNodeGlobals(int nodeId, const math::mat4& parentMatrix, Scene& scene,
                               const std::vector<math::vec3>& translations,
                               const std::vector<math::quat>& rotations,
                               const std::vector<math::vec3>& scales) {
    if (nodeId < 0 || nodeId >= static_cast<int>(scene.nodes.size())) return;
    
    auto& node = scene.nodes[nodeId];
    math::mat4 localMat = math::mat4(1.0f);
    if (node.useMatrix) {
        localMat = node.matrix;
    } else {
        localMat = glm::translate(localMat, translations[nodeId]);
        localMat *= glm::mat4_cast(rotations[nodeId]);
        localMat = glm::scale(localMat, scales[nodeId]);
    }
    
    node.globalTransform = parentMatrix * localMat;
    
    for (int childId : node.children) {
        computeNodeGlobals(childId, node.globalTransform, scene, translations, rotations, scales);
    }
}

static void evaluateAnimationToTRS(const Scene& scene, std::size_t animationIndex, float timeInSeconds,
                                   std::vector<math::vec3>& translations,
                                   std::vector<math::quat>& rotations,
                                   std::vector<math::vec3>& scales) {
    if (animationIndex >= scene.animations.size()) return;
    const auto& anim = scene.animations[animationIndex];
    for (const auto& channel : anim.channels) {
        if (channel.samplerIndex < 0 || channel.samplerIndex >= static_cast<int>(anim.samplers.size())) continue;
        const auto& sampler = anim.samplers[channel.samplerIndex];
        evaluateChannel(channel, sampler, timeInSeconds, translations, rotations, scales);
    }
}

static void computeSkinningMatrices(Scene& scene) {
    for (const auto& obj : scene.objects) {
        if (!obj.hasSkinning || obj.skinIndex < 0 || obj.skinIndex >= static_cast<int>(scene.skins.size())) continue;
        const auto& skin = scene.skins[obj.skinIndex];
        
        math::mat4 invWorld = glm::inverse(obj.transform);
        for (std::size_t j = 0; j < skin.joints.size(); ++j) {
            int jointNode = skin.joints[j];
            math::mat4 globalJ = (jointNode >= 0 && jointNode < static_cast<int>(scene.nodes.size())) 
                                 ? scene.nodes[jointNode].globalTransform 
                                 : math::mat4(1.0f);
            math::mat4 ibm = (j < skin.inverseBindMatrices.size()) ? skin.inverseBindMatrices[j] : math::mat4(1.0f);
            
            math::mat4 jointMat = invWorld * globalJ * ibm;
            
            std::size_t offset = obj.jointOffset + j;
            if (offset < scene.jointMatrices.size()) {
                scene.jointMatrices[offset] = jointMat;
            }
        }
    }
}

void Animator::evaluate(Scene& scene, std::size_t animationIndex, float timeInSeconds) {
    if (animationIndex >= scene.animations.size()) return;

    std::vector<math::vec3> translations(scene.nodes.size());
    std::vector<math::quat> rotations(scene.nodes.size());
    std::vector<math::vec3> scales(scene.nodes.size());
    
    for (std::size_t i = 0; i < scene.nodes.size(); ++i) {
        translations[i] = scene.nodes[i].translation;
        rotations[i] = scene.nodes[i].rotation;
        scales[i] = scene.nodes[i].scale;
    }

    evaluateAnimationToTRS(scene, animationIndex, timeInSeconds, translations, rotations, scales);

    for (int rootId : scene.rootNodes) {
        computeNodeGlobals(rootId, math::mat4(1.0f), scene, translations, rotations, scales);
    }

    computeSkinningMatrices(scene);
}

void Animator::evaluateBlended(Scene& scene, std::size_t animIndexA, float timeA, std::size_t animIndexB, float timeB, float blendFactor) {
    if (blendFactor <= 0.0f || animIndexB >= scene.animations.size()) {
        evaluate(scene, animIndexA, timeA);
        return;
    }
    if (blendFactor >= 1.0f || animIndexA >= scene.animations.size()) {
        evaluate(scene, animIndexB, timeB);
        return;
    }

    std::vector<math::vec3> transA(scene.nodes.size());
    std::vector<math::quat> rotA(scene.nodes.size());
    std::vector<math::vec3> scaleA(scene.nodes.size());
    
    for (std::size_t i = 0; i < scene.nodes.size(); ++i) {
        transA[i] = scene.nodes[i].translation;
        rotA[i] = scene.nodes[i].rotation;
        scaleA[i] = scene.nodes[i].scale;
    }

    std::vector<math::vec3> transB = transA;
    std::vector<math::quat> rotB = rotA;
    std::vector<math::vec3> scaleB = scaleA;

    evaluateAnimationToTRS(scene, animIndexA, timeA, transA, rotA, scaleA);
    evaluateAnimationToTRS(scene, animIndexB, timeB, transB, rotB, scaleB);

    for (std::size_t i = 0; i < scene.nodes.size(); ++i) {
        transA[i] = glm::mix(transA[i], transB[i], blendFactor);
        rotA[i] = glm::slerp(rotA[i], rotB[i], blendFactor);
        scaleA[i] = glm::mix(scaleA[i], scaleB[i], blendFactor);
    }

    for (int rootId : scene.rootNodes) {
        computeNodeGlobals(rootId, math::mat4(1.0f), scene, transA, rotA, scaleA);
    }

    computeSkinningMatrices(scene);
}

} // namespace mgfx::scene

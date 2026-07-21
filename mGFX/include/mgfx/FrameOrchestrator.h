#pragma once

#include "mgfx/Engine.h"
#include "mgfx/vk/Common.h"
#include <string>
#include <vector>

namespace mgfx {
namespace vk {
class RenderGraph;
class XRSwapchain;
} // namespace vk

class ScenePass;
class PostProcessPipeline;
class ShadowPass;
class TextPass;

// Decouples the per-frame view orchestration and RenderGraph pass
// registration from the core Engine lifecycle manager.
class FrameOrchestrator {
public:
    FrameOrchestrator(Engine* engine, vk::RenderGraph* graph);
    ~FrameOrchestrator() = default;

    struct ViewNames {
        std::string passPrefix;
        std::string nameHDRTarget;
        std::string nameDepth;
        std::string nameOpaqueCopy;
        std::string nameNormal;
        std::string nameVelocity;
        std::string nameCulling;
        std::string nameOpaqueScene;
        std::string nameTranslucentScene;
        std::string nameTextOverlay;
        std::string nameTarget;
        std::string nameFinalTransition;
        
        std::string nameTAA;
        std::string nameTAATarget;
        std::string nameMotionBlur;
        std::string nameMotionBlurTarget;
        std::string nameBloom;
        std::string nameAutoExposure;
        std::string namePostProcess;
        
        void init(const std::string& prefix);
    };

    // EDUCATIONAL: Grouping per-view state into a struct cleans up the API 
    // and makes it trivial to add new per-view parameters later.
    struct ViewContext {
        uint32_t eyeIndex;
        bool useXR;
        
        // EDUCATIONAL: We reference cached names instead of allocating per frame.
        const ViewNames* names;

        VkImage targetImage;
        VkImageView targetImageView;
        VkExtent2D extent;
        VkImage depthImage;
        VkDescriptorSet viewSet;
        math::mat4 viewProj;
        math::mat4 view;
        math::mat4 proj;
        std::uint32_t cullingViewIndex;
    };

    void recordGlobalPasses(const vk::FrameContext& fc, const pbr::Atmosphere& activeAtmosphere);

    void recordEyePasses(const vk::FrameContext& fc,
                         const ViewContext& view,
                         const Engine::FrameRenderPlan& plan);

    const ViewNames& getViewNames(uint32_t eyeIndex, bool useXR);

private:
    Engine* m_engine;
    vk::RenderGraph* m_graph;
    
    ViewNames m_monoNames;
    ViewNames m_leftNames;
    ViewNames m_rightNames;
};

} // namespace mgfx

#include "mgfx/FrameOrchestrator.h"
#include "mgfx/Engine.h"
#include "mgfx/ViewOrchestrator.h"
#include "MeshPass.h"
#include "ScenePass.h"
#include "PostProcessPipeline.h"
#include "HDRPass.h"
#include "BloomPass.h"
#include "PostProcessPass.h"
#include "ShadowPass.h"
#include "TextPass.h"
#include "vk/RenderGraph.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/XRSwapchain.h"
#include "IBLPass.h"

namespace mgfx {

void FrameOrchestrator::ViewNames::init(const std::string& prefix) {
    passPrefix = prefix;
    nameHDRTarget = prefix + "HDRTarget";
    nameDepth = prefix + "Depth";
    nameOpaqueCopy = prefix + "OpaqueCopy";
    nameNormal = prefix + "Normal";
    nameVelocity = prefix + "Velocity";
    nameCulling = prefix + "Culling";
    nameOpaqueScene = prefix + "OpaqueScene";
    nameTranslucentScene = prefix + "TranslucentScene";
    nameTextOverlay = prefix + "TextOverlay";
    nameTarget = prefix + "Target";
    nameFinalTransition = prefix + "FinalTransition";
    nameTAA = prefix + "TAA";
    nameTAATarget = prefix + "TAATarget";
    nameMotionBlur = prefix + "MotionBlur";
    nameMotionBlurTarget = prefix + "MotionBlurTarget";
    nameBloom = prefix + "Bloom";
    nameAutoExposure = prefix + "AutoExposure";
    namePostProcess = prefix + "PostProcess";
}

FrameOrchestrator::FrameOrchestrator(Engine* engine, vk::RenderGraph* graph)
    : m_engine(engine), m_graph(graph) {
    m_monoNames.init("");
    m_leftNames.init("Left_");
    m_rightNames.init("Right_");
}

const FrameOrchestrator::ViewNames& FrameOrchestrator::getViewNames(uint32_t eyeIndex, bool useXR) {
    if (!useXR) return m_monoNames;
    return (eyeIndex == 0) ? m_leftNames : m_rightNames;
}

void FrameOrchestrator::recordGlobalPasses(const vk::FrameContext& fc, const pbr::Atmosphere& activeAtmosphere) {
    // EDUCATIONAL: Extracted Global Resource Acquisition
    // Moving the acquire pass here encapsulates resource ownership transfers, keeping the main Engine loop clean.
    // This phase safely transitions background-loaded textures and buffers into graphics-queue-accessible layouts.
    auto pendingAcquires = m_engine->takePendingAcquires();
    auto pendingBufferAcquires = m_engine->takePendingBufferAcquires();
    
    if (!pendingAcquires.empty() || !pendingBufferAcquires.empty()) {
        m_graph->addPass("AsyncAcquire")
            .execute([pendingAcquires, pendingBufferAcquires, this](VkCommandBuffer cmd) {
                std::vector<VkImageMemoryBarrier> barriers;
                barriers.reserve(pendingAcquires.size());
                for (const auto& img : pendingAcquires) {
                    if (!img || img->handle() == VK_NULL_HANDLE) continue;
                    VkImageMemoryBarrier b{};
                    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    b.srcQueueFamilyIndex = m_engine->m_ctx->device().queueFamilies().transfer;
                    b.dstQueueFamilyIndex = m_engine->m_ctx->device().queueFamilies().graphics;
                    
                    if (b.srcQueueFamilyIndex == b.dstQueueFamilyIndex) continue;

                    b.image = img->handle();
                    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    b.subresourceRange.baseMipLevel = 0;
                    b.subresourceRange.levelCount = img->mipLevels();
                    b.subresourceRange.baseArrayLayer = 0;
                    b.subresourceRange.layerCount = 1;
                    b.srcAccessMask = 0;
                    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    barriers.push_back(b);
                }
                
                std::vector<VkBufferMemoryBarrier> bufferBarriers;
                bufferBarriers.reserve(pendingBufferAcquires.size());
                for (const auto& acq : pendingBufferAcquires) {
                    if (acq.buffer == VK_NULL_HANDLE) continue;
                    VkBufferMemoryBarrier b{};
                    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                    b.srcQueueFamilyIndex = m_engine->m_ctx->device().queueFamilies().transfer;
                    b.dstQueueFamilyIndex = m_engine->m_ctx->device().queueFamilies().graphics;
                    
                    if (b.srcQueueFamilyIndex == b.dstQueueFamilyIndex) continue;

                    b.buffer = acq.buffer;
                    b.offset = 0;
                    b.size = acq.size;
                    b.srcAccessMask = 0;
                    b.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
                    bufferBarriers.push_back(b);
                }
                
                if (!barriers.empty() || !bufferBarriers.empty()) {
                    vkCmdPipelineBarrier(cmd,
                                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                         0, 0, nullptr,
                                         static_cast<uint32_t>(bufferBarriers.size()), bufferBarriers.data(),
                                         static_cast<uint32_t>(barriers.size()), barriers.data());
                }
            }).build();
    }

    // EDUCATIONAL: Deferring IBL command recording into the RenderGraph timeline 
    // prevents out-of-order execution recording and improves framework modularity.
    if (m_engine->m_iblPass) {
        m_graph->addPass("IBL_Tick")
            .execute([this, activeAtmosphere](VkCommandBuffer cmd) {
                m_engine->m_iblPass->tickIBL(cmd, activeAtmosphere);
            }).build();
    }
}

void FrameOrchestrator::recordEyePasses(const vk::FrameContext& fc,
                                        const ViewContext& view,
                                        const Engine::FrameRenderPlan& plan) {
    auto scenePass = m_engine->m_scenePass.get();
    auto postPipeline = m_engine->m_postPipeline.get();
    auto shadowPass = m_engine->m_shadowPass.get();
    auto textPass = m_engine->m_textPass;
    const auto& drawItems = m_engine->m_lastDrawableItems;


    // EDUCATIONAL: Using passPrefix allows us to easily differentiate passes
    // for multiple eyes or sub-views without naming collisions in the RenderGraph.
    HDRPass::Target& hdr = postPipeline->hdrPass()->hdrTarget(fc.frameIndex);
    m_graph->registerImage(view.names->nameHDRTarget, hdr.image, VK_IMAGE_ASPECT_COLOR_BIT, {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_COLOR_BIT});
    m_graph->registerImage(view.names->nameDepth, view.depthImage, VK_IMAGE_ASPECT_DEPTH_BIT, {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_DEPTH_BIT});
    
    if (plan.refractionEnabled && plan.hasTranslucent && postPipeline) {
        auto& osc = postPipeline->hdrPass()->opaqueSceneTarget(fc.frameIndex);
        if (osc.image != VK_NULL_HANDLE) {
            m_graph->registerImage(view.names->nameOpaqueCopy, osc.image, VK_IMAGE_ASPECT_COLOR_BIT, {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_COLOR_BIT});
        }
    }
    
    if (plan.writeNormalGBuffer) {
        HDRPass::Target& nrm = postPipeline->hdrPass()->normalTarget(fc.frameIndex);
        m_graph->registerImage(view.names->nameNormal, nrm.image, VK_IMAGE_ASPECT_COLOR_BIT, {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_COLOR_BIT});
        
        HDRPass::Target& vel = postPipeline->hdrPass()->velocityTarget(fc.frameIndex);
        m_graph->registerImage(view.names->nameVelocity, vel.image, VK_IMAGE_ASPECT_COLOR_BIT, {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_COLOR_BIT});
    }
    
    // Shadow cascades/atlas: light-space matrices don't depend on which eye
    // is rendering, so this only needs to run once per frame — gate on the
    // first eye so stereo doesn't re-record (and re-clear) the same targets.
    // ViewOrchestrator's Set 0 descriptors already point at these images
    // (cascadeView/atlasView), so registering + recording them here is what
    // actually populates what mesh.frag has been sampling from all along.
    // P1 sentinel discipline (matching VRS/SSCS/VolFog/SSSR below): when
    // shadows are off, ShadowPass never sized its per-frame targets and
    // ViewOrchestrator binds the 1×1 stub, so skip registration entirely
    // rather than walk into an empty target vector. (This gate was the one
    // the clustered-lighting refactor missed — see docu/mgfx-head-issues.md.)
    if (shadowPass && m_engine->config().quality.shadowsEnabled && view.eyeIndex == 0) {
        shadowPass->registerResources(*m_graph, fc.frameIndex);

        MeshPass* meshPass = m_engine->m_meshPass.get();
        MaterialLibrary* materialLibrary = m_engine->materials();
        ShadowPass::RecordItemDrawFn shadowDrawFn =
            [meshPass, materialLibrary](VkCommandBuffer cmd, const Drawable::Item& it,
                                        VkPipelineLayout layout, bool bindMaterial,
                                        std::uint32_t shadowCascadeIdx, std::uint32_t shadowMatrixSpace,
                                        std::uint32_t itemIndex) {
                // No cross-item material-binding cache here (unlike the main
                // scene playback) — shadow casters are rarely alpha-tested
                // (bindMaterial is false for the common opaque-caster case),
                // so the redundant rebind this costs is negligible.
                meshPass->recordItemDraw(cmd, it, layout, bindMaterial,
                                         shadowCascadeIdx, shadowMatrixSpace,
                                         /*extraFeatureFlags=*/0u, materialLibrary,
                                         /*indirectBuffer=*/VK_NULL_HANDLE, /*indirectOffset=*/0u,
                                         itemIndex, /*pBoundMaterial=*/nullptr);
            };
        shadowPass->registerPasses(*m_graph, fc, view.viewSet, drawItems,
                                   plan.shadowPipelinesAvailable, shadowDrawFn);
    }

    // EDUCATIONAL: Defers the entire pass logic to the underlying sub-components,
    // greatly simplifying the orchestration logic and keeping responsibilities separate.
    scenePass->registerPasses(*m_graph, fc, view, plan, shadowPass, postPipeline, drawItems);

    m_graph->registerImage(view.names->nameTarget, view.targetImage, VK_IMAGE_ASPECT_COLOR_BIT, {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_COLOR_BIT});
    if (postPipeline) {
        postPipeline->registerPasses(*m_graph, fc, *view.names, plan.writeNormalGBuffer, plan.postNeedsDepth, view.targetImageView, view.extent);
    }

    if (textPass) {
        textPass->registerPasses(*m_graph, fc, view);
    }

    auto finalLayout = view.useXR ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    m_graph->addPass(view.names->nameFinalTransition)
        .read(view.names->nameTarget, finalLayout, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_COLOR_BIT)
        .execute([](VkCommandBuffer cmd) {}).build();
}

} // namespace mgfx

#include "ScenePass.h"
#include "mgfx/Engine.h"
#include "PostProcessPipeline.h"
#include "EnginePrivate.h"
#include "HDRPass.h"
#include "MeshPass.h"
#include "ShadowPass.h"
#include "VRSPass.h"
#include "mgfx/FrameOrchestrator.h"
#include "mgfx/ViewOrchestrator.h"
#include "mgfx/vk/BarrierHelper.h"
#include "mgfx/vk/Swapchain.h"
#include <algorithm>

namespace mgfx {

ScenePass::ScenePass(vk::Context* ctx, Engine* engine, vk::DescriptorAllocator* descAlloc)
    : m_ctx(ctx), m_engine(engine), m_descAlloc(descAlloc) {
    m_cullingPass = std::make_unique<CullingPass>(ctx, descAlloc);
    m_skinningPass = std::make_unique<SkinningPass>(ctx);
    m_hzbPass = std::make_unique<HZBPass>(ctx, descAlloc);
    m_lightCullingPass = std::make_unique<LightCullingPass>(ctx, descAlloc);
    m_volumetricFogPass = std::make_unique<VolumetricFogPass>(ctx);
    m_sscsPass = std::make_unique<SSCSPass>(ctx);
    m_sssrPass = std::make_unique<SSSRPass>(ctx);
    m_vrsPass = std::make_unique<VRSPass>(ctx);
}

ScenePass::~ScenePass() {
    m_cullingPass->cleanup();
    m_skinningPass->cleanup();
    m_hzbPass->cleanup();
    m_lightCullingPass->cleanup();
}

void ScenePass::prepare(std::uint32_t width, std::uint32_t height) {
    m_cullingPass->prepare();
    std::uint32_t framesInFlight = m_engine->config().framesInFlight;
    m_skinningPass->prepare(framesInFlight);
    m_hzbPass->prepare(width, height, framesInFlight);
    m_lightCullingPass->prepare();
    
    VkExtent2D ext{width, height};
    // SSCS + volumetric fog: initialize only when enabled — their shaders
    // (sscs.comp / volumetric_fog_inject.comp) still declare the pre-refactor
    // `uniform LightsBlock` at binding 1, where the schema now has the std430
    // lights SSBO, so creating their pipelines is spec-invalid (VUID-07990)
    // and running them would read garbage. Disabled paths stay valid: the
    // graph passes below are gated on the same flags, and ViewOrchestrator
    // binds the shadow-atlas stub when the SSCS mask view is VK_NULL_HANDLE.
    // Whoever revives these features must port the shaders to the lights
    // SSBO first — and will find out here, loudly, on the first enabled run.
    if (m_engine->config().quality.contactShadowsEnabled) {
        m_sscsPass->initialize(ext, m_engine->viewOrchestrator()->layout());
    }
    // SSSR: initialize only when the feature is on (same sentinel discipline
    // as its graph-pass registration below). Beyond skipping dead resources,
    // this matters for correctness-at-a-distance: sssr.comp is stale against
    // the current RenderSchema (it still declares the view UBO at binding 4,
    // where the layout now has the opaque-scene sampler), so merely creating
    // its pipeline is spec-invalid (VUID-07988) and enabling it would bind
    // mismatched data. Whoever revives SSR must update sssr.comp to the
    // binding-2 ViewBlock first — and will find out immediately, here, on
    // the first enabled run rather than via silent garbage reflections.
    if (m_engine->config().quality.screenSpaceReflectionsEnabled) {
        m_sssrPass->initialize(ext, m_engine->viewOrchestrator()->layout());
    }
    if (m_engine->config().quality.clusteredVolumetricFogEnabled) {
        m_volumetricFogPass->initialize(ext, m_engine->viewOrchestrator()->layout());
    }
    m_vrsPass->initialize(ext);
    
    m_frameData.resize(framesInFlight);
}

void ScenePass::prepareFrame(std::uint32_t frameIndex, std::vector<Drawable::Item>& items) {
    m_skinningPass->resetPerFrame(frameIndex);
    if (items.empty()) return;

    auto& fd = m_frameData[frameIndex];
    VkDeviceSize requiredCapacity = items.size();

    if (fd.capacity < requiredCapacity) {
        fd.capacity = requiredCapacity + (requiredCapacity / 2);
        fd.boundsBuffer = std::make_unique<vk::Buffer>(*m_ctx, fd.capacity * sizeof(math::BoundingSphere),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::BufferLocation::HostVisible);
        fd.indirectIn = std::make_unique<vk::Buffer>(*m_ctx, fd.capacity * sizeof(VkDrawIndexedIndirectCommand),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::BufferLocation::HostVisible);
        fd.indirectOutEarly = std::make_unique<vk::Buffer>(*m_ctx, fd.capacity * kMaxCullingViews * sizeof(VkDrawIndexedIndirectCommand),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, vk::BufferLocation::HostVisible);
        fd.indirectOutLate = std::make_unique<vk::Buffer>(*m_ctx, fd.capacity * kMaxCullingViews * sizeof(VkDrawIndexedIndirectCommand),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, vk::BufferLocation::HostVisible);
        fd.historyBuffer = std::make_unique<vk::Buffer>(*m_ctx, fd.capacity * sizeof(std::uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::BufferLocation::DeviceLocal);

        // Seed history to "visible": device-local memory starts as garbage,
        // and an item only ever becomes visible again through the late-cull
        // HZB test — garbage history would leave the first frames randomly
        // (or entirely) unpopulated.
        const std::vector<std::uint32_t> seedVisible(fd.capacity, 1u);
        fd.historyBuffer->uploadStaged(seedVisible.data(), seedVisible.size() * sizeof(std::uint32_t));
    }
    
    // Pack per-item culling inputs into the HostVisible SSBOs the CullingPass reads:
    // a world-space BoundingSphere (center transformed by groupModel, radius scaled by
    // the largest axis magnitude) for frustum/HZB tests, plus one indexed indirect draw
    // command per item. Growth is amortized 1.5× (above), so steady-state frames touch
    // no allocation — only these mapped writes.
    auto* boundsDst = static_cast<math::BoundingSphere*>(fd.boundsBuffer->mapped());
    auto* inDrawsDst = static_cast<VkDrawIndexedIndirectCommand*>(fd.indirectIn->mapped());
    for (std::uint32_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        math::vec3 worldCenter = math::vec3(it.groupModel * math::vec4(it.bounds.center, 1.0f));
        float maxScale = std::max({glm::length(it.groupModel[0]), glm::length(it.groupModel[1]), glm::length(it.groupModel[2])});
        float worldRadius = it.bounds.radius * maxScale;
        boundsDst[i].center = worldCenter;
        boundsDst[i].radius = worldRadius;
        inDrawsDst[i].indexCount = it.indexCount;
        inDrawsDst[i].instanceCount = it.instanceCount;
        inDrawsDst[i].firstIndex = it.firstIndex;
        inDrawsDst[i].vertexOffset = 0;
        inDrawsDst[i].firstInstance = 0;
    }

    fd.drawCount = static_cast<std::uint32_t>(items.size());
}

void ScenePass::executeCullingForView(VkCommandBuffer cmd, std::uint32_t frameIndex, const math::mat4& view, const math::mat4& proj, std::uint32_t viewIndex, std::uint32_t cullMode) {
    if (m_frameData.empty() || m_frameData[frameIndex].boundsBuffer == nullptr) return;
    auto& fd = m_frameData[frameIndex];
    if (viewIndex >= kMaxCullingViews) return;

    // Update descriptors right before execute for this specific view (if multiple views).
    // Or normally we have one descriptor set per view, but we simplify here.
    CullingPass::CullingDispatchContext ctx{};
    ctx.drawCount = fd.drawCount;
    ctx.boundsBuffer = fd.boundsBuffer->handle();
    ctx.indirectBufferIn = fd.indirectIn->handle();
    ctx.indirectBufferOut = (cullMode == 2) ? fd.indirectOutLate->handle() : fd.indirectOutEarly->handle();
    ctx.historyBuffer = fd.historyBuffer->handle();
    ctx.hzbView = m_hzbPass->hzbView(frameIndex);
    ctx.hzbSampler = m_hzbPass->hzbSampler();
    ctx.view = view;
    ctx.proj = proj;
    ctx.outOffset = viewIndex * fd.capacity;
    ctx.cullMode = cullMode;
    ctx.hzbWidth = static_cast<float>(m_hzbPass->width());
    ctx.hzbHeight = static_cast<float>(m_hzbPass->height());

    m_cullingPass->updateDescriptors(frameIndex, ctx);
    m_cullingPass->execute(cmd, frameIndex, ctx);
}

void ScenePass::getCullingBufferAndOffset(std::uint32_t frameIndex, std::uint32_t viewIndex, std::uint32_t cullMode, VkBuffer& outIndirectBuffer, VkDeviceSize& outIndirectOffset) const {
    const auto& fd = m_frameData[frameIndex];
    outIndirectBuffer = (cullMode == 2) ? (fd.indirectOutLate ? fd.indirectOutLate->handle() : VK_NULL_HANDLE) : (fd.indirectOutEarly ? fd.indirectOutEarly->handle() : VK_NULL_HANDLE);
    outIndirectOffset = viewIndex * fd.capacity * sizeof(VkDrawIndexedIndirectCommand);
}

void ScenePass::registerPasses(vk::RenderGraph& graph, const vk::FrameContext& fc, const FrameOrchestrator::ViewContext& view, const Engine::FrameRenderPlan& plan, ShadowPass* shadowPass, PostProcessPipeline* postPipeline, const std::vector<Drawable::Item>& drawItems) {
    // 0. LIGHT CULL
    graph.addPass("LightCull")
        .execute([this, fc, view](VkCommandBuffer cmd) {
            this->m_lightCullingPass->execute(cmd, fc.frameIndex, m_engine->m_lightsBuffers[fc.frameIndex]->handle(), view.view, view.proj, view.extent.width, view.extent.height);
            vk::cmdGlobalMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
        }).build();

    // 1. EARLY CULL
    graph.addPass("EarlyCull")
        .execute([this, fc, view](VkCommandBuffer cmd) {
            this->executeCullingForView(cmd, fc.frameIndex, view.view, view.proj, view.cullingViewIndex, 1 /* Early Cull */);
            vk::cmdGlobalMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                       VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        }).build();

    // 2. EARLY DRAW (Opaque)
    {
        auto earlyPass = graph.addPass("EarlyOpaqueScene");
        earlyPass
            .write(view.names->nameDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
            .write(view.names->nameHDRTarget, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        if (plan.writeNormalGBuffer) {
            earlyPass.write(view.names->nameNormal, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            // Velocity is the G-buffer's third attachment (mesh.frag location 2).
            // Declaring it here transitions it to COLOR_ATTACHMENT_OPTIMAL and lets
            // the raster actually write motion vectors (TAA/motion blur consume them).
            earlyPass.write(view.names->nameVelocity, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        earlyPass.execute([this, fc, view, drawItems, plan, postPipeline](VkCommandBuffer cmd) {
            this->recordOpaqueScene(fc, view.viewSet, drawItems, plan, view.cullingViewIndex, 1, postPipeline);
        }).build();
    }

    // 3. HZB BUILD
    graph.addPass("HZBBuild")
        .read(view.names->nameDepth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
        .execute([this, fc](VkCommandBuffer cmd) {
            // Downsample the just-written early-opaque depth into the Hi-Z pyramid that
            // CullingPass binds (ctx.hzbView) for LateCull. fc.depthImageView is the same
            // VkImage registered under view.names->nameDepth above, so the RenderGraph's
            // read barrier already guarantees SHADER_READ_ONLY_OPTIMAL by this point.
            this->m_hzbPass->execute(cmd, fc.frameIndex, fc.depthImageView);
        }).build();

    // 3.4. VRS (Variable Rate Shading Generation) — P1 sentinel discipline:
    // register the rate-image compute pass only when the feature is enabled.
    // When off, ViewOrchestrator binds the 1×1 rate stub, so the rasterizer
    // shades at full 1×1 everywhere and this dispatch costs nothing.
    if (m_engine->config().quality.variableRateShadingEnabled) {
        graph.addPass("VRSGenerate")
            .execute([this, fc, postPipeline](VkCommandBuffer cmd) {
                VkImageView hdrView = VK_NULL_HANDLE;
                VkImageView velocityView = VK_NULL_HANDLE;
                if (postPipeline && postPipeline->hdrPass()) {
                    hdrView = postPipeline->hdrPass()->hdrTarget(fc.frameIndex).view;
                    velocityView = postPipeline->hdrPass()->velocityTarget(fc.frameIndex).view;
                }
                this->m_vrsPass->execute(cmd, fc.frameIndex, hdrView, velocityView);
            }).build();
    }

    // 3.5. SSCS (Screen Space Contact Shadows) — P1 sentinel discipline: skip
    // registration entirely when disabled. ViewOrchestrator then binds the
    // shadow-atlas stub at binding 12 (mask ≈ 1.0), so mesh.frag's
    // `min(sscs, cascade)` contributes no contact darkening and never samples
    // a stale mask image.
    if (m_engine->config().quality.contactShadowsEnabled) {
        graph.addPass("SSCS")
            .read(view.names->nameDepth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
            .execute([this, fc, view](VkCommandBuffer cmd) {
                this->m_sscsPass->execute(cmd, fc.frameIndex, view.viewSet, fc.depthImageView);
            }).build();
    }

    // 4. VOLUMETRIC FOG (after light cull) — sentinel discipline: when the
    // quality toggle is off, skip registering the pass entirely rather than
    // running the compute dispatch and discarding it (P1: zero contribution
    // means zero GPU cost, not a masked/no-op dispatch).
    if (m_engine->config().quality.clusteredVolumetricFogEnabled) {
        graph.addPass("VolumetricFog")
            .read(view.names->nameDepth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
            .execute([this, fc, view, shadowPass](VkCommandBuffer cmd) {
                // shadowPass->atlasView() already falls back to a 1x1 stub
                // when the atlas isn't in use, so this is safe even with
                // shadowAtlasEnabled=false — no separate null-guard needed.
                VkImageView shadowAtlas = shadowPass ? shadowPass->atlasView(fc.frameIndex) : VK_NULL_HANDLE;
                this->m_volumetricFogPass->execute(cmd, fc.frameIndex, view.viewSet, fc.depthImageView, shadowAtlas);
            }).build();
    }

    // 5. LATE CULL
    graph.addPass("LateCull")
        .execute([this, fc, view](VkCommandBuffer cmd) {
            this->executeCullingForView(cmd, fc.frameIndex, view.view, view.proj, view.cullingViewIndex, 2 /* Late Cull */);
            vk::cmdGlobalMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                       VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        }).build();

    // 5. LATE DRAW
    {
        auto latePass = graph.addPass("LateOpaqueScene");
        latePass
            .write(view.names->nameDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
            .write(view.names->nameHDRTarget, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        if (plan.writeNormalGBuffer) {
            latePass.write(view.names->nameNormal, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            latePass.write(view.names->nameVelocity, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        latePass.execute([this, fc, view, drawItems, plan, postPipeline](VkCommandBuffer cmd) {
            this->recordOpaqueScene(fc, view.viewSet, drawItems, plan, view.cullingViewIndex, 2, postPipeline);
        }).build();
    }

    // 5.5. TRANSLUCENT DRAW — depth-tested (no write), blended on top of the
    // fully-resolved opaque scene. Registered only when there's translucent
    // geometry this frame (P1: zero contribution means zero GPU cost, not a
    // pass that runs and draws nothing).
    if (plan.hasTranslucent) {
        auto translucentPass = graph.addPass(view.names->nameTranslucentScene);
        translucentPass
            .write(view.names->nameDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
            .write(view.names->nameHDRTarget, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        if (plan.writeNormalGBuffer) {
            // Translucent pipelines still declare this attachment for dynamic-
            // rendering format compatibility, but mask its color writes
            // (MeshPass::makeMeshPipelineCreateInfo's maskAdditionalAttachmentsForBlend) —
            // blended surfaces must never corrupt the opaque-authored normal G-buffer.
            translucentPass.write(view.names->nameNormal, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            // Same as nameNormal: the translucent pipeline declares the velocity
            // attachment for format compatibility but masks its writes, so it can't
            // corrupt the opaque-authored motion vectors.
            translucentPass.write(view.names->nameVelocity, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        translucentPass.execute([this, fc, view, drawItems, plan, postPipeline](VkCommandBuffer cmd) {
            this->recordTranslucentScene(fc, view.viewSet, drawItems, plan, view.cullingViewIndex, postPipeline);
        }).build();
    }

    // 6. SSSR (Stochastic Screen Space Reflections) — P1 sentinel discipline:
    // register only when enabled. SSSR composites reflections into the HDR
    // target in-place (VK_IMAGE_LAYOUT_GENERAL); skipping registration when off
    // avoids both the raymarch dispatch and the per-frame HDR layout churn that
    // an always-registered write would impose on the graph.
    if (m_engine->config().quality.screenSpaceReflectionsEnabled) {
        graph.addPass("SSSR")
            .read(view.names->nameDepth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
            .read(view.names->nameNormal, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .write(view.names->nameHDRTarget, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .execute([this, fc, view, postPipeline](VkCommandBuffer cmd) {
                VkImageView normalView = VK_NULL_HANDLE;
                VkImageView hdrView = VK_NULL_HANDLE;
                if (postPipeline && postPipeline->hdrPass()) {
                    normalView = postPipeline->hdrPass()->normalTarget(fc.frameIndex).view;
                    hdrView = postPipeline->hdrPass()->hdrTarget(fc.frameIndex).view;
                }
                this->m_sssrPass->execute(cmd, fc.frameIndex, view.viewSet, fc.depthImageView, normalView, hdrView);
            }).build();
    }
}

void ScenePass::recordScenePassImpl(const vk::FrameContext& fc, VkDescriptorSet viewSet, const std::vector<Drawable::Item>& items, const Engine::FrameRenderPlan& plan, bool isTranslucent, std::uint32_t cullingViewIndex, std::uint32_t cullMode, PostProcessPipeline* postPipeline) {
    MeshPass* meshPass = m_engine->m_meshPass.get();
    if (!meshPass || !postPipeline || !postPipeline->hdrPass()) return;

    // Every scene sub-pass (EarlyOpaqueScene, LateOpaqueScene, TranslucentScene)
    // draws into the *same* HDR/normal/depth targets across the same frame —
    // dynamic rendering has no persistent render-pass object to hold them
    // open, so each one opens its own vkCmdBeginRendering/EndRendering scope
    // here. Only the very first (EarlyOpaqueScene, cullMode==1) may clear;
    // every later scene pass must LOAD so it accumulates instead of erasing
    // what came before it.
    HDRPass* hdrPass = postPipeline->hdrPass();
    const bool isFirstSceneWrite = !isTranslucent && cullMode == 1;
    const VkAttachmentLoadOp loadOp = isFirstSceneWrite ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;

    // The G-buffer mesh variant writes THREE color outputs (mesh.frag):
    //   location 0 = HDR colour, 1 = outNormal (packed), 2 = outVelocity.
    // The bound render pass must therefore declare all three attachments or the
    // pipeline's colorAttachmentCount (3) mismatches VkRenderingInfo — leave the
    // velocity attachment off and every G-buffer draw is spec-invalid.
    VkRenderingAttachmentInfo colorAtts[3]{};
    colorAtts[0].sType             = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAtts[0].imageView         = hdrPass->hdrTarget(fc.frameIndex).view;
    colorAtts[0].imageLayout       = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtts[0].loadOp            = loadOp;
    colorAtts[0].storeOp           = VK_ATTACHMENT_STORE_OP_STORE;
    colorAtts[0].clearValue.color  = {{0.0f, 0.0f, 0.0f, 0.0f}};

    std::uint32_t colorCount = 1;
    if (plan.writeNormalGBuffer) {
        colorAtts[1].sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colorAtts[1].imageView   = hdrPass->normalTarget(fc.frameIndex).view;
        colorAtts[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtts[1].loadOp      = loadOp;
        colorAtts[1].storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

        colorAtts[2].sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colorAtts[2].imageView   = hdrPass->velocityTarget(fc.frameIndex).view;
        colorAtts[2].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtts[2].loadOp      = loadOp;
        colorAtts[2].storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
        colorAtts[2].clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        colorCount = 3;
    }

    VkRenderingAttachmentInfo depthAtt{};
    depthAtt.sType                     = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAtt.imageView                 = fc.depthImageView;
    depthAtt.imageLayout               = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depthAtt.loadOp                    = loadOp;
    depthAtt.storeOp                   = VK_ATTACHMENT_STORE_OP_STORE;
    depthAtt.clearValue.depthStencil   = {1.0f, 0};

    VkRenderingInfo ri{};
    ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea.extent    = fc.extent;
    ri.layerCount           = 1;
    ri.colorAttachmentCount = colorCount;
    ri.pColorAttachments    = colorAtts;
    ri.pDepthAttachment     = &depthAtt;

    vkCmdBeginRendering(fc.cmd, &ri);
    if (isTranslucent) {
        // Translucent draws are depth-sorted and issued directly (no indirect
        // cull buffer — the two-pass HZB indirect path is opaque-only).
        meshPass->playbackTranslucentMainPass(fc.cmd, viewSet, items, plan, fc.extent, m_engine->materials());
    } else {
        VkBuffer indirectBuffer = VK_NULL_HANDLE;
        VkDeviceSize indirectOffset = 0;
        getCullingBufferAndOffset(fc.frameIndex, cullingViewIndex, cullMode, indirectBuffer, indirectOffset);
        meshPass->playbackOpaqueMainPass(fc.cmd, viewSet, items, plan, fc.extent, m_engine->materials(), indirectBuffer, indirectOffset);
    }
    vkCmdEndRendering(fc.cmd);
}

void ScenePass::recordOpaqueScene(const vk::FrameContext& fc, VkDescriptorSet viewSet, const std::vector<Drawable::Item>& items, const Engine::FrameRenderPlan& plan, std::uint32_t cullingViewIndex, std::uint32_t cullMode, PostProcessPipeline* postPipeline) {
    recordScenePassImpl(fc, viewSet, items, plan, false, cullingViewIndex, cullMode, postPipeline);
}
void ScenePass::recordTranslucentScene(const vk::FrameContext& fc, VkDescriptorSet viewSet, const std::vector<Drawable::Item>& items, const Engine::FrameRenderPlan& plan, std::uint32_t cullingViewIndex, PostProcessPipeline* postPipeline) {
    recordScenePassImpl(fc, viewSet, items, plan, true, cullingViewIndex, 0, postPipeline);
}

} // namespace mgfx

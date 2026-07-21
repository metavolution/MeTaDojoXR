#include "mgfx/ViewOrchestrator.h"
#include "mgfx/Engine.h"
#include "ScenePass.h"
#include "ShadowPass.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/XRSwapchain.h"
#include "mgfx/math/Projection.h"
#include "PostProcessPipeline.h"
#include "HDRPass.h"
#include "IBLPass.h"
#include <cstring>
#include <algorithm>

namespace mgfx {

namespace {
math::mat4 outOfFrustumLightSpaceMatrix() {
    math::mat4 m(0.0f);
    m[3][2] = 2.0f;
    m[3][3] = 1.0f;
    return m;
}

float haltonSeq(int index, int base) {
    float f = 1.0f;
    float r = 0.0f;
    while (index > 0) {
        f = f / static_cast<float>(base);
        r = r + f * static_cast<float>(index % base);
        index = index / base;
    }
    return r;
}
}

ViewOrchestrator::ViewOrchestrator(Engine* engine) : m_engine(engine) {}

ViewOrchestrator::~ViewOrchestrator() {
    if (m_viewSetLayout) {
        vkDestroyDescriptorSetLayout(m_engine->m_ctx->device().logical(), m_viewSetLayout, nullptr);
    }
}

void ViewOrchestrator::initialize() {
    auto& dev = m_engine->m_ctx->device();
    m_viewSetLayout = vk::DescriptorSetLayoutBuilder()
        .addBinding(pbr::kAtmosphereBinding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
        // COMPUTE on lights/view/cluster bindings: this per-view set is also
        // bound as set 0 by compute passes (light_cull.comp, sscs.comp,
        // volumetric_fog_inject.comp read lights/view/clusters). Stage flags
        // are a visibility contract, not a cost — omitting COMPUTE made
        // every such vkCreateComputePipelines call spec-invalid
        // (VUID-VkComputePipelineCreateInfo-layout-07988). The shadow atlas
        // (binding 7) also carries COMPUTE now: volumetric_fog_inject.comp
        // samples it to occlude froxels behind multi-light shadow casters.
        .addBinding(pbr::kLightsBinding,     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(pbr::kClusterGridBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(pbr::kClusterIndicesBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(pbr::kViewBinding,       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(pbr::kShadowMapBinding,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT, pbr::kNumShadowCascades)
        .addBinding(pbr::kShadowAtlasBinding,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(pbr::kOpaqueSceneMapBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kEnvIrradianceBinding,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kEnvRadianceBinding,    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kJointBufferBinding,    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         VK_SHADER_STAGE_VERTEX_BIT)
        .addBinding(pbr::kContactShadowsBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kFragmentShadingRateBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .build(dev.logical());
}

void ViewOrchestrator::allocate(uint32_t framesInFlight) {
    m_viewSets.assign(framesInFlight * 2, VK_NULL_HANDLE);
    m_viewBuffers.reserve(framesInFlight * 2);
    for (std::uint32_t i = 0; i < framesInFlight * 2; ++i) {
        m_viewBuffers.push_back(std::make_unique<vk::Buffer>(
            *m_engine->m_ctx,
            sizeof(pbr::ViewBlock),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            vk::BufferLocation::HostVisible));
        m_viewSets[i] = m_engine->m_descAlloc->allocate(m_viewSetLayout);
    }
}

void ViewOrchestrator::validate(std::vector<std::string>& failures) const {
    const std::uint32_t expectedSize = m_engine->config().framesInFlight * 2;
    auto requireSize = [&](std::size_t got, const char* name) {
        if (got != expectedSize) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%s sized to %zu, expected framesInFlight*2 (%u)", name, got, expectedSize);
            failures.emplace_back(buf);
        }
    };
    requireSize(m_viewSets.size(), "m_viewSets");
    requireSize(m_viewBuffers.size(), "m_viewBuffers");
}

// EDUCATIONAL: We encapsulate the complex descriptor set updating logic inside ViewOrchestrator.
// This simplifies Engine::initPerFrame and maintains a better modular structure where the orchestrator 
// naturally handles its own descriptor sets based on Engine state.
void ViewOrchestrator::updateDescriptorSets() {
    auto dev = m_engine->m_ctx->device().logical();
    const std::uint32_t F = m_engine->m_cfg.framesInFlight;
    for (std::uint32_t i = 0; i < F * 2; ++i) {
        std::uint32_t frameIdx = i / 2;
        VkDescriptorBufferInfo aBI{};
        aBI.buffer = m_engine->m_atmosBuffers[frameIdx]->handle(); aBI.range = sizeof(pbr::AtmosphereBlock);
        VkDescriptorBufferInfo lBI{};
        lBI.buffer = m_engine->m_lightsBuffers[frameIdx]->handle(); lBI.range = sizeof(pbr::LightsBlock);
        VkDescriptorBufferInfo vBI{};
        vBI.buffer = viewBuffer(i / 2, i % 2)->handle();    vBI.range = sizeof(pbr::ViewBlock);

        // Shadow array: one VkDescriptorImageInfo per cascade. Vulkan
        // copies the array into the descriptor set, so the temporary
        // lifetime ends at vkUpdateDescriptorSets.
        std::array<VkDescriptorImageInfo, pbr::kNumShadowCascades> sIIs{};
        for (std::uint32_t c = 0; c < pbr::kNumShadowCascades; ++c) {
            sIIs[c].sampler     = m_engine->m_shadowPass->sampler();
            sIIs[c].imageView   = m_engine->m_shadowPass->cascadeView(frameIdx, c);
            sIIs[c].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        // Shadow atlas: single sampler. When the atlas image is disabled
        // (cfg.shadow.shadowAtlasSize==0), bind the 1×1 stub so the descriptor
        // is always valid. Either way mesh.frag's per-light tile-index
        // sentinel keeps the texel from actually being read until a
        // shadowed light claims a tile.
        VkDescriptorImageInfo aII{};
        aII.sampler     = m_engine->m_shadowPass->sampler();
        aII.imageView   = (m_engine->m_cfg.shadow.shadowAtlasSize > 0)
                            ? m_engine->m_shadowPass->atlasView(frameIdx)
                            : m_engine->m_shadowPass->atlasStub()->view();
        aII.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        // Phase 3.7+ — opaque-scene capture for §7.4 refraction. When
        // refraction is enabled the per-frame OpaqueSceneTarget is real
        // and the engine's vkCmdCopyImage chain leaves it in
        // SHADER_READ_ONLY for sampling. When refraction is disabled
        // the per-frame image is *not allocated* (Engine_HDR's gated
        // recreate skips it), so we route the binding to the 1×1 black
        // stub — descriptor stays valid; mesh.frag's renderFlag bit
        // gates the actual sample so the stub is never read.
        VkDescriptorImageInfo oII{};
        // m_postPipeline null-guard: initPerFrame() runs the first
        // updateDescriptorSets() *before* the PostProcessPipeline is
        // constructed, and the engine re-runs this (idempotent) update once it
        // exists. On that first pass — or whenever refraction is off — route to
        // the black stub. Without the guard, a refraction-enabled preset (Ultra)
        // dereferences a null pipeline here during Engine init. Same bring-up
        // discipline as the scenePass() null-guard (see docu/mgfx-head-issues.md).
        if (m_engine->m_cfg.quality.refractionEnabled
                && m_engine->m_postPipeline
                && frameIdx < m_engine->m_postPipeline->hdrPass()->opaqueSceneTargets().size()
                && m_engine->m_postPipeline->hdrPass()->opaqueSceneTarget(frameIdx).view != VK_NULL_HANDLE) {
            oII.sampler     = m_engine->m_postPipeline->hdrPass()->opaqueSceneSampler();
            oII.imageView   = m_engine->m_postPipeline->hdrPass()->opaqueSceneTarget(frameIdx).view;
            oII.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else {
            oII = m_engine->m_blackStubHDR->descriptorInfo();
        }

        // Phase 3.7+ — env-IBL cubes. When envIBLEnabled is on, the real
        // baked irradiance + radiance cubes are bound; when off, both
        // bindings receive the 1×1×6 stub cube so the descriptor stays
        // valid and the shader's `envIBLActive` gate routes ambient
        // through the analytical-sky path.
        VkDescriptorImageInfo iiEnvIrr{};
        VkDescriptorImageInfo iiEnvRad{};
        const bool envCubesLive = m_engine->m_cfg.quality.envIBLEnabled
                                   && m_engine->m_iblPass->irradianceView() != VK_NULL_HANDLE
                                   && m_engine->m_iblPass->radianceView()   != VK_NULL_HANDLE;
        iiEnvIrr.sampler     = m_engine->m_iblPass->sampler();
        iiEnvIrr.imageView   = envCubesLive ? m_engine->m_iblPass->irradianceView()
                                            : m_engine->m_iblPass->stubView();
        iiEnvIrr.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        iiEnvRad.sampler     = m_engine->m_iblPass->sampler();
        iiEnvRad.imageView   = envCubesLive ? m_engine->m_iblPass->radianceView()
                                            : m_engine->m_iblPass->stubView();
        iiEnvRad.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        // Binding 12 must track ScenePass's SSCS gate: when contact shadows are
        // off the pass isn't registered, so bind the shadow-atlas stub (mask ≈ 1.0)
        // rather than a stale SSCS target that mesh.frag would sample as occlusion.
        VkDescriptorImageInfo sscsII{};
        if (m_engine->m_cfg.quality.contactShadowsEnabled && m_engine->scenePass() && m_engine->scenePass()->sscsPass() && m_engine->scenePass()->sscsPass()->getMaskView(frameIdx) != VK_NULL_HANDLE) {
            sscsII.sampler     = m_engine->scenePass()->sscsPass()->sampler();
            sscsII.imageView   = m_engine->scenePass()->sscsPass()->getMaskView(frameIdx);
            sscsII.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else {
            sscsII.sampler     = m_engine->m_shadowPass->sampler();
            sscsII.imageView   = m_engine->m_shadowPass->atlasStub()->view();
            sscsII.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        // Same gate for the fragment-shading-rate image: when VRS is off the
        // generator pass is skipped, so bind the stub instead of a stale rate
        // image that could drive the rasterizer to a wrong (coarse) shading rate.
        VkDescriptorImageInfo vrsII{};
        if (m_engine->m_cfg.quality.variableRateShadingEnabled && m_engine->scenePass() && m_engine->scenePass()->vrsPass() && m_engine->scenePass()->vrsPass()->getRateImageView(frameIdx) != VK_NULL_HANDLE) {
            vrsII.sampler     = m_engine->m_shadowPass->sampler(); // Dummy sampler
            vrsII.imageView   = m_engine->scenePass()->vrsPass()->getRateImageView(frameIdx);
            vrsII.imageLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR;
        } else {
            vrsII.sampler     = m_engine->m_shadowPass->sampler();
            vrsII.imageView   = m_engine->m_shadowPass->atlasStub()->view();
            vrsII.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        VkWriteDescriptorSet w[13]{};
        for (auto& wi : w) wi.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = viewSet(i / 2, i % 2); w[0].dstBinding = pbr::kAtmosphereBinding;
        w[0].descriptorCount = 1;    w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w[0].pBufferInfo = &aBI;
        w[1].dstSet = viewSet(i / 2, i % 2); w[1].dstBinding = pbr::kLightsBinding;
        w[1].descriptorCount = 1;    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].pBufferInfo = &lBI;
        
        // Clustered-lighting buffers live on ScenePass's LightCullingPass.
        // ScenePass is created *after* initPerFrame() in the Engine ctor, so
        // on the first call these buffers don't exist yet — skip bindings
        // kClusterGridBinding/kClusterIndicesBinding here; the ctor re-runs
        // updateDescriptorSets() after ScenePass::prepare() so they are
        // written before frame 0.
        const bool clustersReady = m_engine->scenePass() != nullptr;
        VkDescriptorBufferInfo cgBI{};
        VkDescriptorBufferInfo ciBI{};
        if (clustersReady) {
            cgBI.buffer = m_engine->scenePass()->lightCullingPass()->clusterGridBuffer(frameIdx);
            cgBI.range = VK_WHOLE_SIZE;
            ciBI.buffer = m_engine->scenePass()->lightCullingPass()->clusterIndicesBuffer(frameIdx);
            ciBI.range = VK_WHOLE_SIZE;
        }

        w[9].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[9].dstSet = viewSet(i / 2, i % 2); w[9].dstBinding = pbr::kClusterGridBinding;
        w[9].descriptorCount = 1;    w[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[9].pBufferInfo = &cgBI;
        w[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[10].dstSet = viewSet(i / 2, i % 2); w[10].dstBinding = pbr::kClusterIndicesBinding;
        w[10].descriptorCount = 1;    w[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[10].pBufferInfo = &ciBI;
        w[2].dstSet = viewSet(i / 2, i % 2); w[2].dstBinding = pbr::kViewBinding;
        w[2].descriptorCount = 1;    w[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w[2].pBufferInfo = &vBI;
        w[3].dstSet = viewSet(i / 2, i % 2); w[3].dstBinding = pbr::kShadowMapBinding;
        w[3].descriptorCount = pbr::kNumShadowCascades;
        w[3].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[3].pImageInfo      = sIIs.data();
        w[4].dstSet = viewSet(i / 2, i % 2); w[4].dstBinding = pbr::kShadowAtlasBinding;
        w[4].descriptorCount = 1;
        w[4].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[4].pImageInfo      = &aII;
        w[5].dstSet = viewSet(i / 2, i % 2); w[5].dstBinding = pbr::kOpaqueSceneMapBinding;
        w[5].descriptorCount = 1;
        w[5].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[5].pImageInfo      = &oII;
        w[6].dstSet = viewSet(i / 2, i % 2); w[6].dstBinding = pbr::kEnvIrradianceBinding;
        w[6].descriptorCount = 1;
        w[6].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[6].pImageInfo      = &iiEnvIrr;
        w[7].dstSet = viewSet(i / 2, i % 2); w[7].dstBinding = pbr::kEnvRadianceBinding;
        w[7].descriptorCount = 1;
        w[7].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[7].pImageInfo      = &iiEnvRad;

        VkDescriptorBufferInfo jointBI{};
        jointBI.buffer = m_engine->m_jointBuffers[i / 2]->handle();
        jointBI.offset = 0;
        jointBI.range  = VK_WHOLE_SIZE;

        w[8].dstSet = viewSet(i / 2, i % 2); w[8].dstBinding = pbr::kJointBufferBinding;
        w[8].descriptorCount = 1;
        w[8].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[8].pBufferInfo     = &jointBI;
        
        w[11].dstSet = viewSet(i / 2, i % 2); w[11].dstBinding = pbr::kContactShadowsBinding;
        w[11].descriptorCount = 1;
        w[11].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[11].pImageInfo      = &sscsII;

        w[12].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[12].dstSet = viewSet(i / 2, i % 2); w[12].dstBinding = pbr::kFragmentShadingRateBinding;
        w[12].descriptorCount = 1;
        w[12].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[12].pImageInfo      = &vrsII;

        if (clustersReady) {
            vkUpdateDescriptorSets(dev, 13, w, 0, nullptr);
        } else {
            // Compact out the two cluster writes (w[9]/w[10]) — a descriptor
            // write with a VK_NULL_HANDLE buffer is invalid Vulkan.
            w[9]  = w[11];
            w[10] = w[12];
            vkUpdateDescriptorSets(dev, 11, w, 0, nullptr);
        }
    }
}

void ViewOrchestrator::writeViewUBO(const vk::FrameContext& fc, const Camera& cam, uint32_t eyeIndex, const vk::XRSwapchain::ViewPose* xrPose) {
    const float aspect = static_cast<float>(fc.extent.width) / static_cast<float>(fc.extent.height);
    math::mat4 P, V;
    math::vec3 eyePos = cam.eye;
    if (xrPose) {
        P = math::perspectiveVkOffCenter(xrPose->fov[0], xrPose->fov[1], xrPose->fov[2], xrPose->fov[3], cam.znear, cam.zfar);
        math::quat orientation(xrPose->orientation[3], xrPose->orientation[0], xrPose->orientation[1], xrPose->orientation[2]); // w, x, y, z
        eyePos = math::vec3(xrPose->position[0], xrPose->position[1], xrPose->position[2]);
        math::mat4 viewInv = glm::translate(math::mat4(1.0f), eyePos) * glm::mat4_cast(orientation);
        V = glm::inverse(viewInv);
    } else {
        P = math::perspectiveVk(cam.fovYRad, aspect, cam.znear, cam.zfar);
        V = glm::lookAt(cam.eye, cam.target, cam.up);
    }

    math::vec2 jitter(0.0f);
    if (m_engine->config().quality.antialiasingTAA) {
        // 8-phase Halton jitter
        int phase = m_frameCount % 8;
        float hx = haltonSeq(phase + 1, 2) * 2.0f - 1.0f;
        float hy = haltonSeq(phase + 1, 3) * 2.0f - 1.0f;
        jitter.x = hx / static_cast<float>(fc.extent.width);
        jitter.y = hy / static_cast<float>(fc.extent.height);
        
        // Apply jitter to projection matrix
        // Note: Vulkan NDC is x right, y down, z into screen
        P[2][0] += jitter.x;
        P[2][1] += jitter.y;
    }

    m_lastCamNear = cam.znear;
    m_lastCamFar  = cam.zfar;

    pbr::ViewBlock vb{};
    vb.viewProjection = P * V;
    
    if (!m_lastViewProjectionValid) {
        m_prevViewProjection = vb.viewProjection;
    } else {
        m_prevViewProjection = m_lastViewProjection;
    }
    m_lastViewProjection = vb.viewProjection;
    m_lastView = V;
    m_lastProjection = P;
    m_lastViewProjectionValid = true;

    if (eyeIndex == 0) {
        if (m_engine->m_cfg.quality.shadowsEnabled && m_engine->m_shadowPass) {
            const float camFarClamped = std::min(cam.zfar, m_engine->m_cfg.shadow.shadowZFar);
            m_cachedSplits = m_engine->m_shadowPass->computeCascadeSplits(cam.znear, camFarClamped);
            const auto* lb = static_cast<const pbr::LightsBlock*>(m_engine->m_lightsBuffers[fc.frameIndex]->mapped());
            auto mats = m_engine->m_shadowPass->computeCascadeLightSpaceMatrices(lb, cam, aspect);
            for (std::uint32_t i = 0; i < pbr::kNumShadowCascades; ++i)
                m_cachedCascadeMats[i] = mats[i];
        } else {
            m_cachedSplits = math::vec3(0.0f);
            const math::mat4 unshadowed = outOfFrustumLightSpaceMatrix();
            for (std::uint32_t i = 0; i < pbr::kNumShadowCascades; ++i)
                m_cachedCascadeMats[i] = unshadowed;
        }
    }

    for (std::uint32_t i = 0; i < pbr::kNumShadowCascades; ++i)
        vb.lightSpaceMatrices[i] = m_cachedCascadeMats[i];

    for (std::uint32_t i = 0; i < pbr::kMaxShadowedLights; ++i)
        vb.shadowLightMatrices[i] = m_engine->m_shadowPass ? m_engine->m_shadowPass->shadowedLightMatrices()[i] : math::mat4(1.0f);

    vb.cascadeSplits = math::vec4(m_cachedSplits, 0.0f);
    vb.eyePosWorld   = math::vec4(eyePos, 1.0f);
    const float filterModeF = static_cast<float>(static_cast<std::uint32_t>(m_engine->m_cfg.quality.shadowFilterMode));
    vb.shadowAtlasParams = math::vec4(0.5f, filterModeF, 0.0f, 0.0f);
    vb.invViewProjection = glm::inverse(vb.viewProjection);

    const float volStrength = m_engine->m_cfg.quality.volumetricLightingEnabled ? m_engine->m_cfg.postProcess.volumetricStrength : 0.0f;
    vb.volParams = math::vec4(volStrength, m_engine->m_cfg.postProcess.volumetricHeightFalloff, m_engine->m_cfg.postProcess.volumetricDistanceDensity, m_engine->m_cfg.postProcess.volumetricBaseHeight);
    
    vb.volTint = math::vec4(m_engine->m_cfg.postProcess.volumetricTint.x, m_engine->m_cfg.postProcess.volumetricTint.y, m_engine->m_cfg.postProcess.volumetricTint.z, 
                            m_engine->m_cfg.quality.volumetricLightingEnabled ? m_engine->m_cfg.postProcess.volumetricNoiseAmplitude : 0.0f);
    
    const float scatterW = m_engine->m_cfg.quality.volumetricLightingEnabled ? m_engine->m_cfg.postProcess.volumetricInScatterStrength : 0.0f;
    vb.sunDirParam     = math::vec4(m_engine->m_firstDirToSun, m_engine->m_cfg.postProcess.volumetricPhaseG);
    vb.sunColorScatter = math::vec4(m_engine->m_firstDirColor, scatterW);

    float cloudCoverage = m_engine->m_cfg.quality.volumetricCloudsEnabled ? m_engine->m_currentWeather.cloudCoverage : 0.0f;
    vb.weatherParams = math::vec4(m_engine->m_currentWeather.wetness, m_engine->m_currentWeather.rainIntensity, m_engine->m_currentWeather.snowIntensity, cloudCoverage);
    vb.windParams = math::vec4(m_engine->m_currentWeather.windDir * m_engine->m_currentWeather.windSpeed, m_engine->m_elapsedTime);
    vb.prevViewProjection = m_prevViewProjection;
    vb.jitterParams = math::vec4(jitter.x, jitter.y, m_prevJitter.x, m_prevJitter.y);
    
    if (eyeIndex == 0) { // Update previous state once per frame (not per-eye)
        m_prevJitter = jitter;
    }

    std::memcpy(m_viewBuffers[fc.frameIndex * 2 + eyeIndex]->mapped(), &vb, sizeof(vb));
    
    if (eyeIndex == 0) { // Increment frame count once per frame (not per-eye)
        m_frameCount++;
    }
}

} // namespace mgfx

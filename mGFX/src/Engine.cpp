// Engine.cpp — façade orchestrator. Pass-owner lifecycle code lives in
// sibling translation units (Engine_HDR.cpp / Engine_Bloom.cpp /
// Engine_Shadow.cpp / Engine_Text.cpp) — this file holds the core
// scaffolding the runFrame timeline weaves together: ctor/dtor, the
// shared-layout + main-pipeline + post-pipeline init, the deferred
// Drawable record/playback machinery, atmosphere/lights/material
// uploads, and runFrame itself.
//
// Anon-namespace helpers shared with the per-pass TUs live in
// `EnginePrivate.h` (findMemoryType, recordImageTransition[,Mip]).

#include "EnginePrivate.h"

#include "mgfx/Engine.h"
#include "mgfx/FrameOrchestrator.h"
#include "mgfx/ViewOrchestrator.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Swapchain.h"
#include "mgfx/vk/FrameLoop.h"
#include "mgfx/vk/Common.h"
#include "mgfx/MaterialLibrary.h"
#include "mgfx/pbr/RenderSchema.h"
#include <glm/gtc/quaternion.hpp>

#include "mgfx/Drawable.h"
#include "mgfx/DrawQueue.h"
#include "MeshPass.h"
#include "ScenePass.h"
#include "IBLPass.h"
#include "BloomPass.h"
#include "HDRPass.h"
#include "TextPass.h"
#include "PostProcessPass.h"
#include "PostProcessPipeline.h"
#include "ShadowPass.h"
#include "mgfx/math/Projection.h"
#include "mgfx/pbr/MaterialPack.h"
#include "mgfx/pbr/RenderSchemaValidator.h"
#include "mgfx/vk/Common.h"
#include "vk/RenderGraph.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace mgfx {

namespace {

constexpr std::array<std::uint8_t, 4> kWhiteRGBA = { 0xFFu, 0xFFu, 0xFFu, 0xFFu };

// Tangent-space "no perturbation" normal: (0,0,1) encoded into UNORM by
// `(n + 1) * 0.5 → 255`. Channels (R,G,B,A) = (128, 128, 255, 255).
// mesh.frag's TBN-multiply collapses to the geometric normal when this
// stub is bound, matching the no-normal-map authored case exactly.
constexpr std::array<std::uint8_t, 4> kNeutralNormalRGBA = { 0x80u, 0x80u, 0xFFu, 0xFFu };

// KHR_materials_anisotropy neutral stub (RGBA8_UNORM 255,128,255,255).
// R=1.0, G=128/255≈0.502 → decoded direction (1.0, ~0.004) → atan2≈0 rad.
// B=1.0 → strength multiplier = 1.0 (identity pass-through for anisotropyStrength).
// NOT m_whiteLinear: R=G=255 → atan2(1,1)=π/4 would add 45° spurious rotation.
constexpr std::array<std::uint8_t, 4> kAnisotropyNeutralRGBA = { 0xFFu, 0x80u, 0xFFu, 0xFFu };

// (moved to MeshPass.cpp)



}  // namespace



// ─── Engine ───────────────────────────────────────────────────────────────
Engine::Engine(vk::Context& ctx, vk::Swapchain& swap, vk::FrameLoop& loop, const Config& cfg)
    : m_cfg(cfg), m_ctx(&ctx), m_swap(&swap), m_loop(&loop),
      m_taskGraph(std::make_unique<core::TaskGraph>()),
      m_asyncUploader(std::make_unique<vk::AsyncUploader>(ctx)) {
    if (cfg.validateShaderContract && cfg.shaderSourceDir) {
        pbr::validateShaderContractOrThrow(cfg.shaderSourceDir);
    }

    // ─── Resolve RenderQuality into the runtime scalar-knob fields ────────
    // `m_cfg.quality.*` is the single source of truth for every per-feature
    // ON/OFF toggle — runtime sites read the quality struct directly. The
    // flat scalar fields below (shadowMapSize, shadowAtlasSize, bloomMipCount,
    // tonemapCurve) are *runtime tuning knobs* that the resolver projects
    // from the quality preset when a knob has its preset-default value;
    // explicit caller overrides on the flat fields are preserved. Disabled
    // features stub their backing image to 1×1 so the descriptor set stays
    // valid (Vulkan can't tolerate a null sampler without descriptor indexing).
    {
        const auto& q = m_cfg.quality;
        if (!q.shadowsEnabled) {
            // 1x1 stub depth - preserves descriptor validity, ~zero memory.
            m_cfg.shadow.shadowMapSize  = 1;
            m_cfg.shadow.shadowAtlasSize = 0;
        } else {
            // Quality-driven shadow map size only overrides when explicit.
            if (q.shadowMapSize != 2048) m_cfg.shadow.shadowMapSize = q.shadowMapSize;
            if (!q.shadowAtlasEnabled)   m_cfg.shadow.shadowAtlasSize = 0;
        }

        if (!q.tonemapEnabled) m_cfg.postProcess.tonemapCurve = pbr::TonemapCurve::Linear;

        // One consolidated boot banner so build logs / CLI users can see
        // which feature surface they're running.
        std::fprintf(stderr, "[mgfx] %s\n", q.summary().c_str());
        if (q.hasReservedFeatures()) {
            std::fprintf(stderr,
                "[mgfx] WARN: requested features not yet implemented in mGFX, "
                "ignored this run: %s\n",
                q.reservedFeaturesSummary().c_str());
        }
    }

    const auto& q = m_cfg.quality;

    initWhiteAlbedo();
    initBlackStubHDR();
    
    m_renderGraph = std::make_unique<vk::RenderGraph>();
    m_viewOrchestrator = std::make_unique<ViewOrchestrator>(this);
    
    initLayoutsAndPipeline();
    MeshPassConfig mpCfg{};
    mpCfg.hdrFormat = m_cfg.postProcess.hdrFormat;
    mpCfg.depthFormat = m_swap->depthFormat();
    mpCfg.viewSetLayout = m_viewOrchestrator->layout();
    mpCfg.materialSetLayout = m_materialSetLayout;
    mpCfg.translucentEnabled = q.translucentEnabled;
    m_meshPass = std::make_unique<MeshPass>(m_ctx, mpCfg);

    MaterialLibraryConfig matLibCfg{};
    matLibCfg.maxMaterials = m_cfg.maxMaterials;
    matLibCfg.materialSetLayout = m_materialSetLayout;
                    m_materialLibrary = std::make_unique<MaterialLibrary>(m_ctx, m_descAlloc.get(), matLibCfg);

    initSharedBuffers();
    ShadowPassConfig spCfg;
    spCfg.framesInFlight = m_loop->framesInFlight();
    spCfg.shadowMapSize = m_cfg.shadow.shadowMapSize;
    spCfg.shadowOrthoHalfExtent = m_cfg.shadow.shadowOrthoHalfExtent;
    spCfg.shadowZNear = m_cfg.shadow.shadowZNear;
    spCfg.shadowZFar = m_cfg.shadow.shadowZFar;
    spCfg.shadowCameraDistance = m_cfg.shadow.shadowCameraDistance;
    spCfg.shadowAtlasSize = m_cfg.shadow.shadowAtlasSize;
    spCfg.shadowsEnabled = m_cfg.quality.shadowsEnabled;
    m_shadowPass = std::make_unique<ShadowPass>(m_ctx, spCfg);
    m_drawQueue = std::make_unique<DrawQueue>(*m_ctx, m_cfg.framesInFlight, m_cfg.maxInstancesPerFrame, m_materialLibrary.get(), m_meshPass.get());
    
    IBLPassConfig icfg;
    icfg.enabled = m_cfg.quality.envIBLEnabled;
    icfg.hdrFormat = m_cfg.postProcess.hdrFormat;
    m_iblPass = std::make_unique<IBLPass>(m_ctx, icfg);
    m_iblPass->initialize();                  // before initPerFrame — view set writes env IBL bindings 5/6

    initWhiteAlbedo();

    // Initialize shadow pass before initPerFrame so its stubs and sampler are available
    // for ViewOrchestrator descriptor set binding.
    m_shadowPass->initialize(m_viewOrchestrator->layout(), m_materialSetLayout);

    initPerFrame();
    m_orchestrator = std::make_unique<FrameOrchestrator>(this, m_renderGraph.get());
    m_postPipeline = std::make_unique<PostProcessPipeline>(m_ctx, m_descAlloc.get(), this);
    std::vector<vk::Buffer*> viewBufPtrs(m_loop->framesInFlight());
    std::vector<vk::Buffer*> atmosBufPtrs(m_loop->framesInFlight());
    for (std::uint32_t i = 0; i < m_loop->framesInFlight(); ++i) {
        viewBufPtrs[i] = m_viewOrchestrator->viewBuffer(i, 0);
        atmosBufPtrs[i] = m_atmosBuffers[i].get();
    }
    m_hdrExtent = m_swap->extent();
    m_postPipeline->initialize(m_hdrExtent, viewBufPtrs, atmosBufPtrs);

    if (q.textOverlayEnabled) {
        TextPassConfig tcfg = cfg.text;
        tcfg.enabled = true;
        tcfg.framesInFlight = m_loop->framesInFlight();
        tcfg.colorFormat = m_swap->colorFormat();
        m_textPass = new TextPass(m_ctx, m_descAlloc.get(), m_whiteAlbedo.get(), tcfg);
        m_textPass->prepare();
        m_ownedTextPass.reset(m_textPass);
    }
    
    m_scenePass = std::make_unique<ScenePass>(m_ctx, this, m_descAlloc.get());
    m_scenePass->prepare(m_swap->extent().width, m_swap->extent().height);

    // Second descriptor pass: the initPerFrame() call above ran before
    // ScenePass existed, so the view sets are still missing the clustered-
    // lighting buffers (mesh.frag reads them unconditionally). Re-running
    // the idempotent update writes bindings kClusterGridBinding /
    // kClusterIndicesBinding now that LightCullingPass::prepare() allocated
    // the buffers.
    m_viewOrchestrator->updateDescriptorSets();

    // Phase 3.7+/3.8 — boot-path synchronous bake. Images were allocated by
    // initEnvCubes above. `setAtmosphere` no longer triggers a synchronous
    // bake (Phase 3.8 amortized path); this single oneShot call ensures the
    // cubes are valid before the first runFrame, even if the demo never
    // calls setAtmosphere again.
    if (q.envIBLEnabled) {
        m_iblPass->bakeEnvCubes(pbr::applyWeatherToAtmosphere(m_currentAtmosphere, m_currentWeather));
    }

    // Phase 3.7+ — preflight invariants. Catches the case where a quality
    // toggle is ON but the corresponding init* path didn't actually
    // produce its resource (silent half-init). Throws once with the
    // full list so the failure surfaces *before* frame 0 instead of as
    // a Vulkan validation error or a sampler null-deref mid-render.
    // Add dynamic wrappers for passes
    validatePostInit();
}

void Engine::validatePostInit() {
    const auto& q = m_cfg.quality;
    std::vector<std::string> failures;
    auto require = [&](bool cond, const char* msg) {
        if (!cond) failures.emplace_back(msg);
    };
    // Per-frame size guard. Every per-frame resource MUST have exactly
    // `framesInFlight` slots — runFrame indexes them with `fc.frameIndex`
    // (which the FrameLoop is contractually within `[0, framesInFlight)`).
    // A short vector would index past the end and UB; a long vector would
    // leak GPU memory we'd never sample. Both modes are silent today
    // without this gate, so we check at init.
    const auto F = m_cfg.framesInFlight;
    auto requireFrameSize = [&](std::size_t got, const char* name) {
        if (got != F) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                "%s sized to %zu, expected framesInFlight (%u)",
                name, got, F);
            failures.emplace_back(buf);
        }
    };

    // Always-required primitives (every tier).
    require(m_ctx          != nullptr, "Vulkan context not created");
    require(m_swap         != nullptr, "Swapchain not created");
    require(m_loop         != nullptr, "FrameLoop not created");
    require(m_meshPass     != nullptr, "MeshPass not created");
    require(m_postPipeline != nullptr && m_postPipeline->postProcessPass() != nullptr, "Post process pass not created");
    requireFrameSize(m_atmosBuffers.size(), "m_atmosBuffers");
    requireFrameSize(m_lightsBuffers.size(), "m_lightsBuffers");
    require(m_blackStubHDR != nullptr, "Black-stub HDR fallback missing");
    // Per-frame containers must each match framesInFlight exactly. Catches
    // the silent half-init class where one init* path forgot to push for
    // every frame (e.g. a future refactor that does `push_back` in a loop
    // gated on a quality flag and the flag flickered mid-init).
    m_viewOrchestrator->validate(failures);

    if (m_shadowPass) m_shadowPass->validate(failures);
    if (m_meshPass) m_meshPass->validate(failures);
    if (m_postPipeline) m_postPipeline->validate(failures);
    if (m_iblPass) m_iblPass->validate(failures);
    if (q.textOverlayEnabled) {
        require(m_textPass != nullptr, "text overlay requested but pass failed to init");
        m_textPass->validate(failures);
    }

    // Curve id sanity — out-of-range value would silently default in the
    // dispatcher, hiding the misconfiguration.
    const auto curveId = static_cast<std::int32_t>(m_cfg.postProcess.tonemapCurve);
    require(curveId >= 0 && curveId < pbr::kTonemapCurveCount,
            "tonemapCurve out of range");

    if (!failures.empty()) {
        std::string msg = "Engine preflight failed:";
        for (const auto& f : failures) {
            msg.append("\n  - ");
            msg.append(f);
        }
        throw std::runtime_error(msg);
    }
}

bool Engine::refractionRuntimeResourcesAvailable() const {
    if (!m_postPipeline || !m_postPipeline->hdrPass()) return false;
    return m_postPipeline->hdrPass()->refractionRuntimeResourcesAvailable();
}

Engine::~Engine() {
    if (m_ctx) {
        if (m_loop) m_loop->waitIdle();
        if (m_postPipeline) m_postPipeline->destroyTargets();
        
        m_shadowPass.reset();
        if (m_iblPass) m_iblPass->destroy();
    m_iblPass.reset();
    m_scenePass.reset();
        auto dev = m_ctx->device().logical();

        
        
        // m_postProcessPass manages its own layout
        if (m_materialSetLayout) {
            vkDestroyDescriptorSetLayout(dev, m_materialSetLayout, nullptr);
        }
        
    }
}


void Engine::waitIdle()          { m_loop->waitIdle(); }

void Engine::initWhiteAlbedo() {
    m_whiteAlbedo = std::make_unique<vk::Image>(*m_ctx, vk::Image::CreateInfo{
        .width = 1, .height = 1,
        .format = VK_FORMAT_R8G8B8A8_SRGB,
    });
    m_whiteAlbedo->uploadStaged(kWhiteRGBA.data(), kWhiteRGBA.size());
}

// 1×1 RGBA16F black image used as the descriptor-binding fallback for
// HDR-format sampled inputs whose feature is gated off — bloom (when
// `quality.bloomEnabled = false`) and the captured opaque-scene refraction
// source (when `quality.refractionEnabled = false`). Eight zero bytes
// (= 4× 16-bit half-float zeros) are bit-correct for IEEE 754 binary16
// positive zero, so the upload is a memset rather than per-channel encoding.
void Engine::initBlackStubHDR() {
    m_blackStubHDR = std::make_unique<vk::Image>(*m_ctx, vk::Image::CreateInfo{
        .width  = 1, .height = 1,
        .format = m_cfg.postProcess.hdrFormat,
        // CLAMP — the stub is sampled at any UV by post.frag / mesh.frag
        // when its feature is gated off; clamp keeps the result deterministic.
        .addressU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    });
    static constexpr std::array<std::uint8_t, 8> kHdrZeroPixel{};
    m_blackStubHDR->uploadStaged(kHdrZeroPixel.data(), kHdrZeroPixel.size());
}

// Phase 4.opt — sentinel-discipline neutral stubs for the three non-albedo
// (moved to MaterialLibrary)
void Engine::initLayoutsAndPipeline() {
    auto dev = m_ctx->device().logical();

    m_viewOrchestrator->initialize();

    // Phase 4.opt — implemented material texture surface: scalars + the
    // sampler slots marked Implemented in RenderSchema.h. Keeping the Engine
    // layout data-driven from `kMaterialTextureSlots` means schema, shader
    // validation, and runtime descriptor shape drift together only when the
    // table is deliberately edited. Bindings 7, 8, 10, 11 remain Reserved
    // and are not added here until their upload/write/shader paths exist.
    auto materialLayout = vk::DescriptorSetLayoutBuilder()
        .addBinding(pbr::kMaterialScalarsBinding,
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    VK_SHADER_STAGE_FRAGMENT_BIT);
    for (const auto& slot : pbr::kMaterialTextureSlots) {
        if (slot.state != pbr::MaterialTextureSlotState::Implemented) continue;
        materialLayout.addBinding(slot.binding,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_SHADER_STAGE_FRAGMENT_BIT);
    }
    m_materialSetLayout = materialLayout.build(dev);

    // Post pipeline setup moved to PostProcessPass

    // Pool sizing covers every layout the engine allocates from a single
    // pool. Phase 3.0 slice B added a bloom set layout that allocates one
    // "HDR-source" set per frame plus one "sample-this-mip" set per
    // (frame, mip).
    //   per-frame view   : 3 UBOs + kNumShadowCascades shadow samplers
    //                       + 1 shadow-atlas sampler
    //                       + 1 opaque-scene sampler (Phase 3.7+ refraction)
    //   per-material     : 1 UBO + kImplementedMaterialTextureSamplerCount
    //                       samplers (albedo + normal + MRAO + occlusion
    //                       + emissive — Phase 4.opt)
    //   per-frame post   : 4 samplers (HDR + bloom mip 0 + depth + normals,
    //                       Phase 3.6) + 1 view UBO
    //   per-frame text   : 1 glyph atlas sampler
    //   per-frame bloom  : 1 HDR sampler + kMaxBloomMips per-mip samplers
    const std::uint32_t F = m_cfg.framesInFlight;
    const std::uint32_t M = m_cfg.maxMaterials;
    const std::uint32_t C = pbr::kNumShadowCascades;
    const std::uint32_t B = pbr::kMaxBloomMips;
    // Compute-pass sets (culling early/late/frustum, per-mip HZB reduce,
    // light culling, auto-exposure) also live in this pool — budget them
    // per frame with headroom: ~16 sets, ~24 storage buffers, ~16 sampled
    // inputs and ~16 storage-image mip outputs.
    m_descAlloc = std::make_unique<vk::DescriptorAllocator>(*m_ctx,
        /*maxSets=*/F + M + F + F + F + F * B + F * 24,
        /*sizes=*/std::vector<VkDescriptorPoolSize>{
            // F view UBOs + F post view UBOs (Phase 3.6) + M material UBOs
            // + F post settings + F post atmosphere (sky composite).
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         F * 3 + F * 3 + M},
            // M*implemented material samplers (Phase 4.opt — five live slots)
            // + per-frame shadow array (× cascades)
            // + per-frame shadow-atlas
            // + per-frame opaque-scene (Phase 3.7+ refraction)
            // + per-frame env-IBL irradiance + radiance (Phase 3.7+)
            // + per-frame SSCS mask + FSR rate image
            // + per-frame post (HDR + bloom + depth + normals — Phase 3.6)
            // + per-frame text atlas + per-frame bloom HDR + bloom mips
            // + per-frame compute-pass sampled inputs (HZB chain, culling HZB,
            //   auto-exposure HDR).
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                M * pbr::kImplementedMaterialTextureSamplerCount
                + F * C + F + F + F * 2 + F * 2 + F * 4 + F + F + F * B + F * 16},
            // Storage buffers for Skinning joints, Culling (early/late/frustum
            // sets × 4 buffers), LightCulling, and AutoExposure compute passes
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, F * 24 + 16},
            // Storage images: per-mip HZB reduce outputs (+ headroom for
            // future compute passes that write images).
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, F * 16},
        });

}

// (moved to MeshPass.cpp)

void Engine::initSharedBuffers() {
    // initSharedBuffers: no longer creates m_globalJointBuffer here.

    // Sane defaults so the first frame doesn't render pitch-black.
    setAtmosphere(pbr::Atmosphere{});
    pbr::LightSourceRegistry reg{};
    reg.slots[0].kind     = pbr::LightKind::Directional;
    reg.slots[0].positionOrDirection = math::vec3(0.4f, -1.0f, -0.4f);
    reg.slots[0].color    = math::vec3(1.0f, 0.96f, 0.88f);
    reg.slots[0].radiance = 3.0f;
    setLights(reg);
}

void Engine::initPerFrame() {
    const std::uint32_t F = m_cfg.framesInFlight;
    m_viewOrchestrator->allocate(F);
    m_atmosBuffers.reserve(F);
    m_lightsBuffers.reserve(F);
    m_jointBuffers.reserve(F);
    for (std::uint32_t i = 0; i < F; ++i) {
        m_atmosBuffers.push_back(std::make_unique<vk::Buffer>(
            *m_ctx, sizeof(pbr::AtmosphereBlock),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            vk::BufferLocation::HostVisible));
        m_lightsBuffers.push_back(std::make_unique<vk::Buffer>(
            *m_ctx, sizeof(pbr::LightsBlock),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            vk::BufferLocation::HostVisible));
            
        // 16MB per frame = 250k mat4s (enough for ~2500 heavily skinned characters)
        m_jointBuffers.push_back(std::make_unique<vk::Buffer>(*m_ctx,
            static_cast<VkDeviceSize>(16 * 1024 * 1024),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            vk::BufferLocation::HostVisible));
    }

    m_viewOrchestrator->updateDescriptorSets();
}




Engine::FrameRenderPlan Engine::buildFrameRenderPlan(
        const std::vector<Drawable::Item>& items) const {
    FrameRenderPlan plan{};
    plan.writeNormalGBuffer       = normalGBufferRequired();
    plan.postNeedsDepth           = postDepthConsumersRequired();
    plan.refractionEnabled        = m_cfg.quality.refractionEnabled;
    plan.translucentPipelinesAvailable = m_meshPass->translucentPipelinesAvailable();
    plan.shadowPipelinesAvailable = m_shadowPass ? m_shadowPass->pipelinesAvailable() : false;

    for (const auto& it : items) {
        if (it.translucent) {
            plan.hasTranslucent = true;
            break;
        }
    }

    return plan;
}

// (moved to MeshPass.cpp)

void Engine::initInstanceArenas() {
}

pbr::AtmosphereBlock Engine::packAtmosphere(const pbr::Atmosphere& a) {
    pbr::AtmosphereBlock b{};
    // `quality.atmosphereIBLEnabled = false` collapses the analytical-sky
    // ambient contribution to zero — horizon/zenith tints + worldRadiance
    // + pulse all written as zero so mesh.frag's IBL term reads vec3(0).
    // The caller's authored Atmosphere struct is left untouched (we only
    // gate the *upload*), so flipping the toggle back on at runtime via a
    // future setter would restore the live atmosphere immediately.
    if (!m_cfg.quality.atmosphereIBLEnabled) {
        return b;   // zero-initialised
    }
    b.horizonTint  = math::vec4(a.horizonTint, a.worldRadiance);
    b.zenithTint   = math::vec4(a.zenithTint,  a.pulse);
    // Phase 3.7+ — atmosControl.zw carry the env-IBL gate + radiance LOD
    // ceiling so mesh.frag can dispatch between the real prefiltered
    // cubemap path (binding 5/6) and the analytical-sky fallback in a
    // single uniform read. Off ⇒ z = 0 (cubes are 1×1 stubs and shaders
    // ignore them); On ⇒ z = 1, w = (radianceMips - 1) so the LOD lookup
    // is `roughness * w`.
    const float envActive = m_cfg.quality.envIBLEnabled ? 1.0f : 0.0f;
    const float maxLod    = static_cast<float>(pbr::kEnvRadianceMips - 1);
    b.atmosControl = math::vec4(a.worldRadiance, a.pulse,
                                 envActive,
                                 m_cfg.quality.envIBLEnabled ? maxLod : 0.0f);
    // Phase 3.7+ — `groundTint` rides in the trailing vec4 slot so
    // mesh.frag's `sampleAnalyticalSky` matches the host 3-tint blend
    // (was 2-tint before the meshfrag-atmosphere-3tint slice). The host
    // `pbr::Atmosphere` already carries `groundTint`; this just plumbs
    // it to the GPU.
    b.groundTint = math::vec4(a.groundTint, 0.0f);
    return b;
}

void Engine::updateSnapshots(const vk::FrameContext& fc) {
    // ── Phase 3 Snapshot ───────────────────────────────────────────
    // EDUCATIONAL: The snapshot pattern enforces one-way data flow. Host authority 
    // state (CPU) is captured into the current frame's dedicated GPU buffers.
    // This ensures that GPU commands, which execute asynchronously and may lag behind, 
    // always read exactly the data present when the frame was recorded, avoiding data races.
    const auto activeAtmosphere = pbr::applyWeatherToAtmosphere(m_currentAtmosphere, m_currentWeather);
    const auto packedAtmos = packAtmosphere(activeAtmosphere);
    m_atmosBuffers[fc.frameIndex]->write(&packedAtmos, sizeof(packedAtmos));

    if (!m_masterJointMatrices.empty()) {
        const VkDeviceSize bytes = m_masterJointMatrices.size() * sizeof(math::mat4);
        m_jointBuffers[fc.frameIndex]->write(m_masterJointMatrices.data(), bytes);
    }

    if (m_shadowPass) {
        m_shadowPass->assignShadowAtlasTiles(m_currentLights);
    }

    m_firstDirToSun = math::vec3(0.0f, 1.0f, 0.0f);
    m_firstDirColor = math::vec3(0.0f);
    for (const auto& s : m_currentLights.slots) {
        if (s.kind != pbr::LightKind::Directional) continue;
        const float lenSq = glm::dot(s.positionOrDirection, s.positionOrDirection);
        if (lenSq < 1e-8f) continue;
        m_firstDirToSun = -glm::normalize(s.positionOrDirection);
        m_firstDirColor = s.color * s.radiance;
        break;
    }

    std::array<int, pbr::kMaxLightSlots> slotAtlasIdx{};
    slotAtlasIdx.fill(-1);
    {
        std::uint32_t tile = 0;
        for (std::size_t s = 0; s < m_currentLights.slots.size() &&
                                 tile < pbr::kMaxShadowedLights; ++s) {
            const auto& d = m_currentLights.slots[s];
            if (!d.castsShadow) continue;
            const bool kindOk = (d.kind == pbr::LightKind::Directional)
                              || (d.kind == pbr::LightKind::Spot);
            if (!kindOk) continue;
            slotAtlasIdx[s] = static_cast<int>(tile++);
        }
    }

    const auto packedLights = m_currentLights.pack();
    pbr::LightsBlock lb{};
    std::uint32_t active = 0;
    for (const auto& g : packedLights) if (g.positionKind.w >= 0.0f) ++active;
    lb.activeCount = active;
    for (std::size_t i = 0; i < packedLights.size(); ++i) {
        lb.lights[i]          = packedLights[i];
        lb.lights[i].areaUp.w = (slotAtlasIdx[i] >= 0)
                                  ? static_cast<float>(slotAtlasIdx[i])
                                  : pbr::kInvalidShadowAtlasIndexF;
    }
    m_lightsBuffers[fc.frameIndex]->write(&lb, sizeof(lb));
}

std::optional<math::vec2>
Engine::projectToScreen(const math::vec3& worldPos) const noexcept {
    if (!m_viewOrchestrator->lastViewProjectionValid()) return std::nullopt;
    const math::vec4 clip = m_viewOrchestrator->lastViewProjection() * math::vec4(worldPos, 1.0f);
    // clip.w ≤ 0 means the point is behind (or at) the camera. Bail early
    // — the perspective divide would flip the sign and put the point in
    // a meaningless screen position.
    if (clip.w <= 1e-6f) return std::nullopt;
    const float invW = 1.0f / clip.w;
    const float ndcX = clip.x * invW;
    const float ndcY = clip.y * invW;
    // `perspectiveVk` already y-flipped the projection matrix so that +Y
    // world-up lands at NDC.y = +1 = top of screen. To convert to pixel
    // coords with origin at top-left:
    //   pixel.x = (ndc.x * 0.5 + 0.5) * width
    //   pixel.y = (0.5 - ndc.y * 0.5) * height   ← invert because our
    //                                              text origin is top-left
    const float w = static_cast<float>(m_currentFbExtent.width);
    const float h = static_cast<float>(m_currentFbExtent.height);
    return math::vec2((ndcX * 0.5f + 0.5f) * w,
                       (0.5f - ndcY * 0.5f) * h);
}

void Engine::setAtmosphere(const pbr::Atmosphere& a) {
    m_currentAtmosphere = a;
}

void Engine::setLights(const pbr::LightSourceRegistry& reg) {
    m_currentLights = reg;
}



void Engine::updateSkinning(const scene::SceneHandle& h, const std::vector<math::mat4>& joints) {
    if (joints.empty() || h.numJoints == 0) return;
    
    // Safety check
    if (h.jointOffset + joints.size() <= m_masterJointMatrices.size()) {
        std::memcpy(m_masterJointMatrices.data() + h.jointOffset, 
                    joints.data(), 
                    joints.size() * sizeof(math::mat4));
    }
}




void Engine::runFrame(const Camera& cam,
                       const std::function<void(Drawable&)>& cb) {
    // EDUCATIONAL: Prevent rendering on a minimized window (0x0 extent)
    // to save CPU cycles and avoid invalid Vulkan swapchain operations.
    const VkExtent2D extent = m_swap->extent();
    if (extent.width == 0 || extent.height == 0) {
        return; 
    }

    // EDUCATIONAL: Resize-driven HDR rebuild must happen outside the recording window.
    // Calling vkDeviceWaitIdle is illegal inside an active command buffer, so we resolve
    // any pending resizes before entering the frame execution loop.
    if (m_postPipeline) {
        m_postPipeline->recreateTargetsIfNeeded(extent);
    }

    // MGFX_FRAME_TRACE=1: per-phase CPU breakdown of the record callback for
    // frames over ~2 vsync periods (companion to FrameLoop's coarse trace).
    static const bool kTrace = std::getenv("MGFX_FRAME_TRACE") != nullptr;
    const auto traceNow = [] {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    m_loop->drawFrame([&](const vk::FrameContext& fc) {
        double tp[8] = {};
        if (kTrace) tp[0] = traceNow();
        m_drawQueue->resetPerFrame(fc.frameIndex);
        if (m_textPass) m_textPass->resetPerFrame(fc.frameIndex);
        m_currentFbExtent = fc.extent;
        m_elapsedTime += 1.0f / 60.0f; // Phase 3.9 — simple fixed timestep

        // EDUCATIONAL: Snapshot extraction prevents the orchestrator from being cluttered.
        // It provides a single synchronization point where host state is copied to GPU timelines.
        updateSnapshots(fc);
        if (kTrace) tp[1] = traceNow();


        // ── Phase 3.8: amortized IBL cube re-bake ───────────────────────
        // State preparation runs here. Command recording is now deferred to 
        // the RenderGraph below to ensure out-of-order command recording 
        // does not break RenderGraph modularity.
        const auto activeAtmosphere = pbr::applyWeatherToAtmosphere(m_currentAtmosphere, m_currentWeather);

        // Collect draw items. Nothing records to the command buffer yet;
        // Drawable::draw only populates m_items.
        Drawable drawable(*this, *m_drawQueue);
        cb(drawable);
        if (kTrace) tp[2] = traceNow();
        const FrameRenderPlan framePlan = buildFrameRenderPlan(m_drawQueue->items());

        m_drawQueue->takeItems(m_lastDrawableItems);
        m_lastRenderPlan = framePlan;

        m_renderGraph->reset();

        // EDUCATIONAL: Delegating global pre-pass registration to the orchestrator 
        // cleans up the main rendering loop and encapsulates cross-cutting concerns.
        if (kTrace) tp[3] = traceNow();
        m_orchestrator->recordGlobalPasses(fc, activeAtmosphere);
        if (kTrace) tp[4] = traceNow();

        m_scenePass->prepareFrame(fc.frameIndex, m_lastDrawableItems);
        if (kTrace) tp[5] = traceNow();

        bool useXR = m_ctx->hasXR() && m_ctx->xrSwapchain();
        std::vector<vk::XRSwapchain::ViewPose> xrViews;
        if (useXR) {
            m_ctx->xrSwapchain()->locateViews(xrViews);
        }
        uint32_t viewCount = useXR ? static_cast<uint32_t>(xrViews.size()) : 1;

        for (uint32_t eye = 0; eye < viewCount; ++eye) {
            
            // ── Pass 0: CPU → GPU view UBO upload ───────────────────────────
            m_viewOrchestrator->writeViewUBO(fc, cam, eye, useXR ? &xrViews[eye] : nullptr);

            uint32_t xrImageIndex = 0;
            VkImage targetImage = fc.swapchainImage;
            VkImageView targetImageView = fc.swapchainImageView;
            VkImage depthImage = fc.depthImage;
            VkExtent2D eyeExtent = fc.extent;
            if (useXR) {
                xrImageIndex = m_ctx->xrSwapchain()->acquireImage(eye);
                m_ctx->xrSwapchain()->waitImage(eye);
                targetImage = m_ctx->xrSwapchain()->image(eye, xrImageIndex);
                targetImageView = m_ctx->xrSwapchain()->imageView(eye, xrImageIndex);
                eyeExtent = m_ctx->xrSwapchain()->extent(eye);
            }



        // Phase 4: Modular per-eye render graph construction
        // EDUCATIONAL: De-coupling pass definition from execution enables
        // features like stereo-instanced rendering or multi-view without huge monolithic blocks.

        FrameOrchestrator::ViewContext viewCtx{};
        viewCtx.eyeIndex = eye;
        viewCtx.useXR = useXR;
        viewCtx.names = &m_orchestrator->getViewNames(eye, useXR);

        viewCtx.targetImage = targetImage;
        viewCtx.targetImageView = targetImageView;
        viewCtx.extent = eyeExtent;
        viewCtx.depthImage = depthImage;
        viewCtx.viewSet = m_viewOrchestrator->viewSet(fc.frameIndex, eye);
        viewCtx.cullingViewIndex = eye;

        // EDUCATIONAL: We extract the exact projection matrix already computed by ViewOrchestrator
        // to prevent redundant recalculation and ensure exact mathematical match for culling and rendering.
        viewCtx.viewProj = m_viewOrchestrator->lastViewProjection();
        viewCtx.view = m_viewOrchestrator->lastView();
        viewCtx.proj = m_viewOrchestrator->lastProjection();

        m_orchestrator->recordEyePasses(fc, viewCtx, m_lastRenderPlan);

        if (useXR) {
            m_ctx->xrSwapchain()->releaseImage(eye);
        }
        }

        if (kTrace) tp[6] = traceNow();
        m_renderGraph->compile();
        m_renderGraph->execute(fc.cmd);
        if (kTrace) {
            tp[7] = traceNow();
            const double total = tp[7] - tp[0];
            if (total > 33.0) {
                std::fprintf(stderr,
                    "[mgfx record-trace] total %.1fms: snapshots %.1f, collect %.1f, "
                    "plan %.1f, globalPasses %.1f, scenePrepare %.1f, eyePasses %.1f, "
                    "graphExec %.1f\n",
                    total, tp[1] - tp[0], tp[2] - tp[1], tp[3] - tp[2],
                    tp[4] - tp[3], tp[5] - tp[4], tp[6] - tp[5], tp[7] - tp[6]);
            }
        }
    });
}





void Engine::ensureRefractionRuntimeResources() {
    if (!m_ctx || !m_swap) {
        throw std::runtime_error(
            "Engine::ensureRefractionRuntimeResources: engine context is not initialized");
    }

    const VkExtent2D extent =
        (m_hdrExtent.width != 0 && m_hdrExtent.height != 0)
            ? m_hdrExtent
            : m_swap->extent();
    if (m_postPipeline) {
        m_postPipeline->recreateTargetsIfNeeded(extent);
    }

    if (!m_postPipeline->hdrPass()->refractionRuntimeResourcesAvailable()) {
        throw std::runtime_error(
            "Engine::ensureRefractionRuntimeResources: opaque-scene capture targets are not ready");
    }
}

// Phase 4.opt — quality-flags → PostProcessPushConstantBlock translation.
// Each gated feature gets its primary `*Strength` field zeroed when the
// flag is off so post.frag's `mix() / multiply` collapses to identity
// (bit-identical bypass). Tuning knobs (radius, mip-blur, FXAA thresholds)
// pass through whether or not the feature is enabled — they're inert
// under `*Strength = 0` and keeping them in the push block keeps the host
// code single-path. Pure function of `m_cfg`; safe to call every frame.

bool Engine::postDepthConsumersRequired() const {
    const auto& q = m_cfg.quality;
    return (q.ambientOcclusionEnabled && m_cfg.postProcess.aoStrength > 0.0f) ||
           (q.screenSpaceReflectionsEnabled && m_cfg.postProcess.ssrStrength > 0.0f) ||
           (q.volumetricLightingEnabled && m_cfg.postProcess.volumetricStrength > 0.0f) ||
           (q.depthOfFieldEnabled && m_cfg.postProcess.dofStrength > 0.0f) ||
           (q.screenSpaceGlobalIlluminationEnabled && m_cfg.postProcess.ssgiStrength > 0.0f) ||
           (q.scannerVisionEnabled && m_cfg.postProcess.scannerVisionThickness > 0.0f) ||
           (q.contactShadowsEnabled && m_cfg.postProcess.contactShadowsStrength > 0.0f) ||
           (q.causticsEnabled && m_cfg.postProcess.causticsStrength > 0.0f) ||
           (q.thermalVisionEnabled && m_cfg.postProcess.thermalVisionStrength > 0.0f) ||
           (q.stylizedOutlinesEnabled && m_cfg.postProcess.outlineStrength > 0.0f);
}

bool Engine::normalGBufferRequired() const {
    const auto& q = m_cfg.quality;
    return q.screenSpaceReflectionsEnabled ||
           q.screenSpaceGlobalIlluminationEnabled ||
           q.scannerVisionEnabled ||
           (q.ambientOcclusionEnabled &&
            q.ambientOcclusionMode == AmbientOcclusionMode::GTAO);
}

void Engine::refreshRefractionRuntimeState() {
    if (!m_cfg.quality.refractionEnabled) {
        return;
    }
    ensureRefractionRuntimeResources();
}

void Engine::refreshNormalGBufferMode() {
    if (!m_swap) {
        rewritePostGbufferDescriptors();
        return;
    }

    const VkExtent2D extent =
        (m_hdrExtent.width != 0 && m_hdrExtent.height != 0)
            ? m_hdrExtent
            : m_swap->extent();
    if (m_postPipeline) {
        m_postPipeline->recreateTargetsIfNeeded(extent);
    }
    rewritePostGbufferDescriptors();
}

void Engine::rewritePostGbufferDescriptors() {
    if (!m_ctx || !m_blackStubHDR || !m_postPipeline) return;

    auto dev = m_ctx->device().logical();
    const bool useRealNormal =
        normalGBufferRequired() &&
        !m_postPipeline->hdrPass()->normalTargets().empty() &&
        m_postPipeline->hdrPass()->normalTargets().front().view != VK_NULL_HANDLE;
    const bool useRealDepth = postDepthConsumersRequired() && m_swap->depthImageView() != VK_NULL_HANDLE;

    const std::uint32_t frameCount =
        std::min<std::uint32_t>(m_cfg.framesInFlight,
                                static_cast<std::uint32_t>(m_postPipeline->postProcessPass()->descriptorSets().size()));
    for (std::uint32_t i = 0; i < frameCount; ++i) {
        VkDescriptorImageInfo iiNormal{};
        if (useRealNormal && i < m_postPipeline->hdrPass()->normalTargets().size()) {
            iiNormal.sampler     = m_postPipeline->hdrPass()->normalSampler();
            iiNormal.imageView   = m_postPipeline->hdrPass()->normalTarget(i).view;
            iiNormal.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else {
            iiNormal = m_blackStubHDR->descriptorInfo();
        }
        
        VkDescriptorImageInfo iiDepth{};
        if (useRealDepth) {
            iiDepth.sampler     = m_blackStubHDR->sampler(); // Nearest sampler is fine, or we can use shadowPass sampler if we had it. blackStub is nearest.
            iiDepth.imageView   = m_swap->depthImageView();
            iiDepth.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else {
            iiDepth = m_blackStubHDR->descriptorInfo();
        }

        VkWriteDescriptorSet w[2]{};
        w[0].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet          = m_postPipeline->postProcessPass()->descriptorSets()[i];
        w[0].dstBinding      = pbr::kPostNormalBinding;
        w[0].descriptorCount = 1;
        w[0].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo      = &iiNormal;
        
        w[1].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet          = m_postPipeline->postProcessPass()->descriptorSets()[i];
        w[1].dstBinding      = pbr::kPostDepthBinding;
        w[1].descriptorCount = 1;
        w[1].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[1].pImageInfo      = &iiDepth;
        vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
    }
}
void Engine::setFont(std::span<const std::byte> ttfBytes, float pixelHeight, std::uint32_t atlasSize) {
    if (m_textPass) m_textPass->setFont(ttfBytes, pixelHeight, atlasSize);
}

void Engine::setFontFromFile(const char* path, float pixelHeight, std::uint32_t atlasSize) {
    if (m_textPass) m_textPass->setFontFromFile(path, pixelHeight, atlasSize);
}

bool Engine::hasFont() const noexcept {
    return m_textPass && m_textPass->hasFont();
}

float Engine::textLineHeight() const noexcept {
    return hasFont() ? m_textPass->font()->lineHeight() : 0.0f;
}

float Engine::textAscent() const noexcept {
    return hasFont() ? m_textPass->font()->ascent() : 0.0f;
}

float Engine::textWidth(std::string_view s) const noexcept {
    return hasFont() ? m_textPass->font()->measureWidth(s) : 0.0f;
}

void Engine::setWeather(const pbr::Weather& w) {
    m_currentWeather = w;
}

void Engine::enqueueAcquire(std::shared_ptr<vk::Image> image) {
    std::lock_guard<std::mutex> lock(m_acquireMutex);
    m_pendingAcquires.push_back(std::move(image));
}

std::vector<std::shared_ptr<vk::Image>> Engine::takePendingAcquires() {
    std::lock_guard<std::mutex> lock(m_acquireMutex);
    std::vector<std::shared_ptr<vk::Image>> result = std::move(m_pendingAcquires);
    m_pendingAcquires.clear();
    return result;
}

void Engine::enqueueAcquireBuffer(VkBuffer buffer, std::size_t size) {
    std::lock_guard<std::mutex> lock(m_acquireMutex);
    m_pendingBufferAcquires.push_back({buffer, size});
}

std::vector<Engine::BufferAcquire> Engine::takePendingBufferAcquires() {
    std::lock_guard<std::mutex> lock(m_acquireMutex);
    std::vector<BufferAcquire> result = std::move(m_pendingBufferAcquires);
    m_pendingBufferAcquires.clear();
    return result;
}

} // namespace mgfx

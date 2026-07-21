#include "PostProcessPipeline.h"
#include "mgfx/Engine.h"

namespace mgfx {

PostProcessPipeline::PostProcessPipeline(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, Engine* engine)
    : m_ctx(ctx), m_descAlloc(descAlloc), m_engine(engine)
{
    HDRPassConfig hcfg;
    hcfg.framesInFlight = m_engine->config().framesInFlight;
    hcfg.refractionEnabled = m_engine->config().quality.refractionEnabled;
    hcfg.normalGBufferRequired = m_engine->normalGBufferRequired();
    
    m_hdrPass = std::make_unique<HDRPass>(m_ctx, hcfg);
    m_taaPass = std::make_unique<TAAPass>(m_ctx);
    m_motionBlurPass = std::make_unique<MotionBlurPass>(m_ctx);

    BloomPassConfig bcfg;
    bcfg.framesInFlight = m_engine->config().framesInFlight;
    m_bloomPass = std::make_unique<BloomPass>(m_ctx, m_descAlloc, bcfg);

    m_postProcessPass = std::make_unique<PostProcessPass>(m_ctx, m_descAlloc, m_engine->config().framesInFlight, m_engine->swapchain().colorFormat(), m_engine->config().quality);


    m_autoExposurePass = std::make_unique<AutoExposurePass>(m_ctx, m_descAlloc, m_engine->config().framesInFlight);
}

PostProcessPipeline::~PostProcessPipeline() {
    destroyTargets();
}

void PostProcessPipeline::initialize(VkExtent2D currentExtent, const std::vector<vk::Buffer*>& viewBuffers,
                                     const std::vector<vk::Buffer*>& atmosphereBuffers) {
    m_hdrPass->initialize(currentExtent);
    m_taaPass->initialize(currentExtent);
    m_motionBlurPass->initialize(currentExtent);
    m_postProcessPass->prepare();
    m_postProcessPass->initDescriptors(viewBuffers, atmosphereBuffers);
    m_autoExposurePass->prepare();
    
    for (std::uint32_t i = 0; i < m_engine->config().framesInFlight; ++i) {
        m_postProcessPass->updateExposureDescriptor(i, m_autoExposurePass->getExposureBuffer(i));
    }
    if (m_bloomPass) {
        std::vector<VkImageView> hdrViews;
        for (std::uint32_t i = 0; i < m_engine->config().framesInFlight; ++i) {
            hdrViews.push_back(m_hdrPass->hdrTarget(i).view);
        }
        m_bloomPass->initialize(currentExtent, hdrViews, m_postProcessPass->descriptorSets());
    }
    
    refreshRuntimeState(currentExtent);
}

void PostProcessPipeline::destroyTargets() {
    if (m_hdrPass) m_hdrPass->destroy();
    if (m_taaPass) m_taaPass->destroy();
    if (m_motionBlurPass) m_motionBlurPass->destroy();
    if (m_bloomPass) m_bloomPass->destroy();
    if (m_autoExposurePass) m_autoExposurePass->cleanup();
    // m_postProcessPass handles destruction in its destructor
}

void PostProcessPipeline::recreateTargetsIfNeeded(VkExtent2D currentExtent) {
    const auto& cfg = m_engine->config();
    m_hdrPass->recreateTargetsIfNeeded(currentExtent, {cfg.postProcess.hdrFormat, cfg.framesInFlight, cfg.quality.refractionEnabled, cfg.quality.ambientOcclusionEnabled || cfg.quality.screenSpaceReflectionsEnabled || cfg.quality.antialiasingTAA || cfg.quality.motionBlurEnabled});
    m_taaPass->recreateTargetsIfNeeded(currentExtent);
    m_motionBlurPass->recreateTargetsIfNeeded(currentExtent);
    if (m_bloomPass) m_bloomPass->recreateTargetsIfNeeded(currentExtent, m_postProcessPass->descriptorSets());
}

void PostProcessPipeline::refreshRuntimeState(VkExtent2D currentExtent) {
    if (m_bloomPass) {
        std::vector<VkImageView> hdrViews;
        for (std::uint32_t i = 0; i < m_engine->config().framesInFlight; ++i) {
            hdrViews.push_back(m_hdrPass->hdrTarget(i).view);
        }
        m_bloomPass->refreshRuntimeState(hdrViews, currentExtent);
    }
    
    if (m_autoExposurePass) {
        for (std::uint32_t i = 0; i < m_engine->config().framesInFlight; ++i) {
            m_autoExposurePass->updateDescriptors(i, m_hdrPass->hdrTarget(i).view, m_hdrPass->hdrSampler());
        }
    }

    if (m_postProcessPass) {
        for (std::uint32_t i = 0; i < m_engine->config().framesInFlight; ++i) {
            VkImageView sourceView = m_hdrPass->hdrTarget(i).view;
            if (m_engine->config().quality.antialiasingTAA) sourceView = m_taaPass->resolvedTarget();
            if (m_engine->config().quality.motionBlurEnabled) sourceView = m_motionBlurPass->resolvedTarget();
            m_postProcessPass->updateHdrDescriptor(i,
                sourceView, m_hdrPass->hdrSampler()
            );
            
            VkImageView depthV = m_engine->swapchain().depthImageView();
            VkImageView normV = m_hdrPass->normalTarget(i).view;
            if (!normV) normV = m_engine->blackStubHDR()->view();
            
            m_postProcessPass->updateDepthAndNormalsDescriptor(i,
                depthV, m_hdrPass->depthSampler(),
                normV, m_hdrPass->normalSampler()
            );
        }
    }
}

pbr::PostProcessPushConstantBlock PostProcessPipeline::resolvePushConstants(std::uint32_t frameIndex) const {
    const auto& cfg = m_engine->config();
    pbr::PostProcessPushConstantBlock ppc;
    ppc.exposure = cfg.postProcess.exposure;
    ppc.curveId = static_cast<std::int32_t>(cfg.postProcess.tonemapCurve);
    ppc.bloomStrength = cfg.quality.bloomEnabled && m_bloomPass ? m_bloomPass->config().strength : 0.0f;
    ppc.vignetteStrength = cfg.quality.vignetteEnabled ? cfg.postProcess.vignetteStrength : 0.0f;
    ppc.vignetteInner = cfg.postProcess.vignetteInner;
    ppc.vignetteOuter = cfg.postProcess.vignetteOuter;
    ppc.aoStrength = cfg.quality.ambientOcclusionEnabled ? cfg.postProcess.aoStrength : 0.0f;
    ppc.aoRadius = cfg.postProcess.aoRadius;
    ppc.ssrStrength = cfg.quality.screenSpaceReflectionsEnabled ? cfg.postProcess.ssrStrength : 0.0f;
    ppc.ssrMaxRoughness = cfg.postProcess.ssrMaxRoughness;
    ppc.ssrThickness = cfg.postProcess.ssrThickness;
    ppc.ssrMaxStepsF = static_cast<float>(cfg.postProcess.ssrMaxSteps);
    ppc.ssrStepSize = cfg.postProcess.ssrStepSize;
    ppc.ssrFadeEdge = cfg.postProcess.ssrFadeEdge;
    ppc.ssrRoughBlur = cfg.postProcess.ssrRoughnessBlur;
    
    return ppc;
}


pbr::PostProcessSettingsUBO PostProcessPipeline::resolveSettingsUBO(std::uint32_t frameIndex) const {
    const auto& cfg = m_engine->config();
    pbr::PostProcessSettingsUBO ubo{};
    ubo.ssgiEnabled = cfg.quality.screenSpaceGlobalIlluminationEnabled ? 1 : 0;
    ubo.ssgiStrength = cfg.quality.screenSpaceGlobalIlluminationEnabled ? cfg.postProcess.ssgiStrength : 0.0f;
    ubo.ssgiRadius = cfg.postProcess.ssgiRadius;
    ubo.ssgiMaxSteps = static_cast<std::int32_t>(cfg.postProcess.ssgiMaxSteps);
    ubo.fxaaStrength = cfg.quality.antialiasingFXAA ? cfg.postProcess.fxaaStrength : 0.0f;
    ubo.fxaaEdgeThreshold = cfg.postProcess.fxaaEdgeThreshold;
    ubo.fxaaEdgeThresholdMin = cfg.postProcess.fxaaEdgeThresholdMin;
    ubo.fxaaSubpix = cfg.postProcess.fxaaSubpix;
    ubo.chromaticAberrationStrength = cfg.quality.chromaticAberrationEnabled ? cfg.postProcess.chromaticAberrationStrength : 0.0f;
    ubo.filmGrainStrength = cfg.quality.filmGrainEnabled ? cfg.postProcess.filmGrainStrength : 0.0f;
    ubo.time = m_engine->m_elapsedTime;
    ubo.lensFlareStrength = cfg.quality.lensFlaresEnabled ? cfg.postProcess.lensFlareStrength : 0.0f;
    ubo.lensFlareThreshold = cfg.postProcess.lensFlareThreshold;
    ubo.lensFlareGhosts = cfg.postProcess.lensFlareGhosts;
    ubo.lensFlareHaloWidth = cfg.postProcess.lensFlareHaloWidth;
    ubo.dofStrength = cfg.quality.depthOfFieldEnabled ? cfg.postProcess.dofStrength : 0.0f;
    ubo.dofFocusDistance = cfg.postProcess.dofFocusDistance;
    ubo.dofFocusRange = cfg.postProcess.dofFocusRange;
    ubo.dofBlurRadius = cfg.postProcess.dofBlurRadius;
    ubo.godRaysStrength = cfg.quality.godRaysEnabled ? cfg.postProcess.godRaysStrength : 0.0f;
    ubo.outlineStrength = cfg.quality.stylizedOutlinesEnabled ? cfg.postProcess.outlineStrength : 0.0f;
    ubo.outlineThickness = cfg.postProcess.outlineThickness;
    ubo.outlineDepthThreshold = cfg.postProcess.outlineDepthThreshold;
    ubo.outlineNormalThreshold = cfg.postProcess.outlineNormalThreshold;
    ubo.outlineColor = cfg.postProcess.outlineColor;
    ubo.retroCrtStrength = cfg.quality.retroCrtEnabled ? cfg.postProcess.retroCrtStrength : 0.0f;
    ubo.kuwaharaStrength = cfg.quality.kuwaharaFilterEnabled ? 1.0f : 0.0f;
    ubo.kuwaharaRadius = cfg.postProcess.kuwaharaRadius;
    
    // ABI Drift fix: pack color and strength into vec4
    float nvgStrength = cfg.quality.nightVisionEnabled ? cfg.postProcess.nightVisionStrength : 0.0f;
    ubo.nightVisionColorAndStrength = math::vec4(cfg.postProcess.nightVisionColor.x, cfg.postProcess.nightVisionColor.y, cfg.postProcess.nightVisionColor.z, nvgStrength);
    
    // Scanner Vision mapping
    ubo.scannerVisionThickness = cfg.postProcess.scannerVisionThickness;
    ubo.scannerVisionColor = cfg.postProcess.scannerVisionColor;
    
    // SSCS mapping
    ubo.contactShadowsStrength = cfg.quality.contactShadowsEnabled ? cfg.postProcess.contactShadowsStrength : 0.0f;
    ubo.contactShadowsRayLength = cfg.postProcess.contactShadowsRayLength;
    ubo.contactShadowsMaxSteps = cfg.postProcess.contactShadowsMaxSteps;
    ubo.contactShadowsThickness = cfg.postProcess.contactShadowsThickness;
    
    ubo.halationStrength = cfg.quality.cinematicHalationEnabled ? cfg.postProcess.halationStrength : 0.0f;
    ubo.halationThreshold = cfg.postProcess.halationThreshold;
    ubo.halationRadius = cfg.postProcess.halationRadius;
    
    // ASC CDL mapping
    ubo.colorGradingStrength = cfg.quality.colorGradingEnabled ? cfg.postProcess.colorGradingStrength : 0.0f;
    ubo.colorGradingSlope = cfg.postProcess.colorGradingSlope;
    ubo.colorGradingOffset = cfg.postProcess.colorGradingOffset;
    ubo.colorGradingPower = cfg.postProcess.colorGradingPower;
    ubo.colorGradingSaturation = cfg.postProcess.colorGradingSaturation;
    
    // Phase 19.0 — CAS Sharpening
    ubo.sharpenStrength      = cfg.quality.sharpeningEnabled ? cfg.postProcess.sharpenStrength : 0.0f;
    ubo.lensDropletsStrength = cfg.quality.lensDropletsEnabled ? cfg.postProcess.lensDropletsStrength : 0.0f;
    ubo.causticsStrength     = cfg.quality.causticsEnabled ? cfg.postProcess.causticsStrength : 0.0f;
    ubo.causticsScale        = cfg.postProcess.causticsScale;
    ubo.causticsSpeed        = cfg.postProcess.causticsSpeed;
    ubo._pad_caustics        = 0.0f;
    
    // Animate radius based on time. A pulse every 5 seconds, reaching 100 world units.
    ubo.scannerVisionRadius = cfg.quality.scannerVisionEnabled ? std::fmod(m_engine->m_elapsedTime * 20.0f, 100.0f) : 0.0f;
    
    // Phase 23.0 - Thermal Vision
    ubo.thermalVisionStrength = cfg.quality.thermalVisionEnabled ? cfg.postProcess.thermalVisionStrength : 0.0f;
    ubo.thermalVisionMinTemp  = cfg.postProcess.thermalVisionMinTemp;
    ubo.thermalVisionMaxTemp  = cfg.postProcess.thermalVisionMaxTemp;
    ubo._pad_thermal          = 0.0f;
    ubo.digitalGlitchStrength = cfg.quality.digitalGlitchEnabled ? cfg.postProcess.digitalGlitchStrength : 0.0f;
    ubo.vhsDistortionStrength = cfg.quality.vhsDistortionEnabled ? cfg.postProcess.vhsDistortionStrength : 0.0f;
    ubo.halftoneStrength      = cfg.quality.halftoneEnabled ? cfg.postProcess.halftoneStrength : 0.0f;
    ubo.halftoneScale         = cfg.postProcess.halftoneScale;
    
    // Phase 27.0 - 8-bit Pixelation / Posterization
    ubo.pixelationStrength    = cfg.quality.pixelationEnabled ? cfg.postProcess.pixelationStrength : 0.0f;
    ubo.pixelationDownscale   = cfg.postProcess.pixelationDownscale;
    ubo.posterizationSteps    = cfg.postProcess.posterizationSteps;
    ubo._pad_pixelation       = 0.0f;
    ubo.asciiArtStrength      = cfg.quality.asciiArtEnabled ? cfg.postProcess.asciiArtStrength : 0.0f;
    ubo.asciiArtCharSize      = cfg.postProcess.asciiArtCharSize;
    ubo.radialBlurStrength    = cfg.quality.radialBlurEnabled ? cfg.postProcess.radialBlurStrength : 0.0f;
    ubo.radialBlurSteps       = cfg.postProcess.radialBlurSteps;

    ubo.kaleidoscopeStrength  = cfg.quality.kaleidoscopeEnabled ? cfg.postProcess.kaleidoscopeStrength : 0.0f;
    ubo.kaleidoscopeSegments  = cfg.postProcess.kaleidoscopeSegments;
    ubo.crosshatchStrength    = cfg.quality.crosshatchEnabled ? cfg.postProcess.crosshatchStrength : 0.0f;
    ubo.crosshatchSpacing     = cfg.postProcess.crosshatchSpacing;
    
    // Phase 33.0
    ubo.heatHazeStrength      = cfg.quality.heatHazeEnabled ? cfg.postProcess.heatHazeStrength : 0.0f;
    ubo.heatHazeSpeed         = cfg.postProcess.heatHazeSpeed;
    ubo.heatHazeScale         = cfg.postProcess.heatHazeScale;
    ubo._pad_heathaze         = 0.0f;
    
    // Phase 34.0
    ubo.speedLinesStrength    = cfg.quality.speedLinesEnabled ? cfg.postProcess.speedLinesStrength : 0.0f;
    ubo.speedLinesColor       = cfg.postProcess.speedLinesColor;
    ubo.lensFrostStrength     = cfg.quality.lensFrostEnabled ? cfg.postProcess.lensFrostStrength : 0.0f;
    ubo.lensFrostUVScale      = cfg.postProcess.lensFrostUVScale;
    ubo.filmDamageStrength    = cfg.quality.filmDamageEnabled ? cfg.postProcess.filmDamageStrength : 0.0f;
    ubo._pad_speedlines2      = 0.0f;
    
    // Phase 37.0 — Hologram
    ubo.hologramStrength          = cfg.quality.hologramEnabled ? cfg.postProcess.hologramStrength : 0.0f;
    ubo.hologramScanlineDensity   = cfg.postProcess.hologramScanlineDensity;
    ubo.hologramScanlineSpeed     = cfg.postProcess.hologramScanlineSpeed;
    ubo.hologramFlicker           = cfg.postProcess.hologramFlicker;

    // Phase 38.0 - Color Blindness
    ubo.colorBlindnessType        = cfg.quality.colorBlindnessEnabled ? static_cast<std::int32_t>(cfg.postProcess.colorBlindnessType) : 0;
    ubo.colorBlindnessStrength    = cfg.quality.colorBlindnessEnabled ? cfg.postProcess.colorBlindnessStrength : 0.0f;
    ubo._pad_colorblind1          = 0.0f;
    ubo._pad_colorblind2          = 0.0f;

    // Phase 39.0 - Blueprint Stylization
    ubo.blueprintStrength         = cfg.quality.blueprintEnabled ? cfg.postProcess.blueprintStrength : 0.0f;
    ubo.blueprintGridScale        = cfg.postProcess.blueprintGridScale;
    ubo.ditheringStrength         = cfg.quality.ditheringEnabled ? cfg.postProcess.ditheringStrength : 0.0f;
    ubo.ditheringScale            = cfg.postProcess.ditheringScale;
    ubo._pad_dithering1           = 0.0f;
    ubo._pad_dithering2           = 0.0f;
    ubo._pad_dithering3           = 0.0f;

    // Phase 41.0
    ubo.selectiveColorTarget      = cfg.postProcess.selectiveColorTarget;
    ubo.selectiveColorStrength    = cfg.quality.selectiveColorEnabled ? cfg.postProcess.selectiveColorStrength : 0.0f;
    ubo.selectiveColorTolerance   = cfg.postProcess.selectiveColorTolerance;
    ubo.synthwaveStrength         = cfg.quality.synthwaveEnabled ? cfg.postProcess.synthwaveStrength : 0.0f;
    ubo.fisheyeStrength           = cfg.quality.fisheyeEnabled ? cfg.postProcess.fisheyeStrength : 0.0f;
    ubo.tvStaticStrength          = cfg.quality.tvStaticEnabled ? cfg.postProcess.tvStaticStrength : 0.0f;
    ubo.tiltShiftStrength         = cfg.quality.tiltShiftEnabled ? cfg.postProcess.tiltShiftStrength : 0.0f;
    ubo.tiltShiftFocusLine        = cfg.postProcess.tiltShiftFocusLine;
    ubo.tiltShiftFocusWidth       = cfg.postProcess.tiltShiftFocusWidth;
    ubo.blueprintBackgroundColor  = cfg.postProcess.blueprintBackgroundColor;
    ubo.blueprintLineColor        = cfg.postProcess.blueprintLineColor;
    
    // Phase 46.0
    ubo.stainedGlassStrength      = cfg.quality.stainedGlassEnabled ? cfg.postProcess.stainedGlassStrength : 0.0f;
    ubo.stainedGlassCellSize      = cfg.postProcess.stainedGlassCellSize;
    ubo.stainedGlassEdgeThickness = cfg.postProcess.stainedGlassEdgeThickness;
    
    // Phase 47.0
    ubo.matrixRainStrength        = cfg.quality.matrixRainEnabled ? cfg.postProcess.matrixRainStrength : 0.0f;
    ubo.matrixRainSpeed           = cfg.postProcess.matrixRainSpeed;
    ubo.matrixRainDensity         = cfg.postProcess.matrixRainDensity;

    ubo.pointillismStrength       = cfg.quality.pointillismEnabled ? cfg.postProcess.pointillismStrength : 0.0f;
    ubo.pointillismScale          = cfg.postProcess.pointillismScale;
    ubo.pointillismJitter         = cfg.postProcess.pointillismJitter;
    ubo._pad_pointillism          = 0.0f;
    
    // Phase 49.0
    ubo.gameboyStrength           = cfg.quality.gameboyEnabled ? cfg.postProcess.gameboyStrength : 0.0f;
    ubo.celShadingStrength        = cfg.quality.celShadingEnabled ? cfg.postProcess.celShadingStrength : 0.0f;
    ubo.celShadingLevels          = cfg.postProcess.celShadingLevels;
    ubo.watercolorStrength        = cfg.quality.watercolorEnabled ? cfg.postProcess.watercolorStrength : 0.0f;
    ubo.watercolorEdgeBleed       = cfg.postProcess.watercolorEdgeBleed;
    ubo.popArtStrength            = cfg.quality.popArtEnabled ? cfg.postProcess.popArtStrength : 0.0f;
    ubo.pencilSketchStrength      = cfg.quality.pencilSketchEnabled ? cfg.postProcess.pencilSketchStrength : 0.0f;
    ubo.pencilSketchResolution    = cfg.postProcess.pencilSketchResolution;

    // Phase 54.0 — Screen Space Cinematic Film Burn Effect
    ubo.filmBurnStrength          = cfg.quality.filmBurnEnabled ? cfg.postProcess.filmBurnStrength : 0.0f;
    ubo.filmBurnSpeed             = cfg.postProcess.filmBurnSpeed;

    // Phase 55.0 — Screen Space Swirl Distortion Effect
    ubo.swirlStrength             = cfg.quality.swirlEnabled ? cfg.postProcess.swirlStrength : 0.0f;
    ubo.swirlRadius               = cfg.postProcess.swirlRadius;
    ubo.swirlAngle                = cfg.postProcess.swirlAngle;

    // Phase 56.0 — Screen Space Color Invert Effect
    ubo.colorInvertStrength       = cfg.quality.colorInvertEnabled ? cfg.postProcess.colorInvertStrength : 0.0f;
    // Vignette flows through the post push constants (Phase 3.4); the UBO
    // never carried it in post.frag's settings block.

    // Phase 58.0 — Screen Space Duotone Effect
    ubo.duotoneStrength           = cfg.quality.duotoneEnabled ? cfg.postProcess.duotoneStrength : 0.0f;
    ubo.duotoneColorHigh          = cfg.postProcess.duotoneColorHigh;
    ubo.duotoneColorLow           = cfg.postProcess.duotoneColorLow;

    // Phase 59.0 — Screen Space Emboss Stylization Effect
    ubo.embossStrength            = cfg.quality.embossEnabled ? cfg.postProcess.embossStrength : 0.0f;
    
    // Phase 60.0 — Screen Space Sobel Edge Detection
    ubo.sobelStrength             = cfg.quality.sobelEnabled ? cfg.postProcess.sobelStrength : 0.0f;
    ubo.ortonStrength             = cfg.quality.ortonEnabled ? cfg.postProcess.ortonStrength : 0.0f;
    ubo.bleachBypassStrength      = cfg.quality.bleachBypassEnabled ? cfg.postProcess.bleachBypassStrength : 0.0f;
    ubo.phosphorMaskStrength      = cfg.quality.phosphorMaskEnabled ? cfg.postProcess.phosphorMaskStrength : 0.0f;
    ubo.phosphorMaskScale         = cfg.postProcess.phosphorMaskScale;
    ubo._pad_phosphor             = 0.0f;

    ubo.infraredStrength          = cfg.quality.infraredEnabled ? cfg.postProcess.infraredStrength : 0.0f;
    ubo.technicolorStrength       = cfg.quality.technicolorEnabled ? cfg.postProcess.technicolorStrength : 0.0f;
    ubo._pad_infrared2            = 0.0f;
    ubo._pad_infrared3            = 0.0f;

    ubo._pad_popart3              = 0.0f;
    ubo._pad_gameboy1             = 0.0f;
    ubo._pad_gameboy2             = 0.0f;
    ubo._pad_gameboy3             = 0.0f;
    ubo.drunkVisionStrength       = cfg.quality.drunkVisionEnabled ? cfg.postProcess.drunkVisionStrength : 0.0f;
    ubo.drunkVisionSpeed          = cfg.postProcess.drunkVisionSpeed;
    ubo._pad_drunk1               = 0.0f;
    ubo._pad_drunk2               = 0.0f;

    ubo.drosteStrength            = cfg.quality.drosteEnabled ? cfg.postProcess.drosteStrength : 0.0f;
    ubo.drosteZoom                = cfg.postProcess.drosteZoom;
    ubo.drosteFrequency           = cfg.postProcess.drosteFrequency;
    ubo._pad_droste               = 0.0f;
    
    ubo.pixelSortStrength         = cfg.quality.pixelSortEnabled ? cfg.postProcess.pixelSortStrength : 0.0f;
    ubo.pixelSortThreshold        = cfg.postProcess.pixelSortThreshold;
    ubo._pad_pixelsort1           = 0.0f;
    ubo._pad_pixelsort2           = 0.0f;
    
    ubo.sepiaStrength             = cfg.quality.sepiaEnabled ? cfg.postProcess.sepiaStrength : 0.0f;
    ubo.solarizeStrength          = cfg.quality.solarizeEnabled ? cfg.postProcess.solarizeStrength : 0.0f;
    ubo.solarizeThreshold         = cfg.postProcess.solarizeThreshold;
    ubo.underwaterStrength        = cfg.quality.underwaterEnabled ? cfg.postProcess.underwaterStrength : 0.0f;
    ubo.underwaterSpeed           = cfg.postProcess.underwaterSpeed;
    ubo.underwaterScale           = cfg.postProcess.underwaterScale;
    ubo._pad_underwater1          = 0.0f;
    ubo._pad_underwater2          = 0.0f;
    
    // Phase 72.0
    ubo.cctvStrength              = cfg.quality.cctvEnabled ? cfg.postProcess.cctvStrength : 0.0f;
    ubo.cctvScanlineDensity       = cfg.postProcess.cctvScanlineDensity;
    ubo._pad_cctv1                = 0.0f;
    ubo._pad_cctv2                = 0.0f;
    
    // Phase 73.0
    ubo.blackHoleStrength         = cfg.quality.blackHoleEnabled ? cfg.postProcess.blackHoleStrength : 0.0f;
    ubo.blackHoleMass             = cfg.postProcess.blackHoleMass;
    ubo.blackHolePosition         = cfg.postProcess.blackHolePosition;
    
    return ubo;
}

void PostProcessPipeline::registerPasses(vk::RenderGraph& graph, const vk::FrameContext& fc, const FrameOrchestrator::ViewNames& names, bool writeNormalGBuffer, bool postNeedsDepth, VkImageView targetImageView, VkExtent2D targetExtent) {
    // Register the transient post-process targets before any pass references
    // them: RenderGraph resolves resource names eagerly in .read()/.write(),
    // so an unregistered name throws (this is what left the TAA/motion-blur
    // targets unwired on the ultra tier). Only register the ones that will
    // actually be produced this frame, matching the enable guards below. Their
    // images are stable after recreateTargetsIfNeeded(), which runs earlier in
    // the frame (Engine::renderFrame → PostProcessPipeline::recreateTargetsIfNeeded).
    const vk::ResourceState kInitialUndefined{VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_COLOR_BIT};
    if (m_engine->config().quality.antialiasingTAA) {
        graph.registerImage(names.nameTAATarget, m_taaPass->resolvedImage(), VK_IMAGE_ASPECT_COLOR_BIT, kInitialUndefined);
    }
    if (m_engine->config().quality.motionBlurEnabled) {
        graph.registerImage(names.nameMotionBlurTarget, m_motionBlurPass->resolvedImage(), VK_IMAGE_ASPECT_COLOR_BIT, kInitialUndefined);
    }

    if (m_engine->config().quality.antialiasingTAA) {
        graph.addPass(names.nameTAA)
            .read(names.nameHDRTarget, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .read(names.nameVelocity, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .read(names.nameDepth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
            .write(names.nameTAATarget, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .execute([this, &fc](VkCommandBuffer cmd) {
                m_taaPass->execute(cmd, fc.frameIndex, m_hdrPass->hdrTarget(fc.frameIndex).view, m_hdrPass->velocityTarget(fc.frameIndex).view, fc.depthImageView);
            }).build();
    }

    if (m_engine->config().quality.motionBlurEnabled) {
        VkImageView sourceView = m_engine->config().quality.antialiasingTAA ? m_taaPass->resolvedTarget() : m_hdrPass->hdrTarget(fc.frameIndex).view;
        graph.addPass(names.nameMotionBlur)
            .read(m_engine->config().quality.antialiasingTAA ? names.nameTAATarget : names.nameHDRTarget, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .read(names.nameVelocity, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .write(names.nameMotionBlurTarget, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .execute([this, &fc, sourceView](VkCommandBuffer cmd) {
                m_motionBlurPass->execute(cmd, sourceView, m_hdrPass->velocityTarget(fc.frameIndex).view, m_engine->config().postProcess.motionBlurStrength);
            }).build();
    }

    if (m_bloomPass && m_engine->config().quality.bloomEnabled) {
        VkImageView sourceView = m_hdrPass->hdrTarget(fc.frameIndex).view;
        const std::string* sourceName = &names.nameHDRTarget;
        if (m_engine->config().quality.antialiasingTAA) { sourceView = m_taaPass->resolvedTarget(); sourceName = &names.nameTAATarget; }
        if (m_engine->config().quality.motionBlurEnabled) { sourceView = m_motionBlurPass->resolvedTarget(); sourceName = &names.nameMotionBlurTarget; }
        
        graph.addPass(names.nameBloom)
            .read(*sourceName, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .execute([this, &fc, sourceView](VkCommandBuffer cmd) {
                m_bloomPass->render(cmd, fc.frameIndex, m_hdrPass->hdrTarget(fc.frameIndex).image, sourceView);
            }).build();
    }

    if (m_autoExposurePass && m_engine->config().postProcess.autoExposureEnabled) {
        graph.addPass(names.nameAutoExposure)
            .read(names.nameHDRTarget, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
            .execute([this, &fc](VkCommandBuffer cmd) {
                m_autoExposurePass->execute(cmd, fc.frameIndex, static_cast<float>(fc.deltaSeconds), m_hdrPass->extent(), m_engine->config().postProcess.autoExposureEnabled, m_engine->config().postProcess.autoExposureMinLogLum, m_engine->config().postProcess.autoExposureMaxLogLum);
            }).build();
    }

    // EDUCATIONAL: The final PostProcess pass reads the HDR target (and optionally Normal/Depth buffers)
    // and writes to the final target (swapchain or XR view image). By dynamically adding .read()
    // dependencies only when needed, we minimize unnecessary barriers and pipeline stalls.
    const std::string* postSourceName = &names.nameHDRTarget;
    if (m_engine->config().quality.antialiasingTAA) postSourceName = &names.nameTAATarget;
    if (m_engine->config().quality.motionBlurEnabled) postSourceName = &names.nameMotionBlurTarget;

    auto postPass = graph.addPass(names.namePostProcess)
        .read(*postSourceName, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
        .write(names.nameTarget, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    
    if (writeNormalGBuffer) {
        postPass.read(names.nameNormal, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    }
    // Depth is always read now: post.frag composites the analytical sky
    // onto far-depth texels every frame (kPostAtmosphereBinding), on top of
    // the optional AO/SSR/fog/DoF consumers `postNeedsDepth` used to gate.
    // This also keeps the depth image in the layout the descriptor declares
    // — the conditional read left it in DEPTH_ATTACHMENT_OPTIMAL while the
    // post set still referenced it (per-frame validation error).
    (void)postNeedsDepth;
    postPass.read(names.nameDepth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);

    postPass.execute([this, &fc, targetImageView, targetExtent](VkCommandBuffer cmd) {
        m_postProcessPass->setPushConstants(resolvePushConstants(fc.frameIndex));
        m_postProcessPass->setSettings(resolveSettingsUBO(fc.frameIndex));
        m_postProcessPass->executeView(fc, targetImageView, targetExtent);
    }).build();
}

bool PostProcessPipeline::refractionRuntimeResourcesAvailable() const {
    return m_hdrPass->refractionRuntimeResourcesAvailable();
}

void PostProcessPipeline::validate(std::vector<std::string>& failures) const {
    const auto& q = m_engine->config().quality;
    const bool bloomEnabled = q.bloomEnabled;
    const bool refractionEnabled = q.refractionEnabled;
    const bool normalGBufferRequired = m_engine->normalGBufferRequired();
    const std::uint32_t framesInFlight = m_engine->config().framesInFlight;
    auto requireFrameSize = [&](std::size_t got, const char* name) {
        if (got != framesInFlight) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%s sized to %zu, expected framesInFlight (%u)", name, got, framesInFlight);
            failures.emplace_back(buf);
        }
    };

    if (m_hdrPass) {
        requireFrameSize(m_hdrPass->hdrTargets().size(), "m_hdrTargets");
        if (!m_hdrPass->hdrTargets().empty() && m_hdrPass->hdrTargets().front().view == VK_NULL_HANDLE) {
            failures.push_back("HDR target view missing");
        }
    }
    
    if (m_postProcessPass) {
        requireFrameSize(m_postProcessPass->descriptorSets().size(), "m_postSets");
        m_postProcessPass->validate(failures);
    }
    
    if (bloomEnabled && m_bloomPass == nullptr) {
        failures.push_back("bloomPass missing");
    }
    if (refractionEnabled) {
        if (m_hdrPass->opaqueSceneTargets().empty() || m_hdrPass->opaqueSceneTargets().front().image == VK_NULL_HANDLE) {
            failures.push_back("quality.refractionEnabled but opaque-scene capture image missing");
        }
        requireFrameSize(m_hdrPass->opaqueSceneTargets().size(), "m_opaqueSceneTargets");
    }
    if (normalGBufferRequired) {
        if (m_hdrPass->normalTargets().empty() || 
            m_hdrPass->normalTargets().front().image == VK_NULL_HANDLE || 
            m_hdrPass->normalTargets().front().view == VK_NULL_HANDLE) {
            failures.push_back("post normal consumers enabled but normal G-buffer target missing");
        }
        requireFrameSize(m_hdrPass->normalTargets().size(), "m_normalTargets");
    }
}

} // namespace mgfx

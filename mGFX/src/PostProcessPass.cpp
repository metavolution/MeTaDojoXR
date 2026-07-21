// src/PostProcessPass.cpp
#include "PostProcessPass.h"

namespace mgfx {

PostProcessPass::PostProcessPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, std::uint32_t framesInFlight, VkFormat colorFormat, const RenderQuality& quality)
    : m_ctx(ctx), m_descAlloc(descAlloc), m_framesInFlight(framesInFlight), m_colorFormat(colorFormat), m_quality(quality) {
}


PostProcessPass::~PostProcessPass() {
    cleanup();
}

void PostProcessPass::setSettings(const pbr::PostProcessSettingsUBO& settings) { m_settings = settings; }
namespace {

struct PostSpecData {
    VkBool32 ssgiEnabled;
    VkBool32 fxaaEnabled;
    VkBool32 chromaticAberrationEnabled;
    VkBool32 filmGrainEnabled;
    VkBool32 lensFlaresEnabled;
    VkBool32 depthOfFieldEnabled;
    VkBool32 godRaysEnabled;
    VkBool32 stylizedOutlinesEnabled;
    VkBool32 retroCrtEnabled;
    VkBool32 kuwaharaFilterEnabled;
    VkBool32 nightVisionEnabled;
    VkBool32 contactShadowsEnabled;
    VkBool32 cinematicHalationEnabled;
    VkBool32 colorGradingEnabled;
    VkBool32 scannerVisionEnabled;
    VkBool32 thermalVisionEnabled;
    VkBool32 digitalGlitchEnabled;
    VkBool32 vhsDistortionEnabled;
    VkBool32 halftoneEnabled;
    VkBool32 pixelationEnabled;
    VkBool32 asciiArtEnabled;
    VkBool32 radialBlurEnabled;
    VkBool32 kaleidoscopeEnabled;
    VkBool32 crosshatchEnabled;
    VkBool32 heatHazeEnabled;
    VkBool32 speedLinesEnabled;
    VkBool32 lensFrostEnabled;
    VkBool32 filmDamageEnabled;
    VkBool32 hologramEnabled;
    VkBool32 colorBlindnessEnabled;
    VkBool32 blueprintEnabled;
    VkBool32 ditheringEnabled;
    VkBool32 selectiveColorEnabled;
    VkBool32 synthwaveEnabled;
    VkBool32 fisheyeEnabled;
    VkBool32 tvStaticEnabled;
    VkBool32 tiltShiftEnabled;
    VkBool32 stainedGlassEnabled;
    VkBool32 matrixRainEnabled;
    VkBool32 pointillismEnabled;
    VkBool32 gameboyEnabled;
    VkBool32 celShadingEnabled;
    VkBool32 watercolorEnabled;
    VkBool32 popArtEnabled;
    VkBool32 pencilSketchEnabled;
    VkBool32 filmBurnEnabled;
    VkBool32 swirlEnabled;
    VkBool32 colorInvertEnabled;
    VkBool32 duotoneEnabled;
    VkBool32 embossEnabled;
    VkBool32 sobelEnabled;
    VkBool32 ortonEnabled;
    VkBool32 bleachBypassEnabled;
    VkBool32 phosphorMaskEnabled;
    VkBool32 infraredEnabled;
    VkBool32 technicolorEnabled;
    VkBool32 drunkVisionEnabled;
    VkBool32 drosteEnabled;
    VkBool32 pixelSortEnabled;
    VkBool32 sepiaEnabled;
    VkBool32 solarizeEnabled;
    VkBool32 underwaterEnabled;
    VkBool32 cctvEnabled;
    VkBool32 blackHoleEnabled;
};

} // namespace

void PostProcessPass::prepare() {

    auto dev = m_ctx->device().logical();

    m_postSetLayout = vk::DescriptorSetLayoutBuilder()
        .addBinding(pbr::kPostHdrBinding,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kPostBloomBinding,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kPostDepthBinding,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kPostNormalBinding,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kPostViewBinding,
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kPostExposureBinding,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kPostSettingsBinding,
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(pbr::kPostAtmosphereBinding,
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .build(dev);

    static PostSpecData specData{};
    specData.ssgiEnabled = m_quality.screenSpaceGlobalIlluminationEnabled;
    specData.fxaaEnabled = m_quality.antialiasingFXAA;
    specData.chromaticAberrationEnabled = m_quality.chromaticAberrationEnabled;
    specData.filmGrainEnabled = m_quality.filmGrainEnabled;
    specData.lensFlaresEnabled = m_quality.lensFlaresEnabled;
    specData.depthOfFieldEnabled = m_quality.depthOfFieldEnabled;
    specData.godRaysEnabled = m_quality.godRaysEnabled;
    specData.stylizedOutlinesEnabled = m_quality.stylizedOutlinesEnabled;
    specData.retroCrtEnabled = m_quality.retroCrtEnabled;
    specData.kuwaharaFilterEnabled = m_quality.kuwaharaFilterEnabled;
    specData.nightVisionEnabled = m_quality.nightVisionEnabled;
    specData.contactShadowsEnabled = m_quality.contactShadowsEnabled;
    specData.cinematicHalationEnabled = m_quality.cinematicHalationEnabled;
    specData.colorGradingEnabled = m_quality.colorGradingEnabled;
    specData.scannerVisionEnabled = m_quality.scannerVisionEnabled;
    specData.thermalVisionEnabled = m_quality.thermalVisionEnabled;
    specData.digitalGlitchEnabled = m_quality.digitalGlitchEnabled;
    specData.vhsDistortionEnabled = m_quality.vhsDistortionEnabled;
    specData.halftoneEnabled = m_quality.halftoneEnabled;
    specData.pixelationEnabled = m_quality.pixelationEnabled;
    specData.asciiArtEnabled = m_quality.asciiArtEnabled;
    specData.radialBlurEnabled = m_quality.radialBlurEnabled;
    specData.kaleidoscopeEnabled = m_quality.kaleidoscopeEnabled;
    specData.crosshatchEnabled = m_quality.crosshatchEnabled;
    specData.heatHazeEnabled = m_quality.heatHazeEnabled;
    specData.speedLinesEnabled = m_quality.speedLinesEnabled;
    specData.lensFrostEnabled = m_quality.lensFrostEnabled;
    specData.filmDamageEnabled = m_quality.filmDamageEnabled;
    specData.hologramEnabled = m_quality.hologramEnabled;
    specData.colorBlindnessEnabled = m_quality.colorBlindnessEnabled;
    specData.blueprintEnabled = m_quality.blueprintEnabled;
    specData.ditheringEnabled = m_quality.ditheringEnabled;
    specData.selectiveColorEnabled = m_quality.selectiveColorEnabled;
    specData.synthwaveEnabled = m_quality.synthwaveEnabled;
    specData.fisheyeEnabled = m_quality.fisheyeEnabled;
    specData.tvStaticEnabled = m_quality.tvStaticEnabled;
    specData.tiltShiftEnabled = m_quality.tiltShiftEnabled;
    specData.stainedGlassEnabled = m_quality.stainedGlassEnabled;
    specData.matrixRainEnabled = m_quality.matrixRainEnabled;
    specData.pointillismEnabled = m_quality.pointillismEnabled;
    specData.gameboyEnabled = m_quality.gameboyEnabled;
    specData.celShadingEnabled = m_quality.celShadingEnabled;
    specData.watercolorEnabled = m_quality.watercolorEnabled;
    specData.popArtEnabled = m_quality.popArtEnabled;
    specData.pencilSketchEnabled = m_quality.pencilSketchEnabled;
    specData.filmBurnEnabled = m_quality.filmBurnEnabled;
    specData.swirlEnabled = m_quality.swirlEnabled;
    specData.colorInvertEnabled = m_quality.colorInvertEnabled;
    specData.duotoneEnabled = m_quality.duotoneEnabled;
    specData.embossEnabled = m_quality.embossEnabled;
    specData.sobelEnabled = m_quality.sobelEnabled;
    specData.ortonEnabled = m_quality.ortonEnabled;
    specData.bleachBypassEnabled = m_quality.bleachBypassEnabled;
    specData.phosphorMaskEnabled = m_quality.phosphorMaskEnabled;
    specData.infraredEnabled = m_quality.infraredEnabled;
    specData.technicolorEnabled = m_quality.technicolorEnabled;
    specData.drunkVisionEnabled = m_quality.drunkVisionEnabled;
    specData.drosteEnabled = m_quality.drosteEnabled;
    specData.pixelSortEnabled = m_quality.pixelSortEnabled;
    specData.sepiaEnabled = m_quality.sepiaEnabled;
    specData.solarizeEnabled = m_quality.solarizeEnabled;
    specData.underwaterEnabled = m_quality.underwaterEnabled;
    specData.cctvEnabled = m_quality.cctvEnabled;
    specData.blackHoleEnabled = m_quality.blackHoleEnabled;

    static std::vector<VkSpecializationMapEntry> specEntries;
    if (specEntries.empty()) {
        specEntries.push_back({ 0, offsetof(PostSpecData, ssgiEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 1, offsetof(PostSpecData, fxaaEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 2, offsetof(PostSpecData, chromaticAberrationEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 3, offsetof(PostSpecData, filmGrainEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 4, offsetof(PostSpecData, lensFlaresEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 5, offsetof(PostSpecData, depthOfFieldEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 6, offsetof(PostSpecData, godRaysEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 7, offsetof(PostSpecData, stylizedOutlinesEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 8, offsetof(PostSpecData, retroCrtEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 9, offsetof(PostSpecData, kuwaharaFilterEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 10, offsetof(PostSpecData, nightVisionEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 11, offsetof(PostSpecData, contactShadowsEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 12, offsetof(PostSpecData, cinematicHalationEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 13, offsetof(PostSpecData, colorGradingEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 14, offsetof(PostSpecData, scannerVisionEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 15, offsetof(PostSpecData, thermalVisionEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 16, offsetof(PostSpecData, digitalGlitchEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 17, offsetof(PostSpecData, vhsDistortionEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 18, offsetof(PostSpecData, halftoneEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 19, offsetof(PostSpecData, pixelationEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 20, offsetof(PostSpecData, asciiArtEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 21, offsetof(PostSpecData, radialBlurEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 22, offsetof(PostSpecData, kaleidoscopeEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 23, offsetof(PostSpecData, crosshatchEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 24, offsetof(PostSpecData, heatHazeEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 25, offsetof(PostSpecData, speedLinesEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 26, offsetof(PostSpecData, lensFrostEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 27, offsetof(PostSpecData, filmDamageEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 28, offsetof(PostSpecData, hologramEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 29, offsetof(PostSpecData, colorBlindnessEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 30, offsetof(PostSpecData, blueprintEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 31, offsetof(PostSpecData, ditheringEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 32, offsetof(PostSpecData, selectiveColorEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 33, offsetof(PostSpecData, synthwaveEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 34, offsetof(PostSpecData, fisheyeEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 35, offsetof(PostSpecData, tvStaticEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 36, offsetof(PostSpecData, tiltShiftEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 37, offsetof(PostSpecData, stainedGlassEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 38, offsetof(PostSpecData, matrixRainEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 39, offsetof(PostSpecData, pointillismEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 40, offsetof(PostSpecData, gameboyEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 41, offsetof(PostSpecData, celShadingEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 42, offsetof(PostSpecData, watercolorEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 43, offsetof(PostSpecData, popArtEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 44, offsetof(PostSpecData, pencilSketchEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 45, offsetof(PostSpecData, filmBurnEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 46, offsetof(PostSpecData, swirlEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 47, offsetof(PostSpecData, colorInvertEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 48, offsetof(PostSpecData, duotoneEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 49, offsetof(PostSpecData, embossEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 50, offsetof(PostSpecData, sobelEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 51, offsetof(PostSpecData, ortonEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 52, offsetof(PostSpecData, bleachBypassEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 53, offsetof(PostSpecData, phosphorMaskEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 54, offsetof(PostSpecData, infraredEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 55, offsetof(PostSpecData, technicolorEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 56, offsetof(PostSpecData, drunkVisionEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 57, offsetof(PostSpecData, drosteEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 58, offsetof(PostSpecData, pixelSortEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 59, offsetof(PostSpecData, sepiaEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 60, offsetof(PostSpecData, solarizeEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 61, offsetof(PostSpecData, underwaterEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 62, offsetof(PostSpecData, cctvEnabled), sizeof(VkBool32) });
        specEntries.push_back({ 63, offsetof(PostSpecData, blackHoleEnabled), sizeof(VkBool32) });
    }

    VkSpecializationInfo specInfo{};
    specInfo.mapEntryCount = static_cast<std::uint32_t>(specEntries.size());
    specInfo.pMapEntries = specEntries.data();
    specInfo.dataSize = sizeof(specData);
    specInfo.pData = &specData;

    vk::Pipeline::CreateInfo pci{};

    pci.vertexShaderPath   = "shaders/post.vert.spv";
    pci.fragmentShaderPath = "shaders/post.frag.spv";
    pci.colorFormat        = m_colorFormat;
    pci.depthFormat        = VK_FORMAT_UNDEFINED;
    pci.depthTest          = false;
    pci.cullMode           = VK_CULL_MODE_NONE;
    pci.frontFace          = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pci.vertexInput        = vk::noVertexInput();
    pci.pushConstantSize   = sizeof(pbr::PostProcessPushConstantBlock);
    pci.pushConstantStages = VK_SHADER_STAGE_FRAGMENT_BIT;
    pci.setLayouts         = { m_postSetLayout };
    pci.fragmentSpecializationInfo = &specInfo;
    m_postPipeline = std::make_unique<vk::Pipeline>(*m_ctx, pci);

    m_settingsBuffers.resize(m_framesInFlight);
    for (std::uint32_t i = 0; i < m_framesInFlight; ++i) {
        m_settingsBuffers[i] = std::make_unique<vk::Buffer>(
            *m_ctx, sizeof(pbr::PostProcessSettingsUBO),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            vk::BufferLocation::HostVisible
        );
    }

}

void PostProcessPass::cleanup() {
    if (m_postSetLayout) {
        vkDestroyDescriptorSetLayout(m_ctx->device().logical(), m_postSetLayout, nullptr);
        m_postSetLayout = VK_NULL_HANDLE;
    }
    m_postPipeline.reset();
}

void PostProcessPass::initDescriptors(const std::vector<vk::Buffer*>& viewBuffers,
                                      const std::vector<vk::Buffer*>& atmosphereBuffers) {
    m_postSets.resize(m_framesInFlight);
    for (std::uint32_t i = 0; i < m_framesInFlight; ++i) {
        m_postSets[i] = m_descAlloc->allocate(m_postSetLayout);
        VkDescriptorBufferInfo bIView{};
        bIView.buffer = viewBuffers[i]->handle();
        bIView.range  = sizeof(pbr::ViewBlock);
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = m_postSets[i];
        w.dstBinding      = pbr::kPostViewBinding;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo     = &bIView;
        VkDescriptorBufferInfo bISettings{};
        bISettings.buffer = m_settingsBuffers[i]->handle();
        bISettings.range  = sizeof(pbr::PostProcessSettingsUBO);
        VkWriteDescriptorSet ws{};
        ws.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws.dstSet          = m_postSets[i];
        ws.dstBinding      = pbr::kPostSettingsBinding;
        ws.descriptorCount = 1;
        ws.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        ws.pBufferInfo     = &bISettings;
        VkDescriptorBufferInfo bIAtmos{};
        bIAtmos.buffer = atmosphereBuffers[i]->handle();
        bIAtmos.range  = sizeof(pbr::AtmosphereBlock);
        VkWriteDescriptorSet wa{};
        wa.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wa.dstSet          = m_postSets[i];
        wa.dstBinding      = pbr::kPostAtmosphereBinding;
        wa.descriptorCount = 1;
        wa.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        wa.pBufferInfo     = &bIAtmos;
        VkWriteDescriptorSet writes[] = {w, ws, wa};
        vkUpdateDescriptorSets(m_ctx->device().logical(), 3, writes, 0, nullptr);
    }
}

void PostProcessPass::updateExposureDescriptor(std::uint32_t frameIndex, vk::Buffer* exposureBuffer) {
    VkDescriptorBufferInfo bIExp{};
    bIExp.buffer = exposureBuffer->handle();
    bIExp.range  = sizeof(float);
    VkWriteDescriptorSet w{};
    w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet          = m_postSets[frameIndex];
    w.dstBinding      = pbr::kPostExposureBinding;
    w.descriptorCount = 1;
    w.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo     = &bIExp;
    vkUpdateDescriptorSets(m_ctx->device().logical(), 1, &w, 0, nullptr);
}

void PostProcessPass::updateHdrDescriptor(
        std::uint32_t frameIndex,
        VkImageView hdrView, VkSampler hdrSampler) {
    auto dev = m_ctx->device().logical();
    VkDescriptorImageInfo iiHdr{};
    iiHdr.sampler     = hdrSampler;
    iiHdr.imageView   = hdrView;
    iiHdr.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet w{};
    w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet          = m_postSets[frameIndex];
    w.dstBinding      = pbr::kPostHdrBinding;
    w.descriptorCount = 1;
    w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo      = &iiHdr;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
}

void PostProcessPass::updateDepthAndNormalsDescriptor(
        std::uint32_t frameIndex,
        VkImageView depthView, VkSampler depthSampler,
        VkImageView normalsView, VkSampler normalsSampler) {
    auto dev = m_ctx->device().logical();
    VkDescriptorImageInfo iiDepth{};
    iiDepth.sampler     = depthSampler;
    iiDepth.imageView   = depthView;
    iiDepth.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorImageInfo iiNormals{};
    iiNormals.sampler     = normalsSampler;
    iiNormals.imageView   = normalsView;
    iiNormals.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet w[2]{};
    w[0].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet          = m_postSets[frameIndex];
    w[0].dstBinding      = pbr::kPostDepthBinding;
    w[0].descriptorCount = 1;
    w[0].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo      = &iiDepth;

    w[1].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet          = m_postSets[frameIndex];
    w[1].dstBinding      = pbr::kPostNormalBinding;
    w[1].descriptorCount = 1;
    w[1].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[1].pImageInfo      = &iiNormals;

    vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
}

void PostProcessPass::execute(const vk::FrameContext& fc) {
    executeView(fc, fc.swapchainImageView, fc.extent);
}

void PostProcessPass::executeView(const vk::FrameContext& fc, VkImageView targetImageView, VkExtent2D targetExtent) {
    VkRenderingAttachmentInfo swapAtt{};
    swapAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    swapAtt.imageView   = targetImageView;
    swapAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    swapAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    swapAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri2{};
    ri2.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri2.renderArea.extent    = targetExtent;
    ri2.layerCount           = 1;
    ri2.colorAttachmentCount = 1;
    ri2.pColorAttachments    = &swapAtt;
    m_settingsBuffers[fc.frameIndex]->write(&m_settings, sizeof(m_settings));

    vkCmdBeginRendering(fc.cmd, &ri2);
    m_postPipeline->bindAndSetViewport(fc.cmd, targetExtent);
    VkDescriptorSet ps = m_postSets[fc.frameIndex];
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m_postPipeline->layout(),
                            0, 1, &ps, 0, nullptr);
    vkCmdPushConstants(fc.cmd, m_postPipeline->layout(),
                        VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, sizeof(m_pushConstants), &m_pushConstants);
    vkCmdDraw(fc.cmd, 3, 1, 0, 0);
    vkCmdEndRendering(fc.cmd);
}

} // namespace mgfx

// ShadowPass.cpp — shadow targets, multi-light atlas, shadow pipeline,
// PSSM cascade math, atlas-tile assignment.

#include "ShadowPass.h"
#include "vk/RenderGraph.h"
#include "EnginePrivate.h"
#include "mgfx/math/Projection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace mgfx {

namespace {

enum class ShadowPipelineVariant : std::uint8_t {
    OpaqueSingleSided,
    OpaqueDoubleSided,
    MaskedSingleSided,
    MaskedDoubleSided,
};

vk::Pipeline::CreateInfo makeShadowPipelineCreateInfo(
        VkDescriptorSetLayout viewSetLayout,
        VkDescriptorSetLayout materialSetLayout,
        ShadowPipelineVariant variant) {
    const bool masked =
        variant == ShadowPipelineVariant::MaskedSingleSided ||
        variant == ShadowPipelineVariant::MaskedDoubleSided;
    const bool doubleSided =
        variant == ShadowPipelineVariant::OpaqueDoubleSided ||
        variant == ShadowPipelineVariant::MaskedDoubleSided;

    vk::Pipeline::CreateInfo pci{};
    pci.vertexShaderPath   = masked ? "shaders/shadow.vert.spv"
                                    : "shaders/shadow_opaque.vert.spv";
    pci.fragmentShaderPath = masked ? "shaders/shadow.frag.spv"
                                    : "shaders/shadow_opaque.frag.spv";
    pci.colorFormat        = VK_FORMAT_UNDEFINED;
    pci.depthFormat        = VK_FORMAT_D32_SFLOAT;
    pci.depthTest          = true;
    pci.cullMode           = doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_FRONT_BIT;
    pci.frontFace          = VK_FRONT_FACE_CLOCKWISE;
    pci.vertexInput        = masked ? vk::shadowVertexInputDescription()
                                    : vk::shadowOpaqueVertexInputDescription();
    pci.pushConstantSize   = sizeof(pbr::MeshPushConstantBlock);
    pci.setLayouts         = { viewSetLayout };
    if (masked) {
        pci.setLayouts.push_back(materialSetLayout);
    }
    return pci;
}

std::array<math::vec3, 8> frustumSliceCornersWorld(
        const math::vec3& eye, const math::vec3& target, const math::vec3& up,
        float fovYRad, float aspect, float zNear, float zFar) {
    const math::mat4 V    = math::lookAt(eye, target, up);
    const math::mat4 invV = glm::inverse(V);

    const float tanHalfFovY = std::tan(0.5f * fovYRad);
    const float nh = zNear * tanHalfFovY;
    const float nw = nh * aspect;
    const float fh = zFar  * tanHalfFovY;
    const float fw = fh * aspect;

    const math::vec3 cornersV[8] = {
        { -nw, -nh, -zNear }, {  nw, -nh, -zNear },
        {  nw,  nh, -zNear }, { -nw,  nh, -zNear },
        { -fw, -fh, -zFar  }, {  fw, -fh, -zFar  },
        {  fw,  fh, -zFar  }, { -fw,  fh, -zFar  },
    };
    std::array<math::vec3, 8> out;
    for (std::size_t i = 0; i < 8; ++i) {
        out[i] = math::vec3(invV * math::vec4(cornersV[i], 1.0f));
    }
    return out;
}

} // namespace

ShadowPass::ShadowPass(vk::Context* ctx, const ShadowPassConfig& cfg)
    : m_ctx(ctx), m_cfg(cfg) {
    for (std::uint32_t c = 0; c < pbr::kNumShadowCascades; ++c) {
        m_cascadeNames[c] = "ShadowCascade_" + std::to_string(c);
        m_passCascadeNames[c] = "Pass_ShadowCascade_" + std::to_string(c);
    }
    m_atlasName = "ShadowAtlas";
    m_passAtlasName = "Pass_ShadowAtlas";
}

ShadowPass::~ShadowPass() {
    destroy();
}

void ShadowPass::initialize(VkDescriptorSetLayout viewSetLayout, VkDescriptorSetLayout materialSetLayout) {
    const std::uint32_t F = m_cfg.framesInFlight;
    auto& dev = m_ctx->device();
    auto  dlog = dev.logical();

    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.borderColor  = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        sci.maxLod       = 1.0f;
        VK_CHECK(vkCreateSampler(dlog, &sci, nullptr, &m_sampler));
    }

    if (m_cfg.shadowsEnabled) {
        m_targets.resize(F);
        for (auto& target : m_targets) {
            for (auto& cascade : target.cascades) {
                VkImageCreateInfo ici{};
                ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ici.imageType     = VK_IMAGE_TYPE_2D;
                ici.format        = VK_FORMAT_D32_SFLOAT;
                ici.extent        = { m_cfg.shadowMapSize, m_cfg.shadowMapSize, 1 };
                ici.mipLevels     = 1;
                ici.arrayLayers   = 1;
                ici.samples       = VK_SAMPLE_COUNT_1_BIT;
                ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
                ici.usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                  | VK_IMAGE_USAGE_SAMPLED_BIT;
                ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
                ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VK_CHECK(vkCreateImage(dlog, &ici, nullptr, &cascade.image));

                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(dlog, cascade.image, &mr);
                VkMemoryAllocateInfo mai{};
                mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.allocationSize  = mr.size;
                mai.memoryTypeIndex = vk::findMemoryType(dev.memoryProps(),
                                                                  mr.memoryTypeBits,
                                                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                VK_CHECK(vkAllocateMemory(dlog, &mai, nullptr, &cascade.memory));
                VK_CHECK(vkBindImageMemory(dlog, cascade.image, cascade.memory, 0));

                VkImageViewCreateInfo ivi{};
                ivi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                ivi.image    = cascade.image;
                ivi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                ivi.format   = VK_FORMAT_D32_SFLOAT;
                ivi.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
                VK_CHECK(vkCreateImageView(dlog, &ivi, nullptr, &cascade.view));
            }
        }
    }

    m_cascadeSplits = computeCascadeSplits(m_cfg.shadowZNear, m_cfg.shadowZFar);

    constexpr std::array<std::uint8_t, 4> kWhiteRGBA8{0xFFu, 0xFFu, 0xFFu, 0xFFu};
    m_atlasStub = std::make_unique<vk::Image>(*m_ctx, vk::Image::CreateInfo{
        .width = 1, .height = 1,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
    });
    m_atlasStub->uploadStaged(kWhiteRGBA8.data(), kWhiteRGBA8.size());

    m_atlases.assign(F, ShadowAtlas{});

    if (m_cfg.shadowAtlasSize > 0) {
        for (auto& atlas : m_atlases) {
            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_2D;
            ici.format        = VK_FORMAT_D32_SFLOAT;
            ici.extent        = { m_cfg.shadowAtlasSize, m_cfg.shadowAtlasSize, 1 };
            ici.mipLevels     = 1;
            ici.arrayLayers   = 1;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                              | VK_IMAGE_USAGE_SAMPLED_BIT;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VK_CHECK(vkCreateImage(dlog, &ici, nullptr, &atlas.image));

            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(dlog, atlas.image, &mr);
            VkMemoryAllocateInfo mai{};
            mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize  = mr.size;
            mai.memoryTypeIndex = vk::findMemoryType(dev.memoryProps(),
                                                              mr.memoryTypeBits,
                                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(dlog, &mai, nullptr, &atlas.memory));
            VK_CHECK(vkBindImageMemory(dlog, atlas.image, atlas.memory, 0));

            VkImageViewCreateInfo ivi{};
            ivi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivi.image    = atlas.image;
            ivi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivi.format   = VK_FORMAT_D32_SFLOAT;
            ivi.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
            VK_CHECK(vkCreateImageView(dlog, &ivi, nullptr, &atlas.view));
        }
    }

    if (m_cfg.shadowsEnabled) {
        m_shadowOpaquePipeline = std::make_unique<vk::Pipeline>(*m_ctx,
            makeShadowPipelineCreateInfo(viewSetLayout, materialSetLayout,
                                         ShadowPipelineVariant::OpaqueSingleSided));
        m_shadowOpaquePipelineDoubleSided = std::make_unique<vk::Pipeline>(*m_ctx,
            makeShadowPipelineCreateInfo(viewSetLayout, materialSetLayout,
                                         ShadowPipelineVariant::OpaqueDoubleSided));
        m_shadowPipeline = std::make_unique<vk::Pipeline>(*m_ctx,
            makeShadowPipelineCreateInfo(viewSetLayout, materialSetLayout,
                                         ShadowPipelineVariant::MaskedSingleSided));
        m_shadowPipelineDoubleSided = std::make_unique<vk::Pipeline>(*m_ctx,
            makeShadowPipelineCreateInfo(viewSetLayout, materialSetLayout,
                                         ShadowPipelineVariant::MaskedDoubleSided));
    }
}

void ShadowPass::destroy() { std::fprintf(stderr, "DEBUG: ShadowPass::destroy() called\n");
    m_shadowOpaquePipeline.reset();
    m_shadowOpaquePipelineDoubleSided.reset();
    m_shadowPipeline.reset();
    m_shadowPipelineDoubleSided.reset();

    for (auto& t : m_targets) {
        for (auto& c : t.cascades) {
            if (c.view)   vkDestroyImageView(m_ctx->device().logical(), c.view, nullptr);
            if (c.image)  vkDestroyImage(m_ctx->device().logical(), c.image, nullptr);
            if (c.memory) vkFreeMemory(m_ctx->device().logical(), c.memory, nullptr);
        }
    }
    m_targets.clear();

    for (auto& a : m_atlases) {
        if (a.view)   vkDestroyImageView(m_ctx->device().logical(), a.view, nullptr);
        if (a.image)  vkDestroyImage(m_ctx->device().logical(), a.image, nullptr);
        if (a.memory) vkFreeMemory(m_ctx->device().logical(), a.memory, nullptr);
    }
    m_atlases.clear();

    if (m_sampler) {
        vkDestroySampler(m_ctx->device().logical(), m_sampler, nullptr);
        m_sampler = VK_NULL_HANDLE;
    }
    m_atlasStub.reset();
}

void ShadowPass::validate(std::vector<std::string>& failures) const {
    if (m_cfg.shadowsEnabled && !pipelinesAvailable()) {
        failures.push_back("quality.shadowsEnabled but shadow pipelines missing");
    }
}


math::vec3 ShadowPass::computeCascadeSplits(float near, float far, float lambda) const {
    const std::uint32_t N = pbr::kNumShadowCascades;
    math::vec3 out(far);
    const float ratio = far / std::max(near, 1e-4f);
    for (std::uint32_t i = 1; i <= N; ++i) {
        const float p   = static_cast<float>(i) / static_cast<float>(N);
        const float logS  = near * std::pow(ratio, p);
        const float uniS  = near + (far - near) * p;
        const float split = lambda * logS + (1.0f - lambda) * uniS;
        if (i - 1 < 3) out[static_cast<glm::length_t>(i - 1)] = split;
    }
    return out;
}

std::array<math::mat4, pbr::kNumShadowCascades>
ShadowPass::computeCascadeLightSpaceMatrices(const pbr::LightsBlock* lb, const Camera& cam, float aspect) const {
    std::array<math::mat4, pbr::kNumShadowCascades> out;
    out.fill(math::mat4(1.0f));

    if (!lb || lb->activeCount == 0u) return out;
    const auto& l0 = lb->lights[0];
    if (static_cast<int>(l0.positionKind.w) != 0 /*Directional*/) return out;

    const math::vec3 dirN = glm::normalize(math::vec3(l0.positionKind));
    const math::vec3 up = (std::abs(dirN.y) > 0.99f)
                            ? math::vec3(1.0f, 0.0f, 0.0f)
                            : math::vec3(0.0f, 1.0f, 0.0f);

    const float camNear = cam.znear;
    const float camFar  = std::min(cam.zfar, m_cfg.shadowZFar);
    const math::vec3 splits = computeCascadeSplits(camNear, camFar);
    const float bounds[pbr::kNumShadowCascades + 1] = {
        camNear, splits.x, splits.y, splits.z,
    };

    for (std::uint32_t i = 0; i < pbr::kNumShadowCascades; ++i) {
        const float zNear = bounds[i];
        const float zFar  = bounds[i + 1];
        const auto corners = frustumSliceCornersWorld(
            cam.eye, cam.target, cam.up, cam.fovYRad, aspect, zNear, zFar);

        math::vec3 centroid(0.0f);
        for (const auto& c : corners) centroid += c;
        centroid *= (1.0f / 8.0f);

        float radius = 0.0f;
        for (const auto& c : corners) {
            radius = std::max(radius, glm::length(c - centroid));
        }

        const float worldUnitsPerTexel =
            (2.0f * radius) / static_cast<float>(m_cfg.shadowMapSize);

        const math::vec3 lightEye = centroid + dirN * radius * 1.5f;
        math::mat4 V = math::lookAt(lightEye, centroid, up);

        math::vec3 originLight = math::vec3(V * math::vec4(centroid, 1.0f));
        originLight.x = std::floor(originLight.x / worldUnitsPerTexel)
                         * worldUnitsPerTexel;
        originLight.y = std::floor(originLight.y / worldUnitsPerTexel)
                         * worldUnitsPerTexel;
        const math::vec3 snappedCentre =
            math::vec3(glm::inverse(V) * math::vec4(originLight, 1.0f));
        V = math::lookAt(snappedCentre + dirN * radius * 1.5f,
                          snappedCentre, up);

        const float h = radius;
        const math::mat4 P = math::orthoVk(
            -h, h, -h, h, 0.0f, radius * 5.0f);
        out[i] = P * V;
    }
    return out;
}


void ShadowPass::registerResources(vk::RenderGraph& graph, std::uint32_t frameIndex) {
    // Shadows disabled → m_targets was never sized (initialize() only fills it
    // when shadowsEnabled; only m_atlases + the stub exist). Nothing to
    // register; ViewOrchestrator binds the stub views. Mirrors the
    // m_targets.empty() guard in cascadeView() (ShadowPass.h).
    if (m_targets.empty()) return;
    ShadowTarget& sh  = m_targets[frameIndex];
    ShadowAtlas&  atl = m_atlases[frameIndex];

    for (std::uint32_t c = 0; c < pbr::kNumShadowCascades; ++c) {
        if (sh.cascades[c].image != VK_NULL_HANDLE) {
            graph.registerImage(m_cascadeNames[c], sh.cascades[c].image, VK_IMAGE_ASPECT_DEPTH_BIT, 
                {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_DEPTH_BIT});
        }
    }

    if (atl.image != VK_NULL_HANDLE) {
        graph.registerImage(m_atlasName, atl.image, VK_IMAGE_ASPECT_DEPTH_BIT, 
            {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_ASPECT_DEPTH_BIT});
    }
}

void ShadowPass::assignShadowAtlasTiles(const pbr::LightSourceRegistry& reg) {
    m_shadowedLightCount = 0;
    for (auto& m : m_shadowedLightMatrices) m = math::mat4(1.0f);

    for (std::size_t s = 0; s < reg.slots.size() &&
                              m_shadowedLightCount < pbr::kMaxShadowedLights;
         ++s) {
        const auto& d = reg.slots[s];
        if (!d.castsShadow) continue;

        math::mat4 lightVP(1.0f);
        if (d.kind == pbr::LightKind::Directional) {
            const math::vec3 toLight = -glm::normalize(d.positionOrDirection);
            const math::vec3 lightEye = toLight * m_cfg.shadowCameraDistance;
            const math::vec3 up = (std::abs(toLight.y) > 0.99f)
                                    ? math::vec3(1.0f, 0.0f, 0.0f)
                                    : math::vec3(0.0f, 1.0f, 0.0f);
            const math::mat4 V = math::lookAt(lightEye, math::vec3(0.0f), up);
            const float h = m_cfg.shadowOrthoHalfExtent;
            const math::mat4 P = math::orthoVk(
                -h, h, -h, h, m_cfg.shadowZNear, m_cfg.shadowZFar);
            lightVP = P * V;
        } else if (d.kind == pbr::LightKind::Spot) {
            const math::vec3 dir = glm::normalize(d.spotDirection);
            const math::vec3 up  = (std::abs(dir.y) > 0.99f)
                                     ? math::vec3(1.0f, 0.0f, 0.0f)
                                     : math::vec3(0.0f, 1.0f, 0.0f);
            const math::mat4 V = math::lookAt(d.positionOrDirection,
                                                d.positionOrDirection + dir,
                                                up);
            const float fov  = std::clamp(2.0f * d.outerConeRadians,
                                            math::radians(2.0f),
                                            math::radians(170.0f));
            const float zFar = (d.rangeMeters > 0.0f)
                                  ? d.rangeMeters
                                  : m_cfg.shadowZFar;
            const math::mat4 P = math::perspectiveVk(
                fov, /*aspect*/1.0f, m_cfg.shadowZNear, zFar);
            lightVP = P * V;
        } else {
            continue;
        }

        m_shadowedLightMatrices[m_shadowedLightCount] = lightVP;
        ++m_shadowedLightCount;
    }
}

ShadowPass::ShadowPipelineChoice ShadowPass::shadowPipelineFor(bool doubleSided, bool alphaTested) const {
    if (!alphaTested) {
        return { doubleSided ? m_shadowOpaquePipelineDoubleSided.get()
                             : m_shadowOpaquePipeline.get(),
                 /*bindMaterial=*/false };
    } else {
        return { doubleSided ? m_shadowPipelineDoubleSided.get()
                             : m_shadowPipeline.get(),
                 /*bindMaterial=*/true };
    }
}

void ShadowPass::playbackShadowPass(VkCommandBuffer cmd,
                                    VkDescriptorSet viewSet,
                                    const std::vector<Drawable::Item>& items,
                                    std::uint32_t matrixIdx,
                                    std::uint32_t matrixSpace,
                                    const RecordItemDrawFn& drawFn) {
    const VkExtent2D extent = (matrixSpace == pbr::kShadowMatrixSpaceAtlas)
        ? VkExtent2D{ m_cfg.shadowAtlasSize, m_cfg.shadowAtlasSize }
        : VkExtent2D{ m_cfg.shadowMapSize,   m_cfg.shadowMapSize };
    auto drawBucket = [&](ShadowBucketKey bucket,
                          ShadowPipelineChoice choice) {
        if (!choice.pipeline) return;
        const vk::Pipeline& pipeline = *choice.pipeline;
        pipeline.bindAndSetViewport(cmd, extent);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipeline.layout(),
                                /*firstSet*/0, 1, &viewSet, 0, nullptr);
        for (std::uint32_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            if ((it.featureFlags & pbr::kFeatureFlagNoShadows) != 0) continue;
            if (it.translucent) continue;
            if (it.doubleSided != bucket.doubleSided) continue;
            if (it.alphaTestedShadow != bucket.alphaTested) continue;
            drawFn(cmd, it, pipeline.layout(), choice.bindMaterial, matrixIdx, matrixSpace, i);
        }
    };
    for (const ShadowBucketKey bucket : shadowBucketOrder()) {
        drawBucket(bucket, shadowPipelineFor(bucket.doubleSided, bucket.alphaTested));
    }
}

void ShadowPass::registerPasses(vk::RenderGraph& graph,
                                const vk::FrameContext& fc,
                                VkDescriptorSet viewSet,
                                const std::vector<Drawable::Item>& items,
                                bool pipelinesAvailable,
                                const RecordItemDrawFn& drawFn) {
    if (m_targets.empty()) return;  // shadows disabled — see registerResources
    ShadowTarget& sh  = m_targets[fc.frameIndex];
    ShadowAtlas&  atl = m_atlases[fc.frameIndex];

    for (std::uint32_t c = 0; c < pbr::kNumShadowCascades; ++c) {
        auto& cascade = sh.cascades[c];
        if (cascade.image == VK_NULL_HANDLE) continue;
        
        auto pass = graph.addPass(m_passCascadeNames[c]);

        if (!pipelinesAvailable) {
            pass.write(m_cascadeNames[c], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_ASPECT_DEPTH_BIT)
                .execute([](VkCommandBuffer){}).build();
            continue;
        }

        pass.write(m_cascadeNames[c], VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT);

        pass.execute([this, c, viewSet, items, drawFn, cascade](VkCommandBuffer cmd) {
            VkClearValue dcShadow{}; dcShadow.depthStencil = { 1.0f, 0 };
            VkRenderingAttachmentInfo shadowAtt{};
            shadowAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            shadowAtt.imageView   = cascade.view;
            shadowAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            shadowAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
            shadowAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
            shadowAtt.clearValue  = dcShadow;
            VkRenderingInfo riS{};
            riS.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
            riS.renderArea.extent    = { m_cfg.shadowMapSize, m_cfg.shadowMapSize };
            riS.layerCount           = 1;
            riS.colorAttachmentCount = 0;
            riS.pDepthAttachment     = &shadowAtt;
            vkCmdBeginRendering(cmd, &riS);
            playbackShadowPass(cmd, viewSet, items, c, pbr::kShadowMatrixSpaceCascade, drawFn);
            vkCmdEndRendering(cmd);
        }).build();

        // The descriptor bound into Set 0 (ViewOrchestrator) always declares
        // this cascade as VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL for
        // mesh.frag's sampler — so the image must actually be transitioned
        // there before the opaque scene pass samples it later this frame.
        // A no-op read-only pass is the same idiom used above for the
        // "pipelines not ready yet" stub; here it runs after the real draw.
        graph.addPass(m_passCascadeNames[c] + "_ToShaderRead")
            .read(m_cascadeNames[c], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                  VK_IMAGE_ASPECT_DEPTH_BIT)
            .execute([](VkCommandBuffer){}).build();
    }

    const bool atlasActive = atl.image != VK_NULL_HANDLE && m_shadowedLightCount > 0;
    if (atl.image != VK_NULL_HANDLE) {
        auto pass = graph.addPass(m_passAtlasName);
        if (!atlasActive) {
            pass.write(m_atlasName, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_ASPECT_DEPTH_BIT)
                .execute([](VkCommandBuffer){}).build();
        } else {
            pass.write(m_atlasName, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_ASPECT_DEPTH_BIT);

            pass.execute([this, viewSet, items, drawFn, atl](VkCommandBuffer cmd) {
                VkClearValue dcAtlas{}; dcAtlas.depthStencil = { 1.0f, 0 };
                VkRenderingAttachmentInfo att{};
                att.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                att.imageView   = atl.view;
                att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                att.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
                att.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
                att.clearValue  = dcAtlas;
                VkRenderingInfo ri{};
                ri.sType             = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea.extent = { m_cfg.shadowAtlasSize, m_cfg.shadowAtlasSize };
                ri.layerCount        = 1;
                ri.pDepthAttachment  = &att;
                vkCmdBeginRendering(cmd, &ri);
                const std::uint32_t tileSize = m_cfg.shadowAtlasSize / 2;
                for (std::uint32_t t = 0; t < m_shadowedLightCount; ++t) {
                    const std::uint32_t tx = t & 1u;
                    const std::uint32_t ty = (t >> 1u) & 1u;
                    const std::int32_t x = static_cast<std::int32_t>(tx * tileSize);
                    const std::int32_t y = static_cast<std::int32_t>(ty * tileSize);

                    VkViewport vp{};
                    vp.x = static_cast<float>(x);
                    vp.y = static_cast<float>(y);
                    vp.width = static_cast<float>(tileSize);
                    vp.height = static_cast<float>(tileSize);
                    vp.minDepth = 0.0f;
                    vp.maxDepth = 1.0f;
                    vkCmdSetViewport(cmd, 0, 1, &vp);

                    VkRect2D scissor{};
                    scissor.offset = {x, y};
                    scissor.extent = {tileSize, tileSize};
                    vkCmdSetScissor(cmd, 0, 1, &scissor);

                    playbackShadowPass(cmd, viewSet, items, t, pbr::kShadowMatrixSpaceAtlas, drawFn);
                }
                vkCmdEndRendering(cmd);
            }).build();

            // Same shader-read transition as the cascades, above — the atlas
            // descriptor is sampled at VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            // later this frame (mesh.frag) and by SSCS/VolumetricFog passes.
            graph.addPass(m_passAtlasName + "_ToShaderRead")
                .read(m_atlasName, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT)
                .execute([](VkCommandBuffer){}).build();
        }
    }
}

}  // namespace mgfx

// Engine_Bloom.cpp — HDR bloom mip chain (Phase 3.0 slice B).
//
// One mip-chain image per frame-in-flight. The chain is rendered between
// the scene HDR pass and the tonemap post pass:
//   Pass 0 (extract):     HDR → bloom mip 0          (blend OFF)
//   Pass 1.. (downsample) bloom mip i-1 → mip i       (blend OFF)
//   Pass 2.. (upsample)   bloom mip i+1 → mip i       (additive blend)
//
// At chain end every mip is left in SHADER_READ_ONLY so the next downstream
// pass (post.frag's binding 1) sees a valid layout. When `bloomEnabled` is
// false renderBloomChain still emits the necessary first-time UNDEFINED →
// SHADER_READ_ONLY transitions and then early-exits — the post push then
// zeroes the contribution, so output is bit-identical to the pre-bloom path.

#include "EnginePrivate.h"

#include "BloomPass.h"
#include "mgfx/vk/Common.h"

#include <algorithm>
#include <stdexcept>

namespace mgfx {

BloomPass::BloomPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, const BloomPassConfig& cfg)
    : m_ctx(ctx), m_descAlloc(descAlloc), m_cfg(cfg) {
}

BloomPass::~BloomPass() {
    destroy();
}

void BloomPass::initialize(VkExtent2D hdrExtent, const std::vector<VkImageView>& hdrViews, std::vector<VkDescriptorSet>& postSets) {
    auto dev = m_ctx->device().logical();

    // Linear / clamp-to-edge sampler. Bloom's own passes sample one mip per
    // draw through distinct VkImageViews, while post/SSR can sample the full
    // chain with textureLod for rough reflection blur.
    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod       = static_cast<float>(pbr::kMaxBloomMips - 1u);
        sci.borderColor  = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &m_sampler));
    }

    m_setLayout = vk::DescriptorSetLayoutBuilder()
        .addBinding(pbr::kBloomSrcBinding,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .build(dev);

    // The mip-chain image array exists at every tier so resize / runtime
    // toggle paths can write into a known slot (the per-frame entries
    // stay zero-initialised when bloom is gated off).
    m_targets.resize(m_cfg.framesInFlight);

    // Phase 3.7+ — when bloom is gated off, skip the two render pipelines,
    // the per-frame HDR descriptor sets, and the mip-chain image. A later
    // setBloomEnabled(true) re-enters ensureBloomRuntimeResources() before
    // allocating the chain, so Basic-tier boot stays cheap without making
    // the live feature a construction-time-only choice.
    if (!m_cfg.enabled) {
        recreateTargetsIfNeeded(hdrExtent, postSets);   // wires the stub
        return;
    }

    ensureRuntimeResources(hdrViews);

    // Initial allocation at the live HDR extent. Subsequent resizes are
    // chained from recreateHdrTargetsIfNeeded.
    recreateTargetsIfNeeded(hdrExtent, postSets);
}

void BloomPass::ensureRuntimeResources(const std::vector<VkImageView>& hdrViews) {
    if (!m_ctx || !m_descAlloc) {
        throw std::runtime_error(
            "BloomPass::ensureBloomRuntimeResources: engine descriptor context is not initialized");
    }
    if (m_sampler == VK_NULL_HANDLE || m_setLayout == VK_NULL_HANDLE) {
        throw std::runtime_error(
            "BloomPass::ensureBloomRuntimeResources: bloom sampler/layout not initialized");
    }
    if (hdrViews.size() != m_cfg.framesInFlight || hdrViews.empty() ||
        hdrViews.front() == VK_NULL_HANDLE) {
        throw std::runtime_error(
            "BloomPass::ensureBloomRuntimeResources: HDR targets are not ready");
    }
    for (const auto& view : hdrViews) {
        if (view == VK_NULL_HANDLE) {
            throw std::runtime_error(
                "BloomPass::ensureBloomRuntimeResources: an HDR target view is not ready");
        }
    }
    if (m_targets.empty()) {
        m_targets.resize(m_cfg.framesInFlight);
    }

    // Two pipelines that differ only in blend state. They both share
    // shaders/post.vert (the standard full-screen triangle) and the
    // bloom.frag passId dispatcher. Keep this idempotent so the public
    // runtime setter can call it freely without duplicating Vulkan objects.
    vk::Pipeline::CreateInfo pci{};
    pci.vertexShaderPath   = "shaders/post.vert.spv";
    pci.fragmentShaderPath = "shaders/bloom.frag.spv";
    pci.colorFormat        = m_cfg.hdrFormat;
    pci.depthFormat        = VK_FORMAT_UNDEFINED;
    pci.depthTest          = false;
    pci.cullMode           = VK_CULL_MODE_NONE;
    pci.frontFace          = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pci.vertexInput        = vk::noVertexInput();
    pci.pushConstantSize   = sizeof(pbr::BloomPushConstantBlock);
    pci.pushConstantStages = VK_SHADER_STAGE_FRAGMENT_BIT;
    pci.setLayouts         = { m_setLayout };
    pci.alphaBlend         = false;
    pci.additiveBlend      = false;
    if (!m_combinePipeline) {
        m_combinePipeline = std::make_unique<vk::Pipeline>(*m_ctx, pci);
    }

    pci.alphaBlend         = false;
    pci.additiveBlend      = true;
    if (!m_additivePipeline) {
        m_additivePipeline = std::make_unique<vk::Pipeline>(*m_ctx, pci);
    }

    // Per-frame "sample HDR" descriptor sets. Wired to HDR by the caller
    // path through recreateHdrTargetsIfNeeded → the post-set wire block
    // above (kept symmetric so a resize re-wires both sets in one go).
    if (m_hdrSets.size() != m_cfg.framesInFlight) {
        m_hdrSets.assign(m_cfg.framesInFlight, VK_NULL_HANDLE);
    }
    auto dev = m_ctx->device().logical();
    for (std::uint32_t i = 0; i < m_cfg.framesInFlight; ++i) {
        if (m_hdrSets[i] == VK_NULL_HANDLE) {
            m_hdrSets[i] = m_descAlloc->allocate(m_setLayout);
        }
        VkDescriptorImageInfo ii{};
        ii.sampler     = m_sampler;
        ii.imageView   = hdrViews[i];
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = m_hdrSets[i];
        w.dstBinding      = pbr::kBloomSrcBinding;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo      = &ii;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }
}

void BloomPass::refreshRuntimeState(const std::vector<VkImageView>& hdrViews, VkExtent2D hdrExtent) {
    if (!m_cfg.enabled) {
        return;
    }
    ensureRuntimeResources(hdrViews);
    // caller must call recreateTargetsIfNeeded with postSets.
}

void BloomPass::destroy() {
    if (!m_ctx) return;
    auto dev = m_ctx->device().logical();
    for (auto& bt : m_targets) {
        for (auto& mip : bt.mips) {
            if (mip.view) {
                vkDestroyImageView(dev, mip.view, nullptr);
                mip.view = VK_NULL_HANDLE;
            }
            // sampleSet is freed when the pool is reset/destroyed.
            mip = {};
        }
        if (bt.fullView) {
            vkDestroyImageView(dev, bt.fullView, nullptr);
            bt.fullView = VK_NULL_HANDLE;
        }
        if (bt.image)  { vkDestroyImage(dev, bt.image, nullptr);   bt.image  = VK_NULL_HANDLE; }
        if (bt.memory) { vkFreeMemory(dev, bt.memory, nullptr);    bt.memory = VK_NULL_HANDLE; }
        bt.mipCount = 0;
}
    m_baseExtent    = {0, 0};
    m_mipCountAlloc = 0;
    
    if (m_sampler) {
        vkDestroySampler(dev, m_sampler, nullptr);
        m_sampler = VK_NULL_HANDLE;
    }
    if (m_setLayout) {
        vkDestroyDescriptorSetLayout(dev, m_setLayout, nullptr);
        m_setLayout = VK_NULL_HANDLE;
    }
    m_combinePipeline.reset();
    m_additivePipeline.reset();
}


void BloomPass::stubPostDescriptor(std::vector<VkDescriptorSet>& postSets, VkDescriptorImageInfo stubInfo) {
    if (!postSets.empty()) {
        for (std::uint32_t f = 0; f < m_cfg.framesInFlight; ++f) {
            VkWriteDescriptorSet w{};
            w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet          = postSets[f];
            w.dstBinding      = pbr::kPostBloomBinding;
            w.descriptorCount = 1;
            w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo      = &stubInfo;
            vkUpdateDescriptorSets(m_ctx->device().logical(), 1, &w, 0, nullptr);
        }
    }
}

void BloomPass::recreateTargetsIfNeeded(VkExtent2D hdrExtent, std::vector<VkDescriptorSet>& postSets) {
    if (m_targets.empty()) return;   // initBloom not yet run
    if (hdrExtent.width == 0 || hdrExtent.height == 0) return;

    // Phase 3.7+ — bloom is gated by quality.bloomEnabled. When disabled
    // we don't allocate any per-frame mip-chain image and route the post
    // pipeline's binding=kPostBloomBinding to the 1×1 black stub so the
    // descriptor stays valid. The bright-extract / downsample / upsample
    // passes in renderBloomChain already early-return when image == NULL,
    // so the runtime path needs no additional gating here.
    if (!m_cfg.enabled) {
        // stubbing handled by caller via stubPostDescriptor
        return;
    }

    const std::uint32_t mipCountReq =
        std::clamp(m_cfg.mipCount, 1u, pbr::kMaxBloomMips);

    const std::uint32_t baseW = std::max(1u, hdrExtent.width  / 2u);
    const std::uint32_t baseH = std::max(1u, hdrExtent.height / 2u);

    if (m_baseExtent.width  == baseW &&
        m_baseExtent.height == baseH &&
        m_mipCountAlloc == mipCountReq &&
        m_targets.front().image != VK_NULL_HANDLE) {
        return;
    }

    // m_loop->waitIdle(); handled by caller

    auto& dev = m_ctx->device();

    // Tear down only the extent-dependent state — keep sampleSet handles
    // around to be reused after we (re)allocate them. Simplest is to
    // release everything and reallocate, since the descriptor pool the
    // sets came from is alive for the lifetime of the engine.
    for (auto& bt : m_targets) {
        for (auto& mip : bt.mips) {
            if (mip.view) {
                vkDestroyImageView(dev.logical(), mip.view, nullptr);
                mip.view = VK_NULL_HANDLE;
            }
            // sampleSet stays — re-write its descriptor below.
        }
        if (bt.fullView) {
            vkDestroyImageView(dev.logical(), bt.fullView, nullptr);
            bt.fullView = VK_NULL_HANDLE;
        }
        if (bt.image)  { vkDestroyImage(dev.logical(), bt.image, nullptr);  bt.image  = VK_NULL_HANDLE; }
        if (bt.memory) { vkFreeMemory(dev.logical(), bt.memory, nullptr);   bt.memory = VK_NULL_HANDLE; }
        bt.mipCount = 0;
    }

    for (std::uint32_t f = 0; f < m_cfg.framesInFlight; ++f) {
        auto& bt = m_targets[f];
        bt.mipCount = mipCountReq;

        VkImageCreateInfo ici{};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = m_cfg.hdrFormat;
        ici.extent        = { baseW, baseH, 1 };
        ici.mipLevels     = mipCountReq;
        ici.arrayLayers   = 1;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                          | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(dev.logical(), &ici, nullptr, &bt.image));

        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(dev.logical(), bt.image, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize  = mr.size;
        mai.memoryTypeIndex = vk::findMemoryType(dev.memoryProps(), mr.memoryTypeBits,
                                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev.logical(), &mai, nullptr, &bt.memory));
        VK_CHECK(vkBindImageMemory(dev.logical(), bt.image, bt.memory, 0));

        std::uint32_t w = baseW, h = baseH;
        for (std::uint32_t m = 0; m < mipCountReq; ++m) {
            auto& mip = bt.mips[m];
            mip.width  = w;
            mip.height = h;

            VkImageViewCreateInfo ivi{};
            ivi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivi.image    = bt.image;
            ivi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivi.format   = m_cfg.hdrFormat;
            ivi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1 };
            VK_CHECK(vkCreateImageView(dev.logical(), &ivi, nullptr, &mip.view));

            if (mip.sampleSet == VK_NULL_HANDLE) {
                mip.sampleSet = m_descAlloc->allocate(m_setLayout);
            }
            VkDescriptorImageInfo ii{};
            ii.sampler     = m_sampler;
            ii.imageView   = mip.view;
            ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkWriteDescriptorSet wri{};
            wri.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wri.dstSet          = mip.sampleSet;
            wri.dstBinding      = pbr::kBloomSrcBinding;
            wri.descriptorCount = 1;
            wri.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            wri.pImageInfo      = &ii;
            vkUpdateDescriptorSets(dev.logical(), 1, &wri, 0, nullptr);

            w = std::max(1u, w / 2u);
            h = std::max(1u, h / 2u);
        }

        // Phase 3.7+ — full-mip view bound at post.binding=1. Distinct
        // from the per-mip views above (which target single mip levels
        // for render-pass attachments + per-mip descriptor sets); this
        // one covers mips 0..N-1 so post.frag's `textureLod(bloomColor,
        // hitUv, mip)` can sample any mip level from a single binding.
        // Default sampling (no explicit lod) still returns mip 0, so
        // the existing additive composite path at vUV is unchanged.
        VkImageViewCreateInfo fvi{};
        fvi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        fvi.image    = bt.image;
        fvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        fvi.format   = m_cfg.hdrFormat;
        fvi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCountReq, 0, 1 };
        VK_CHECK(vkCreateImageView(dev.logical(), &fvi, nullptr, &bt.fullView));
    }

    m_baseExtent     = { baseW, baseH };
    m_mipCountAlloc  = mipCountReq;

    // Wire post.binding=1 to the full-mip bloom view (covers mips 0..N-1).
    // Without this the post pipeline's second sampler points at a torn-
    // down view after every resize. Using fullView here means SSR's
    // `textureLod` sampling can reach the full chain through binding 1
    // — no extra descriptor slot needed.
    //
    // CROSS-FILE COUPLING — `post.frag::ssrSampledColor` consumes this
    // binding as `bloomColor` and depends on it spanning the full mip
    // range. Renaming or removing `BloomTarget::fullView`, or rewiring
    // this descriptor to a per-mip view, silently breaks SSR
    // roughness-aware reflection blur (no shader compile error, only
    // wrong runtime output). If you refactor the bloom mip chain, audit
    // `shaders/post.frag::ssrSampledColor` at the same time.
    if (!postSets.empty()) {
        for (std::uint32_t f = 0; f < m_cfg.framesInFlight; ++f) {
            VkDescriptorImageInfo ii{};
            ii.sampler     = m_sampler;
            ii.imageView   = m_targets[f].fullView;
            ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkWriteDescriptorSet w{};
            w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet          = postSets[f];
            w.dstBinding      = pbr::kPostBloomBinding;
            w.descriptorCount = 1;
            w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo      = &ii;
            vkUpdateDescriptorSets(dev.logical(), 1, &w, 0, nullptr);
        }
    }
}

void BloomPass::render(VkCommandBuffer cmd, std::uint32_t frameIndex,
                               VkImage hdrImage, VkImageView /*hdrView*/) {
    if (frameIndex >= m_targets.size()) return;
    auto& bt = m_targets[frameIndex];
    if (bt.image == VK_NULL_HANDLE || bt.mipCount == 0) return;

    // First-frame layout state. After the first invocation every mip ends
    // in SHADER_READ_ONLY and stays there between frames — Vulkan layouts
    // persist across queue submissions for the same image.
    static_assert(pbr::kMaxBloomMips <= 16, "bump per-frame layout state");
    // We don't need persistent per-mip layout tracking because the chain
    // either (a) ends with every mip in SHADER_READ_ONLY (steady state),
    // or (b) on the very first frame transitions UNDEFINED → SHADER_READ
    // → … through the chain. The two paths converge, so we use UNDEFINED
    // as the "lossy" entry transition for non-mip-0 mips since contents
    // before the downsample pass are undefined regardless.

    if (!m_cfg.enabled) {
        // Disabled path: just guarantee every mip is in SHADER_READ_ONLY
        // so post.frag's binding 1 has a valid layout. Driver may track
        // the "from" layout perfectly; we use UNDEFINED to be safe across
        // first-and-subsequent invocations (UNDEFINED → SHADER_READ_ONLY
        // is always legal, just discards undefined contents — irrelevant
        // because bloomStrength=0 multiplies them out).
        for (std::uint32_t m = 0; m < bt.mipCount; ++m) {
            engine_priv::recordImageTransitionMip(cmd, bt.image, m,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,           0,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        return;
    }

    // Helper lambda that records (transition → render → transition) for
    // a single mip-level draw. Keeps the chain loop terse and the layout
    // state machine inline.
    auto runPass = [&](std::uint32_t dstMipLevel,
                       const BloomMip& dst,
                       VkDescriptorSet srcSet,
                       const pbr::BloomPushConstantBlock& push,
                       vk::Pipeline& pipeline,
                       VkAttachmentLoadOp loadOp,
                       VkImageLayout entryLayout) {
        // Transition dst mip into COLOR_ATTACHMENT_OPTIMAL.
        engine_priv::recordImageTransitionMip(cmd, bt.image, dstMipLevel,
            entryLayout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);

        VkRenderingAttachmentInfo att{};
        att.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView   = dst.view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp      = loadOp;
        att.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
        att.clearValue.color = { { 0.0f, 0.0f, 0.0f, 0.0f } };

        VkExtent2D ext{ dst.width, dst.height };
        VkRenderingInfo ri{};
        ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea.extent    = ext;
        ri.layerCount           = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments    = &att;
        vkCmdBeginRendering(cmd, &ri);

        pipeline.bindAndSetViewport(cmd, ext);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 pipeline.layout(),
                                 /*firstSet*/0, 1, &srcSet, 0, nullptr);
        vkCmdPushConstants(cmd, pipeline.layout(),
                            VK_SHADER_STAGE_FRAGMENT_BIT,
                            0, sizeof(push), &push);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        // Transition back so the next pass can sample this mip.
        engine_priv::recordImageTransitionMip(cmd, bt.image, dstMipLevel,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    };

    // ─── Pass 0: bright-pass extract — HDR → bloom mip 0 ──────────────────
    {
        const auto& mip0 = bt.mips[0];
        pbr::BloomPushConstantBlock push{};
        // Source for extract is the full-res HDR target.
        push.srcTexelSize  = math::vec2(1.0f / float(m_baseExtent.width),
                                          1.0f / float(m_baseExtent.height));
        push.thresholdKnee = m_cfg.threshold;
        push.intensity     = 1.0f;
        push.passId        = pbr::kBloomPassExtract;
        runPass(/*dstMipLevel*/0, mip0, m_hdrSets[frameIndex], push,
                 *m_combinePipeline, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_UNDEFINED);
        (void)hdrImage;  // image is sampled via descriptor; the view is
                         // captured at descriptor-write time.
    }

    // ─── Pass 1..N-1: downsample — mip i-1 → mip i ────────────────────────
    for (std::uint32_t i = 1; i < bt.mipCount; ++i) {
        const auto& src = bt.mips[i - 1];
        const auto& dst = bt.mips[i];
        pbr::BloomPushConstantBlock push{};
        push.srcTexelSize  = math::vec2(1.0f / float(src.width),
                                          1.0f / float(src.height));
        push.thresholdKnee = 0.0f;
        push.intensity     = 1.0f;
        push.passId        = pbr::kBloomPassDownsample;
        runPass(/*dstMipLevel*/i, dst, src.sampleSet, push,
                 *m_combinePipeline, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_UNDEFINED);
    }

    // ─── Pass N-1..0: upsample (additive blend) — mip i+1 → mip i ─────────
    // We walk *down* from the top (smallest) mip to mip 0. For each step
    // the destination already holds its downsampled value (left
    // SHADER_READ_ONLY by the loop above) so we use LOAD_OP_LOAD and
    // additive blend to accumulate the larger-mip contribution on top.
    for (std::uint32_t i = bt.mipCount - 1; i > 0; --i) {
        const std::uint32_t dstLevel = i - 1;
        const auto& src = bt.mips[i];
        const auto& dst = bt.mips[dstLevel];
        pbr::BloomPushConstantBlock push{};
        push.srcTexelSize  = math::vec2(1.0f / float(src.width),
                                          1.0f / float(src.height));
        push.thresholdKnee = 0.0f;
        push.intensity     = m_cfg.intensity;
        push.passId        = pbr::kBloomPassUpsample;
        runPass(dstLevel, dst, src.sampleSet, push,
                 *m_additivePipeline, VK_ATTACHMENT_LOAD_OP_LOAD,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
}

void BloomPass::setMipCount(std::uint32_t n) {
    m_cfg.mipCount = std::clamp(n, 1u, pbr::kMaxBloomMips);
    // Defer the actual reallocation to the next runFrame's resize-aware
    // recreate pass; spending a vkDeviceWaitIdle here would stall the
    // frame queue if a caller flips it mid-loop.
}

}  // namespace mgfx

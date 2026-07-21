// Engine_Text.cpp — Phase 3.3 text-overlay plumbing.
//
// initTextResources runs once at construction. It builds:
//   - the text descriptor set layout (single combined-image-sampler at set 0
//     binding 0, fragment-only)
//   - per-frame text descriptor sets, pre-bound to a placeholder atlas (the
//     1×1 white albedo) so the set is always valid even before a font is
//     loaded; replaced on `setFont`/`setFontFromFile`
//   - per-frame text instance arenas (HostVisible, vertex usage, sized by
//     `Config::maxTextGlyphsPerFrame × sizeof(InstanceData)`)
//   - the unit-quad mesh consumed by every glyph instance
//   - the text pipeline (alpha blend ON, no depth test, CCW front face,
//     swapchain colorFormat, no depth attachment)

#include "TextPass.h"
#include "mgfx/vk/Common.h"
#include "mgfx/vk/Mesh.h"
#include "mgfx/vk/Image.h"
#include "mgfx/FrameOrchestrator.h"
#include "vk/RenderGraph.h"

#include <cstring>
#include <stdexcept>

namespace mgfx {

TextPass::TextPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, vk::Image* whiteAlbedo, const TextPassConfig& cfg)
    : m_ctx(ctx), m_descAlloc(descAlloc), m_whiteAlbedo(whiteAlbedo), m_cfg(cfg) {}

TextPass::~TextPass() {
    cleanup();
}

void TextPass::cleanup() {
    if (m_ctx && m_textSetLayout) {
        vkDestroyDescriptorSetLayout(m_ctx->device().logical(), m_textSetLayout, nullptr);
        m_textSetLayout = VK_NULL_HANDLE;
    }
}

void TextPass::prepare() {
    if (!m_cfg.enabled) return;

    auto dev = m_ctx->device().logical();

    m_textSetLayout = vk::DescriptorSetLayoutBuilder()
        .addBinding(pbr::kTextAtlasBinding,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_SHADER_STAGE_FRAGMENT_BIT)
        .build(dev);

    m_textSets.resize(m_cfg.framesInFlight, VK_NULL_HANDLE);
    for (std::uint32_t i = 0; i < m_cfg.framesInFlight; ++i) {
        m_textSets[i] = m_descAlloc->allocate(m_textSetLayout);
        VkDescriptorImageInfo ii = m_whiteAlbedo->descriptorInfo();
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = m_textSets[i];
        w.dstBinding      = pbr::kTextAtlasBinding;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo      = &ii;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }

    const VkDeviceSize cap = static_cast<VkDeviceSize>(m_cfg.maxTextGlyphsPerFrame)
                              * sizeof(vk::InstanceData);
    m_textArenas.resize(m_cfg.framesInFlight);
    for (auto& a : m_textArenas) {
        a.buf = std::make_unique<vk::Buffer>(*m_ctx, cap,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vk::BufferLocation::HostVisible);
        a.byteOffset = 0;
        a.capacity   = cap;
    }

    m_textUnitQuad = std::make_unique<vk::Mesh>(vk::Mesh::makeUnitQuad(*m_ctx));

    vk::Pipeline::CreateInfo pci{};
    pci.vertexShaderPath   = "shaders/text.vert.spv";
    pci.fragmentShaderPath = "shaders/text.frag.spv";
    pci.colorFormat        = m_cfg.colorFormat;
    pci.depthFormat        = VK_FORMAT_UNDEFINED;
    pci.depthTest          = false;
    pci.cullMode           = VK_CULL_MODE_NONE;
    pci.frontFace          = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pci.alphaBlend         = true;
    pci.vertexInput        = vk::textVertexInputDescription();
    pci.pushConstantSize   = sizeof(pbr::TextPushConstantBlock);
    pci.pushConstantStages = VK_SHADER_STAGE_FRAGMENT_BIT;
    pci.setLayouts         = { m_textSetLayout };
    m_textPipeline = std::make_unique<vk::Pipeline>(*m_ctx, pci);

    if (m_cfg.fontPath) {
        setFontFromFile(m_cfg.fontPath, m_cfg.fontPixelHeight, m_cfg.fontAtlasSize);
    }
}

void TextPass::writeTextDescriptorsForFont() {
    if (!m_font || m_textSets.empty()) return;
    auto dev = m_ctx->device().logical();
    const auto fontInfo = m_font->image().descriptorInfo();
    for (auto set : m_textSets) {
        VkDescriptorImageInfo ii = fontInfo;
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = set;
        w.dstBinding      = pbr::kTextAtlasBinding;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo      = &ii;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }
}

void TextPass::setFont(std::span<const std::byte> ttfBytes,
                      float pixelHeight,
                      std::uint32_t atlasSize) {
    if (!m_textPipeline) return;
    m_font = std::make_unique<vk::FontAtlas>(*m_ctx, ttfBytes, pixelHeight, atlasSize);
    writeTextDescriptorsForFont();
}

void TextPass::setFontFromFile(const char* path,
                              float pixelHeight,
                              std::uint32_t atlasSize) {
    auto bytes = vk::readTtfFile(path);
    setFont(bytes, pixelHeight, atlasSize);
}

void TextPass::emitTextGlyphs(std::uint32_t     frameIndex,
                             std::string_view  text,
                             math::vec2        anchorPx,
                             float             pxSize,
                             const math::vec4& color,
                             VkExtent2D        fbExtent) {
    if (!m_font) {
        throw std::runtime_error("TextPass::emitTextGlyphs: no font loaded");
    }
    if (text.empty() || fbExtent.width == 0 || fbExtent.height == 0) return;

    auto& arena = m_textArenas[frameIndex % m_cfg.framesInFlight];
    const float fbW = static_cast<float>(fbExtent.width);
    const float fbH = static_cast<float>(fbExtent.height);
    const float scale = (pxSize > 0.0f) ? (pxSize / m_font->pixelHeight()) : 1.0f;
    const float ascent     = m_font->ascent()     * scale;
    const float lineHeight = m_font->lineHeight() * scale;

    float cursorX = anchorPx.x;
    float cursorY = anchorPx.y;
    auto* dst = static_cast<std::uint8_t*>(arena.buf->mapped());

    for (char ch : text) {
        const auto cp = static_cast<std::uint32_t>(static_cast<unsigned char>(ch));
        if (cp == '\n') {
            cursorX = anchorPx.x;
            cursorY += lineHeight;
            continue;
        }
        const auto& g = m_font->glyph(cp);

        const float baselineY = cursorY + ascent;
        const float px0 = cursorX  + g.xoff * scale;
        const float py0 = baselineY + g.yoff * scale;
        const float px1 = px0 + g.quadW * scale;
        const float py1 = py0 + g.quadH * scale;

        if (g.quadW > 0.0f && g.quadH > 0.0f) {
            if (m_textGlyphCount >= m_cfg.maxTextGlyphsPerFrame) {
                throw std::runtime_error("TextPass::emitTextGlyphs: per-frame glyph budget exhausted");
            }

            vk::InstanceData inst{};
            math::mat4 M(1.0f);
            M[0][0] = 2.0f * (px1 - px0) / fbW;
            M[1][1] = 2.0f * (py1 - py0) / fbH;
            M[3][0] = 2.0f * px0 / fbW - 1.0f;
            M[3][1] = 2.0f * py0 / fbH - 1.0f;
            inst.model         = M;
            inst.baseColorTint = color;
            inst.pbrOverride   = math::vec4(g.u0, g.v0, g.u1, g.v1);

            const VkDeviceSize off = arena.byteOffset;
            std::memcpy(dst + off, &inst, sizeof(inst));
            arena.byteOffset += sizeof(inst);
            ++m_textGlyphCount;
        }
        cursorX += g.xadvance * scale;
    }
}

void TextPass::execute(const vk::FrameContext& fc) {
    executeView(fc, fc.swapchainImageView, fc.extent);
}

void TextPass::executeView(const vk::FrameContext& fc, VkImageView targetImageView, VkExtent2D targetExtent) {
    if (m_textGlyphCount == 0) return;

    VkRenderingAttachmentInfo textAtt{};
    textAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    textAtt.imageView   = targetImageView;
    textAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    textAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
    textAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{};
    ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea.extent    = targetExtent;
    ri.layerCount           = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments    = &textAtt;
    vkCmdBeginRendering(fc.cmd, &ri);

    m_textPipeline->bindAndSetViewport(fc.cmd, targetExtent);

    VkDescriptorSet ts = m_textSets[fc.frameIndex];
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m_textPipeline->layout(),
                            0, 1, &ts, 0, nullptr);

    pbr::TextPushConstantBlock tpc{};
    tpc.gammaPow = 1.0f;
    vkCmdPushConstants(fc.cmd, m_textPipeline->layout(),
                        VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, sizeof(tpc), &tpc);

    VkBuffer vbo = m_textUnitQuad->vertexBuffer();
    VkDeviceSize voff = 0;
    vkCmdBindVertexBuffers(fc.cmd, 0, 1, &vbo, &voff);
    VkBuffer ibo = m_textArenas[fc.frameIndex].buf->handle();
    VkDeviceSize ioff = 0;
    vkCmdBindVertexBuffers(fc.cmd, vk::kInstanceBinding, 1, &ibo, &ioff);

    m_textUnitQuad->draw(fc.cmd, m_textGlyphCount);

    vkCmdEndRendering(fc.cmd);
}

void TextPass::validate(std::vector<std::string>& failures) const {
    if (!m_textPipeline) {
        failures.push_back("TextPass pipeline missing");
    }
}

void TextPass::registerPasses(vk::RenderGraph& graph, const vk::FrameContext& fc, const FrameOrchestrator::ViewContext& view) {
    if (m_textGlyphCount == 0) return;

    graph.addPass(view.names->nameTextOverlay)
        .write(view.names->nameTarget, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
        .execute([this, fc, view](VkCommandBuffer cmd) {
            this->executeView(fc, view.targetImageView, view.extent);
        }).build();
}

} // namespace mgfx

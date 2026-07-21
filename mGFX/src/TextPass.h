#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/FrameLoop.h"
#include "mgfx/vk/Font.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Mesh.h"
#include "mgfx/pbr/RenderSchema.h"
#include "mgfx/math/Types.h"
#include "mgfx/IRenderPass.h"

#include <vector>
#include <memory>
#include <string_view>
#include <span>
#include "mgfx/TextPassConfig.h"
#include "mgfx/FrameOrchestrator.h"

namespace mgfx {

class TextPass : public IRenderPass {
public:
    TextPass(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, vk::Image* whiteAlbedo, const TextPassConfig& cfg);
    ~TextPass() override;

    void prepare() override;
    void cleanup() override;
    void validate(std::vector<std::string>& failures) const override;

    void setFont(std::span<const std::byte> ttfBytes, float pixelHeight, std::uint32_t atlasSize);
    void setFontFromFile(const char* path, float pixelHeight, std::uint32_t atlasSize);

    // Reset this frame slot's glyph state. MUST reset the arena's byteOffset
    // together with the count: executeView draws m_textGlyphCount instances
    // from buffer offset 0, and emitTextGlyphs writes at byteOffset — if only
    // the count resets, writes march past the buffer end (heap overflow after
    // ~maxTextGlyphsPerFrame total glyphs across ALL frames, historically the
    // "intermittent" segfault in runs long enough to cross it) while draws
    // keep reading frame-stale data at offset 0.
    void resetPerFrame(std::uint32_t frameIndex) {
        m_textGlyphCount = 0;
        if (!m_textArenas.empty()) {
            m_textArenas[frameIndex % m_cfg.framesInFlight].byteOffset = 0;
        }
    }
    void emitTextGlyphs(std::uint32_t frameIndex, std::string_view text, math::vec2 anchorPx, float pxSize, const math::vec4& color, VkExtent2D fbExtent);
    void execute(const vk::FrameContext& fc) override;
    void executeView(const vk::FrameContext& fc, VkImageView targetImageView, VkExtent2D targetExtent);
    void registerPasses(vk::RenderGraph& graph, const vk::FrameContext& fc, const FrameOrchestrator::ViewContext& view);

    bool hasFont() const { return m_font != nullptr; }
    vk::FontAtlas* font() const { return m_font.get(); }

private:
    void writeTextDescriptorsForFont();

    struct InstanceArena {
        std::unique_ptr<vk::Buffer> buf;
        VkDeviceSize                byteOffset = 0;
        VkDeviceSize                capacity   = 0;
    };

    vk::Context* m_ctx = nullptr;
    vk::DescriptorAllocator* m_descAlloc = nullptr;
    vk::Image* m_whiteAlbedo = nullptr;
    TextPassConfig m_cfg;

    std::unique_ptr<vk::FontAtlas>    m_font;
    std::unique_ptr<vk::Mesh>         m_textUnitQuad;
    VkDescriptorSetLayout             m_textSetLayout = VK_NULL_HANDLE;
    std::unique_ptr<vk::Pipeline>     m_textPipeline;
    std::vector<VkDescriptorSet>      m_textSets;            // one per frame
    std::vector<InstanceArena>        m_textArenas;          // one per frame
    std::uint32_t                     m_textGlyphCount = 0;  // queued this frame
};

} // namespace mgfx

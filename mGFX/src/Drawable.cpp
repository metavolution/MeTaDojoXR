// mgfx/src/Drawable.cpp
#include "mgfx/Engine.h"
#include "MeshPass.h"
#include "TextPass.h"
#include <cstring>
#include <stdexcept>

namespace mgfx {

// ─── Drawable ─────────────────────────────────────────────────────────────
// Phase 2.0: each call records into m_items. The engine plays the list
// back once per pipeline pass (shadow → opaque → translucent → post).
// Instance data is allocated from the per-frame arena at record time so
// both passes share the same arena slot — no double allocation, no
// callback re-entry. Phase 3.0 adds a translucent bucket (Item::translucent)
// that the opaque pass skips and the translucent pass exclusively renders.
void Drawable::draw(const vk::Mesh& mesh,
                     MaterialHandle  material,
                     const math::mat4& model,
                     const math::vec4& baseColorTint,
                     pbr::RenderMode   renderMode,
                     std::uint32_t     featureFlags,
                     bool              doubleSided,
                     bool              hasSkinning) {
    m_dq->draw(mesh, material, model, baseColorTint, renderMode, featureFlags, doubleSided, hasSkinning);
}

void Drawable::drawInstanced(const vk::Mesh& mesh,
                              MaterialHandle  material,
                              std::span<const vk::InstanceData> instances,
                              const math::mat4& groupModel,
                              const math::vec4& baseColorTint,
                              pbr::RenderMode   renderMode,
                              std::uint32_t     featureFlags,
                              bool              doubleSided,
                              bool              hasSkinning) {
    m_dq->drawInstanced(mesh, material, instances, groupModel, baseColorTint, renderMode, featureFlags, doubleSided, hasSkinning);
}

void Drawable::drawTranslucent(const vk::Mesh& mesh,
                                MaterialHandle  material,
                                const math::mat4& model,
                                const math::vec4& baseColorTint,
                                pbr::RenderMode   renderMode,
                                std::uint32_t     featureFlags,
                                bool              doubleSided,
                                bool              hasSkinning) {
    m_dq->drawTranslucent(mesh, material, model, baseColorTint, renderMode, featureFlags, doubleSided, hasSkinning);
}

void Drawable::drawTranslucentInstanced(const vk::Mesh& mesh,
                                         MaterialHandle  material,
                                         std::span<const vk::InstanceData> instances,
                                         const math::mat4& groupModel,
                                         const math::vec4& baseColorTint,
                                         pbr::RenderMode   renderMode,
                                         std::uint32_t     featureFlags,
                                         bool              doubleSided,
                                         bool              hasSkinning) {
    m_dq->drawTranslucentInstanced(mesh, material, instances, groupModel, baseColorTint, renderMode, featureFlags, doubleSided, hasSkinning);
}

void Drawable::drawText(std::string_view  text,
                         math::vec2        anchorPx,
                         float             pxSize,
                         const math::vec4& color) {
    // Drawable is a friend of Engine, so we can reach into the text arena.
    // The Engine owns lifecycle + the playback at the end of runFrame; we
    // just enqueue glyph instances here.
    //
    // When the text-overlay feature is disabled (RenderQuality::basic()),
    // the text pipeline is never built — silently drop so demo code that
    // calls drawText regardless of tier still works as a no-op.
    if (!m_engine->m_textPass) return;
    m_engine->m_textPass->emitTextGlyphs(m_dq->currentFrame(), text, anchorPx, pxSize, color, m_engine->m_currentFbExtent);
}

}  // namespace mgfx

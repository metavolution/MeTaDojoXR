#pragma once

#include <span>
#include <string_view>
#include <vector>
#include <cstdint>
#include <vulkan/vulkan.h>

#include "mgfx/math/Types.h"
#include "mgfx/pbr/Material.h"
#include "mgfx/vk/Mesh.h"
#include "mgfx/DrawQueue.h"

namespace mgfx {

class Engine;

class Drawable {
public:
    void draw(const vk::Mesh& mesh,
              MaterialHandle  material,
              const math::mat4& model,
              const math::vec4& baseColorTint = math::vec4(1.0f),
              pbr::RenderMode   renderMode    = pbr::RenderMode::Full,
              std::uint32_t     featureFlags  = 0,
              bool              doubleSided   = false,
              bool              hasSkinning   = false);

    void drawInstanced(const vk::Mesh& mesh,
                        MaterialHandle  material,
                        std::span<const vk::InstanceData> instances,
                        const math::mat4& groupModel    = math::mat4(1.0f),
                        const math::vec4& baseColorTint = math::vec4(1.0f),
                        pbr::RenderMode   renderMode    = pbr::RenderMode::Full,
                        std::uint32_t     featureFlags  = 0,
                        bool              doubleSided   = false,
                        bool              hasSkinning   = false);

    void drawTranslucent(const vk::Mesh& mesh,
                          MaterialHandle  material,
                          const math::mat4& model,
                          const math::vec4& baseColorTint = math::vec4(1.0f),
                          pbr::RenderMode   renderMode    = pbr::RenderMode::Full,
                          std::uint32_t     featureFlags  = 0,
                          bool              doubleSided   = false,
                          bool              hasSkinning   = false);

    void drawTranslucentInstanced(const vk::Mesh& mesh,
                                   MaterialHandle  material,
                                   std::span<const vk::InstanceData> instances,
                                   const math::mat4& groupModel    = math::mat4(1.0f),
                                   const math::vec4& baseColorTint = math::vec4(1.0f),
                                   pbr::RenderMode   renderMode    = pbr::RenderMode::Full,
                                   std::uint32_t     featureFlags  = 0,
                                   bool              doubleSided   = false,
                                   bool              hasSkinning   = false);

    void drawText(std::string_view text,
                   math::vec2        anchorPx,
                   float             pxSize = 0.0f,
                   const math::vec4& color  = math::vec4(1.0f));

private:
    friend class Engine;
    Drawable(Engine& e, DrawQueue& dq) : m_engine(&e), m_dq(&dq) {}

public:
    using Item = DrawQueue::Item;

private:
    Engine*    m_engine;
    DrawQueue* m_dq;
};

} // namespace mgfx

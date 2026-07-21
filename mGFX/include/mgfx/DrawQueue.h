#pragma once
#include <span>
#include <vector>
#include <memory>
#include <vulkan/vulkan.h>

#include "mgfx/math/Types.h"
#include "mgfx/MaterialLibrary.h"
#include "mgfx/vk/Mesh.h"

namespace mgfx {

namespace vk { class Buffer; class Context; }
class MaterialLibrary;
class MeshPass;

class DrawQueue {
public:
    struct Item {
        const vk::Mesh* mesh         = nullptr;
        MaterialHandle  material     = kInvalidMaterial;
        math::mat4      groupModel   = math::mat4(1.0f);
        math::vec4      baseColorTint = math::vec4(1.0f);
        pbr::RenderMode renderMode   = pbr::RenderMode::Full;
        std::uint32_t   featureFlags = 0;
        VkBuffer        instanceBuf  = VK_NULL_HANDLE;
        VkDeviceSize    instanceOffset = 0;
        std::uint32_t   instanceCount = 1;
        bool            translucent   = false;
        bool            doubleSided   = false;
        bool            alphaTestedShadow = false;
        math::BoundingSphere bounds{};
        std::uint32_t        firstIndex = 0;
        std::uint32_t        indexCount = 0;
        bool                 hasSkinning = false;
        std::uint32_t        jointOffset = 0;
        VkBuffer             dynamicVbo = VK_NULL_HANDLE;
        VkDeviceSize         dynamicVboOffset = 0;
    };

    DrawQueue(vk::Context& ctx, uint32_t framesInFlight, uint32_t maxInstancesPerFrame, MaterialLibrary* matLib, MeshPass* meshPass);
    ~DrawQueue();

    void resetPerFrame(uint32_t frameIndex);

    void draw(const vk::Mesh& mesh, MaterialHandle material, const math::mat4& model, const math::vec4& baseColorTint, pbr::RenderMode renderMode, std::uint32_t featureFlags, bool doubleSided, bool hasSkinning = false);
    void drawInstanced(const vk::Mesh& mesh, MaterialHandle material, std::span<const vk::InstanceData> instances, const math::mat4& groupModel, const math::vec4& baseColorTint, pbr::RenderMode renderMode, std::uint32_t featureFlags, bool doubleSided, bool hasSkinning = false);
    void drawTranslucent(const vk::Mesh& mesh, MaterialHandle material, const math::mat4& model, const math::vec4& baseColorTint, pbr::RenderMode renderMode, std::uint32_t featureFlags, bool doubleSided, bool hasSkinning = false);
    void drawTranslucentInstanced(const vk::Mesh& mesh, MaterialHandle material, std::span<const vk::InstanceData> instances, const math::mat4& groupModel, const math::vec4& baseColorTint, pbr::RenderMode renderMode, std::uint32_t featureFlags, bool doubleSided, bool hasSkinning = false);

    const std::vector<Item>& items() const { return m_items; }
    void takeItems(std::vector<Item>& out) { out.swap(m_items); }
    uint32_t currentFrame() const { return m_currentFrameForArena; }

private:
    struct InstanceArena {
        std::unique_ptr<vk::Buffer> buf;
        VkDeviceSize                capacity   = 0;
        VkDeviceSize                byteOffset = 0;
    };

    vk::Context* m_ctx;
    MaterialLibrary* m_matLib;
    MeshPass* m_meshPass;
    uint32_t m_currentFrameForArena = 0;

    std::vector<InstanceArena> m_instanceArenas;
    std::unique_ptr<vk::Buffer> m_identityInstanceBuf;
    std::vector<Item> m_items;
};

} // namespace mgfx

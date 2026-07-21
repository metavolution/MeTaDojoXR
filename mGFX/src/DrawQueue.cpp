#include "mgfx/DrawQueue.h"
#include "MeshPass.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/MaterialLibrary.h"

#include <cstring>
#include <stdexcept>

namespace mgfx {

DrawQueue::DrawQueue(vk::Context& ctx, uint32_t framesInFlight, uint32_t maxInstancesPerFrame, MaterialLibrary* matLib, MeshPass* meshPass)
    : m_ctx(&ctx), m_matLib(matLib), m_meshPass(meshPass) {

    const VkDeviceSize cap = static_cast<VkDeviceSize>(maxInstancesPerFrame) * sizeof(vk::InstanceData);
    m_instanceArenas.resize(framesInFlight);
    for (auto& a : m_instanceArenas) {
        a.buf = std::make_unique<vk::Buffer>(*m_ctx, cap,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vk::BufferLocation::HostVisible);
        a.byteOffset = 0;
        a.capacity   = cap;
    }

    m_identityInstanceBuf = std::make_unique<vk::Buffer>(*m_ctx,
        sizeof(vk::InstanceData),
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        vk::BufferLocation::HostVisible);
    const vk::InstanceData id = vk::kIdentityInstance;
    auto* dst = static_cast<vk::InstanceData*>(m_identityInstanceBuf->mapped());
    *dst = id;
}

DrawQueue::~DrawQueue() = default;

void DrawQueue::resetPerFrame(uint32_t frameIndex) {
    m_currentFrameForArena = frameIndex;
    m_instanceArenas[m_currentFrameForArena].byteOffset = 0;
    m_items.clear();
}

void DrawQueue::draw(const vk::Mesh& mesh,
                     MaterialHandle  material,
                     const math::mat4& model,
                     const math::vec4& baseColorTint,
                     pbr::RenderMode renderMode,
                     std::uint32_t   featureFlags,
                     bool            doubleSided,
                     bool            hasSkinning) {
    const bool materialDoubleSided =
        material < m_matLib->count() && m_matLib->get(material).doubleSided;
    const bool materialAlphaTestedShadow =
        material < m_matLib->count() && m_matLib->get(material).alphaTestedShadow;
    for (const auto& chunk : mesh.chunks()) {
        Item it{};
        it.mesh           = &mesh;
        it.material       = material;
        it.groupModel     = model;
        it.baseColorTint  = baseColorTint;
        it.renderMode     = renderMode;
        it.featureFlags   = featureFlags;
        it.instanceBuf    = m_identityInstanceBuf->handle();
        it.instanceOffset = 0;
        it.instanceCount  = 1;
        it.translucent    = false;
        it.doubleSided    = doubleSided || materialDoubleSided;
        it.alphaTestedShadow = materialAlphaTestedShadow;
        it.bounds         = chunk.bounds;
        it.firstIndex     = chunk.firstIndex;
        it.indexCount     = chunk.indexCount;
        it.hasSkinning    = hasSkinning;
        m_items.push_back(it);
    }
}

void DrawQueue::drawInstanced(const vk::Mesh& mesh,
                              MaterialHandle  material,
                              std::span<const vk::InstanceData> instances,
                              const math::mat4& groupModel,
                              const math::vec4& baseColorTint,
                              pbr::RenderMode renderMode,
                              std::uint32_t   featureFlags,
                              bool            doubleSided,
                              bool            hasSkinning) {
    if (instances.empty()) return;
    const bool materialDoubleSided =
        material < m_matLib->count() && m_matLib->get(material).doubleSided;
    const bool materialAlphaTestedShadow =
        material < m_matLib->count() && m_matLib->get(material).alphaTestedShadow;

    auto& arena = m_instanceArenas[m_currentFrameForArena];
    const VkDeviceSize bytes = sizeof(vk::InstanceData) * instances.size();
    if (arena.byteOffset + bytes > arena.capacity) {
        throw std::runtime_error(
            "DrawQueue::drawInstanced: per-frame instance arena exhausted "
            "— raise Engine::Config::maxInstancesPerFrame");
    }
    auto* dst = static_cast<std::uint8_t*>(arena.buf->mapped()) + arena.byteOffset;
    std::memcpy(dst, instances.data(), bytes);

    for (const auto& chunk : mesh.chunks()) {
        if (hasSkinning) {
            for (std::size_t i = 0; i < instances.size(); ++i) {
                Item it{};
                it.mesh           = &mesh;
                it.material       = material;
                it.groupModel     = groupModel;
                it.baseColorTint  = baseColorTint;
                it.renderMode     = renderMode;
                it.featureFlags   = featureFlags;
                it.instanceBuf    = arena.buf->handle();
                it.instanceOffset = arena.byteOffset + i * sizeof(vk::InstanceData);
                it.instanceCount  = 1;
                it.translucent    = false;
                it.doubleSided    = doubleSided || materialDoubleSided;
                it.alphaTestedShadow = materialAlphaTestedShadow;
                it.bounds         = chunk.bounds;
                it.firstIndex     = chunk.firstIndex;
                it.indexCount     = chunk.indexCount;
                it.hasSkinning    = true;
                it.jointOffset    = std::bit_cast<std::uint32_t>(instances[i].pbrOverride.z);
                m_items.push_back(it);
            }
        } else {
            Item it{};
            it.mesh           = &mesh;
            it.material       = material;
            it.groupModel     = groupModel;
            it.baseColorTint  = baseColorTint;
            it.renderMode     = renderMode;
            it.featureFlags   = featureFlags;
            it.instanceBuf    = arena.buf->handle();
            it.instanceOffset = arena.byteOffset;
            it.instanceCount  = static_cast<std::uint32_t>(instances.size());
            it.translucent    = false;
            it.doubleSided    = doubleSided || materialDoubleSided;
            it.alphaTestedShadow = materialAlphaTestedShadow;
            it.bounds         = chunk.bounds;
            it.firstIndex     = chunk.firstIndex;
            it.indexCount     = chunk.indexCount;
            it.hasSkinning    = false;
            it.jointOffset    = 0;
            m_items.push_back(it);
        }
    }
    arena.byteOffset += bytes;
}

void DrawQueue::drawTranslucent(const vk::Mesh& mesh,
                                MaterialHandle  material,
                                const math::mat4& model,
                                const math::vec4& baseColorTint,
                                pbr::RenderMode renderMode,
                                std::uint32_t   featureFlags,
                                bool            doubleSided,
                                bool            hasSkinning) {
    if (!m_meshPass->translucentPipelinesAvailable()) return;
    draw(mesh, material, model, baseColorTint, renderMode, featureFlags, doubleSided, hasSkinning);
    m_items.back().translucent = true;
}

void DrawQueue::drawTranslucentInstanced(const vk::Mesh& mesh,
                                         MaterialHandle  material,
                                         std::span<const vk::InstanceData> instances,
                                         const math::mat4& groupModel,
                                         const math::vec4& baseColorTint,
                                         pbr::RenderMode renderMode,
                                         std::uint32_t   featureFlags,
                                         bool            doubleSided,
                                         bool            hasSkinning) {
    if (!m_meshPass->translucentPipelinesAvailable()) return;
    drawInstanced(mesh, material, instances, groupModel, baseColorTint, renderMode, featureFlags, doubleSided, hasSkinning);
    m_items.back().translucent = true;
}

} // namespace mgfx

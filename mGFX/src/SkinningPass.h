#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/Pipeline.h"

#include <memory>
#include <vector>

namespace mgfx {

class SkinningPass {
public:
    struct DispatchContext {
        std::uint32_t vertexCount;
        std::uint32_t jointOffset;
        std::uint32_t inVertexOffset;
        std::uint32_t outVertexOffset;
        VkBuffer      jointBuffer;
        VkBuffer      inVertexBuffer;
        VkBuffer      outVertexBuffer;
    };

    explicit SkinningPass(vk::Context* ctx);
    ~SkinningPass();

    void prepare(std::uint32_t framesInFlight);
    void cleanup();

    // Dynamically updates descriptors and executes the skinning dispatch
    void resetPerFrame(std::uint32_t frameIndex);
    void execute(VkCommandBuffer cmd, const DispatchContext& ctx);

private:
    vk::Context* m_ctx = nullptr;
    std::vector<std::unique_ptr<vk::DescriptorAllocator>> m_frameAllocators;
    std::uint32_t m_currentFrame = 0;

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    std::unique_ptr<vk::Pipeline> m_pipeline;

    // Use push descriptors if available, or dynamically updated sets
    // Since we dispatch per-mesh, we might need multiple descriptor sets per frame, 
    // or just use PushDescriptorSets. mGFX might not have PushDescriptors exposed, 
    // so we can pre-allocate a pool or just update a set per dispatch.
    // Wait, updating a set while command buffer is in flight is unsafe!
    // We should allocate N sets per frame, or use dynamic offsets?
    // Actually, binding 0 is joints (SSBO), binding 1 is rest VBO (SSBO), binding 2 is dynamic VBO (SSBO).
    // The rest VBO changes per mesh. So we need a new descriptor set per mesh.
    // Let's allocate a pool of descriptor sets per frame.
    std::vector<VkDescriptorSet> m_descSets;
    std::uint32_t m_currentSetIndex = 0;
};

} // namespace mgfx

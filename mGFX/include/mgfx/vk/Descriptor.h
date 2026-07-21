// mgfx/vk/Descriptor.h — declarative descriptor set layout + pool helpers.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// Vulkan's descriptor model has three concepts:
//
//   VkDescriptorSetLayout — what shapes a set can have (bindings + types)
//   VkDescriptorPool      — a memory pool from which sets are allocated
//   VkDescriptorSet       — a concrete allocation, populated by vkUpdateDescriptorSets
//
// Phase 1.6 ships two small helpers around this:
//
//   DescriptorSetLayoutBuilder — fluent API to build a layout
//                                ("set 0: binding 0 UBO vert+frag, binding 1 sampler frag")
//
//   DescriptorAllocator        — owns one pool sized at construction;
//                                allocate(layout) hands out sets;
//                                resetAll() recycles the pool wholesale.
//
// Phase 2+ may grow a multi-pool grow-on-demand variant; for the cube and
// the upcoming material+light wiring we won't outgrow the simple pool.
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace mgfx::vk {

class Context;

// ─── Layout builder ──────────────────────────────────────────────────────
class DescriptorSetLayoutBuilder {
public:
    DescriptorSetLayoutBuilder& addBinding(std::uint32_t binding,
                                           VkDescriptorType type,
                                           VkShaderStageFlags stages,
                                           std::uint32_t count = 1);

    VkDescriptorSetLayout build(VkDevice device) const;

private:
    std::vector<VkDescriptorSetLayoutBinding> m_bindings;
};

// ─── Pool wrapper ────────────────────────────────────────────────────────
class DescriptorAllocator {
public:
    DescriptorAllocator(Context& ctx,
                        std::uint32_t maxSets,
                        const std::vector<VkDescriptorPoolSize>& sizes);
    ~DescriptorAllocator();

    DescriptorAllocator(const DescriptorAllocator&)            = delete;
    DescriptorAllocator& operator=(const DescriptorAllocator&) = delete;

    VkDescriptorSet allocate(VkDescriptorSetLayout layout);
    void            reset();
    VkDescriptorPool handle() const noexcept { return m_pool; }

private:
    Context*         m_ctx  = nullptr;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
};

}  // namespace mgfx::vk

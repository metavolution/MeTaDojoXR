// Descriptor.cpp — descriptor layout builder + pool allocator.

#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Common.h"

namespace mgfx::vk {

DescriptorSetLayoutBuilder& DescriptorSetLayoutBuilder::addBinding(
        std::uint32_t binding, VkDescriptorType type,
        VkShaderStageFlags stages, std::uint32_t count) {
    VkDescriptorSetLayoutBinding b{};
    b.binding         = binding;
    b.descriptorType  = type;
    b.descriptorCount = count;
    b.stageFlags      = stages;
    m_bindings.push_back(b);
    return *this;
}

VkDescriptorSetLayout DescriptorSetLayoutBuilder::build(VkDevice device) const {
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = static_cast<std::uint32_t>(m_bindings.size());
    ci.pBindings    = m_bindings.data();

    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &ci, nullptr, &layout));
    return layout;
}

DescriptorAllocator::DescriptorAllocator(Context& ctx, std::uint32_t maxSets,
        const std::vector<VkDescriptorPoolSize>& sizes)
    : m_ctx(&ctx) {

    VkDescriptorPoolCreateInfo ci{};
    ci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    ci.maxSets       = maxSets;
    ci.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
    ci.pPoolSizes    = sizes.data();
    VK_CHECK(vkCreateDescriptorPool(ctx.device().logical(), &ci, nullptr, &m_pool));
}

DescriptorAllocator::~DescriptorAllocator() {
    if (!m_ctx || !m_pool) return;
    auto dev = m_ctx->device().logical();
    if (dev != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(dev, m_pool, nullptr);
    }
    m_pool = VK_NULL_HANDLE;
}

VkDescriptorSet DescriptorAllocator::allocate(VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool     = m_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts        = &layout;

    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(m_ctx->device().logical(), &ai, &set));
    return set;
}

void DescriptorAllocator::reset() {
    if (m_ctx && m_pool) {
        VK_CHECK(vkResetDescriptorPool(m_ctx->device().logical(), m_pool, 0));
    }
}

}  // namespace mgfx::vk

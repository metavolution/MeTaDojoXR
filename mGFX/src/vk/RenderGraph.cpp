// src/vk/RenderGraph.cpp
#include "RenderGraph.h"

#include <stdexcept>
#include <algorithm>

namespace mgfx::vk {
ResourceID RenderGraph::registerImage(std::string_view name, VkImage image, VkImageAspectFlags aspectMask, ResourceState initialState) {
    auto it = m_resourceMap.find(name);
    if (it != m_resourceMap.end()) {
        ResourceID id = it->second;
        m_resources[id].image = image;
        m_resources[id].currentState = initialState;
        return id;
    } else {
        ResourceID id = m_resources.size();
        RenderResource res;
        res.name = std::string(name);
        res.type = ResourceType::Image;
        res.image = image;
        res.currentState = initialState;
        m_resources.push_back(res);
        m_resourceMap[res.name] = id;
        return id;
    }
}

ResourceID RenderGraph::registerBuffer(std::string_view name, VkBuffer buffer, ResourceState initialState) {
    auto it = m_resourceMap.find(name);
    if (it != m_resourceMap.end()) {
        ResourceID id = it->second;
        m_resources[id].buffer = buffer;
        m_resources[id].currentState = initialState;
        return id;
    } else {
        ResourceID id = m_resources.size();
        RenderResource res;
        res.name = std::string(name);
        res.type = ResourceType::Buffer;
        res.buffer = buffer;
        res.currentState = initialState;
        m_resources.push_back(res);
        m_resourceMap[res.name] = id;
        return id;
    }
}

ResourceID RenderGraph::getResourceId(std::string_view name) const {
    auto it = m_resourceMap.find(name);
    if (it == m_resourceMap.end()) {
        throw std::runtime_error("RenderGraph: Unregistered resource requested: " + std::string(name));
    }
    return it->second;
}

RenderGraph::PassBuilder& RenderGraph::PassBuilder::read(std::string_view resourceName, VkImageLayout layout, VkPipelineStageFlags2 stageMask, VkAccessFlags2 accessMask, VkImageAspectFlags aspectMask) {
    m_pass.reads.push_back({m_graph.getResourceId(resourceName), {layout, stageMask, accessMask, aspectMask}});
    return *this;
}

RenderGraph::PassBuilder& RenderGraph::PassBuilder::write(std::string_view resourceName, VkImageLayout layout, VkPipelineStageFlags2 stageMask, VkAccessFlags2 accessMask, VkImageAspectFlags aspectMask) {
    m_pass.writes.push_back({m_graph.getResourceId(resourceName), {layout, stageMask, accessMask, aspectMask}});
    return *this;
}

RenderGraph::PassBuilder& RenderGraph::PassBuilder::readBuffer(std::string_view resourceName, VkPipelineStageFlags2 stageMask, VkAccessFlags2 accessMask) {
    m_pass.reads.push_back({m_graph.getResourceId(resourceName), {VK_IMAGE_LAYOUT_UNDEFINED, stageMask, accessMask, 0}});
    return *this;
}

RenderGraph::PassBuilder& RenderGraph::PassBuilder::writeBuffer(std::string_view resourceName, VkPipelineStageFlags2 stageMask, VkAccessFlags2 accessMask) {
    m_pass.writes.push_back({m_graph.getResourceId(resourceName), {VK_IMAGE_LAYOUT_UNDEFINED, stageMask, accessMask, 0}});
    return *this;
}

RenderGraph::PassBuilder& RenderGraph::PassBuilder::execute(std::function<void(VkCommandBuffer)> callback) {
    m_pass.executeCallback = std::move(callback);
    return *this;
}

// void RenderGraph::PassBuilder::build() {
// }

RenderGraph::PassBuilder RenderGraph::addPass(std::string_view name) {
    if (m_passCount >= m_passes.size()) {
        m_passes.push_back(RenderPassDef{});
    }
    RenderPassDef& pass = m_passes[m_passCount++];
    if (pass.name != name) {
        pass.name = std::string(name);
    }
    pass.reads.clear();
    pass.writes.clear();
    pass.executeCallback = nullptr;
    return PassBuilder(*this, pass);
}

void RenderGraph::compile() {
    if (m_barriersBeforePass.size() < m_passCount) {
        m_barriersBeforePass.resize(m_passCount);
    }
    for (size_t i = 0; i < m_passCount; ++i) {
        m_barriersBeforePass[i].imageBarriers.clear();
        m_barriersBeforePass[i].bufferBarriers.clear();
    }
    // EDUCATIONAL: To maximize performance, we allocate a flat array for resource states
    // instead of creating an unordered_map inside the tight pass loop. This turns 
    // O(1) amortized hash lookups into O(1) guaranteed array indexing, saving 
    // substantial CPU time per frame. We keep track of which resources were touched 
    // in this pass using `m_compileActiveResources` to quickly clear them for the next pass.
    // By keeping these vectors as class members, we prevent per-frame dynamic allocations.
    if (m_compilePassAccesses.size() < m_resources.size()) {
        m_compilePassAccesses.resize(m_resources.size());
    }
    m_compileActiveResources.reserve(16);

    // Iterate through passes and resources to infer barriers
    for (size_t i = 0; i < m_passCount; ++i) {
        const auto& pass = m_passes[i];
        
        // Ensure our flat array is large enough in case new resources were added
        if (m_compilePassAccesses.size() < m_resources.size()) {
            m_compilePassAccesses.resize(m_resources.size());
        }
        
        m_compileActiveResources.clear();
        
        for (const auto& read : pass.reads) {
            ResourceID resId = read.first;
            auto& state = m_compilePassAccesses[resId];
            
            // If this is the first access in this pass, mark it as active
            if (state.stageMask == VK_PIPELINE_STAGE_2_NONE && state.accessMask == VK_ACCESS_2_NONE) {
                m_compileActiveResources.push_back(resId);
                state.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            }
            
            // Reads typically establish the layout if not written later
            if (state.layout == VK_IMAGE_LAYOUT_UNDEFINED) state.layout = read.second.layout;
            state.stageMask |= read.second.stageMask;
            state.accessMask |= read.second.accessMask;
            state.aspectMask |= read.second.aspectMask;
        }
        
        for (const auto& write : pass.writes) {
            ResourceID resId = write.first;
            auto& state = m_compilePassAccesses[resId];
            
            // If this is the first access in this pass, mark it as active
            if (state.stageMask == VK_PIPELINE_STAGE_2_NONE && state.accessMask == VK_ACCESS_2_NONE) {
                m_compileActiveResources.push_back(resId);
                state.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            }
            
            state.layout = write.second.layout; // Writes determine the final layout for the pass
            state.stageMask |= write.second.stageMask;
            state.accessMask |= write.second.accessMask;
            state.aspectMask |= write.second.aspectMask;
        }

        for (ResourceID resId : m_compileActiveResources) {
            if (resId >= m_resources.size()) {
                throw std::runtime_error("RenderGraph::compile: Invalid ResourceID requested: " + std::to_string(resId));
            }
            
            const auto& requestedState = m_compilePassAccesses[resId];
            auto& res = m_resources[resId];
            bool needsBarrier = false;
            
            if (res.type == ResourceType::Image) {
                bool layoutChanged = res.currentState.layout != requestedState.layout;
                needsBarrier = layoutChanged || 
                                    (res.currentState.accessMask & VK_ACCESS_2_MEMORY_WRITE_BIT) ||
                                    (requestedState.accessMask & VK_ACCESS_2_MEMORY_WRITE_BIT);

                if (needsBarrier) {
                    VkImageMemoryBarrier2 barrier{};
                    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    barrier.srcStageMask = res.currentState.stageMask ? res.currentState.stageMask : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                    barrier.srcAccessMask = res.currentState.accessMask;
                    barrier.dstStageMask = requestedState.stageMask;
                    barrier.dstAccessMask = requestedState.accessMask;
                    barrier.oldLayout = res.currentState.layout;
                    barrier.newLayout = requestedState.layout;
                    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.image = res.image;
                    barrier.subresourceRange.aspectMask = requestedState.aspectMask;
                    barrier.subresourceRange.baseMipLevel = 0;
                    barrier.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
                    barrier.subresourceRange.baseArrayLayer = 0;
                    barrier.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;

                    m_barriersBeforePass[i].imageBarriers.push_back(barrier);
                }
            } else if (res.type == ResourceType::Buffer) {
                needsBarrier = (res.currentState.accessMask & VK_ACCESS_2_MEMORY_WRITE_BIT) ||
                               (requestedState.accessMask & VK_ACCESS_2_MEMORY_WRITE_BIT);

                if (needsBarrier) {
                    VkBufferMemoryBarrier2 barrier{};
                    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                    barrier.srcStageMask = res.currentState.stageMask ? res.currentState.stageMask : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                    barrier.srcAccessMask = res.currentState.accessMask;
                    barrier.dstStageMask = requestedState.stageMask;
                    barrier.dstAccessMask = requestedState.accessMask;
                    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.buffer = res.buffer;
                    barrier.offset = 0;
                    barrier.size = VK_WHOLE_SIZE;

                    m_barriersBeforePass[i].bufferBarriers.push_back(barrier);
                }
            }
            
            if (needsBarrier) {
                res.currentState = requestedState;
            } else {
                // EDUCATIONAL: Fault-Tolerant Execution Flow
                // If a barrier is not needed (e.g., Read after Read), we MUST still accumulate 
                // the stage and access masks. Otherwise, a subsequent Write would only wait 
                // for the first Reader and cause a data race with the second Reader.
                res.currentState.stageMask |= requestedState.stageMask;
                res.currentState.accessMask |= requestedState.accessMask;
            }
            
            // Clear the tracked state for this resource so it's fresh for the next pass
            m_compilePassAccesses[resId] = ResourceState{};
        }
    }
}

void RenderGraph::execute(VkCommandBuffer cmd) {
    for (size_t i = 0; i < m_passCount; ++i) {
        const auto& barriers = m_barriersBeforePass[i];
        if (!barriers.imageBarriers.empty() || !barriers.bufferBarriers.empty()) {
            VkDependencyInfo depInfo{};
            depInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            depInfo.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.imageBarriers.size());
            depInfo.pImageMemoryBarriers = barriers.imageBarriers.data();
            depInfo.bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.bufferBarriers.size());
            depInfo.pBufferMemoryBarriers = barriers.bufferBarriers.data();
            vkCmdPipelineBarrier2(cmd, &depInfo);
        }

        if (m_passes[i].executeCallback) {
            m_passes[i].executeCallback(cmd);
        }
    }
}

void RenderGraph::reset() {
    // EDUCATIONAL: We clear the passes but intentionally leave m_barriersBeforePass
    // alone. By NOT clearing it, we preserve the capacity of the inner barrier
    // vectors (imageBarriers and bufferBarriers) across frames, completely 
    // eliminating per-frame dynamic memory allocation for Vulkan barriers.
    // We also use m_passCount to reuse RenderPassDef capacities instead of
    // m_passes.clear() which would destroy inner string and vector allocations.
    m_passCount = 0;
}

} // namespace mgfx::vk

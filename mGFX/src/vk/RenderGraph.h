// src/vk/RenderGraph.h
#pragma once

#include <vulkan/vulkan.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <functional>
#include <cstdint>

namespace mgfx::vk {

enum class ResourceType {
    Image,
    Buffer
};

// EDUCATIONAL: Using a strongly typed integer ID (ResourceID) for resource tracking
// instead of strings entirely eliminates per-frame string allocation, hashing, and 
// lookup overhead during the render graph compile phase. This ensures maximum 
// performance and fault-tolerant execution flow.
using ResourceID = size_t;

struct ResourceState {
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 stageMask = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 accessMask = VK_ACCESS_2_NONE;
    VkImageAspectFlags aspectMask = 0;
};

struct RenderResource {
    std::string name;
    ResourceType type;
    VkImage image = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    ResourceState currentState;
};

struct RenderPassDef {
    std::string name;
    std::vector<std::pair<ResourceID, ResourceState>> reads;
    std::vector<std::pair<ResourceID, ResourceState>> writes;
    std::function<void(VkCommandBuffer)> executeCallback;
};

// EDUCATIONAL: The RenderGraph abstracts Vulkan synchronization (barriers) by
// analyzing resource dependencies between passes. It builds a directed sequence
// of operations, automatically injecting VkImageMemoryBarrier2 where needed.
class RenderGraph {
public:
    RenderGraph() = default;

    // Register a persistent resource that the graph will track and transition. Returns its ID.
    ResourceID registerImage(std::string_view name, VkImage image, VkImageAspectFlags aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, ResourceState initialState = {});
    
    // Register a persistent buffer resource. Returns its ID.
    ResourceID registerBuffer(std::string_view name, VkBuffer buffer, ResourceState initialState = {});
    
    // Get ResourceID by name
    ResourceID getResourceId(std::string_view name) const;
    
    // Create a new pass builder
    class PassBuilder {
    public:
        PassBuilder(RenderGraph& graph, RenderPassDef& pass) : m_graph(graph), m_pass(pass) {}
        
        PassBuilder& read(std::string_view resourceName, VkImageLayout layout, VkPipelineStageFlags2 stageMask, VkAccessFlags2 accessMask, VkImageAspectFlags aspectMask = VK_IMAGE_ASPECT_COLOR_BIT);
        PassBuilder& write(std::string_view resourceName, VkImageLayout layout, VkPipelineStageFlags2 stageMask, VkAccessFlags2 accessMask, VkImageAspectFlags aspectMask = VK_IMAGE_ASPECT_COLOR_BIT);
        PassBuilder& readBuffer(std::string_view resourceName, VkPipelineStageFlags2 stageMask, VkAccessFlags2 accessMask);
        PassBuilder& writeBuffer(std::string_view resourceName, VkPipelineStageFlags2 stageMask, VkAccessFlags2 accessMask);
        PassBuilder& execute(std::function<void(VkCommandBuffer)> callback);
        
        void build() {}
    private:
        RenderGraph& m_graph;
        RenderPassDef& m_pass;
    };

    PassBuilder addPass(std::string_view name);

    // Compile the graph: infers barriers.
    // Call once per frame before execution.
    void compile();

    // Execute the ordered passes and inject barriers automatically.
    void execute(VkCommandBuffer cmd);

    // Reset the graph structure (resources are kept, but passes are cleared)
    void reset();

private:
    // EDUCATIONAL: Using a flat vector indexed by ResourceID guarantees O(1) direct 
    // memory access. This is cache-friendly and outperforms hash maps drastically.
    std::vector<RenderResource> m_resources;
    
    // EDUCATIONAL: Using a transparent string hash allows us to perform unordered_map lookups
    // with std::string_view without allocating temporary std::string objects.
    // This is crucial for per-frame performance when looking up resource IDs.
    struct StringHash {
        using is_transparent = void;
        size_t operator()(std::string_view txt) const {
            return std::hash<std::string_view>{}(txt);
        }
    };
    std::unordered_map<std::string, ResourceID, StringHash, std::equal_to<>> m_resourceMap;
    std::vector<RenderPassDef> m_passes;
    size_t m_passCount = 0;
    
    struct BarrierInjection {
        std::vector<VkImageMemoryBarrier2> imageBarriers;
        std::vector<VkBufferMemoryBarrier2> bufferBarriers;
    };
    // Mapped by pass index
    std::vector<BarrierInjection> m_barriersBeforePass;
    
    // EDUCATIONAL: Cached vectors to prevent per-frame dynamic allocations during compile()
    std::vector<ResourceState> m_compilePassAccesses;
    std::vector<ResourceID> m_compileActiveResources;
};

} // namespace mgfx::vk


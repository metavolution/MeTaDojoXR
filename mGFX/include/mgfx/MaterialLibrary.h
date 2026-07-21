#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Image.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/pbr/Material.h"
#include "mgfx/pbr/MaterialPack.h"
#include "mgfx/pbr/RenderSchema.h"

#include <vector>
#include <memory>
#include <unordered_map>
#include <cstring>

namespace mgfx {

using MaterialHandle = std::uint32_t;
constexpr MaterialHandle kInvalidMaterial = ~0u;

struct MaterialTextureInputs {
    const vk::Image* albedo               = nullptr;
    const vk::Image* normal               = nullptr;
    const vk::Image* mrao                 = nullptr;
    const vk::Image* occlusion            = nullptr;
    const vk::Image* emissive             = nullptr;
    const vk::Image* transmission         = nullptr;
    const vk::Image* specular             = nullptr;
    const vk::Image* specularColor        = nullptr;
    const vk::Image* thickness            = nullptr;
    const vk::Image* iridescence          = nullptr;
    const vk::Image* iridescenceThickness = nullptr;
    const vk::Image* sheenColor           = nullptr;
    const vk::Image* sheenRoughness       = nullptr;
    const vk::Image* clearcoat            = nullptr;
    const vk::Image* clearcoatRoughness   = nullptr;
    const vk::Image* clearcoatNormal      = nullptr;
    const vk::Image* anisotropy           = nullptr;
    const vk::Image* height               = nullptr;
};

struct MaterialKey {
    pbr::PackedMaterialUBO ubo;
    bool doubleSided;
    bool alphaTestedShadow;
    const vk::Image* textures[pbr::kImplementedMaterialTextureSamplerCount];

    bool operator==(const MaterialKey& o) const noexcept {
        return std::memcmp(this, &o, sizeof(MaterialKey)) == 0;
    }
};

// EDUCATIONAL: Using std::string_view for hashing memory-contiguous structures 
// is drastically faster than byte-by-byte loops. Because we explicitly zero-pad 
// the MaterialKey via memset during construction, the struct representation is 
// strictly deterministic, allowing us to safely use fast block memory operations 
// (memcmp and string_view hashing) for the descriptor cache.
struct MaterialKeyHash {
    std::size_t operator()(const MaterialKey& key) const noexcept {
        return std::hash<std::string_view>{}(std::string_view(reinterpret_cast<const char*>(&key), sizeof(key)));
    }
};

struct MaterialEntry {
    std::unique_ptr<vk::Buffer> ubo;
    VkDescriptorSet             set = VK_NULL_HANDLE;
    bool                        doubleSided = false;
    bool                        alphaTestedShadow = false;
    MaterialKey                 key;
    std::uint32_t               refCount = 0;
};

struct MaterialLibraryConfig {
    std::uint32_t maxMaterials = 64;
    VkDescriptorSetLayout materialSetLayout = VK_NULL_HANDLE;
};

class MaterialLibrary {
public:
    MaterialLibrary(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, const MaterialLibraryConfig& cfg);
    ~MaterialLibrary() = default;

    MaterialHandle createMaterial(const pbr::Material& m,
                                  const vk::Image* albedo    = nullptr,
                                  const vk::Image* normal    = nullptr,
                                  const vk::Image* mrao      = nullptr,
                                  const vk::Image* occlusion = nullptr,
                                  const vk::Image* emissive  = nullptr);

    MaterialHandle createMaterial(const pbr::Material& m,
                                  const MaterialTextureInputs& textures);

    void updateMaterial(MaterialHandle h, const pbr::Material& m);
    void updateMaterialTextures(MaterialHandle h, const MaterialTextureInputs& textures);

    void releaseMaterial(MaterialHandle h);

    const MaterialEntry& get(MaterialHandle handle) const {
        return m_materials[handle];
    }

    std::uint32_t count() const {
        return static_cast<std::uint32_t>(m_materials.size());
    }

private:
    void initMaterialStubs();

    vk::Context* m_ctx = nullptr;
    vk::DescriptorAllocator* m_descAlloc = nullptr;
    MaterialLibraryConfig m_cfg;

    std::unique_ptr<vk::Image> m_neutralNormal;
    std::unique_ptr<vk::Image> m_whiteAlbedo;
    std::unique_ptr<vk::Image> m_whiteLinear;
    std::unique_ptr<vk::Image> m_anisotropyNeutral;

    std::vector<MaterialEntry> m_materials;
    std::unordered_map<MaterialKey, MaterialHandle, MaterialKeyHash> m_materialCache;
    std::vector<MaterialHandle> m_freeList;
};

} // namespace mgfx

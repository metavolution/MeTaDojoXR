#include "mgfx/MaterialLibrary.h"
#include <stdexcept>

namespace mgfx {

constexpr std::array<std::uint8_t, 4> kWhiteRGBA = { 0xFFu, 0xFFu, 0xFFu, 0xFFu };
constexpr std::array<std::uint8_t, 4> kNeutralNormalRGBA = { 0x80u, 0x80u, 0xFFu, 0xFFu };
constexpr std::array<std::uint8_t, 4> kAnisotropyNeutralRGBA = { 0xFFu, 0x80u, 0xFFu, 0xFFu };

void MaterialLibrary::initMaterialStubs() {
    m_neutralNormal = std::make_unique<vk::Image>(*m_ctx, vk::Image::CreateInfo{
        .width = 1, .height = 1,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
    });
    m_neutralNormal->uploadStaged(kNeutralNormalRGBA.data(), kNeutralNormalRGBA.size());

    m_whiteLinear = std::make_unique<vk::Image>(*m_ctx, vk::Image::CreateInfo{
        .width = 1, .height = 1,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
    });
    m_whiteLinear->uploadStaged(kWhiteRGBA.data(), kWhiteRGBA.size());

    // Alias whiteAlbedo to whiteLinear for now since they are structurally identical
    m_whiteAlbedo = std::make_unique<vk::Image>(*m_ctx, vk::Image::CreateInfo{
        .width = 1, .height = 1,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
    });
    m_whiteAlbedo->uploadStaged(kWhiteRGBA.data(), kWhiteRGBA.size());

    m_anisotropyNeutral = std::make_unique<vk::Image>(*m_ctx, vk::Image::CreateInfo{
        .width = 1, .height = 1,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
    });
    m_anisotropyNeutral->uploadStaged(kAnisotropyNeutralRGBA.data(), kAnisotropyNeutralRGBA.size());
}

MaterialLibrary::MaterialLibrary(vk::Context* ctx, vk::DescriptorAllocator* descAlloc, const MaterialLibraryConfig& cfg)
    : m_ctx(ctx), m_descAlloc(descAlloc), m_cfg(cfg) {
    m_materials.reserve(cfg.maxMaterials);
    initMaterialStubs();
}

MaterialHandle MaterialLibrary::createMaterial(const pbr::Material& m,
                                        const vk::Image* albedo,
                                        const vk::Image* normal,
                                        const vk::Image* mrao,
                                        const vk::Image* occlusion,
                                        const vk::Image* emissive) {
    MaterialTextureInputs textures{};
    textures.albedo    = albedo;
    textures.normal    = normal;
    textures.mrao      = mrao;
    textures.occlusion = occlusion;
    textures.emissive  = emissive;
    return createMaterial(m, textures);
}

MaterialHandle MaterialLibrary::createMaterial(const pbr::Material& m,
                                        const MaterialTextureInputs& textures) {
    if (m_materials.size() >= m_cfg.maxMaterials) {
        throw std::runtime_error(
            "MaterialLibrary::createMaterial: exceeded maxMaterials");
    }

    MaterialKey key{};
    std::memset(&key, 0, sizeof(key)); // Zero padding just in case
    key.ubo = pbr::pack(m);
    key.doubleSided = m.doubleSided;
    key.alphaTestedShadow = (m.alphaMode == pbr::AlphaMode::Mask);
    key.textures[0] = textures.albedo;
    key.textures[1] = textures.normal;
    key.textures[2] = textures.mrao;
    key.textures[3] = textures.emissive;
    key.textures[4] = textures.occlusion;
    key.textures[5] = textures.transmission;
    key.textures[6] = textures.specular;
    key.textures[7] = textures.specularColor;
    key.textures[8] = textures.thickness;
    key.textures[9] = textures.iridescence;
    key.textures[10] = textures.iridescenceThickness;
    key.textures[11] = textures.sheenColor;
    key.textures[12] = textures.sheenRoughness;
    key.textures[13] = textures.clearcoat;
    key.textures[14] = textures.clearcoatRoughness;
    key.textures[15] = textures.clearcoatNormal;
    key.textures[16] = textures.anisotropy;
    key.textures[17] = textures.height;

    if (auto it = m_materialCache.find(key); it != m_materialCache.end()) {
        m_materials[it->second].refCount++;
        return it->second;
    }

    MaterialHandle handle;
    if (!m_freeList.empty()) {
        handle = m_freeList.back();
        m_freeList.pop_back();
    } else {
        if (m_materials.size() >= m_cfg.maxMaterials) {
            throw std::runtime_error("MaterialLibrary::createMaterial: exceeded maxMaterials");
        }
        handle = static_cast<MaterialHandle>(m_materials.size());
        m_materials.push_back(MaterialEntry{});
    }

    auto& e = m_materials[handle];
    e.key = key;
    e.refCount = 1;

    if (!e.ubo) {
        e.ubo = std::make_unique<vk::Buffer>(
            *m_ctx, sizeof(pbr::PackedMaterialUBO),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, vk::BufferLocation::HostVisible);
    }
    e.doubleSided = key.doubleSided;
    e.alphaTestedShadow = key.alphaTestedShadow;
    e.ubo->write(&key.ubo, sizeof(key.ubo));

    if (!e.set) {
        e.set = m_descAlloc->allocate(m_cfg.materialSetLayout);
    }

    struct Wire {
        std::uint32_t    binding;
        const vk::Image* input;
        const vk::Image* stub;
    };
    const Wire wires[] = {
        { pbr::kAlbedoBinding,           textures.albedo,               m_whiteAlbedo.get()    },
        { pbr::kNormalBinding,           textures.normal,               m_neutralNormal.get()  },
        { pbr::kMraoBinding,             textures.mrao,                 m_whiteLinear.get()    },
        { pbr::kEmissiveBinding,         textures.emissive,             m_whiteAlbedo.get()    },
        { pbr::kOcclusionBinding,        textures.occlusion,            m_whiteLinear.get()    },
        { pbr::kTransmissionBinding,     textures.transmission,         m_whiteLinear.get()    },
        { pbr::kSpecularBinding,         textures.specular,             m_whiteLinear.get()    },
        { pbr::kSpecularColorBinding,    textures.specularColor,        m_whiteLinear.get()    },
        { pbr::kThicknessBinding,        textures.thickness,            m_whiteLinear.get()    },
        { pbr::kIridescenceBinding,      textures.iridescence,          m_whiteLinear.get()    },
        { pbr::kIridescenceThicknessBinding, textures.iridescenceThickness, m_whiteLinear.get() },
        { pbr::kSheenColorBinding,       textures.sheenColor,           m_whiteAlbedo.get()    },
        { pbr::kSheenRoughnessBinding,   textures.sheenRoughness,       m_whiteLinear.get()    },
        { pbr::kClearcoatBinding,        textures.clearcoat,            m_whiteLinear.get()    },
        { pbr::kClearcoatRoughnessBinding, textures.clearcoatRoughness, m_whiteLinear.get()    },
        { pbr::kClearcoatNormalBinding,  textures.clearcoatNormal,      m_neutralNormal.get()  },
        { pbr::kAnisotropyBinding,       textures.anisotropy,           m_anisotropyNeutral.get() },
        { pbr::kHeightBinding,           textures.height,               m_whiteLinear.get()    },
    };

    static_assert(std::size(wires) == pbr::kImplementedMaterialTextureSamplerCount,
                  "Wire array length must match schema implemented texture count");

    VkDescriptorBufferInfo mBI{};
    mBI.buffer = e.ubo->handle();
    mBI.range  = sizeof(pbr::PackedMaterialUBO);

    std::array<VkDescriptorImageInfo, std::size(wires)> imageInfos{};
    for (std::size_t i = 0; i < std::size(wires); ++i) {
        const auto& wire = wires[i];
        imageInfos[i] = (wire.input ? *wire.input : *wire.stub).descriptorInfo();
    }

    VkWriteDescriptorSet w[1 + std::size(wires)]{};
    for (auto& wi : w) wi.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet          = e.set;
    w[0].dstBinding      = pbr::kMaterialScalarsBinding;
    w[0].descriptorCount = 1;
    w[0].descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w[0].pBufferInfo     = &mBI;
    for (std::size_t i = 0; i < std::size(wires); ++i) {
        auto& wi          = w[1 + i];
        wi.dstSet         = e.set;
        wi.dstBinding     = wires[i].binding;
        wi.descriptorCount = 1;
        wi.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wi.pImageInfo      = &imageInfos[i];
    }
    vkUpdateDescriptorSets(m_ctx->device().logical(),
                            static_cast<std::uint32_t>(std::size(w)),
                            w, 0, nullptr);

    m_materialCache.insert({key, handle});

    return handle;
}

void MaterialLibrary::releaseMaterial(MaterialHandle h) {
    if (h >= m_materials.size() || m_materials[h].refCount == 0) return;
    
    if (--m_materials[h].refCount == 0) {
        m_materialCache.erase(m_materials[h].key);
        m_freeList.push_back(h);
    }
}

void MaterialLibrary::updateMaterial(MaterialHandle h, const pbr::Material& m) {
    if (h >= static_cast<MaterialHandle>(m_materials.size())) return;
    m_materials[h].doubleSided = m.doubleSided;
    m_materials[h].alphaTestedShadow = (m.alphaMode == pbr::AlphaMode::Mask);
    const auto packed = pbr::pack(m);
    m_materials[h].ubo->write(&packed, sizeof(packed));
}

void MaterialLibrary::updateMaterialTextures(MaterialHandle h, const MaterialTextureInputs& textures) {
    if (h >= static_cast<MaterialHandle>(m_materials.size())) return;
    auto& e = m_materials[h];
    if (e.refCount == 0 || !e.set) return;

    struct Wire {
        std::uint32_t    binding;
        const vk::Image* input;
        const vk::Image* stub;
    };
    const Wire wires[] = {
        { pbr::kAlbedoBinding,           textures.albedo,               m_whiteAlbedo.get()    },
        { pbr::kNormalBinding,           textures.normal,               m_neutralNormal.get()  },
        { pbr::kMraoBinding,             textures.mrao,                 m_whiteLinear.get()    },
        { pbr::kEmissiveBinding,         textures.emissive,             m_whiteAlbedo.get()    },
        { pbr::kOcclusionBinding,        textures.occlusion,            m_whiteLinear.get()    },
        { pbr::kTransmissionBinding,     textures.transmission,         m_whiteLinear.get()    },
        { pbr::kSpecularBinding,         textures.specular,             m_whiteLinear.get()    },
        { pbr::kSpecularColorBinding,    textures.specularColor,        m_whiteLinear.get()    },
        { pbr::kThicknessBinding,        textures.thickness,            m_whiteLinear.get()    },
        { pbr::kIridescenceBinding,      textures.iridescence,          m_whiteLinear.get()    },
        { pbr::kIridescenceThicknessBinding, textures.iridescenceThickness, m_whiteLinear.get() },
        { pbr::kSheenColorBinding,       textures.sheenColor,           m_whiteAlbedo.get()    },
        { pbr::kSheenRoughnessBinding,   textures.sheenRoughness,       m_whiteLinear.get()    },
        { pbr::kClearcoatBinding,        textures.clearcoat,            m_whiteLinear.get()    },
        { pbr::kClearcoatRoughnessBinding, textures.clearcoatRoughness, m_whiteLinear.get()    },
        { pbr::kClearcoatNormalBinding,  textures.clearcoatNormal,      m_neutralNormal.get()  },
        { pbr::kAnisotropyBinding,       textures.anisotropy,           m_anisotropyNeutral.get() },
        { pbr::kHeightBinding,           textures.height,               m_whiteLinear.get()    },
    };

    std::array<VkDescriptorImageInfo, std::size(wires)> imageInfos{};
    for (std::size_t i = 0; i < std::size(wires); ++i) {
        const auto& wire = wires[i];
        imageInfos[i] = (wire.input ? *wire.input : *wire.stub).descriptorInfo();
    }

    VkWriteDescriptorSet w[std::size(wires)]{};
    for (std::size_t i = 0; i < std::size(wires); ++i) {
        auto& wi = w[i];
        wi.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wi.dstSet = e.set;
        wi.dstBinding = wires[i].binding;
        wi.descriptorCount = 1;
        wi.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wi.pImageInfo = &imageInfos[i];
    }
    vkUpdateDescriptorSets(m_ctx->device().logical(),
                           static_cast<std::uint32_t>(std::size(w)),
                           w, 0, nullptr);
}

} // namespace mgfx

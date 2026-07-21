// MaterialPack.cpp — Material → PackedMaterialUBO
//
// One pack site, one shape. Every assignment is a 1-line write of a
// material field into the std140 layout described in MaterialPack.h.
// If you find yourself adding logic here beyond direct assignment, ask
// whether it should live in the BRDF host reference instead.

#include "mgfx/pbr/MaterialPack.h"

#include "mgfx/pbr/Material.h"

namespace mgfx::pbr {

PackedMaterialUBO pack(const Material& m) {
    PackedMaterialUBO u{};

    u.baseColorFactor = m.baseColorFactor;

    u.mraoUnlit = math::vec4(
        m.metallic,
        m.roughness,
        m.occlusionStrength,
        m.unlit ? kUnlitFlagOn : kUnlitFlagOff);

    u.emissive = math::vec4(m.emissiveFactor, m.emissiveStrength);

    // alphaCutoff carries the "alpha mode" through the sentinel: -1 means
    // "not MASK, do not discard". MASK threshold writes the cutoff value.
    const float alphaCut = (m.alphaMode == AlphaMode::Mask)
                              ? m.alphaCutoff
                              : kAlphaCutoffDisabled;
    u.normalAlphaIor = math::vec4(m.normalScale, alphaCut, m.ior, m.specularWeight);

    u.specularColorClearcoat = math::vec4(m.specularColorFactor, m.clearcoatFactor);

    u.ccSheenAniso = math::vec4(
        m.clearcoatRoughnessFactor,
        m.anisotropyStrength,
        m.anisotropyRotation,
        m.clearcoatNormalScale);

    u.sheenColorRoughness = math::vec4(m.sheenColorFactor, m.sheenRoughnessFactor);

    u.iridescence = math::vec4(
        m.iridescenceFactor,
        m.iridescenceIor,
        m.iridescenceThicknessMin,
        m.iridescenceThicknessMax);

    u.transmissionVolume = math::vec4(
        m.transmissionFactor,
        m.thicknessFactor,
        m.attenuationDistance,
        0.0f);

    u.attenuationColor = math::vec4(m.attenuationColor, m.parallaxHeightScale);

    return u;
}

PackedMaterialUBO identity() {
    return pack(Material{});
}

}  // namespace mgfx::pbr

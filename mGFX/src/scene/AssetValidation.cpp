// mgfx/src/scene/AssetValidation.cpp — see header for design.
//
// Cheap correctness sweep over a finished Scene. The render pipeline
// trusts the post-validation invariants: no NaN/Inf in vertex data, no
// out-of-range mesh/material indices, no zero-length normals/tangents.

#include "mgfx/scene/AssetValidation.h"

#include <cmath>

#include <glm/geometric.hpp>

#include "mgfx/core/Log.h"
#include "mgfx/scene/Scene.h"

namespace mgfx::scene {

namespace {

struct TextureSlotExpectation {
    const char*             slotName;
    TextureIndex MaterialDef::*slot;
    TextureSource::Role     expectedRole;
    bool                    expectedSrgb;
    bool                    allowLinearColor = false;
};

constexpr TextureSlotExpectation kTextureSlotExpectations[] = {
    {"baseColor",              &MaterialDef::baseColor,              TextureSource::Role::Color,      true,  true },
    {"metallicRoughness",      &MaterialDef::metallicRoughness,      TextureSource::Role::ScalarData, false},
    {"normal",                 &MaterialDef::normal,                 TextureSource::Role::Normal,     false},
    {"occlusion",              &MaterialDef::occlusion,              TextureSource::Role::ScalarData, false},
    {"emissive",               &MaterialDef::emissive,               TextureSource::Role::Color,      true,  true },
    {"transmissionTex",        &MaterialDef::transmissionTex,        TextureSource::Role::ScalarData, false},
    {"specularTex",            &MaterialDef::specularTex,            TextureSource::Role::ScalarData, false},
    {"specularColorTex",       &MaterialDef::specularColorTex,       TextureSource::Role::Color,      true,  true },
    {"thicknessTex",           &MaterialDef::thicknessTex,           TextureSource::Role::ScalarData, false},
    {"iridescenceTex",         &MaterialDef::iridescenceTex,         TextureSource::Role::ScalarData, false},
    {"iridescenceThicknessTex",&MaterialDef::iridescenceThicknessTex,TextureSource::Role::ScalarData, false},
    {"sheenColorTex",          &MaterialDef::sheenColorTex,          TextureSource::Role::Color,      true,  true },
    {"sheenRoughnessTex",      &MaterialDef::sheenRoughnessTex,      TextureSource::Role::ScalarData, false},
    {"clearcoatTex",           &MaterialDef::clearcoatTex,           TextureSource::Role::ScalarData, false},
    {"clearcoatRoughnessTex",  &MaterialDef::clearcoatRoughnessTex,  TextureSource::Role::ScalarData, false},
    {"clearcoatNormalTex",     &MaterialDef::clearcoatNormalTex,     TextureSource::Role::Normal,     false},
    {"anisotropyTex",          &MaterialDef::anisotropyTex,          TextureSource::Role::Anisotropy, false},
};

const char* roleName(TextureSource::Role role) noexcept {
    switch (role) {
        case TextureSource::Role::Color:       return "Color";
        case TextureSource::Role::LinearColor: return "LinearColor";
        case TextureSource::Role::ScalarData:  return "ScalarData";
        case TextureSource::Role::Normal:      return "Normal";
        case TextureSource::Role::Anisotropy:  return "Anisotropy";
    }
    return "?";
}

bool isFiniteVec3(const math::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
bool isFiniteVec4(const math::vec4& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}
bool isFiniteVec2(const math::vec2& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

// Length-squared without sqrt. Cheap; we only need to compare against a
// minimum threshold (1e-12 catches zero-length without false-positiving
// on tiny-but-valid vectors).
float lengthSquared(const math::vec3& v) noexcept {
    return v.x*v.x + v.y*v.y + v.z*v.z;
}

void emit(ValidationReport& r, IssueSeverity sev, std::string where, std::string msg) {
    log::Level lvl = log::Level::Info;
    switch (sev) {
        case IssueSeverity::Warning: lvl = log::Level::Warn;  break;
        case IssueSeverity::Error:   lvl = log::Level::Error; break;
        default: break;
    }
    // Write to logger; also accumulate in the report.
    if (lvl == log::Level::Info)  log::info ("VALIDATE", "%s : %s", where.c_str(), msg.c_str());
    if (lvl == log::Level::Warn)  log::warn ("VALIDATE", "%s : %s", where.c_str(), msg.c_str());
    if (lvl == log::Level::Error) log::error("VALIDATE", "%s : %s", where.c_str(), msg.c_str());
    r.issues.push_back({sev, std::move(where), std::move(msg)});
}

void validateMesh(const Scene& scene, std::size_t meshIdx, ValidationReport& r) {
    const auto& m = scene.meshes[meshIdx];
    if (m.vertices.empty()) {
        emit(r, IssueSeverity::Error,
              "meshes[" + std::to_string(meshIdx) + "].vertices",
              "empty vertex buffer — mesh would render nothing");
        return;
    }
    if (m.indices.size() < 3 || m.indices.size() % 3 != 0) {
        emit(r, IssueSeverity::Error,
              "meshes[" + std::to_string(meshIdx) + "].indices",
              "index count " + std::to_string(m.indices.size()) +
              " is not a positive multiple of 3");
    }

    // Vertex finiteness sweep — cheap to do all attributes in one pass.
    // Limit per-mesh issue spam: report at most kMaxPerMesh issues.
    constexpr std::size_t kMaxPerMesh = 4;
    std::size_t issuesThisMesh = 0;
    auto addIfRoom = [&](IssueSeverity sev, std::size_t v, const char* attr, const char* what) {
        if (issuesThisMesh >= kMaxPerMesh) return;
        emit(r, sev,
              "meshes[" + std::to_string(meshIdx) + "].vertices[" + std::to_string(v) + "]." + attr,
              what);
        ++issuesThisMesh;
    };
    for (std::size_t i = 0; i < m.vertices.size() && issuesThisMesh < kMaxPerMesh; ++i) {
        const auto& v = m.vertices[i];
        if (!isFiniteVec3(v.position))   addIfRoom(IssueSeverity::Error,   i, "position", "non-finite (NaN/Inf)");
        if (!isFiniteVec3(v.normal))     addIfRoom(IssueSeverity::Error,   i, "normal",   "non-finite (NaN/Inf)");
        if (!isFiniteVec2(v.uv))         addIfRoom(IssueSeverity::Warning, i, "uv",       "non-finite (NaN/Inf)");
        if (!isFiniteVec4(v.color))      addIfRoom(IssueSeverity::Warning, i, "color",    "non-finite (NaN/Inf)");
        if (!isFiniteVec4(v.tangent))    addIfRoom(IssueSeverity::Warning, i, "tangent",  "non-finite (NaN/Inf)");

        if (lengthSquared(v.normal) < 1e-12f) {
            addIfRoom(IssueSeverity::Warning, i, "normal", "zero-length normal — would NaN the BRDF; loader should drop or fix");
        }
        const math::vec3 tangent(v.tangent);
        if (lengthSquared(tangent) < 1e-12f) {
            addIfRoom(IssueSeverity::Warning, i, "tangent", "zero-length tangent — normal mapping will fall back to a synthetic frame");
        } else if (lengthSquared(v.normal) >= 1e-12f) {
            const float dotNT = std::abs(glm::dot(glm::normalize(v.normal), glm::normalize(tangent)));
            if (dotNT > 0.999f) {
                addIfRoom(IssueSeverity::Warning, i, "tangent", "tangent nearly parallel to normal — TBN frame is degenerate");
            }
        }
    }

    // Index range + degenerate triangle sweep (also bounded).
    const std::uint32_t maxValid = static_cast<std::uint32_t>(m.vertices.size());
    std::size_t triIssues = 0;
    for (std::size_t i = 0; i + 2 < m.indices.size() && triIssues < kMaxPerMesh; i += 3) {
        const auto a = m.indices[i], b = m.indices[i+1], c = m.indices[i+2];
        if (a >= maxValid || b >= maxValid || c >= maxValid) {
            emit(r, IssueSeverity::Error,
                  "meshes[" + std::to_string(meshIdx) + "].indices[" + std::to_string(i) + "]",
                  "index out of range (max valid = " + std::to_string(maxValid - 1) + ")");
            ++triIssues;
        } else if (a == b || b == c || a == c) {
            emit(r, IssueSeverity::Warning,
                  "meshes[" + std::to_string(meshIdx) + "].indices[" + std::to_string(i) + "]",
                  "degenerate triangle (two indices equal)");
            ++triIssues;
        }
    }
}

void validateObject(const Scene& scene, std::size_t objIdx, ValidationReport& r) {
    const auto& o = scene.objects[objIdx];
    const auto where = "objects[" + std::to_string(objIdx) + "]";

    if (o.mesh < 0 || static_cast<std::size_t>(o.mesh) >= scene.meshes.size()) {
        emit(r, IssueSeverity::Error, where + ".mesh",
              "mesh index " + std::to_string(o.mesh) + " out of range (have " +
              std::to_string(scene.meshes.size()) + " meshes)");
    }
    // material < 0 is allowed (means "use engine default"); only OOB is bad.
    if (o.material >= 0 && static_cast<std::size_t>(o.material) >= scene.materials.size()) {
        emit(r, IssueSeverity::Error, where + ".material",
              "material index " + std::to_string(o.material) + " out of range");
    }

    // Transform finiteness — a single NaN here propagates to every drawn
    // vertex and silently kills the object on screen.
    const float* m = &o.transform[0][0];
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(m[i])) {
            emit(r, IssueSeverity::Error, where + ".transform",
                  "non-finite element at index " + std::to_string(i));
            break;
        }
    }
}

void validateMaterial(const Scene& scene, std::size_t matIdx, ValidationReport& r) {
    const auto& m = scene.materials[matIdx];
    const auto where = "materials[" + std::to_string(matIdx) + "]";
    const std::int32_t numTex = static_cast<std::int32_t>(scene.textures.size());

    auto checkSlot = [&](const TextureSlotExpectation& expectation) {
        const TextureIndex idx = m.*(expectation.slot);
        if (idx == kNoTexture) return;            // identity, OK
        if (idx < 0 || idx >= numTex) {
            emit(r, IssueSeverity::Error, where + "." + expectation.slotName,
                  "texture index " + std::to_string(idx) + " out of range (have " +
                  std::to_string(numTex) + " textures)");
            return;
        }

        const auto& texture = scene.textures[static_cast<std::size_t>(idx)];
        const bool roleMatches =
            texture.role == expectation.expectedRole ||
            (expectation.allowLinearColor &&
             texture.role == TextureSource::Role::LinearColor);
        if (!roleMatches) {
            emit(r, IssueSeverity::Warning, where + "." + expectation.slotName,
                 "texture role is " + std::string(roleName(texture.role)) +
                 " but slot expects " + roleName(expectation.expectedRole));
        }
        bool srgbMatches = texture.sRGB == expectation.expectedSrgb;
        if (expectation.allowLinearColor &&
            texture.role == TextureSource::Role::LinearColor) {
            srgbMatches = !texture.sRGB;
        }
        if (!srgbMatches) {
            emit(r, IssueSeverity::Warning, where + "." + expectation.slotName,
                 std::string("texture sRGB flag is ") +
                 (texture.sRGB ? "true" : "false") +
                 " but slot expects " +
                 (expectation.expectedSrgb ? "true" : "false"));
        }
    };
    for (const auto& expectation : kTextureSlotExpectations) {
        checkSlot(expectation);
    }
}

}  // anonymous namespace

ValidationReport validateScene(const Scene& scene) {
    ValidationReport r;
    for (std::size_t i = 0; i < scene.meshes.size();    ++i) validateMesh    (scene, i, r);
    for (std::size_t i = 0; i < scene.materials.size(); ++i) validateMaterial(scene, i, r);
    for (std::size_t i = 0; i < scene.objects.size();   ++i) validateObject  (scene, i, r);

    log::info("VALIDATE",
              "scene %s: %zu meshes / %zu materials / %zu textures / %zu objects / %zu lights / %zu tris — %zu errors, %zu warnings",
              scene.sourcePath.empty() ? "(in-memory)" : scene.sourcePath.c_str(),
              scene.meshes.size(), scene.materials.size(), scene.textures.size(),
              scene.objects.size(), scene.lights.size(), scene.triangleCount(),
              r.errorCount(), r.warningCount());
    return r;
}

}  // namespace mgfx::scene

// mgfx/src/scene/gltf/GLTFLoader.cpp — see header for design.
//
// ─── FILE ORGANISATION ────────────────────────────────────────────────────
// 1. tinygltf single-TU implementation (TINYGLTF_IMPLEMENTATION + bundled
//    stb_image and json.hpp implementations).
// 2. Anonymous-namespace helpers: accessor reads, transform composition,
//    image source resolution, KHR-extension extractors.
// 3. GLTFLoader interface methods.
// ───────────────────────────────────────────────────────────────────────────

// ─── 1. tinygltf single-TU implementation ────────────────────────────────
// tinygltf bundles stb_image.h + stb_image_write.h + json.hpp. We disable
// the writer (we only read) and the experimental Draco support (not in our
// scope). One TU per implementation symbol — see header.
#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define TINYGLTF_NO_INCLUDE_STB_IMAGE_WRITE
#include "tiny_gltf.h"

#include "mgfx/scene/gltf/GLTFLoader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "mgfx/core/Log.h"
#include "mgfx/scene/BoundaryDropLogger.h"
#include "mgfx/scene/EmbeddedImageStore.h"
#include "mgfx/scene/GeometryProcessing.h"

namespace mgfx::scene::gltf {

namespace {

namespace tg = tinygltf;
namespace fs = std::filesystem;

constexpr std::string_view kBoundaryMaterial = "GLTFMaterial";
constexpr std::string_view kBoundaryMesh     = "GLTFMesh";
constexpr std::string_view kBoundaryNode     = "GLTFNode";
constexpr std::string_view kBoundaryTexture  = "GLTFTexture";

// ─── Accessor helpers ────────────────────────────────────────────────────
// Each helper handles ONE component layout. The combinatorial space
// (vec2/vec3/vec4 × float/ubyte/ushort × normalized/unnormalized) is
// limited because glTF 2.0 narrows it: positions/normals/tangents are
// always float, UVs are float or normalized ushort, colors are float or
// normalized ubyte/ushort, indices are unnormalized ubyte/ushort/uint.

const std::uint8_t* accessorBytes(const tg::Model& model, int accessorId) {
    if (accessorId < 0) return nullptr;
    const auto& acc  = model.accessors[static_cast<std::size_t>(accessorId)];
    if (acc.bufferView < 0) return nullptr;
    const auto& view = model.bufferViews[static_cast<std::size_t>(acc.bufferView)];
    const auto& buf  = model.buffers[static_cast<std::size_t>(view.buffer)];
    return buf.data.data() + view.byteOffset + acc.byteOffset;
}

std::size_t accessorByteStride(const tg::Model& model, int accessorId, std::size_t elementSize) {
    const auto& acc  = model.accessors[static_cast<std::size_t>(accessorId)];
    const auto& view = model.bufferViews[static_cast<std::size_t>(acc.bufferView)];
    return view.byteStride != 0 ? view.byteStride : elementSize;
}

std::size_t accessorCount(const tg::Model& model, int accessorId) {
    if (accessorId < 0) return 0;
    return model.accessors[static_cast<std::size_t>(accessorId)].count;
}

// Read N consecutive vec3 floats from a vec3-float accessor.
void readVec3FloatAccessor(const tg::Model& model, int id, std::vector<math::vec3>& out) {
    if (id < 0) return;
    const auto* data = accessorBytes(model, id);
    if (!data) return;
    const auto count   = accessorCount(model, id);
    const auto stride  = accessorByteStride(model, id, sizeof(float) * 3);
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float* f = reinterpret_cast<const float*>(data + i * stride);
        out[i] = math::vec3(f[0], f[1], f[2]);
    }
}

void readVec2FloatAccessor(const tg::Model& model, int id, std::vector<math::vec2>& out) {
    if (id < 0) return;
    const auto& acc = model.accessors[static_cast<std::size_t>(id)];
    const auto* data = accessorBytes(model, id);
    if (!data) return;
    const auto count = accessorCount(model, id);
    out.resize(count);

    if (acc.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT) {
        const auto stride = accessorByteStride(model, id, sizeof(float) * 2);
        for (std::size_t i = 0; i < count; ++i) {
            const float* f = reinterpret_cast<const float*>(data + i * stride);
            out[i] = math::vec2(f[0], f[1]);
        }
    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT && acc.normalized) {
        const auto stride = accessorByteStride(model, id, sizeof(std::uint16_t) * 2);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* u = reinterpret_cast<const std::uint16_t*>(data + i * stride);
            out[i] = math::vec2(float(u[0]) / 65535.0f, float(u[1]) / 65535.0f);
        }
    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE && acc.normalized) {
        const auto stride = accessorByteStride(model, id, 2);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* u = data + i * stride;
            out[i] = math::vec2(float(u[0]) / 255.0f, float(u[1]) / 255.0f);
        }
    }
}

void readVec4FloatAccessor(const tg::Model& model, int id, std::vector<math::vec4>& out) {
    if (id < 0) return;
    const auto* data = accessorBytes(model, id);
    if (!data) return;
    const auto count   = accessorCount(model, id);
    const auto stride  = accessorByteStride(model, id, sizeof(float) * 4);
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float* f = reinterpret_cast<const float*>(data + i * stride);
        out[i] = math::vec4(f[0], f[1], f[2], f[3]);
    }
}

void readUVec4Accessor(const tg::Model& model, int id, std::vector<math::uvec4>& out) {
    if (id < 0) return;
    const auto& acc  = model.accessors[static_cast<std::size_t>(id)];
    const auto* data = accessorBytes(model, id);
    if (!data) return;
    const auto count = accessorCount(model, id);
    out.resize(count, math::uvec4(0));

    if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) {
        const auto stride = accessorByteStride(model, id, 4);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* u = data + i * stride;
            out[i] = math::uvec4(u[0], u[1], u[2], u[3]);
        }
    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) {
        const auto stride = accessorByteStride(model, id, sizeof(std::uint16_t) * 4);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* u = reinterpret_cast<const std::uint16_t*>(data + i * stride);
            out[i] = math::uvec4(u[0], u[1], u[2], u[3]);
        }
    }
}
// COLOR_0 is special: glTF allows vec3 OR vec4, float OR normalized
// ubyte/ushort. We always emit vec4 float; missing alpha becomes 1.
void readColorAccessor(const tg::Model& model, int id, std::vector<math::vec4>& out) {
    if (id < 0) return;
    const auto& acc  = model.accessors[static_cast<std::size_t>(id)];
    const auto* data = accessorBytes(model, id);
    if (!data) return;
    const auto count = accessorCount(model, id);
    const int comps  = (acc.type == TINYGLTF_TYPE_VEC3) ? 3 : 4;
    out.resize(count, math::vec4(1.0f));

    auto put = [&](std::size_t i, float c0, float c1, float c2, float c3) {
        out[i] = (comps == 3) ? math::vec4(c0, c1, c2, 1.0f)
                              : math::vec4(c0, c1, c2, c3);
    };

    if (acc.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT) {
        const auto elemSize = sizeof(float) * static_cast<std::size_t>(comps);
        const auto stride   = accessorByteStride(model, id, elemSize);
        for (std::size_t i = 0; i < count; ++i) {
            const float* f = reinterpret_cast<const float*>(data + i * stride);
            put(i, f[0], f[1], f[2], comps == 4 ? f[3] : 1.0f);
        }
    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE && acc.normalized) {
        const auto stride = accessorByteStride(model, id, static_cast<std::size_t>(comps));
        for (std::size_t i = 0; i < count; ++i) {
            const auto* u = data + i * stride;
            put(i, float(u[0])/255.0f, float(u[1])/255.0f, float(u[2])/255.0f,
                comps == 4 ? float(u[3])/255.0f : 1.0f);
        }
    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT && acc.normalized) {
        const auto stride = accessorByteStride(model, id, sizeof(std::uint16_t) * static_cast<std::size_t>(comps));
        for (std::size_t i = 0; i < count; ++i) {
            const auto* u = reinterpret_cast<const std::uint16_t*>(data + i * stride);
            put(i, float(u[0])/65535.0f, float(u[1])/65535.0f, float(u[2])/65535.0f,
                comps == 4 ? float(u[3])/65535.0f : 1.0f);
        }
    }
}

// Indices: glTF allows ubyte, ushort, or uint. Always cast up to uint32.
void readIndices(const tg::Model& model, int id, std::vector<std::uint32_t>& out) {
    if (id < 0) return;
    const auto& acc  = model.accessors[static_cast<std::size_t>(id)];
    const auto* data = accessorBytes(model, id);
    if (!data) return;
    const auto count = accessorCount(model, id);
    out.resize(count);
    switch (acc.componentType) {
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
            for (std::size_t i = 0; i < count; ++i) out[i] = data[i];
            break;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
            for (std::size_t i = 0; i < count; ++i)
                out[i] = reinterpret_cast<const std::uint16_t*>(data)[i];
            break;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
            for (std::size_t i = 0; i < count; ++i)
                out[i] = reinterpret_cast<const std::uint32_t*>(data)[i];
            break;
        default:
            break;
    }
}

// ─── Triangulation ───────────────────────────────────────────────────────
// glTF supports POINTS, LINES, LINE_LOOP, LINE_STRIP, TRIANGLES, TRIANGLE_STRIP,
// TRIANGLE_FAN. The mGFX render pipeline is triangle-only — we expand strips
// and fans to TRIANGLES, log a boundary drop for line/point modes.
std::vector<std::uint32_t> triangulate(const std::vector<std::uint32_t>& indices,
                                        int mode,
                                        std::size_t vertexCount,
                                        std::string_view assetPath)
{
    // If no indices, the primitive is "non-indexed" — generate sequential
    // indices [0, 1, 2, ...].
    auto base = indices;
    if (base.empty()) {
        base.resize(vertexCount);
        for (std::size_t i = 0; i < vertexCount; ++i) base[i] = static_cast<std::uint32_t>(i);
    }

    std::vector<std::uint32_t> out;
    switch (mode) {
        case TINYGLTF_MODE_TRIANGLES:
            return base;
        case TINYGLTF_MODE_TRIANGLE_STRIP:
            if (base.size() < 3) return out;
            out.reserve((base.size() - 2) * 3);
            for (std::size_t i = 0; i + 2 < base.size(); ++i) {
                if ((i & 1u) == 0) {
                    out.push_back(base[i]);
                    out.push_back(base[i + 1]);
                    out.push_back(base[i + 2]);
                } else {
                    // flip winding to keep faces consistent
                    out.push_back(base[i]);
                    out.push_back(base[i + 2]);
                    out.push_back(base[i + 1]);
                }
            }
            return out;
        case TINYGLTF_MODE_TRIANGLE_FAN:
            if (base.size() < 3) return out;
            out.reserve((base.size() - 2) * 3);
            for (std::size_t i = 1; i + 1 < base.size(); ++i) {
                out.push_back(base[0]);
                out.push_back(base[i]);
                out.push_back(base[i + 1]);
            }
            return out;
        default:
            MGFX_REPORT_BOUNDARY_DROP(
                kBoundaryMesh, "primitive.mode",
                std::string(assetPath),
                "mode=" + std::to_string(mode),
                "non-triangle topology — primitive skipped");
            return out;
    }
}

// ─── Transform composition ───────────────────────────────────────────────
// glTF nodes carry EITHER `matrix` OR (translation/rotation/scale). We
// resolve each node into a local mat4, then multiply by parent mat4 during
// the recursive walk to produce world-space.
math::mat4 nodeLocalMatrix(const tg::Node& node) {
    if (node.matrix.size() == 16) {
        math::mat4 m;
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                m[c][r] = static_cast<float>(node.matrix[static_cast<std::size_t>(c * 4 + r)]);
        return m;
    }
    math::vec3 t(0.0f), s(1.0f);
    glm::quat  q(1, 0, 0, 0);
    if (node.translation.size() == 3)
        t = math::vec3(static_cast<float>(node.translation[0]),
                       static_cast<float>(node.translation[1]),
                       static_cast<float>(node.translation[2]));
    if (node.scale.size() == 3)
        s = math::vec3(static_cast<float>(node.scale[0]),
                       static_cast<float>(node.scale[1]),
                       static_cast<float>(node.scale[2]));
    if (node.rotation.size() == 4)
        // glTF rotation is (x, y, z, w); GLM quat ctor is (w, x, y, z).
        q = glm::quat(static_cast<float>(node.rotation[3]),
                      static_cast<float>(node.rotation[0]),
                      static_cast<float>(node.rotation[1]),
                      static_cast<float>(node.rotation[2]));
    auto T = glm::translate(math::mat4(1.0f), t);
    auto R = glm::mat4_cast(q);
    auto S = glm::scale(math::mat4(1.0f), s);
    return T * R * S;
}

void computeNodeGlobals(const tg::Model& model, int nodeId, const math::mat4& parentTransform, std::vector<math::mat4>& globals) {
    if (nodeId < 0 || nodeId >= static_cast<int>(model.nodes.size())) return;
    globals[static_cast<std::size_t>(nodeId)] = parentTransform * nodeLocalMatrix(model.nodes[static_cast<std::size_t>(nodeId)]);
    for (int childId : model.nodes[static_cast<std::size_t>(nodeId)].children) {
        computeNodeGlobals(model, childId, globals[static_cast<std::size_t>(nodeId)], globals);
    }
}

// ─── Image source resolution ─────────────────────────────────────────────
// glTF images can come from three places:
//   1. URI = filesystem path (relative or absolute)        → external path
//   2. URI = "data:image/...;base64,..."                    → embedded
//   3. bufferView (no URI)                                  → embedded (GLB)
//
// For (2) and (3) we hand the *raw compressed bytes* (not decoded pixels)
// to EmbeddedImageStore. The texture cache decodes via stbi_load_from_memory
// at GPU upload time. This is the legacy 26-second-savings pattern.
std::string resolveImageSource(const tg::Model& model, int imageId,
                                const fs::path& assetDir,
                                const std::string& mimeType,
                                AssetCapabilityReport& capsExtracted)
{
    if (imageId < 0) return {};
    const auto& img = model.images[static_cast<std::size_t>(imageId)];

    // Case 2: data URI. Keep the compressed payload in the embedded store so
    // texture upload decodes through the same path as GLB bufferView images.
    if (!img.uri.empty() && tg::IsDataURI(img.uri)) {
        std::vector<unsigned char> bytes;
        std::string decodedMime;
        if (tg::DecodeDataURI(&bytes, decodedMime, img.uri, 0, false)) {
            capsExtracted.hasEmbeddedTextures = true;
            return EmbeddedImageStore::instance().store(
                mimeType.empty() ? decodedMime : mimeType,
                bytes.data(), bytes.size());
        }
    }

    // Case 3: bufferView-backed (most common in GLB — image bytes inside BIN).
    if (img.bufferView >= 0) {
        const auto& view = model.bufferViews[static_cast<std::size_t>(img.bufferView)];
        const auto& buf  = model.buffers[static_cast<std::size_t>(view.buffer)];
        const auto* data = buf.data.data() + view.byteOffset;
        capsExtracted.hasEmbeddedTextures = true;
        return EmbeddedImageStore::instance().store(
            mimeType.empty() ? img.mimeType : mimeType,
            data, view.byteLength);
    }

    // tinygltf decodes data URIs and external sidecar files into img.image
    // (a vector of decoded RGBA pixels). For our pipeline we want the raw
    // compressed bytes, but if tinygltf already decoded, we re-encode is
    // not worth the round-trip — we stash the decoded RGBA8 bytes with a
    // synthetic mime "image/x-mgfx-raw-rgba" the texture cache recognises.
    if (!img.image.empty()) {
        // Stash decoded RGBA8 — the engine's texture cache will detect the
        // mime and skip stbi (it already has decoded bytes).
        // We pack: 8-byte header (width:u32, height:u32) + raw RGBA8 bytes.
        const auto w = static_cast<std::uint32_t>(img.width);
        const auto h = static_cast<std::uint32_t>(img.height);
        std::vector<std::uint8_t> pack(8 + img.image.size());
        std::memcpy(pack.data() + 0, &w, 4);
        std::memcpy(pack.data() + 4, &h, 4);
        std::memcpy(pack.data() + 8, img.image.data(), img.image.size());
        capsExtracted.hasEmbeddedTextures = true;
        return EmbeddedImageStore::instance().store(
            "image/x-mgfx-raw-rgba", pack.data(), pack.size());
    }

    // Case 1: external URI — return the resolved filesystem path.
    if (!img.uri.empty()) {
        const fs::path resolved = assetDir / img.uri;
        return resolved.string();
    }
    return {};
}

// ─── Texture cascade (sampler + image) ───────────────────────────────────
TextureSource buildTextureSource(const tg::Model& model,
                                   int textureId,
                                   const fs::path& assetDir,
                                   bool sRGB,
                                   TextureSource::Role role,
                                   AssetCapabilityReport& capsExtracted)
{
    TextureSource ts;
    ts.sRGB = sRGB;
    ts.role = role;
    if (textureId < 0) return ts;

    const auto& tex = model.textures[static_cast<std::size_t>(textureId)];
    ts.uri = resolveImageSource(model, tex.source, assetDir, /*mime*/{}, capsExtracted);

    // Sampler resolution: glTF samplers are optional; absent = default
    // (LINEAR/LINEAR + REPEAT/REPEAT). When present, we map glTF enum
    // values to our small intent enums.
    if (tex.sampler >= 0 && tex.sampler < static_cast<int>(model.samplers.size())) {
        const auto& s = model.samplers[static_cast<std::size_t>(tex.sampler)];
        auto wrap = [](int gltfMode) {
            switch (gltfMode) {
                case TINYGLTF_TEXTURE_WRAP_CLAMP_TO_EDGE:   return TextureSource::Wrap::ClampToEdge;
                case TINYGLTF_TEXTURE_WRAP_MIRRORED_REPEAT: return TextureSource::Wrap::MirrorRepeat;
                default:                                    return TextureSource::Wrap::Repeat;
            }
        };
        ts.wrapU = wrap(s.wrapS);
        ts.wrapV = wrap(s.wrapT);

        // Filter cascade: first authored filter wins. tinygltf may leave
        // mag/min as -1 if unauthored — keep the default LINEAR.
        if (s.magFilter == TINYGLTF_TEXTURE_FILTER_NEAREST) ts.mag = TextureSource::Filter::Nearest;
        if (s.minFilter == TINYGLTF_TEXTURE_FILTER_NEAREST ||
            s.minFilter == TINYGLTF_TEXTURE_FILTER_NEAREST_MIPMAP_NEAREST ||
            s.minFilter == TINYGLTF_TEXTURE_FILTER_NEAREST_MIPMAP_LINEAR)
            ts.min = TextureSource::Filter::Nearest;
    }

    // Mime hint based on extension (only used when stbi can't auto-detect).
    auto extOf = [](std::string_view uri) -> std::string {
        const auto dot = uri.find_last_of('.');
        return dot == std::string_view::npos ? std::string{} : std::string(uri.substr(dot));
    };
    const auto ext = extOf(ts.uri);
    if      (ext == ".png" ) ts.mimeType = "image/png";
    else if (ext == ".jpg" || ext == ".jpeg") ts.mimeType = "image/jpeg";
    else if (ext == ".tga" ) ts.mimeType = "image/x-tga";
    else if (ext == ".ktx" || ext == ".ktx2") ts.mimeType = "image/ktx2";
    return ts;
}

// ─── KHR_texture_transform — UV affine transform baked at extraction ─────
// Per the glTF extension spec the operation on UVs is:
//
//     uv' = scale * R(rotation) * uv + offset
//
// where R is a 2D CCW rotation. We bake this into the mesh's TEXCOORD_0
// stream so the rest of the pipeline stays texture-info-agnostic — no UBO
// per material, no shader branch, no UV transform plumbing on the GPU.
//
// The extension is per-`TextureInfo` (per-slot). In the well-authored 99%
// case all material slots carry the same transform; we authoritative-pick
// `baseColorTexture` and emit a `BOUNDARY_DROP` if any other slot
// disagrees (the divergent transform is dropped — at-extraction baking
// can only encode one transform into the per-vertex UV).
struct UVTransform {
    math::vec2 offset   = math::vec2(0.0f, 0.0f);
    float       rotation = 0.0f;
    math::vec2 scale    = math::vec2(1.0f, 1.0f);

    bool isIdentity() const noexcept {
        return offset.x == 0.0f && offset.y == 0.0f &&
               rotation == 0.0f &&
               scale.x  == 1.0f && scale.y  == 1.0f;
    }
    bool equals(const UVTransform& o) const noexcept {
        return offset.x == o.offset.x && offset.y == o.offset.y &&
               rotation == o.rotation &&
               scale.x  == o.scale.x  && scale.y  == o.scale.y;
    }
};

// Read KHR_texture_transform from a TextureInfo-shaped `extensions` map.
// Missing or malformed extension blocks read as the identity transform.
// Templated to accept tg::TextureInfo / tg::NormalTextureInfo /
// tg::OcclusionTextureInfo (they aren't a class hierarchy in tinygltf;
// they each have their own `extensions` field of type tg::ExtensionMap).
template <class TextureInfoLike>
UVTransform readTexTransform(const TextureInfoLike& ti) {
    UVTransform t;
    auto it = ti.extensions.find("KHR_texture_transform");
    if (it == ti.extensions.end()) return t;
    const tg::Value& ext = it->second;
    auto getF = [&](const char* key, float fallback) -> float {
        if (!ext.Has(key)) return fallback;
        const auto& v = ext.Get(key);
        if (v.IsReal()) return static_cast<float>(v.GetNumberAsDouble());
        if (v.IsInt())  return static_cast<float>(v.GetNumberAsInt());
        return fallback;
    };
    auto getArr2 = [&](const char* key, math::vec2 fallback) -> math::vec2 {
        if (!ext.Has(key)) return fallback;
        const auto& a = ext.Get(key);
        if (!a.IsArray() || a.ArrayLen() < 2) return fallback;
        return { static_cast<float>(a.Get(0).GetNumberAsDouble()),
                 static_cast<float>(a.Get(1).GetNumberAsDouble()) };
    };
    t.offset   = getArr2("offset",   math::vec2(0.0f, 0.0f));
    t.scale    = getArr2("scale",    math::vec2(1.0f, 1.0f));
    t.rotation = getF   ("rotation", 0.0f);
    return t;
}

// Apply the transform in-place to a UV array. Identity short-circuits in
// the caller; this function trusts the transform is non-identity.
void applyUVTransform(std::vector<math::vec2>& uvs, const UVTransform& t) {
    const float c = std::cos(t.rotation);
    const float s = std::sin(t.rotation);
    for (auto& uv : uvs) {
        // R(rotation) · uv — CCW rotation in UV space (UV-space y is
        // flipped relative to image-space y; the spec defines R the way
        // implementations commonly bake it, so this matches glTF
        // sample-viewer outputs on the spec test assets).
        const float ru = c * uv.x - s * uv.y;
        const float rv = s * uv.x + c * uv.y;
        uv.x = t.scale.x * ru + t.offset.x;
        uv.y = t.scale.y * rv + t.offset.y;
    }
}

// ─── KHR-extension extraction registry ───────────────────────────────────
//
// The glTF KHR_materials_* extensions all follow the same shape from the
// loader's perspective: an opt-in JSON object keyed by the extension name,
// containing a small set of scalar fields, each of which maps to one
// `MaterialDef` member. This table captures that shape declaratively so
// that:
//
//   1. `buildMaterial` extracts every supported extension in one pass over
//      the table — no copy-pasted if-blocks per extension.
//   2. The boundary-drop allowlist is auto-derived: any extension *not* in
//      the table is logged as dropped. There is no separate `||` chain to
//      keep in sync with the extraction code (which historically drifted).
//   3. Adding a new KHR_materials_* extension is a single new row here
//      (plus the unavoidable per-extension `MaterialDef` field and
//      `translateMaterial` line). The loader code itself never grows.
//
// Sister tables in the codebase that follow the same idiom:
//   - `include/mgfx/pbr/RenderSchema.h::kMaterialTextureSlots[]` — the
//     schema's per-material texture binding inventory
//   - `Engine.cpp::createMaterial` `wires[]` — the descriptor-write
//     inventory derived from the schema table
//   - `include/mgfx/scene/AssetCapabilityReport.h::kCapabilityFields[]` —
//     reflection over the capability bitset for the gate
//
// Field-presence semantics: when an extension is present but a particular
// scalar key is absent from the JSON, the `MaterialDef` field is left at
// its constructor default (the engine's identity value for "this lobe is
// off"). The `typeCoercionFallback` only kicks in when the JSON key is
// present but the value isn't a number — the same edge case the prior
// `getNum(it->second.Get(...), <fallback>)` calls covered.
struct KhrScalarField {
    const char*           jsonKey;
    float MaterialDef::*  target;
    float                 typeCoercionFallback;
};

// RGB color-factor fields (specularColorFactor, sheenColorFactor, attenuationColor).
// Fallback is stored as three component floats to avoid GLM constexpr constraints.
struct KhrVec3Field {
    const char*                jsonKey;
    math::vec3 MaterialDef::*  target;
    float                      fallbackR, fallbackG, fallbackB;
};

struct KhrExtensionDescriptor {
    const char*                          extName;
    bool AssetCapabilityReport::*        capBit;        // always set when extension present
    bool MaterialDef::*                  presenceFlag;  // optional — set true on presence; nullptr to skip
    std::span<const KhrScalarField>      scalarFields;
    std::span<const KhrVec3Field>        vec3Fields = {};  // RGB color factors; empty for scalar-only extensions
};

// Per-extension scalar-field tables. Defined separately so each row in the
// extension registry below stays one logical line.
inline constexpr KhrScalarField kKhrIorFields[] = {
    {"ior", &MaterialDef::ior, 1.5f},
};
inline constexpr KhrScalarField kKhrTransmissionFields[] = {
    {"transmissionFactor", &MaterialDef::transmission, 0.0f},
};
inline constexpr KhrScalarField kKhrClearcoatFields[] = {
    {"clearcoatFactor",          &MaterialDef::clearcoat,          0.0f},
    {"clearcoatRoughnessFactor", &MaterialDef::clearcoatRoughness, 0.03f},
};
inline constexpr KhrScalarField kKhrIridescenceFields[] = {
    // Thin-film interference: 4 scalars define the optical model.
    // - factor: lobe weight (0 = off, 1 = full).
    // - ior: thin-film index of refraction (typical 1.0–1.5).
    // - thicknessMin/Max nm: visible-spectrum interference orders 100–400 nm.
    {"iridescenceFactor",            &MaterialDef::iridescenceFactor,       0.0f},
    {"iridescenceIor",               &MaterialDef::iridescenceIor,          1.3f},
    {"iridescenceThicknessMinimum",  &MaterialDef::iridescenceThicknessMin, 100.0f},
    {"iridescenceThicknessMaximum",  &MaterialDef::iridescenceThicknessMax, 400.0f},
};

inline constexpr KhrScalarField kKhrEmissiveStrengthFields[] = {
    // Multiplies emissiveFactor; 1.0 is the identity (no change). Enables
    // HDR-range emission without re-authoring the emissiveFactor clamp.
    {"emissiveStrength", &MaterialDef::emissiveStrength, 1.0f},
};

inline constexpr KhrScalarField kKhrSpecularScalarFields[] = {
    // Scales F0 contribution: 1.0 = full Fresnel, 0 = no specular reflection.
    {"specularFactor", &MaterialDef::specularWeight, 1.0f},
};
inline constexpr KhrVec3Field kKhrSpecularVec3Fields[] = {
    // Tints the specular highlight color (default white = unmodified F0).
    {"specularColorFactor", &MaterialDef::specularColorFactor, 1.0f, 1.0f, 1.0f},
};

inline constexpr KhrScalarField kKhrSheenScalarFields[] = {
    {"sheenRoughnessFactor", &MaterialDef::sheenRoughnessFactor, 0.0f},
};
inline constexpr KhrVec3Field kKhrSheenVec3Fields[] = {
    // Velvet/fabric retroreflection tint. (0,0,0) = no sheen lobe (identity).
    {"sheenColorFactor", &MaterialDef::sheenColorFactor, 0.0f, 0.0f, 0.0f},
};

// ─── KHR per-extension TEXTURE-slot table ─────────────────────────────────
// One row per "this KHR extension carries this texture slot under this JSON
// key, intended to be uploaded with this sRGB encoding and texture role, into
// this MaterialDef field". Sister table to the scalar/vec3 registries above.
// Adding a new KHR-extension texture slot is a single new row here — the
// extraction loop in `buildMaterial` never grows.
//
// The sRGB column is load-bearing: glTF KHR specs require RGB color tints
// (specularColor, sheenColor) to be sRGB-encoded, while scalar/normal
// channels (transmission, specular factor, thickness, iridescence, sheen
// roughness) are linear. `getOrInsertTexture` keys the dedup cache by
// `(textureId, sRGB)` so the same image referenced at two encodings
// produces two distinct cache entries with correct format flags.
//
// This table is the single source of truth that ties:
//   * the `kSupportedKhrExtensions[].extName` namespace
//   * the JSON sub-object key inside the extension blob
//   * the upload-format flag (sRGB vs linear)
//   * the destination `MaterialDef::*Tex` field
// — eliminating four parallel call sites that historically drifted.
struct KhrTextureField {
    const char*                          extName;
    const char*                          texKey;
    bool                                 sRGB;
    TextureSource::Role                  role;
    TextureIndex MaterialDef::*          target;
};

inline constexpr KhrTextureField kKhrTextureSlots[] = {
    {"KHR_materials_transmission", "transmissionTexture",         /*sRGB*/false, TextureSource::Role::ScalarData, &MaterialDef::transmissionTex},
    {"KHR_materials_specular",     "specularTexture",             /*sRGB*/false, TextureSource::Role::ScalarData, &MaterialDef::specularTex},
    {"KHR_materials_specular",     "specularColorTexture",        /*sRGB*/true,  TextureSource::Role::Color,      &MaterialDef::specularColorTex},
    {"KHR_materials_volume",       "thicknessTexture",            /*sRGB*/false, TextureSource::Role::ScalarData, &MaterialDef::thicknessTex},
    {"KHR_materials_iridescence",  "iridescenceTexture",          /*sRGB*/false, TextureSource::Role::ScalarData, &MaterialDef::iridescenceTex},
    {"KHR_materials_iridescence",  "iridescenceThicknessTexture", /*sRGB*/false, TextureSource::Role::ScalarData, &MaterialDef::iridescenceThicknessTex},
    {"KHR_materials_sheen",        "sheenColorTexture",           /*sRGB*/true,  TextureSource::Role::Color,      &MaterialDef::sheenColorTex},
    {"KHR_materials_sheen",        "sheenRoughnessTexture",       /*sRGB*/false, TextureSource::Role::ScalarData, &MaterialDef::sheenRoughnessTex},
    {"KHR_materials_clearcoat",    "clearcoatTexture",            /*sRGB*/false, TextureSource::Role::ScalarData, &MaterialDef::clearcoatTex},
    {"KHR_materials_clearcoat",    "clearcoatRoughnessTexture",   /*sRGB*/false, TextureSource::Role::ScalarData, &MaterialDef::clearcoatRoughnessTex},
    {"KHR_materials_clearcoat",    "clearcoatNormalTexture",      /*sRGB*/false, TextureSource::Role::Normal,     &MaterialDef::clearcoatNormalTex},
    {"KHR_materials_anisotropy",   "anisotropyTexture",           /*sRGB*/false, TextureSource::Role::Anisotropy, &MaterialDef::anisotropyTex},
};

inline constexpr KhrScalarField kKhrAnisotropyFields[] = {
    // 0 = isotropic. 1 = fully anisotropic along the tangent direction.
    {"anisotropyStrength", &MaterialDef::anisotropyStrength, 0.0f},
    // Rotation of the anisotropy tangent in the UV tangent frame (radians).
    {"anisotropyRotation", &MaterialDef::anisotropyRotation, 0.0f},
};

inline constexpr KhrScalarField kKhrVolumeScalarFields[] = {
    // Thickness of the solid volume in metres; 0 = thin surface (no volume).
    {"thicknessFactor",     &MaterialDef::thickness,           0.0f},
    // Mean-free-path for Beer-Lambert decay. ∞ proxy = clear medium (no tint).
    {"attenuationDistance", &MaterialDef::attenuationDistance, 1e20f},
};
inline constexpr KhrVec3Field kKhrVolumeVec3Fields[] = {
    // Color of the scattered light at attenuationDistance (default clear white).
    {"attenuationColor", &MaterialDef::attenuationColor, 1.0f, 1.0f, 1.0f},
};

// The registry. Add a row here = one new KHR_materials_* extension supported.
// The drop-allowlist is auto-derived from this table; nothing else changes
// in this file.
inline constexpr KhrExtensionDescriptor kSupportedKhrExtensions[] = {
    // Bypasses the BRDF: the surface is `baseColorFactor` regardless of lighting.
    {"KHR_materials_unlit",        &AssetCapabilityReport::hasUnlit,        &MaterialDef::unlit, {}},
    // Overrides the default dielectric IoR (1.5) for Fresnel reflection.
    {"KHR_materials_ior",          &AssetCapabilityReport::hasIor,          nullptr, kKhrIorFields},
    // Refractive transmission lobe (frosted glass, water, gemstones).
    {"KHR_materials_transmission", &AssetCapabilityReport::hasTransmission, nullptr, kKhrTransmissionFields},
    // Second smooth specular layer over a rougher base (car paint, lacquered wood).
    {"KHR_materials_clearcoat",    &AssetCapabilityReport::hasClearcoat,    nullptr, kKhrClearcoatFields},
    // Thin-film interference (soap bubbles, beetle wings, oil-on-water).
    {"KHR_materials_iridescence",       &AssetCapabilityReport::hasIridescence,      nullptr, kKhrIridescenceFields},
    // Boosts emissiveFactor into HDR range without re-clamping the factor.
    {"KHR_materials_emissive_strength", &AssetCapabilityReport::hasEmissiveStrength, nullptr, kKhrEmissiveStrengthFields},
    // Dielectric F0 scale + tint (anisotropic highlight, gemstones, coated glass).
    {"KHR_materials_specular",          &AssetCapabilityReport::hasSpecular,         nullptr, kKhrSpecularScalarFields, kKhrSpecularVec3Fields},
    // Velvet/fabric retroreflective lobe (colour + roughness).
    {"KHR_materials_sheen",             &AssetCapabilityReport::hasSheen,            nullptr, kKhrSheenScalarFields,    kKhrSheenVec3Fields},
    // Anisotropic specular — brushed metal, satin, hair fibres.
    {"KHR_materials_anisotropy",        &AssetCapabilityReport::hasAnisotropy,       nullptr, kKhrAnisotropyFields},
    // Volumetric scattering (thickness + Beer-Lambert attenuation).
    {"KHR_materials_volume",            &AssetCapabilityReport::hasVolume,           nullptr, kKhrVolumeScalarFields,   kKhrVolumeVec3Fields},
};

// ─── Material extraction ─────────────────────────────────────────────────
MaterialDef buildMaterial(const tg::Model& model,
                            const tg::Material& m,
                            const fs::path& assetDir,
                            const std::string& assetPath,
                            std::vector<TextureSource>& sceneTextures,
                            std::unordered_map<int, TextureIndex>& texCache,
                            AssetCapabilityReport& capsExtracted,
                            UVTransform& outUVTransform)
{
    MaterialDef out;
    out.name         = m.name;
    out.sourceFormat = "GLTF";

    // Cache or upsert a TextureSource — dedups identical
    // (textureId, sRGB, role). Role is part of the key because normal maps
    // intentionally use different sampler/mip/fallback policy than scalar
    // masks even though both upload as UNORM.
    auto getOrInsertTexture = [&](int textureId, bool sRGB, TextureSource::Role role) -> TextureIndex {
        if (textureId < 0) return kNoTexture;
        const int key = textureId * 16 +
                        static_cast<int>(role) * 2 +
                        (sRGB ? 1 : 0);
        auto it = texCache.find(key);
        if (it != texCache.end()) return it->second;
        TextureSource ts = buildTextureSource(model, textureId, assetDir, sRGB, role, capsExtracted);
        if (ts.uri.empty()) return kNoTexture;
        const auto idx = static_cast<TextureIndex>(sceneTextures.size());
        sceneTextures.push_back(std::move(ts));
        texCache.emplace(key, idx);
        return idx;
    };

    // ─ PBR factors (pbrMetallicRoughness) ────────────────────────────────
    const auto& pbr = m.pbrMetallicRoughness;
    capsExtracted.hasPBRMetallicRoughness = true;
    out.baseColorFactor = math::vec4(
        static_cast<float>(pbr.baseColorFactor[0]),
        static_cast<float>(pbr.baseColorFactor[1]),
        static_cast<float>(pbr.baseColorFactor[2]),
        static_cast<float>(pbr.baseColorFactor[3]));
    out.metallicFactor  = static_cast<float>(pbr.metallicFactor);
    out.roughnessFactor = static_cast<float>(pbr.roughnessFactor);

    if (pbr.baseColorTexture.index >= 0) {
        out.baseColor = getOrInsertTexture(pbr.baseColorTexture.index, /*sRGB*/true, TextureSource::Role::Color);
        capsExtracted.hasBaseColorTexture = true;
    }
    if (pbr.metallicRoughnessTexture.index >= 0) {
        out.metallicRoughness = getOrInsertTexture(pbr.metallicRoughnessTexture.index, /*sRGB*/false, TextureSource::Role::ScalarData);
        capsExtracted.hasMetallicRoughnessTexture = true;
    }

    // ─ Normal / occlusion / emissive ─────────────────────────────────────
    if (m.normalTexture.index >= 0) {
        out.normal = getOrInsertTexture(m.normalTexture.index, /*sRGB*/false, TextureSource::Role::Normal);
        out.normalScale = static_cast<float>(m.normalTexture.scale);
        capsExtracted.hasNormalTexture = true;
    }
    if (m.occlusionTexture.index >= 0) {
        out.occlusion = getOrInsertTexture(m.occlusionTexture.index, /*sRGB*/false, TextureSource::Role::ScalarData);
        out.occlusionStrength = static_cast<float>(m.occlusionTexture.strength);
        capsExtracted.hasOcclusionTexture = true;
    }
    if (m.emissiveFactor.size() == 3 &&
        (m.emissiveFactor[0] != 0.0 || m.emissiveFactor[1] != 0.0 || m.emissiveFactor[2] != 0.0)) {
        out.emissiveFactor = math::vec3(
            static_cast<float>(m.emissiveFactor[0]),
            static_cast<float>(m.emissiveFactor[1]),
            static_cast<float>(m.emissiveFactor[2]));
        capsExtracted.hasEmissive = true;
    }
    if (m.emissiveTexture.index >= 0) {
        out.emissive = getOrInsertTexture(m.emissiveTexture.index, /*sRGB*/true, TextureSource::Role::Color);
        capsExtracted.hasEmissive = true;
        capsExtracted.hasEmissiveTexture = true;
    }

    // ─ Alpha + double-sided ──────────────────────────────────────────────
    if (m.alphaMode == "MASK") {
        out.alphaMode   = AlphaMode::Mask;
        out.alphaCutoff = static_cast<float>(m.alphaCutoff);
        capsExtracted.hasAlphaMaskCutoff = true;
    } else if (m.alphaMode == "BLEND") {
        out.alphaMode = AlphaMode::Blend;
        capsExtracted.hasAlphaBlend = true;
    }
    if (m.doubleSided) {
        out.doubleSided = true;
        capsExtracted.hasDoubleSided = true;
    }

    // ─ KHR_materials_* extensions ────────────────────────────────────────
    auto getNum = [](const tg::Value& v, double fallback) -> double {
        if (v.IsReal())   return v.GetNumberAsDouble();
        if (v.IsInt())    return static_cast<double>(v.GetNumberAsInt());
        return fallback;
    };

    // Single pass over the supported-KHR registry. For each row whose
    // extension is present in the asset: optionally flip a presence bool
    // (e.g. `unlit`), always set the capability bit, then walk the row's
    // scalar fields and copy any that the JSON object actually carries.
    for (const auto& ext : kSupportedKhrExtensions) {
        const auto it = m.extensions.find(ext.extName);
        if (it == m.extensions.end()) continue;
        if (ext.presenceFlag) out.*(ext.presenceFlag) = true;
        capsExtracted.*(ext.capBit) = true;
        for (const auto& field : ext.scalarFields) {
            if (it->second.Has(field.jsonKey)) {
                out.*(field.target) = static_cast<float>(
                    getNum(it->second.Get(field.jsonKey),
                           static_cast<double>(field.typeCoercionFallback)));
            }
        }
        for (const auto& field : ext.vec3Fields) {
            if (!it->second.Has(field.jsonKey)) continue;
            const auto& arr = it->second.Get(field.jsonKey);
            if (arr.IsArray() && arr.ArrayLen() >= 3) {
                // Guard each element: a malformed GLB can embed non-number
                // values (null, string) inside a colour array. Fall through
                // to the per-component fallback rather than calling
                // GetNumberAsDouble() on a non-numeric tg::Value (UB).
                auto elemF = [&](int i, float fb) -> float {
                    const auto& v = arr.Get(i);
                    return v.IsNumber() ? static_cast<float>(v.GetNumberAsDouble()) : fb;
                };
                out.*(field.target) = math::vec3(
                    elemF(0, field.fallbackR),
                    elemF(1, field.fallbackG),
                    elemF(2, field.fallbackB));
            } else {
                out.*(field.target) = math::vec3(
                    field.fallbackR, field.fallbackG, field.fallbackB);
            }
        }
    }

    // ─ KHR extension texture extraction ─────────────────────────────────────
    // Texture infos are nested JSON objects inside the extension blob — not
    // accessible via the typed glTF material fields. We read the `index` key
    // from each sub-object directly, then resolve via `getOrInsertTexture`
    // (which keys the dedup cache by `(textureId, sRGB)`, producing two
    // distinct entries when the same image is referenced at two encodings —
    // the regression-safety net for the per-slot sRGB plumbing).
    //
    // The slot inventory itself lives in `kKhrTextureSlots[]` (above). This
    // block is therefore mechanical: walk the table, look up the extension
    // blob, read the `index` key, populate the destination field. Adding a
    // new KHR-extension texture slot is one new row in the table; this loop
    // does not change.
    {
        auto getExtTexIdx = [](const tg::Value& extObj, const char* key) -> int {
            if (!extObj.Has(key)) return -1;
            const auto& ti = extObj.Get(key);
            if (!ti.Has("index")) return -1;
            const auto& v = ti.Get("index");
            if (v.IsInt())  return v.GetNumberAsInt();
            if (v.IsReal()) return static_cast<int>(v.GetNumberAsDouble());
            return -1;
        };
        for (const auto& slot : kKhrTextureSlots) {
            const auto it = m.extensions.find(slot.extName);
            if (it == m.extensions.end()) continue;
            const int idx = getExtTexIdx(it->second, slot.texKey);
            if (idx >= 0) out.*slot.target = getOrInsertTexture(idx, slot.sRGB, slot.role);
        }
    }

    // Drop-detection: anything the asset uses that isn't in the registry.
    // The membership scan is O(N×K) in (asset extensions × supported
    // extensions); both N and K are tiny (single digits in practice), so a
    // linear lookup is the right tradeoff vs. building a hash set per call.
    for (const auto& [extName, _] : m.extensions) {
        bool supported = false;
        for (const auto& ext : kSupportedKhrExtensions) {
            if (extName == ext.extName) { supported = true; break; }
        }
        if (!supported) {
            MGFX_REPORT_BOUNDARY_DROP(
                kBoundaryMaterial, extName, assetPath,
                m.name.empty() ? "(unnamed)" : m.name,
                "engine has no support — extension dropped");
        }
    }

    // KHR_texture_transform — bake the baseColor slot's transform into the
    // mesh's TEXCOORD_0 stream at the call site (walkNode). Other slots
    // are checked for divergent transforms and a drop is logged so the
    // operator notices the pathological multi-transform-per-material case.
    outUVTransform = readTexTransform(pbr.baseColorTexture);
    auto noteDivergent = [&](const auto& ti, const char* slotName) {
        const auto t = readTexTransform(ti);
        if (t.isIdentity()) return;
        if (t.equals(outUVTransform)) return;
        MGFX_REPORT_BOUNDARY_DROP(
            kBoundaryMaterial, "KHR_texture_transform", assetPath,
            std::string(slotName) + " slot of " + (m.name.empty() ? "(unnamed)" : m.name),
            "per-slot UV transform diverges from baseColor — dropped (bake uses baseColor)");
    };
    noteDivergent(pbr.metallicRoughnessTexture, "metallicRoughness");
    noteDivergent(m.normalTexture,              "normal");
    noteDivergent(m.occlusionTexture,           "occlusion");
    noteDivergent(m.emissiveTexture,            "emissive");

    return out;
}

// ─── Recursive node walk ─────────────────────────────────────────────────
struct WalkContext {
    const tg::Model&         model;
    const fs::path           assetDir;
    const std::string&       assetPath;

    Scene&                                       scene;
    std::vector<TextureSource>&                  sceneTextures;
    std::unordered_map<int, MaterialIndex>&      materialCache;
    std::unordered_map<int, TextureIndex>&       textureCache;
    // Per-material baked UV transform (populated by getOrBuildMaterial,
    // applied per-primitive in walkNode). Empty / identity entries skip
    // the UV bake step. Keyed by tg::Material index, like materialCache.
    std::unordered_map<int, UVTransform>&        uvTransformCache;
    AssetCapabilityReport&                       capsExtracted;
    const std::vector<math::mat4>&               nodeGlobals;
};

MaterialIndex getOrBuildMaterial(WalkContext& ctx, int materialId) {
    if (materialId < 0) return kInvalidIndex;
    auto it = ctx.materialCache.find(materialId);
    if (it != ctx.materialCache.end()) return it->second;
    UVTransform uvT;
    MaterialDef def = buildMaterial(
        ctx.model,
        ctx.model.materials[static_cast<std::size_t>(materialId)],
        ctx.assetDir, ctx.assetPath,
        ctx.sceneTextures, ctx.textureCache, ctx.capsExtracted, uvT);
    const auto idx = static_cast<MaterialIndex>(ctx.scene.materials.size());
    ctx.scene.materials.push_back(std::move(def));
    ctx.materialCache.emplace(materialId, idx);
    if (!uvT.isIdentity()) ctx.uvTransformCache.emplace(materialId, uvT);
    return idx;
}

void walkNode(WalkContext& ctx, int nodeId, const math::mat4& parentXform) {
    if (nodeId < 0 || nodeId >= static_cast<int>(ctx.model.nodes.size())) return;
    const auto& node  = ctx.model.nodes[static_cast<std::size_t>(nodeId)];
    const auto  world = parentXform * nodeLocalMatrix(node);

    // Capture the index range of objects emitted by this node so a node-level
    // extension (EXT_mesh_gpu_instancing) can apply to every primitive that
    // came out of this mesh.
    const std::size_t objectsBeginIdx = ctx.scene.objects.size();

    // Emit one SceneObject per primitive of the node's mesh.
    if (node.mesh >= 0 && node.mesh < static_cast<int>(ctx.model.meshes.size())) {
        const auto& mesh = ctx.model.meshes[static_cast<std::size_t>(node.mesh)];
        for (std::size_t p = 0; p < mesh.primitives.size(); ++p) {
            const auto& prim = mesh.primitives[p];

            // Position is required; no positions = skip.
            auto posIt = prim.attributes.find("POSITION");
            if (posIt == prim.attributes.end()) {
                MGFX_REPORT_BOUNDARY_DROP(
                    kBoundaryMesh, "primitive.POSITION", ctx.assetPath,
                    mesh.name + "[" + std::to_string(p) + "]",
                    "primitive has no POSITION attribute — skipped");
                continue;
            }

            // Build the MeshData.
            MeshData md;
            md.name = mesh.name + "/" + std::to_string(p);

            std::vector<math::vec3> positions, normals;
            std::vector<math::vec2> uvs;
            std::vector<math::vec4> tangents, colors;
            readVec3FloatAccessor(ctx.model, posIt->second, positions);

            if (auto it = prim.attributes.find("NORMAL");   it != prim.attributes.end())
                readVec3FloatAccessor(ctx.model, it->second, normals);
            if (auto it = prim.attributes.find("TEXCOORD_0"); it != prim.attributes.end())
                readVec2FloatAccessor(ctx.model, it->second, uvs);
            if (auto it = prim.attributes.find("TANGENT");  it != prim.attributes.end())
                readVec4FloatAccessor(ctx.model, it->second, tangents);
            if (auto it = prim.attributes.find("COLOR_0");  it != prim.attributes.end())
                readColorAccessor(ctx.model, it->second, colors);
            
            std::vector<math::uvec4> joints;
            std::vector<math::vec4> weights;
            if (auto it = prim.attributes.find("JOINTS_0"); it != prim.attributes.end())
                readUVec4Accessor(ctx.model, it->second, joints);
            if (auto it = prim.attributes.find("WEIGHTS_0"); it != prim.attributes.end())
                readVec4FloatAccessor(ctx.model, it->second, weights);

            // Bake KHR_texture_transform into UVs if the primitive's material
            // authored a non-identity transform on its baseColor slot. This
            // must happen *after* getOrBuildMaterial populates the cache —
            // we need the material extracted first to know the transform.
            const MaterialIndex matIdxEarly = getOrBuildMaterial(ctx, prim.material);
            if (!uvs.empty()) {
                if (auto it = ctx.uvTransformCache.find(prim.material);
                    it != ctx.uvTransformCache.end()) {
                    applyUVTransform(uvs, it->second);
                }
            }

            md.vertices.resize(positions.size());
            const bool hasNormals = !normals.empty();
            const bool hasTangents = !tangents.empty();
            const bool hasJoints = !joints.empty();
            const bool hasWeights = !weights.empty();
            for (std::size_t i = 0; i < positions.size(); ++i) {
                auto& v = md.vertices[i];
                v.position = positions[i];
                v.normal   = (hasNormals && i < normals.size()) ? normals[i] : math::vec3(0.0f);
                v.uv       = (i < uvs.size())      ? uvs[i]      : math::vec2(0, 0);
                v.color    = (i < colors.size())   ? colors[i]   : math::vec4(1.0f);
                v.tangent  = (hasTangents && i < tangents.size()) ? tangents[i] : math::vec4(0, 0, 0, 1);
                if (hasJoints && i < joints.size()) v.joints = joints[i];
                if (hasWeights && i < weights.size()) v.weights = weights[i];
            }
            ctx.capsExtracted.hasVertexNormals  |= hasNormals;
            ctx.capsExtracted.hasVertexUVs      |= !uvs.empty();
            ctx.capsExtracted.hasVertexTangents |= hasTangents;
            ctx.capsExtracted.hasVertexColors   |= !colors.empty();

            // Indices + triangulation.
            std::vector<std::uint32_t> rawIndices;
            readIndices(ctx.model, prim.indices, rawIndices);
            md.indices = triangulate(rawIndices, prim.mode, positions.size(), ctx.assetPath);
            if (md.indices.empty()) continue;
            ctx.capsExtracted.hasIndexedMeshes = true;

            // Material was resolved (and UV transform cache primed) above
            // so the UV bake step had something to look up. Reuse that.
            const MaterialIndex matIdx = matIdxEarly;

            const auto meshIdx = static_cast<MeshIndex>(ctx.scene.meshes.size());
            ctx.scene.meshes.push_back(std::move(md));

            SceneObject obj;
            obj.name      = node.name + "/" + mesh.name + "/" + std::to_string(p);
            obj.transform = world;
            obj.mesh      = meshIdx;
            obj.material  = matIdx;

            if (node.skin >= 0 && node.skin < static_cast<int>(ctx.model.skins.size())) {
                const auto& skin = ctx.model.skins[static_cast<std::size_t>(node.skin)];
                std::vector<math::mat4> ibms;
                if (skin.inverseBindMatrices >= 0) {
                    readVec4FloatAccessor(ctx.model, skin.inverseBindMatrices, reinterpret_cast<std::vector<math::vec4>&>(ibms));
                } else {
                    ibms.resize(skin.joints.size(), math::mat4(1.0f));
                }
                
                obj.hasSkinning = true;
                obj.skinIndex = node.skin;
                obj.jointOffset = static_cast<std::uint32_t>(ctx.scene.jointMatrices.size());
                obj.numJoints = static_cast<std::uint32_t>(skin.joints.size());

                math::mat4 invWorld = glm::inverse(world);
                for (std::size_t j = 0; j < skin.joints.size(); ++j) {
                    int jointNode = skin.joints[j];
                    math::mat4 globalJ = (jointNode >= 0 && jointNode < static_cast<int>(ctx.nodeGlobals.size())) 
                                         ? ctx.nodeGlobals[static_cast<std::size_t>(jointNode)] 
                                         : math::mat4(1.0f);
                    math::mat4 ibm = (j < ibms.size()) ? ibms[j] : math::mat4(1.0f);
                    
                    // Transform joint matrices into mesh's instance local space
                    // because the shader will apply the `model` matrix (which is `world`)
                    math::mat4 jointMat = invWorld * globalJ * ibm;
                    ctx.scene.jointMatrices.push_back(jointMat);
                }
            }

            ctx.scene.objects.push_back(std::move(obj));
        }
    }

    // EXT_mesh_gpu_instancing — per-instance T/R/S accessors on this node
    // multiply through every SceneObject that came out of this node's mesh.
    // The instance transform is local (in the node's frame); the renderer
    // composes `world * instanceTransforms[i]` via groupModel * instance.model.
    if (auto eit = node.extensions.find("EXT_mesh_gpu_instancing");
        eit != node.extensions.end() && eit->second.IsObject()) {
        const std::size_t objectsEndIdx = ctx.scene.objects.size();
        if (objectsEndIdx > objectsBeginIdx && eit->second.Has("attributes")) {
            const auto& attrs = eit->second.Get("attributes");
            const int tId = attrs.Has("TRANSLATION") ? attrs.Get("TRANSLATION").GetNumberAsInt() : -1;
            const int rId = attrs.Has("ROTATION")    ? attrs.Get("ROTATION").GetNumberAsInt()    : -1;
            const int sId = attrs.Has("SCALE")       ? attrs.Get("SCALE").GetNumberAsInt()       : -1;

            std::vector<math::vec3> ts;
            std::vector<math::vec4> rs;   // glTF (x,y,z,w)
            std::vector<math::vec3> ss;
            if (tId >= 0) readVec3FloatAccessor(ctx.model, tId, ts);
            if (rId >= 0) readVec4FloatAccessor(ctx.model, rId, rs);
            if (sId >= 0) readVec3FloatAccessor(ctx.model, sId, ss);

            // Spec: all present attributes share a single instance count.
            std::size_t n = 0;
            n = std::max(n, ts.size());
            n = std::max(n, rs.size());
            n = std::max(n, ss.size());

            if (n > 0) {
                std::vector<math::mat4> instanceMats;
                instanceMats.reserve(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const math::vec3 t = (i < ts.size()) ? ts[i] : math::vec3(0.0f);
                    const math::vec4 q = (i < rs.size()) ? rs[i] : math::vec4(0,0,0,1);
                    const math::vec3 s = (i < ss.size()) ? ss[i] : math::vec3(1.0f);
                    math::mat4 M(1.0f);
                    M = glm::translate(M, t);
                    // glTF authors quaternions as (x,y,z,w); GLM's quat ctor takes (w,x,y,z).
                    M = M * glm::mat4_cast(glm::quat(q.w, q.x, q.y, q.z));
                    M = glm::scale(M, s);
                    instanceMats.push_back(M);
                }
                for (std::size_t i = objectsBeginIdx; i < objectsEndIdx; ++i) {
                    ctx.scene.objects[i].instanceTransforms = instanceMats;
                }
                ctx.capsExtracted.hasGpuInstancing = true;
            }
        }
    }

    // KHR_lights_punctual reference on this node?
    if (auto it = node.extensions.find("KHR_lights_punctual"); it != node.extensions.end()) {
        if (it->second.Has("light")) {
            const int lightId = it->second.Get("light").GetNumberAsInt();
            // Light authored on the model; we extract once at the document
            // level (see extractLights below) and stamp world-space here.
            if (lightId >= 0 && lightId < static_cast<int>(ctx.scene.lights.size())) {
                auto& L = ctx.scene.lights[static_cast<std::size_t>(lightId)];
                // Position is the node's world translation.
                L.positionOrDirection = math::vec3(world[3]);
                // Direction is the node's local -Z axis transformed to world.
                L.spotDirection = glm::normalize(math::vec3(world * math::vec4(0, 0, -1, 0)));
                if (L.kind == pbr::LightKind::Directional)
                    L.positionOrDirection = L.spotDirection;
            }
        }
    }

    for (int childId : node.children) walkNode(ctx, childId, world);
}

// ─── Document-level light extraction (KHR_lights_punctual) ───────────────
// glTF authors lights at the document level (`extensions.KHR_lights_punctual.lights[]`)
// and references them per-node. We extract the document array once; the
// node walk stamps world transforms.
void extractLights(const tg::Model& model, Scene& scene, AssetCapabilityReport& caps,
                    const std::string& assetPath) {
    auto it = model.extensions.find("KHR_lights_punctual");
    if (it == model.extensions.end()) return;
    if (!it->second.Has("lights")) return;
    const auto& lights = it->second.Get("lights");
    if (!lights.IsArray()) return;

    auto getNumOr = [](const tg::Value& v, const char* key, double fallback) -> double {
        if (!v.Has(key)) return fallback;
        const auto& sub = v.Get(key);
        if (sub.IsReal()) return sub.GetNumberAsDouble();
        if (sub.IsInt())  return static_cast<double>(sub.GetNumberAsInt());
        return fallback;
    };

    const auto count = lights.ArrayLen();
    for (std::size_t i = 0; i < count; ++i) {
        const auto& L = lights.Get(static_cast<int>(i));
        pbr::LightDescriptor ld;
        const auto type = L.Has("type") ? L.Get("type").Get<std::string>() : std::string("directional");
        if      (type == "directional") { ld.kind = pbr::LightKind::Directional; caps.hasDirectionalLights = true; }
        else if (type == "point")       { ld.kind = pbr::LightKind::Point;       caps.hasPointLights = true; }
        else if (type == "spot")        { ld.kind = pbr::LightKind::Spot;        caps.hasSpotLights = true; }
        else {
            MGFX_REPORT_BOUNDARY_DROP(
                "GLTFLight", "type", assetPath, type,
                "unknown punctual light type — slot left as None");
            continue;
        }

        if (L.Has("color") && L.Get("color").IsArray() && L.Get("color").ArrayLen() == 3) {
            const auto& c = L.Get("color");
            // Per-element IsNumber() guard mirrors the material Vec3 parse pattern.
            // Malformed glTF may embed null/string inside a colour array; calling
            // GetNumberAsDouble() on a non-numeric tg::Value is undefined behaviour.
            // glTF spec default light colour is [1,1,1] — use 1.0f as fallback.
            const auto colorF = [&](int i) -> float {
                const auto& v = c.Get(i);
                return v.IsNumber() ? static_cast<float>(v.GetNumberAsDouble()) : 1.0f;
            };
            ld.color = math::vec3(colorF(0), colorF(1), colorF(2));
        }
        ld.radiance      = static_cast<float>(getNumOr(L, "intensity", 1.0));
        ld.rangeMeters   = static_cast<float>(getNumOr(L, "range", 0.0));
        ld.label         = L.Has("name") ? L.Get("name").Get<std::string>() : std::string{};
        ld.isStatic      = true;

        if (ld.kind == pbr::LightKind::Spot && L.Has("spot")) {
            const auto& s = L.Get("spot");
            ld.innerConeRadians = static_cast<float>(getNumOr(s, "innerConeAngle", 0.0));
            ld.outerConeRadians = static_cast<float>(getNumOr(s, "outerConeAngle", 0.7853981633));
        }
        scene.lights.push_back(std::move(ld));
    }
}

// ─── Metadata mapping (asset.extras → scene.metadata) ────────────────────
void mapMetadata(const tg::Model& model, Scene& scene) {
    if (!model.asset.extras.IsObject()) return;
    for (const auto& key : model.asset.extras.Keys()) {
        const auto& v = model.asset.extras.Get(key);
        std::string sval;
        if      (v.IsString()) sval = v.Get<std::string>();
        else if (v.IsReal())   sval = std::to_string(v.GetNumberAsDouble());
        else if (v.IsInt())    sval = std::to_string(v.GetNumberAsInt());
        else if (v.IsBool())   sval = v.Get<bool>() ? "true" : "false";
        if (!sval.empty()) scene.metadata.emplace("gltf:" + key, std::move(sval));
    }
}

}  // anonymous namespace

// ───────────────────────────────────────────────────────────────────────
// GLTFLoader interface
// ───────────────────────────────────────────────────────────────────────

GLTFLoader::GLTFLoader()  = default;
GLTFLoader::~GLTFLoader() = default;

bool GLTFLoader::canHandle(const AssetHeaderView& header) const noexcept {
    // GLB: first 4 bytes are "glTF". Cheap and unambiguous.
    if (header.startsWith("glTF")) return true;
    // ASCII glTF: first non-whitespace char is '{'. Header sniff already
    // skipped no whitespace — we only check the extension here, not bytes,
    // because ASCII glTF can have BOM / leading whitespace and a 16-byte
    // sniff isn't a reliable JSON detector.
    if (header.extensionIs(".gltf")) return true;
    return false;
}

AssetCapabilityReport GLTFLoader::staticCapabilities() const noexcept {
    AssetCapabilityReport r;
    // Geometry
    r.hasIndexedMeshes  = true;
    r.hasVertexNormals  = true;
    r.hasVertexTangents = true;
    r.hasVertexUVs      = true;
    r.hasVertexColors   = true;
    // Materials
    r.hasPBRMetallicRoughness     = true;
    r.hasEmissive                 = true;
    r.hasBaseColorTexture         = true;
    r.hasMetallicRoughnessTexture = true;
    r.hasNormalTexture            = true;
    r.hasOcclusionTexture         = true;
    r.hasEmissiveTexture          = true;
    r.hasAlphaMaskCutoff          = true;
    r.hasAlphaBlend               = true;
    r.hasDoubleSided              = true;
    r.hasUnlit                    = true;
    r.hasIor                      = true;
    r.hasTransmission             = true;
    r.hasClearcoat                = true;
    r.hasIridescence              = true;
    r.hasEmissiveStrength         = true;
    r.hasSpecular                 = true;
    r.hasSheen                    = true;
    r.hasAnisotropy               = true;
    r.hasVolume                   = true;
    // Lights
    r.hasDirectionalLights        = true;
    r.hasPointLights              = true;
    r.hasSpotLights               = true;
    r.hasAreaLights               = false;   // not in KHR_lights_punctual
    // Embedded
    r.hasEmbeddedTextures         = true;    // GLB BIN-chunk image bytes
    // EXT_mesh_gpu_instancing — per-node TRS arrays
    r.hasGpuInstancing            = true;
    return r;
}

bool GLTFLoader::load(std::string_view path, FormatLoadOutcome& out) {
    out.success = false;
    out.scene = Scene{};
    out.scene.sourcePath   = std::string(path);
    out.scene.sourceFormat = "GLTF";

    tg::Model    model;
    tg::TinyGLTF ctx;
    std::string  err, warn;

    const std::string sPath(path);
    const bool isBinary =
        sPath.size() >= 4 &&
        (sPath[sPath.size()-4] == '.') &&
        ((sPath[sPath.size()-3] == 'g' || sPath[sPath.size()-3] == 'G')) &&
        ((sPath[sPath.size()-2] == 'l' || sPath[sPath.size()-2] == 'L')) &&
        ((sPath[sPath.size()-1] == 'b' || sPath[sPath.size()-1] == 'B'));

    bool ok = false;
    try {
        if (isBinary) {
            ok = ctx.LoadBinaryFromFile(&model, &err, &warn, sPath);
            out.scene.sourceFormat = "GLB";
        } else {
            ok = ctx.LoadASCIIFromFile(&model, &err, &warn, sPath);
        }
    } catch (const std::exception& e) {
        out.diagnostics.push_back({LoadDiagnostic::Severity::Error,
                                    std::string("tinygltf threw: ") + e.what()});
        return false;
    }

    if (!warn.empty())
        out.diagnostics.push_back({LoadDiagnostic::Severity::Warning, warn});
    if (!err.empty())
        out.diagnostics.push_back({LoadDiagnostic::Severity::Error,   err});
    if (!ok) {
        log::error("GLTF", "tinygltf load failed for %s : %s", sPath.c_str(), err.c_str());
        return false;
    }

    log::info("GLTF", "parsed %s : %zu nodes / %zu meshes / %zu materials / %zu textures / %zu images",
              sPath.c_str(),
              model.nodes.size(), model.meshes.size(),
              model.materials.size(), model.textures.size(), model.images.size());

    // Document-level lights first (so node walk can index into scene.lights).
    extractLights(model, out.scene, out.extractedCapabilities, sPath);
    mapMetadata(model, out.scene);

    // Walk the scenes (a glTF file may declare a default scene; we walk
    // that one — falling back to the first scene if not declared).
    int sceneId = (model.defaultScene >= 0) ? model.defaultScene : 0;
    if (sceneId < 0 || sceneId >= static_cast<int>(model.scenes.size())) {
        out.diagnostics.push_back({LoadDiagnostic::Severity::Error,
                                    "glTF document has no usable scene"});
        return false;
    }

    const fs::path assetDir = fs::path(sPath).parent_path();
    std::vector<TextureSource>                 sceneTextures;
    std::unordered_map<int, MaterialIndex>     materialCache;
    std::unordered_map<int, TextureIndex>      textureCache;
    std::unordered_map<int, UVTransform>       uvTransformCache;

    // --- Extract Nodes and Skins (Phase 7) ---
    out.scene.nodes.resize(model.nodes.size());
    for (std::size_t i = 0; i < model.nodes.size(); ++i) {
        const auto& gn = model.nodes[i];
        auto& sn = out.scene.nodes[i];
        sn.name = gn.name;
        sn.children = gn.children;
        if (gn.translation.size() == 3) sn.translation = math::vec3(gn.translation[0], gn.translation[1], gn.translation[2]);
        if (gn.rotation.size() == 4) sn.rotation = math::quat(gn.rotation[3], gn.rotation[0], gn.rotation[1], gn.rotation[2]);
        if (gn.scale.size() == 3) sn.scale = math::vec3(gn.scale[0], gn.scale[1], gn.scale[2]);
        if (gn.matrix.size() == 16) {
            sn.useMatrix = true;
            for (int c = 0; c < 4; ++c)
                for (int r = 0; r < 4; ++r)
                    sn.matrix[c][r] = static_cast<float>(gn.matrix[c * 4 + r]);
        }
    }
    for (std::size_t i = 0; i < out.scene.nodes.size(); ++i) {
        for (int child : out.scene.nodes[i].children) {
            if (child >= 0 && child < static_cast<int>(out.scene.nodes.size())) {
                out.scene.nodes[child].parent = static_cast<std::int32_t>(i);
            }
        }
    }
    out.scene.rootNodes = model.scenes[static_cast<std::size_t>(sceneId)].nodes;

    out.scene.skins.resize(model.skins.size());
    for (std::size_t i = 0; i < model.skins.size(); ++i) {
        const auto& gs = model.skins[i];
        auto& ss = out.scene.skins[i];
        ss.name = gs.name;
        ss.joints = gs.joints;
        
        std::vector<math::mat4> ibms;
        if (gs.inverseBindMatrices >= 0) {
            readVec4FloatAccessor(model, gs.inverseBindMatrices, reinterpret_cast<std::vector<math::vec4>&>(ibms));
        } else {
            ibms.resize(gs.joints.size(), math::mat4(1.0f));
        }
        ss.inverseBindMatrices = std::move(ibms);
    }

    std::vector<math::mat4> nodeGlobals(model.nodes.size(), math::mat4(1.0f));
    for (int rootId : model.scenes[static_cast<std::size_t>(sceneId)].nodes) {
        computeNodeGlobals(model, rootId, math::mat4(1.0f), nodeGlobals);
    }

    WalkContext wctx{
        .model            = model,
        .assetDir         = assetDir,
        .assetPath        = sPath,
        .scene            = out.scene,
        .sceneTextures    = sceneTextures,
        .materialCache    = materialCache,
        .textureCache     = textureCache,
        .uvTransformCache = uvTransformCache,
        .capsExtracted    = out.extractedCapabilities,
        .nodeGlobals      = nodeGlobals,
    };
    for (int rootId : model.scenes[static_cast<std::size_t>(sceneId)].nodes)
        walkNode(wctx, rootId, math::mat4(1.0f));

    // --- Extract Animations (Phase 7) ---
    for (const auto& gltfAnim : model.animations) {
        scene::Animation anim;
        anim.name = gltfAnim.name;
        
        for (const auto& gltfSampler : gltfAnim.samplers) {
            scene::AnimationSampler samp;
            if (gltfSampler.interpolation == "STEP") samp.interpolation = scene::Interpolation::Step;
            else if (gltfSampler.interpolation == "CUBICSPLINE") samp.interpolation = scene::Interpolation::CubicSpline;
            else samp.interpolation = scene::Interpolation::Linear;
            
            if (gltfSampler.input >= 0) {
                const auto* data = accessorBytes(model, gltfSampler.input);
                if (data) {
                    std::size_t count = accessorCount(model, gltfSampler.input);
                    std::size_t stride = accessorByteStride(model, gltfSampler.input, sizeof(float));
                    samp.input.resize(count);
                    for (std::size_t i = 0; i < count; ++i) {
                        samp.input[i] = *reinterpret_cast<const float*>(data + i * stride);
                    }
                }
            }
            if (gltfSampler.output >= 0) {
                const auto* data = accessorBytes(model, gltfSampler.output);
                if (data) {
                    std::size_t count = accessorCount(model, gltfSampler.output);
                    const auto& acc = model.accessors[static_cast<std::size_t>(gltfSampler.output)];
                    int comps = 1;
                    if (acc.type == TINYGLTF_TYPE_VEC2) comps = 2;
                    else if (acc.type == TINYGLTF_TYPE_VEC3) comps = 3;
                    else if (acc.type == TINYGLTF_TYPE_VEC4) comps = 4;
                    
                    std::size_t stride = accessorByteStride(model, gltfSampler.output, static_cast<std::size_t>(comps) * sizeof(float));
                    samp.output.resize(count * static_cast<std::size_t>(comps));
                    
                    if (acc.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT) {
                        for (std::size_t i = 0; i < count; ++i) {
                            const float* f = reinterpret_cast<const float*>(data + i * stride);
                            for (int c = 0; c < comps; ++c) samp.output[i * comps + c] = f[c];
                        }
                    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_BYTE && acc.normalized) {
                        for (std::size_t i = 0; i < count; ++i) {
                            const std::int8_t* b = reinterpret_cast<const std::int8_t*>(data + i * stride);
                            for (int c = 0; c < comps; ++c) samp.output[i * comps + c] = std::max(b[c] / 127.0f, -1.0f);
                        }
                    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE && acc.normalized) {
                        for (std::size_t i = 0; i < count; ++i) {
                            const std::uint8_t* b = reinterpret_cast<const std::uint8_t*>(data + i * stride);
                            for (int c = 0; c < comps; ++c) samp.output[i * comps + c] = b[c] / 255.0f;
                        }
                    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_SHORT && acc.normalized) {
                        for (std::size_t i = 0; i < count; ++i) {
                            const std::int16_t* s = reinterpret_cast<const std::int16_t*>(data + i * stride);
                            for (int c = 0; c < comps; ++c) samp.output[i * comps + c] = std::max(s[c] / 32767.0f, -1.0f);
                        }
                    } else if (acc.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT && acc.normalized) {
                        for (std::size_t i = 0; i < count; ++i) {
                            const std::uint16_t* s = reinterpret_cast<const std::uint16_t*>(data + i * stride);
                            for (int c = 0; c < comps; ++c) samp.output[i * comps + c] = s[c] / 65535.0f;
                        }
                    }
                }
            }
            anim.samplers.push_back(std::move(samp));
        }
        
        for (const auto& gltfChannel : gltfAnim.channels) {
            scene::AnimationChannel ch;
            ch.samplerIndex = gltfChannel.sampler;
            ch.targetNode = gltfChannel.target_node;
            if (gltfChannel.target_path == "rotation") ch.targetPath = scene::TargetPath::Rotation;
            else if (gltfChannel.target_path == "scale") ch.targetPath = scene::TargetPath::Scale;
            else if (gltfChannel.target_path == "weights") ch.targetPath = scene::TargetPath::Weights;
            else ch.targetPath = scene::TargetPath::Translation;
            anim.channels.push_back(ch);
        }
        out.scene.animations.push_back(std::move(anim));
    }

    // Move the texture pool into the scene now that all nodes are walked.
    out.scene.textures = std::move(sceneTextures);

    prepareSceneGeometryForRendering(out.scene, &out.extractedCapabilities);

    log::info("GLTF", "extracted %zu objects / %zu meshes / %zu materials / %zu textures / %zu lights / %zu tris",
              out.scene.objects.size(), out.scene.meshes.size(),
              out.scene.materials.size(), out.scene.textures.size(),
              out.scene.lights.size(), out.scene.triangleCount());

    out.success = !out.scene.objects.empty() || !out.scene.lights.empty();
    return out.success;
}

}  // namespace mgfx::scene::gltf

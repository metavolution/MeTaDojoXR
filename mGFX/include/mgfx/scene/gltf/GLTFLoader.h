#pragma once
//
// mgfx/scene/gltf/GLTFLoader.h — glTF 2.0 + GLB 2.0 loader.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// Concrete IAssetFormatLoader for the glTF format family:
//
//   * GLB binary (one-file, magic `glTF` at byte 0, embedded JSON + binary
//     buffer + optionally embedded image buffers in the BIN chunk)
//   * glTF 2.0 ASCII (`{` opener, sidecar .bin + sidecar texture files)
//
// Implementation notes (file is single-TU around tinygltf):
//
//   * `TINYGLTF_IMPLEMENTATION` is `#define`d in GLTFLoader.cpp ONLY. Any
//     other TU that #includes tiny_gltf.h must skip the implementation.
//
//   * tinygltf bundles `stb_image.h` + `json.hpp`; we use those bundled
//     copies (lets us not fight version drift with the standalone stb fetch
//     used by Font.cpp).
//
//   * Embedded image bytes (GLB BIN chunk slices for texture URIs of the
//     form `data:image/...` with base64, OR bufferView-backed images) are
//     handed to EmbeddedImageStore → the engine retrieves them by
//     `embedded://N` URI at GPU upload time. **No base64 round-trip on the
//     hot path**, which is the legacy 26-second savings.
//
//   * Scene-graph: nodes are walked depth-first; per-primitive transforms
//     are baked into world space and stored on `SceneObject.transform`.
//     We do NOT preserve the node tree.
//
//   * Triangulation: we accept the glTF spec's `mode == TRIANGLES` directly
//     and FAN-triangulate `TRIANGLE_FAN` and `TRIANGLE_STRIP`. Other modes
//     (LINES, POINTS) emit a boundary-drop and are skipped.
//
//   * KHR_lights_punctual → LightDescriptor[] (Directional/Point/Spot only;
//     Area is not in the punctual ext).
//
//   * KHR_materials_* extensions: clearcoat / ior / transmission / unlit
//     are extracted into MaterialDef. Anything else (sheen, anisotropy,
//     iridescence, volume) is logged via BoundaryDropLogger and dropped.
// ───────────────────────────────────────────────────────────────────────────

#include <array>
#include <span>
#include <string_view>

#include "mgfx/scene/IAssetFormatLoader.h"

namespace mgfx::scene::gltf {

class GLTFLoader final : public IAssetFormatLoader {
public:
    GLTFLoader();
    ~GLTFLoader() override;

    std::string_view formatName() const noexcept override { return "GLTF"; }

    std::span<const std::string_view> extensions() const noexcept override {
        return {m_extensions.data(), m_extensions.size()};
    }

    bool canHandle(const AssetHeaderView& header) const noexcept override;

    AssetCapabilityReport staticCapabilities() const noexcept override;

    bool load(std::string_view path, FormatLoadOutcome& outResult) override;

private:
    static constexpr std::array<std::string_view, 2> m_extensions = {".glb", ".gltf"};
};

}  // namespace mgfx::scene::gltf

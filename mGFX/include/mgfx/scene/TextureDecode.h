#pragma once
//
// mgfx/scene/TextureDecode.h — turn compressed/encoded texture bytes into RGBA8.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// The asset pipeline produces `TextureSource` records whose `uri` field is
// either a filesystem path or an `embedded://N` handle into the
// `EmbeddedImageStore`. The render side has to turn either source into a
// raw RGBA8 byte buffer it can hand to `vk::Image::uploadStaged`.
//
// Decoding lives in `mgfx_scene` because that's where `STB_IMAGE_IMPLEMENTATION`
// is defined (via tinygltf's bundled stb_image inside `GLTFLoader.cpp`).
// Putting the decoder in `mgfx_vk` would either (a) multi-define stb's
// symbols when both libraries link into the same executable, or (b) require
// a parallel stb fetch in the backend — neither acceptable.
//
// `decodeImage` handles three input shapes uniformly:
//
//   1. `embedded://N` URI  → look up bytes in EmbeddedImageStore, decode
//                             via stbi_load_from_memory (PNG/JPEG/etc.)
//   2. `embedded://N` URI with mime `image/x-mgfx-raw-rgba`
//                          → already-decoded RGBA8 with an 8-byte header
//                             (width:u32, height:u32) — skip stbi
//   3. external file path  → stbi_load(path)
//
// The "raw-rgba" path exists because tinygltf decodes external sidecar
// files / data: URIs eagerly into `image.image`; re-encoding to PNG just
// to round-trip through stbi would be silly. GLTFLoader stashes those with
// the special mime; we read the prefix here.
//
// On failure, returns a default 1×1 white pixel so the upload pipeline
// stays single-path. The caller logs the failure separately if it cares.
// ───────────────────────────────────────────────────────────────────────────

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

namespace mgfx::scene {

// Owning RGBA8 byte buffer. `pixels` is `width * height * 4` bytes.
struct DecodedImage {
    // RGBA8 bytes; freed by the unique_ptr deleter (always `delete[]`,
    // even when the bytes originated inside stbi — the .cpp adopts into a
    // `new uint8_t[]` allocation so the deleter stays uniform).
    struct Deleter { void operator()(std::uint8_t* p) const noexcept; };
    using pixels_type = std::unique_ptr<std::uint8_t[], Deleter>;

    pixels_type   pixels;
    std::uint32_t width  = 0;
    std::uint32_t height = 0;
    bool          ok     = false;   // false ⇒ pixels points at the 1×1 white fallback
};

// Resolve `uri` (either `embedded://N` or a filesystem path), decode to
// RGBA8, return owning bytes. Always returns a usable image — on failure,
// returns a 1×1 white pixel and sets `ok = false`.
DecodedImage decodeImage(std::string_view uri);

// Convenience: release the matching EmbeddedImageStore slot after the
// decoded bytes have been uploaded to the GPU. No-op for filesystem URIs.
// Call this strictly AFTER the GPU upload completes — the caller of
// `decodeImage` owns the lifetime of the decoded `DecodedImage`.
void releaseEmbeddedSourceIfAny(std::string_view uri);

}  // namespace mgfx::scene

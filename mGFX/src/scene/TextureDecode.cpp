// mgfx/src/scene/TextureDecode.cpp — see header for design.
//
// stb_image's symbols are defined in GLTFLoader.cpp via tinygltf's bundled
// implementation (STB_IMAGE_IMPLEMENTATION). We include the header here
// without the implementation macro and link against the same TU.

#include "mgfx/scene/TextureDecode.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "mgfx/scene/EmbeddedImageStore.h"

// stb_image lives inside tinygltf's source tree; the path is added by the
// `mgfx_scene` target's PRIVATE include directory in CMakeLists.txt.
// IMPORTANT: do NOT define STB_IMAGE_IMPLEMENTATION here — it's already
// defined inside GLTFLoader.cpp's tinygltf TU.
#include <stb_image.h>

namespace mgfx::scene {

void DecodedImage::Deleter::operator()(std::uint8_t* p) const noexcept {
    if (!p) return;
    // Distinguish between stbi-allocated bytes (use stbi_image_free) and
    // our owned-vector bytes (use delete[]). We tag the latter by storing
    // a sentinel as the *first* word past the buffer end is not safe; we
    // instead always allocate via `new uint8_t[]` and `delete[]`, copying
    // out of stbi when needed. That keeps the deleter trivially correct.
    delete[] p;
}

namespace {

// Always-safe 1×1 white fallback. Returned on every decode-failure path.
DecodedImage makeFallbackWhite() noexcept {
    DecodedImage out;
    auto* px = new std::uint8_t[4];
    px[0] = px[1] = px[2] = px[3] = 0xFF;
    out.pixels = DecodedImage::pixels_type(px);
    out.width  = 1;
    out.height = 1;
    out.ok     = false;
    return out;
}

bool startsWith(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

// Adopt stbi-allocated bytes into a `delete[]`-managed buffer so the
// DecodedImage deleter is uniform.
DecodedImage adoptStbiPixels(std::uint8_t* stbiBytes, int w, int h) {
    if (!stbiBytes || w <= 0 || h <= 0) {
        if (stbiBytes) stbi_image_free(stbiBytes);
        return makeFallbackWhite();
    }
    const std::size_t bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u;
    auto* owned = new std::uint8_t[bytes];
    std::memcpy(owned, stbiBytes, bytes);
    stbi_image_free(stbiBytes);

    DecodedImage out;
    out.pixels = DecodedImage::pixels_type(owned);
    out.width  = static_cast<std::uint32_t>(w);
    out.height = static_cast<std::uint32_t>(h);
    out.ok     = true;
    return out;
}

}  // namespace

DecodedImage decodeImage(std::string_view uri) {
    if (uri.empty()) return makeFallbackWhite();

    // ─── embedded://N URI path ───────────────────────────────────────────
    if (startsWith(uri, "embedded://")) {
        const std::uint8_t* data = nullptr;
        std::size_t         size = 0;
        std::string         mime;
        if (!EmbeddedImageStore::instance().retrieve(uri, &data, &size, &mime))
            return makeFallbackWhite();

        // Special prefix-encoded RGBA8 (set by GLTFLoader for tinygltf-
        // pre-decoded data: URIs / external sidecar files).
        constexpr std::string_view kRawRgbaMime = "image/x-mgfx-raw-rgba";
        if (mime == kRawRgbaMime) {
            if (size < 8) return makeFallbackWhite();
            std::uint32_t w = 0, h = 0;
            std::memcpy(&w, data + 0, 4);
            std::memcpy(&h, data + 4, 4);
            const std::size_t expectedBytes = std::size_t(w) * std::size_t(h) * 4u;
            if (8 + expectedBytes != size || w == 0 || h == 0) return makeFallbackWhite();
            auto* owned = new std::uint8_t[expectedBytes];
            std::memcpy(owned, data + 8, expectedBytes);
            DecodedImage out;
            out.pixels = DecodedImage::pixels_type(owned);
            out.width  = w;
            out.height = h;
            out.ok     = true;
            return out;
        }

        // Generic compressed (PNG/JPEG/TGA/BMP/...) — let stbi sniff the magic.
        int w = 0, h = 0, ch = 0;
        std::uint8_t* px = stbi_load_from_memory(data, static_cast<int>(size),
                                                  &w, &h, &ch, /*req_comp*/4);
        return adoptStbiPixels(px, w, h);
    }

    // ─── filesystem path ─────────────────────────────────────────────────
    int w = 0, h = 0, ch = 0;
    const std::string path(uri);                  // stbi needs NUL terminator
    std::uint8_t* px = stbi_load(path.c_str(), &w, &h, &ch, /*req_comp*/4);
    if (!px) {
        std::fprintf(stderr, "[mgfx scene] decodeImage failed for '%s' : %s\n",
                     path.c_str(), stbi_failure_reason() ? stbi_failure_reason() : "?");
        return makeFallbackWhite();
    }
    return adoptStbiPixels(px, w, h);
}

void releaseEmbeddedSourceIfAny(std::string_view uri) {
    constexpr std::string_view kPrefix = "embedded://";
    if (uri.size() < kPrefix.size() || uri.substr(0, kPrefix.size()) != kPrefix) return;
    EmbeddedImageStore::instance().release(uri);
}

}  // namespace mgfx::scene

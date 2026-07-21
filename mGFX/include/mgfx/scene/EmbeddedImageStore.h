#pragma once
//
// mgfx/scene/EmbeddedImageStore.h — zero-copy GLB / USDZ texture transfer.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// glTF binary (`.glb`) and USDZ archives ship texture bytes *inside* the
// asset file. The naive path is to base64-encode them as data URIs and let
// the texture loader decode the base64 back to bytes — the legacy code did
// this and paid 26+ seconds for an 87 MB Drone GLB. The win is obvious:
// hand the raw compressed bytes to stbi_load_from_memory directly.
//
// EmbeddedImageStore is the side-channel that makes that possible:
//
//   1. The loader (GLTFLoader / USDLoader) calls `store(mime, bytes, size)`
//      and gets back a synthetic URI like `embedded://17`.
//   2. The TextureSource emitted in the Scene carries that URI.
//   3. At upload time, the render side calls `retrieve(uri, ...)`, gets
//      the raw bytes back, and feeds them straight to stbi.
//   4. After successful GPU upload, the render side calls `release(uri)`
//      to free the host-memory slot.
//
// Why a singleton instead of plumbing a context object through?
//   The producer (loader) and consumer (texture cache) live in different
//   subsystems with no natural "context" between them — the URI string is
//   the natural dependency. A singleton + URI hand-off is the smallest
//   possible coupling. The legacy code did this for the same reason.
//
// Thread safety:
//   All methods are thread-safe; `store` is called from loader threads
//   (potentially many in parallel for big assets), `retrieve` from the
//   render thread. A single mutex around the map is sufficient — entries
//   are large (compressed image bytes), accesses are infrequent.
// ───────────────────────────────────────────────────────────────────────────

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace mgfx::scene {

class EmbeddedImageStore {
public:
    static EmbeddedImageStore& instance() noexcept {
        static EmbeddedImageStore s;
        return s;
    }

    // Stores a copy of `data[..size]` and returns a synthetic URI.
    // `mimeType` is preserved (used by stbi to disambiguate JPEG vs PNG
    // when the magic isn't sufficient — rarely needed in practice).
    std::string store(std::string mimeType,
                       const void* data,
                       std::size_t size) {
        std::scoped_lock lock(m_mutex);
        const std::uint64_t id = m_nextId++;
        Entry e;
        e.mimeType = std::move(mimeType);
        e.bytes.resize(size);
        std::memcpy(e.bytes.data(), data, size);
        m_entries.emplace(id, std::move(e));
        m_totalBytes += size;
        return "embedded://" + std::to_string(id);
    }

    // Returns true and fills out parameters on hit; returns false on miss
    // (unknown URI or already-released).
    bool retrieve(std::string_view uri,
                   const std::uint8_t** outData,
                   std::size_t* outSize,
                   std::string* outMimeType = nullptr) const {
        const std::uint64_t id = parseId(uri);
        if (id == kInvalidId) return false;
        std::scoped_lock lock(m_mutex);
        auto it = m_entries.find(id);
        if (it == m_entries.end()) return false;
        if (outData) *outData = it->second.bytes.data();
        if (outSize) *outSize = it->second.bytes.size();
        if (outMimeType) *outMimeType = it->second.mimeType;
        return true;
    }

    // Drops one entry. Stale `retrieve` returns false rather than hitting
    // a recycled ID (we never reuse IDs; the counter is monotonic).
    void release(std::string_view uri) {
        const std::uint64_t id = parseId(uri);
        if (id == kInvalidId) return;
        std::scoped_lock lock(m_mutex);
        auto it = m_entries.find(id);
        if (it == m_entries.end()) return;
        m_totalBytes -= it->second.bytes.size();
        m_entries.erase(it);
    }

    // Drop everything (scene unload, asset reload).
    void clear() {
        std::scoped_lock lock(m_mutex);
        m_entries.clear();
        m_totalBytes = 0;
        // ID counter intentionally NOT reset — guarantees URI uniqueness
        // across the process lifetime.
    }

    std::size_t entryCount() const noexcept {
        std::scoped_lock lock(m_mutex);
        return m_entries.size();
    }

    std::size_t totalBytes() const noexcept {
        std::scoped_lock lock(m_mutex);
        return m_totalBytes;
    }

private:
    EmbeddedImageStore() = default;

    static constexpr std::uint64_t kInvalidId = ~std::uint64_t{0};

    static std::uint64_t parseId(std::string_view uri) {
        constexpr std::string_view kScheme = "embedded://";
        if (uri.size() <= kScheme.size()) return kInvalidId;
        if (uri.substr(0, kScheme.size()) != kScheme) return kInvalidId;
        std::uint64_t id = 0;
        for (std::size_t i = kScheme.size(); i < uri.size(); ++i) {
            const char c = uri[i];
            if (c < '0' || c > '9') return kInvalidId;
            id = id * 10 + static_cast<std::uint64_t>(c - '0');
        }
        return id;
    }

    struct Entry {
        std::string                mimeType;
        std::vector<std::uint8_t>  bytes;
    };

    mutable std::mutex                              m_mutex;
    std::unordered_map<std::uint64_t, Entry>        m_entries;
    std::uint64_t                                   m_nextId    = 0;
    std::size_t                                     m_totalBytes = 0;
};

}  // namespace mgfx::scene

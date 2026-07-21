#pragma once
//
// mgfx/scene/UniversalAssetLoader.h — Strategy/registry orchestrator.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// The single entry point callers use:
//
//     mgfx::scene::UniversalAssetLoader loader;
//     loader.registerFormatLoader(std::make_unique<gltf::GLTFLoader>());
//     loader.registerFormatLoader(std::make_unique<usd::USDLoader>());
//
//     auto result = loader.loadAsset("Drone.glb");
//     if (result.success) engine.adopt(result.scene);
//
// The orchestrator is dumb on purpose — it only does five things:
//
//   1. Read the first 16 bytes of the file (header sniff)
//   2. Find the loader whose `canHandle` returns true
//   3. Call its `load(path, outcome)` inside a try/catch (defence in depth;
//      the loader contract says it doesn't throw, this catches the bug if
//      it ever does)
//   4. Run AssetCapabilityGate + AssetValidation on the produced Scene
//   5. Insert into the LRU cache; return
//
// LRU cache:
//   Keyed by canonical (absolute, lexically_normal) file path. Capacity is
//   small (8 by default) — assets are large and we don't want to pin
//   gigabytes of GPU-bound bytes in host memory. Eviction is least-recently-
//   loaded; cache hits skip every step and return a *copy* of the cached
//   Scene (cheap — Scene is mostly vectors of POD).
//
//   The cache is opt-out: `loadAssetUncached` skips it entirely (used by
//   reload-on-disk-change watchers).
// ───────────────────────────────────────────────────────────────────────────

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "mgfx/scene/IAssetFormatLoader.h"
#include <future>

namespace mgfx::core {
class TaskGraph;
}

namespace mgfx::scene {

class UniversalAssetLoader {
public:
    struct Config {
        // Maximum number of distinct asset paths to keep cached. Anything
        // larger than this evicts least-recently-used. 0 disables caching.
        std::size_t cacheCapacity = 8;

        // If true, validation errors abort the load (FormatLoadOutcome
        // .success = false). If false, errors are logged but the scene
        // is still returned. Default: true (strict).
        bool abortOnValidationError = true;

        // Optional task graph for async loading.
        core::TaskGraph* taskGraph = nullptr;
    };

    UniversalAssetLoader() = default;
    explicit UniversalAssetLoader(Config cfg) : m_cfg(cfg) {}

    // Register a concrete loader. First-registered-wins on canHandle ties,
    // but in practice the format sniffs are mutually exclusive.
    void registerFormatLoader(std::unique_ptr<IAssetFormatLoader> loader);

    // Cache-aware load. Returns by value — Scene is cheap-to-copy.
    FormatLoadOutcome loadAsset(std::string_view path);

    // Asynchronous load using the configured TaskGraph.
    std::future<FormatLoadOutcome> loadAssetAsync(std::string_view path);

    // Cache-bypass load. Use when you know the file changed on disk.
    FormatLoadOutcome loadAssetUncached(std::string_view path);

    // Drop one cached entry by path (or all entries with empty path).
    void invalidate(std::string_view path = {});

    // Diagnostics
    std::size_t cacheSize() const noexcept;
    std::size_t registeredLoaderCount() const noexcept;

private:
    // Internal — owns the dispatch + validation + caching logic.
    FormatLoadOutcome runLoaders(std::string_view path);
    IAssetFormatLoader* selectLoader(const AssetHeaderView& header) const;

    Config                                                m_cfg;
    std::vector<std::unique_ptr<IAssetFormatLoader>>      m_loaders;

    // LRU cache: list keeps order (front = most recent), map indexes into it.
    struct CacheNode { std::string key; FormatLoadOutcome value; };
    mutable std::mutex                                    m_mutex;
    std::list<CacheNode>                                  m_lru;
    std::unordered_map<std::string,
                        std::list<CacheNode>::iterator>   m_index;
};

}  // namespace mgfx::scene

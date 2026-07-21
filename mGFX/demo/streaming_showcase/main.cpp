// demo/streaming_showcase/main.cpp — Seamless Asynchronous Asset Streaming
//
// ─── PURPOSE ──────────────────────────────────────────────────────────────
// Demonstrates the true power of mGFX's Phase 75 Asynchronous Task Graph
// Integration. Assets are streamed into memory and uploaded to VRAM entirely
// in the background without dropping a single frame or stalling the main loop.
// 
// We use `UniversalAssetLoader::loadAssetAsync()` to fetch the data from disk,
// then `engine.adopt()` transfers the data to the GPU via `AsyncUploader`.

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "mgfx/Engine.h"
#include "mgfx/scene/UniversalAssetLoader.h"
#include "mgfx/scene/asset_inspect/AutoFit.h"
#include "mgfx/scene/gltf/GLTFLoader.h"
#if MGFX_HAS_USD
#  include "mgfx/scene/usd/USDLoader.h"
#endif

using namespace mgfx;
using mgfx::scene::asset_inspect::AutoFit;
using mgfx::scene::asset_inspect::computeAutoFit;
using mgfx::scene::asset_inspect::autoFitMatrix;

namespace {

struct StreamedChunk {
    std::string path;
    std::string label;
    math::vec3 position;

    // Async state
    std::future<scene::FormatLoadOutcome> futureOutcome;
    bool isPending = false;
    bool isLoaded = false;
    
    scene::SceneHandle handle;
    math::mat4 fit = math::mat4(1.0f);

    StreamedChunk(std::string p, std::string l, math::vec3 pos) : path(std::move(p)), label(std::move(l)), position(pos) {}
    StreamedChunk(StreamedChunk&&) = default;
    StreamedChunk& operator=(StreamedChunk&&) = default;
};

void drawHandle(Drawable& d, const scene::SceneHandle& h, const math::mat4& fit) {
    for (const auto& o : h.objects) {
        const auto& mesh = *h.meshes[o.meshIndex];
        const auto  mat  =  h.materials[o.materialIndex];
        const math::mat4 M = fit * o.transform;
        std::uint32_t flags = o.hasSkinning ? mgfx::pbr::kFeatureFlagSkinning : 0;

        if (!o.instances.empty()) {
            if (o.translucent) {
                d.drawTranslucentInstanced(mesh, mat, std::span<const vk::InstanceData>(o.instances),
                                  M, o.baseColorTint, mgfx::pbr::RenderMode::Full, flags);
            } else {
                d.drawInstanced(mesh, mat, std::span<const vk::InstanceData>(o.instances),
                                  M, o.baseColorTint, mgfx::pbr::RenderMode::Full, flags);
            }
        } else if (o.translucent) {
            d.drawTranslucent(mesh, mat, M, o.baseColorTint, mgfx::pbr::RenderMode::Full, flags);
        } else {
            d.draw           (mesh, mat, M, o.baseColorTint, mgfx::pbr::RenderMode::Full, flags);
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    RenderQuality quality = RenderQuality::high();
    quality.parseFromArgv(argc, argv);

    std::string assetDir = "assets/gfx-assets/";
#ifdef MGFX_DEMO_ASSET_DIR
    assetDir = std::string(MGFX_DEMO_ASSET_DIR);
#endif

    Engine::Config cfg{};
    cfg.quality = quality;
    cfg.validateShaderContract = true;
    cfg.maxMaterials = 256;
#ifdef MGFX_DEMO_SHADER_DIR
    cfg.shaderSourceDir = MGFX_DEMO_SHADER_DIR;
#endif
#ifdef MGFX_DEMO_FONT_PATH
    cfg.text.fontPath = MGFX_DEMO_FONT_PATH;
    cfg.text.fontPixelHeight = 18.0f;
#endif

    vk::Context ctx(vk::Context::CreateInfo{
        .width  = 1920,
        .height = 1080,
        .title  = "mGFX Streaming Showcase",
    });
    vk::Swapchain swap(ctx);
    vk::FrameLoop loop(ctx, swap);

    Engine engine(ctx, swap, loop, cfg);

    scene::UniversalAssetLoader loader;
    loader.registerFormatLoader(std::make_unique<scene::gltf::GLTFLoader>());
#if MGFX_HAS_USD
    loader.registerFormatLoader(std::make_unique<scene::usd::USDLoader>());
#endif

    // Define chunks to be streamed in as the camera moves.
    std::vector<StreamedChunk> chunks;
    chunks.emplace_back(assetDir + "sabers/obiwan_lightsaber_solo.glb", "Obi-Wan Saber", math::vec3(-3.0f, 0.0f, 0.0f));
    chunks.emplace_back(assetDir + "sabers/luke_skywalkers_lightsaber.glb", "Luke Saber", math::vec3(0.0f, 0.0f, 0.0f));
    chunks.emplace_back(assetDir + "enemy-drones/drone1.glb", "Enemy Drone", math::vec3(3.0f, 0.0f, 0.0f));
    chunks.emplace_back(assetDir + "rooms/room01-complete.glb", "Room", math::vec3(0.0f, 0.0f, 6.0f));

    pbr::Atmosphere atmo{};
    atmo.horizonTint   = math::vec3(0.42f, 0.36f, 0.32f);
    atmo.zenithTint    = math::vec3(0.20f, 0.13f, 0.10f);
    atmo.worldRadiance = 0.55f;
    engine.setAtmosphere(atmo);

    pbr::LightSourceRegistry reg{};
    reg.slots[0].kind                = pbr::LightKind::Directional;
    reg.slots[0].positionOrDirection = math::vec3(-0.40f, -1.00f, -0.35f);
    reg.slots[0].color               = math::vec3(1.00f, 0.96f, 0.88f);
    reg.slots[0].radiance            = 3.4f;
    reg.slots[0].castsShadow         = true;
    reg.activeCount = 1;
    engine.setLights(reg);

    Camera cam{
        .eye      = math::vec3(0.0f, 0.30f, 6.5f),
        .target   = math::vec3(0.0f, 0.10f, 0.0f),
        .fovYRad  = math::radians(46.0f),
    };

    double t = 0.0;
    int chunkIndex = 0;
    double nextSpawnTime = 1.0; // Start spawning after 1 second

    while (!ctx.shouldClose()) {
        ctx.pollEvents();
        t += 1.0 / 60.0;
        
        // Spawn chunks periodically
        if (t >= nextSpawnTime && chunkIndex < chunks.size()) {
            chunks[chunkIndex].isPending = true;
            chunks[chunkIndex].futureOutcome = loader.loadAssetAsync(chunks[chunkIndex].path);
            chunkIndex++;
            nextSpawnTime = t + 2.0; // Next chunk 2 seconds later
        }

        // Check for completed streams
        for (auto& chunk : chunks) {
            if (chunk.isPending && chunk.futureOutcome.valid()) {
                if (chunk.futureOutcome.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                    auto outcome = chunk.futureOutcome.get();
                    if (outcome.success) {
                        const AutoFit af = computeAutoFit(outcome.scene, chunk.label, 1.0f);
                        chunk.fit = autoFitMatrix(af, chunk.position);
                        chunk.handle = engine.adopt(outcome.scene);
                        chunk.isLoaded = true;
                        std::printf("Streamed chunk adopted successfully: %s\n", chunk.label.c_str());
                    } else {
                        std::printf("Failed to stream chunk: %s\n", chunk.label.c_str());
                    }
                    chunk.isPending = false;
                }
            }
        }

        // Camera orbit
        const float r  = 8.0f;
        const float th = float(t) * 0.2f;
        cam.eye = math::vec3(std::sin(th) * r, 2.0f, std::cos(th) * r);
        cam.target = math::vec3(0.0f, 0.0f, 0.0f);

        engine.runFrame(cam, [&](Drawable& d) {
            for (const auto& chunk : chunks) {
                if (chunk.isLoaded) {
                    drawHandle(d, chunk.handle, chunk.fit);
                }
            }
            d.drawText("Asynchronous Streaming Showcase", math::vec2(16.0f, 14.0f), 16.0f);
        });
    }
    
    engine.waitIdle();
    return 0;
}
catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 1;
}

// demo/asset_load/main.cpp — load a GLB and a USDZ side-by-side.
//
// ─── WHAT THIS DEMO PROVES ─────────────────────────────────────────────────
// The user-facing payoff for the entire Phase 4 asset-loader build-out:
//   ① one process, two formats (glTF binary + Universal Scene Description
//      compressed package), same render pipeline, no plumbing differences;
//   ② GLB internal images and USDZ archive members both reach the GPU
//      through `EmbeddedImageStore` — zero `/tmp` files, zero fopen of
//      archive members, zero base64 round-trips;
//   ③ both formats round-trip through `Scene → Engine::adopt(...) →
//      SceneHandle` and render side-by-side via the canonical replay shape
//      documented in `mgfx/scene/SceneHandle.h`.
//
// The demo deliberately stays small (≤ ~150 LOC). It is the smallest
// possible end-to-end proof of the loader; tests live under tests/ and
// cover the property-level invariants.
//
// CLI:
//   --glb=<path>     (default: assets/gfx-assets/rooms/room01-complete.glb)
//   --usdz=<path>    (default: assets/gfx-assets/SC2Artanis.usdz)
//   --no-usd         skip the USDZ slot if pxr isn't present at build time
//
// Layout: GLB on the left (x=-2.0), USDZ on the right (x=+2.0). Each scene
// is auto-fitted into a unit cube via its bounding box (computed from the
// adopted meshes' vertex positions) so wildly different asset scales still
// frame nicely.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include <glm/gtc/matrix_transform.hpp>

#include "mgfx/Engine.h"
#include "mgfx/scene/UniversalAssetLoader.h"
#include "mgfx/scene/gltf/GLTFLoader.h"
#if MGFX_HAS_USD
#  include "mgfx/scene/usd/USDLoader.h"
#endif

using namespace mgfx;

namespace {

struct CliArgs {
    std::string glbPath  = "assets/gfx-assets/rooms/room01-complete.glb";
    std::string usdzPath = "assets/gfx-assets/SC2Artanis.usdz";
    bool        useUsd   = true;
};

CliArgs parseCli(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string_view s = argv[i];
        constexpr std::string_view kGlb  = "--glb=";
        constexpr std::string_view kUsdz = "--usdz=";
        if (s.starts_with(kGlb))       a.glbPath  = std::string(s.substr(kGlb.size()));
        else if (s.starts_with(kUsdz)) a.usdzPath = std::string(s.substr(kUsdz.size()));
        else if (s == "--no-usd")      a.useUsd   = false;
        else std::fprintf(stderr, "[asset_load] ignoring unknown arg: %s\n", argv[i]);
    }
    return a;
}

// Bounding-box fit: walks the CPU-side Scene (vk::Mesh discards CPU vertex
// data after upload) to compute the world-space AABB across all draw
// objects, then scale + translate so the asset fits centred at
// `targetCentre` with max half-extent `targetHalfExtent`. Computed once
// before the render loop.
math::mat4 fitMatrix(const scene::Scene& s,
                       const math::vec3& targetCentre,
                       float targetHalfExtent) {
    if (s.objects.empty()) return math::mat4(1.0f);
    math::vec3 lo( std::numeric_limits<float>::max());
    math::vec3 hi(-std::numeric_limits<float>::max());
    bool any = false;
    for (const auto& o : s.objects) {
        if (o.mesh < 0 || static_cast<std::size_t>(o.mesh) >= s.meshes.size()) continue;
        const auto& mesh = s.meshes[static_cast<std::size_t>(o.mesh)];
        for (const auto& v : mesh.vertices) {
            const math::vec4 pw = o.transform * math::vec4(v.position, 1.0f);
            lo = math::vec3(std::min(lo.x, pw.x), std::min(lo.y, pw.y), std::min(lo.z, pw.z));
            hi = math::vec3(std::max(hi.x, pw.x), std::max(hi.y, pw.y), std::max(hi.z, pw.z));
            any = true;
        }
    }
    if (!any) return math::mat4(1.0f);
    const math::vec3 centre = (lo + hi) * 0.5f;
    const math::vec3 ext    = (hi - lo) * 0.5f;
    const float maxHalf = std::max({ext.x, ext.y, ext.z, 1e-6f});
    const float scale   = targetHalfExtent / maxHalf;
    math::mat4 M(1.0f);
    M = glm::translate(M, targetCentre);
    M = glm::scale    (M, math::vec3(scale));
    M = glm::translate(M, -centre);
    return M;
}

void drawHandle(Drawable& d, const scene::SceneHandle& h, const math::mat4& fit) {
    for (const auto& o : h.objects) {
        const auto& mesh = *h.meshes[o.meshIndex];
        const auto  mat  =  h.materials[o.materialIndex];
        const math::mat4 M = fit * o.transform;
        std::uint32_t flags = o.hasSkinning ? mgfx::pbr::kFeatureFlagSkinning : 0;
        
        if (!o.instances.empty()) {
            // EXT_mesh_gpu_instancing path — one bound buffer, N indexed draws.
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

}  // anonymous namespace

int main(int argc, char** argv) try {
    const CliArgs cli = parseCli(argc, argv);

    vk::Context ctx(vk::Context::CreateInfo{
        .width  = 2560,
        .height = 1440,
        .title  = "mGFX — asset_load (GLB ⟷ USDZ)",
    });
    vk::Swapchain swap(ctx);
    vk::FrameLoop loop(ctx, swap);

    Engine engine(ctx, swap, loop, Engine::Config{
        .validateShaderContract  = true,
#ifdef MGFX_DEMO_SHADER_DIR
        .shaderSourceDir         = MGFX_DEMO_SHADER_DIR,
#endif
    });

    // ── Loader registration ──────────────────────────────────────────────
    scene::UniversalAssetLoader loader;
    loader.registerFormatLoader(std::make_unique<scene::gltf::GLTFLoader>());
#if MGFX_HAS_USD
    if (cli.useUsd) {
        loader.registerFormatLoader(std::make_unique<scene::usd::USDLoader>());
    }
#endif

    struct LoadedAsset {
        scene::SceneHandle handle;
        math::mat4         fit = math::mat4(1.0f);
    };

    auto loadAndAdopt = [&](const std::string& path,
                              const math::vec3& centre,
                              float halfExtent) -> LoadedAsset {
        LoadedAsset la;
        auto outcome = loader.loadAsset(path);
        if (!outcome.success) {
            std::fprintf(stderr, "[asset_load] load failed for '%s'\n", path.c_str());
            return la;
        }
        std::printf("[asset_load] %s : %zu objects / %zu meshes / %zu materials / %zu textures / %zu lights / %zu tris\n",
                    path.c_str(),
                    outcome.scene.objects.size(),
                    outcome.scene.meshes.size(),
                    outcome.scene.materials.size(),
                    outcome.scene.textures.size(),
                    outcome.scene.lights.size(),
                    outcome.scene.triangleCount());
        la.fit    = fitMatrix(outcome.scene, centre, halfExtent);
        la.handle = engine.adopt(outcome.scene);
        return la;
    };

    constexpr float kHalfExtent = 1.0f;
    LoadedAsset glb = loadAndAdopt(cli.glbPath, math::vec3(-2.0f, 0.0f, 0.0f), kHalfExtent);
#if MGFX_HAS_USD
    LoadedAsset usdz = cli.useUsd ? loadAndAdopt(cli.usdzPath, math::vec3(+2.0f, 0.0f, 0.0f), kHalfExtent)
                                   : LoadedAsset{};
#else
    LoadedAsset usdz{};
#endif

    if (glb.handle.failedTextureDecodes || usdz.handle.failedTextureDecodes) {
        std::fprintf(stderr,
            "[asset_load] note: %u/%u textures fell back to 1×1 stub (glb/usdz)\n",
            glb.handle.failedTextureDecodes, usdz.handle.failedTextureDecodes);
    }

    // ── Lighting + atmosphere — shared sunset rig (same as engine_minimal) ─
    pbr::Atmosphere atmo{};
    atmo.horizonTint   = math::vec3(0.95f, 0.55f, 0.30f);
    atmo.zenithTint    = math::vec3(0.10f, 0.20f, 0.55f);
    atmo.worldRadiance = 0.7f;
    engine.setAtmosphere(atmo);

    pbr::LightSourceRegistry reg{};
    reg.slots[0].kind     = pbr::LightKind::Directional;
    reg.slots[0].positionOrDirection = math::vec3(0.4f, -1.0f, -0.4f);
    reg.slots[0].color    = math::vec3(1.0f, 0.96f, 0.88f);
    reg.slots[0].radiance = 4.0f;
    reg.slots[1].kind     = pbr::LightKind::Directional;
    reg.slots[1].positionOrDirection = math::vec3(-0.5f, -0.3f, 0.6f);
    reg.slots[1].color    = math::vec3(0.55f, 0.70f, 1.0f);
    reg.slots[1].radiance = 1.0f;
    reg.activeCount = 2;
    // Layer scene-authored lights on top of the seed rig — KHR_lights_punctual
    // (GLB) and UsdLux (USDZ) lights merged into the first available None slots.
    const auto mGlb  = reg.merge(glb.handle.lights);
    const auto mUsdz = reg.merge(usdz.handle.lights);
    if (mGlb || mUsdz) {
        std::printf("[asset_load] merged %u GLB + %u USDZ scene lights into registry\n",
                    mGlb, mUsdz);
    }
    engine.setLights(reg);

    // ── Slow orbit camera so both subjects stay framed ──────────────────
    Camera cam{
        .eye      = math::vec3(0.0f, 1.5f, 6.5f),
        .target   = math::vec3(0.0f),
        .fovYRad  = math::radians(50.0f),
    };

    double t = 0.0;
    while (!ctx.shouldClose()) {
        ctx.pollEvents();
        t += 1.0 / 60.0;
        const float r  = 6.5f;
        const float th = float(t) * 0.25f;
        cam.eye = math::vec3(std::sin(th) * r, 1.5f, std::cos(th) * r);

        engine.runFrame(cam, [&](Drawable& d) {
            drawHandle(d, glb.handle,  glb.fit);
            drawHandle(d, usdz.handle, usdz.fit);
        });
    }
    engine.waitIdle();
    return 0;
}
catch (const std::exception& e) {
    std::fprintf(stderr, "[asset_load] fatal: %s\n", e.what());
    return 1;
}

// demo/procedural_tree/main.cpp — showcase for Procedural Fractal Tree Generation.
//
// This demo showcases the new makeTree() procedural mesh generation.
// It generates a complex 3D L-System tree geometry purely on the CPU,
// which is then uploaded as a single mesh and drawn.
// This is perfect for generating procedural forests.

#include <cmath>
#include <cstdio>
#include <vector>
#include <glm/gtc/matrix_transform.hpp>
#include "mgfx/Engine.h"
#include "mgfx/vk/Mesh.h"

using namespace mgfx;

int main() try {
    vk::Context ctx(vk::Context::CreateInfo{
        .title = "mGFX — Procedural Tree Demo"
    });
    vk::Swapchain swap(ctx);
    vk::FrameLoop loop(ctx, swap);

    Engine::Config cfg{};
    cfg.validateShaderContract = true;
#ifdef MGFX_DEMO_SHADER_DIR
    cfg.shaderSourceDir = MGFX_DEMO_SHADER_DIR;
#endif
#ifdef MGFX_DEMO_FONT_PATH
    cfg.text.fontPath = MGFX_DEMO_FONT_PATH;
    cfg.text.fontPixelHeight = 24.0f;
#endif
    Engine engine(ctx, swap, loop, cfg);

    // Generate procedural tree
    vk::Mesh tree = vk::Mesh::makeTree(engine.context(), 8.0f, 0.4f, 5);
    
    // Create wood material
    pbr::Material mtlWood{};
    mtlWood.baseColorFactor = math::vec4(0.4f, 0.25f, 0.15f, 1.0f);
    mtlWood.metallic = 0.0f;
    mtlWood.roughness = 0.85f;
    MaterialHandle hWood = engine.materials()->createMaterial(mtlWood);
    
    // Create ground plane
    vk::Mesh plane = vk::Mesh::makePlane(engine.context(), 50.0f, 1);
    pbr::Material mtlGround{};
    mtlGround.baseColorFactor = math::vec4(0.15f, 0.3f, 0.1f, 1.0f);
    mtlGround.metallic = 0.0f;
    mtlGround.roughness = 0.9f;
    MaterialHandle hGround = engine.materials()->createMaterial(mtlGround);

    pbr::Atmosphere atmo{};
    atmo.horizonTint = math::vec3(0.6f, 0.7f, 0.9f);
    atmo.zenithTint = math::vec3(0.2f, 0.4f, 0.8f);
    atmo.worldRadiance = 1.0f;
    engine.setAtmosphere(atmo);

    pbr::LightSourceRegistry reg{};
    reg.slots[0].kind = pbr::LightKind::Directional;
    reg.slots[0].positionOrDirection = glm::normalize(math::vec3(1.0f, -0.8f, 1.0f));
    reg.slots[0].color = math::vec3(1.0f, 0.9f, 0.8f);
    reg.slots[0].radiance = 3.0f;
    engine.setLights(reg);

    double t = 0.0;
    while (!ctx.shouldClose()) {
        ctx.pollEvents();
        t += 1.0 / 60.0;

        float camX = std::sin(t * 0.3f) * 20.0f;
        float camZ = std::cos(t * 0.3f) * 20.0f;

        Camera cam{
            .eye = math::vec3(camX, 5.0f, camZ),
            .target = math::vec3(0.0f, 4.0f, 0.0f),
            .fovYRad = math::radians(60.0f),
        };

        engine.runFrame(cam, [&](Drawable& draw) {
            // Draw ground
            draw.draw(plane, hGround, math::mat4(1.0f));
            
            // Draw central tree
            draw.draw(tree, hWood, math::mat4(1.0f));
            
            // Draw some smaller trees around
            for(int i = 0; i < 5; ++i) {
                float angle = (float(i) / 5.0f) * 2.0f * 3.14159f;
                math::vec3 pos(std::cos(angle) * 10.0f, 0.0f, std::sin(angle) * 10.0f);
                math::mat4 M = glm::translate(math::mat4(1.0f), pos);
                M = glm::scale(M, math::vec3(0.6f + (i * 0.1f)));
                draw.draw(tree, hWood, M);
            }

            draw.drawText("Procedural L-System Fractal Tree\nGeometry generated dynamically", math::vec2(20.0f, 20.0f), 24.0f);
        });
    }
    engine.waitIdle();
    return 0;
}
catch (const std::exception& e) {
    std::fprintf(stderr, "[mgfx procedural_tree demo] fatal: %s\n", e.what());
    return 1;
}

// demo/torus_knot_showcase/main.cpp — showcase for Procedural Torus Knot Generation.
#include <cmath>
#include <cstdio>
#include <vector>
#include <glm/gtc/matrix_transform.hpp>
#include "mgfx/Engine.h"
#include "mgfx/vk/Mesh.h"

using namespace mgfx;

int main() try {
    vk::Context ctx(vk::Context::CreateInfo{
        .title = "mGFX — Torus Knot Demo"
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

    vk::Mesh knot = vk::Mesh::makeTorusKnot(engine.context(), 1.5f, 0.4f, 2, 3, 256, 64);
    
    pbr::Material mtlKnot{};
    mtlKnot.baseColorFactor = math::vec4(1.0f, 0.8f, 0.2f, 1.0f); // Gold
    mtlKnot.metallic = 1.0f;
    mtlKnot.roughness = 0.2f;
    mtlKnot.clearcoatFactor = 1.0f;
    mtlKnot.clearcoatRoughnessFactor = 0.05f;
    MaterialHandle hKnot = engine.materials()->createMaterial(mtlKnot);
    
    vk::Mesh plane = vk::Mesh::makePlane(engine.context(), 50.0f, 1);
    pbr::Material mtlGround{};
    mtlGround.baseColorFactor = math::vec4(0.1f, 0.15f, 0.2f, 1.0f);
    mtlGround.metallic = 0.0f;
    mtlGround.roughness = 0.9f;
    MaterialHandle hGround = engine.materials()->createMaterial(mtlGround);

    pbr::Atmosphere atmo{};
    atmo.horizonTint = math::vec3(0.6f, 0.4f, 0.7f);
    atmo.zenithTint = math::vec3(0.2f, 0.1f, 0.4f);
    atmo.worldRadiance = 1.2f;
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

        float camX = std::sin(t * 0.3f) * 8.0f;
        float camZ = std::cos(t * 0.3f) * 8.0f;

        Camera cam{
            .eye = math::vec3(camX, 4.0f, camZ),
            .target = math::vec3(0.0f, 0.0f, 0.0f),
            .fovYRad = math::radians(60.0f),
        };

        engine.runFrame(cam, [&](Drawable& draw) {
            draw.draw(plane, hGround, glm::translate(math::mat4(1.0f), math::vec3(0.0f, -2.5f, 0.0f)));
            
            math::mat4 M = glm::rotate(math::mat4(1.0f), float(t * 0.5), math::vec3(0.0f, 1.0f, 0.0f));
            M = glm::rotate(M, float(t * 0.2), math::vec3(1.0f, 0.0f, 0.0f));
            draw.draw(knot, hKnot, M);

            draw.drawText("Procedural Torus Knot\nGeometry dynamically generated", math::vec2(20.0f, 20.0f), 24.0f);
        });
    }
    engine.waitIdle();
    return 0;
}
catch (const std::exception& e) {
    std::fprintf(stderr, "[mgfx torus_knot demo] fatal: %s\n", e.what());
    return 1;
}

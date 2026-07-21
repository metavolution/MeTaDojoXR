// demo/engine_minimal/main.cpp — the smallest possible mGFX program.
//
// Same scene as the cube demo (one cube, one PBR material, one directional
// light) but rebuilt through the `mgfx::Engine` façade. Shows how much
// boilerplate the façade collapses: this file is ~50 LoC vs ~360 in
// demo/cube/main.cpp.

#include <cmath>
#include <cstdio>

#include <glm/gtc/matrix_transform.hpp>

#include "mgfx/Engine.h"
#include "mgfx/pbr/Weather.h"

using namespace mgfx;

int main() try {
    vk::Context ctx(vk::Context::CreateInfo{
        .title                   = "mGFX — engine façade demo",
    });
    vk::Swapchain swap(ctx);
    vk::FrameLoop loop(ctx, swap);

    Engine engine(ctx, swap, loop, Engine::Config{
        .validateShaderContract  = true,
#ifdef MGFX_DEMO_SHADER_DIR
        .shaderSourceDir         = MGFX_DEMO_SHADER_DIR,
#endif
    });

    // Mesh + material live for the whole program.
    vk::Mesh cube = vk::Mesh::makeCube(engine.context());

    pbr::Material mtl{};
    mtl.baseColorFactor = math::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    mtl.metallic        = 0.2f;
    mtl.roughness       = 0.4f;
    const MaterialHandle h = engine.materials()->createMaterial(mtl);

    // Sunset atmosphere + one warm directional + one cool fill light.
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
    engine.setLights(reg);

    Camera cam{
        .eye      = math::vec3(0.0f, 1.5f, 4.5f),
        .target   = math::vec3(0.0f),
        .fovYRad  = math::radians(50.0f),
    };

    double t = 0.0;
    while (!ctx.shouldClose()) {
        ctx.pollEvents();
        t += 1.0 / 60.0;  // dependency-free heartbeat; FrameLoop owns real time
        
        // Cycle weather to demonstrate rain and snow!
        pbr::Weather weather{};
        weather.rainIntensity = std::max(0.0, std::sin(t * 0.5));
        weather.snowIntensity = std::max(0.0, std::cos(t * 0.5));
        weather.wetness = weather.rainIntensity * 0.8; 
        engine.setWeather(weather);

        engine.runFrame(cam, [&](Drawable& draw) {
            math::mat4 M = math::mat4(1.0f);
            M = glm::rotate(M, float(t) * 0.7f, math::vec3(0, 1, 0));
            M = glm::rotate(M, float(t) * 0.3f, math::vec3(1, 0, 0));
            draw.draw(cube, h, M);
        });
    }
    engine.waitIdle();
    return 0;
}
catch (const std::exception& e) {
    std::fprintf(stderr, "[mgfx engine demo] fatal: %s\n", e.what());
    return 1;
}

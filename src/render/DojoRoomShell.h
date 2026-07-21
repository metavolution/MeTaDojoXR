#pragma once

// Procedural room shell for the fully-procedural (no-glb) dojo.
//
// When no room glb is loaded (--procedural-room, or an asset that failed to
// load), this builds a minimal enclosing hall from the shared DojoRoomEnvelope:
// left / right / back walls floor→ceiling, LIT gray so they shade under the
// hall's directionals, inward-facing. The floor is the hex deck (drawn
// separately) and the ceiling is deliberately left OPEN so the starfield and LED
// rails read overhead — an orbital dojo platform, not a sealed box. The camera
// side (+Z) is open too. Same envelope the LED bars use, so bars, deck, and
// walls all line up with zero assets.

#include <cstdint>
#include <vector>

#include "mgfx/math/Types.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Mesh.h"
#include "render/DojoSceneLayout.h"

namespace mdojo {

struct RoomShellParams {
    mgfx::math::vec4 wallColor = mgfx::math::vec4(0.26f, 0.28f, 0.34f, 1.0f);  // cool gray, lit
};

inline mgfx::vk::Mesh buildDojoRoomShell(mgfx::vk::Context& ctx,
                                         const DojoRoomEnvelope& env,
                                         const RoomShellParams& p = {}) {
    using namespace mgfx;

    std::vector<vk::Vertex> verts;
    std::vector<std::uint32_t> idx;

    // Emit one wall as a quad: centre ± half1 ± half2, single inward normal.
    auto addWall = [&](const math::vec3& c, const math::vec3& half1,
                       const math::vec3& half2, const math::vec3& n) {
        const math::vec4 tan(1.0f, 0.0f, 0.0f, 1.0f);
        auto add = [&](const math::vec3& pos) -> std::uint32_t {
            vk::Vertex v{};
            v.position = pos; v.normal = n; v.uv = math::vec2(0.0f, 0.0f);
            v.color = p.wallColor; v.tangent = tan;
            const auto id = static_cast<std::uint32_t>(verts.size());
            verts.push_back(v);
            return id;
        };
        const std::uint32_t v0 = add(c - half1 - half2);
        const std::uint32_t v1 = add(c + half1 - half2);
        const std::uint32_t v2 = add(c + half1 + half2);
        const std::uint32_t v3 = add(c - half1 + half2);
        // Double-sided material is used, so winding is not critical.
        idx.push_back(v0); idx.push_back(v1); idx.push_back(v2);
        idx.push_back(v0); idx.push_back(v2); idx.push_back(v3);
    };

    const float yMid  = 0.5f * (env.floorY + env.ceilingY);
    const float yHalf = 0.5f * (env.ceilingY - env.floorY);
    const float zBack = env.forwardZ - env.halfZ;

    // Left / right walls (span Z × Y), inward normals.
    addWall(math::vec3(-env.halfX, yMid, env.forwardZ),
            math::vec3(0.0f, 0.0f, env.halfZ), math::vec3(0.0f, yHalf, 0.0f),
            math::vec3(1.0f, 0.0f, 0.0f));
    addWall(math::vec3(env.halfX, yMid, env.forwardZ),
            math::vec3(0.0f, 0.0f, env.halfZ), math::vec3(0.0f, yHalf, 0.0f),
            math::vec3(-1.0f, 0.0f, 0.0f));
    // Back wall (span X × Y), inward normal +Z.
    addWall(math::vec3(0.0f, yMid, zBack),
            math::vec3(env.halfX, 0.0f, 0.0f), math::vec3(0.0f, yHalf, 0.0f),
            math::vec3(0.0f, 0.0f, 1.0f));

    return vk::Mesh(ctx, verts, idx);
}

}  // namespace mdojo

// mgfx/vk/Mesh.h — Vertex layout + vertex+index buffer pair.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// A Mesh is a pair (VBO, IBO) plus the index count. The Vertex struct is
// the canonical mGFX vertex format — every renderable mesh in the engine
// uses this exact layout. Adding a new attribute means changing this
// struct, the static helper `vertexInputBindings()`, and the GLSL shader's
// `in` declarations all together. That coupling is intentional: the shape
// of vertex data is part of the renderer's ABI and shouldn't drift.
//
// Phase 1 layout (matches glTF + the older renderer's Vertex bit-for-bit):
//
//   location 0: vec3 position   offset  0   bytes  0..11
//   location 1: vec3 normal     offset 12   bytes 12..23
//   location 2: vec2 uv         offset 24   bytes 24..31
//   location 3: vec4 color      offset 32   bytes 32..47   (COLOR_0; default white)
//   location 4: vec4 tangent    offset 48   bytes 48..63   (xyz=tangent, w=handedness ±1)
//   location 11: uvec4 joints   offset 64   bytes 64..79   (JOINTS_0)
//   location 12: vec4 weights   offset 80   bytes 80..95   (WEIGHTS_0)
//   total stride: 96 bytes
//
// The canonical Vertex is fixed in stone. Adding a new attribute means
// changing this struct, vertexInputDescription(), and the mesh shaders all
// at once — that's deliberate ABI coupling.
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include <span>

#include <vulkan/vulkan.h>

#include "mgfx/math/Types.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/vk/Instance.h"

namespace mgfx::vk {

class Context;

struct Vertex {
    math::vec3 position;   // local space
    math::vec3 normal;     // local space
    math::vec2 uv;         // 0..1
    math::vec4 color   = math::vec4(1.0f);            // COLOR_0 (default white)
    math::vec4 tangent = math::vec4(1, 0, 0, 1);      // glTF tangent: xyz + handedness
    math::uvec4 joints = math::uvec4(0);              // JOINTS_0
    math::vec4 weights = math::vec4(0.0f);            // WEIGHTS_0
};
static_assert(sizeof(Vertex) == 96,
              "Vertex layout drift — shader vertex input depends on this");
static_assert(offsetof(Vertex, position) ==  0, "");
static_assert(offsetof(Vertex, normal)   == 12, "");
static_assert(offsetof(Vertex, uv)       == 24, "");
static_assert(offsetof(Vertex, color)    == 32, "");
static_assert(offsetof(Vertex, tangent)  == 48, "");
static_assert(offsetof(Vertex, joints)   == 64, "");
static_assert(offsetof(Vertex, weights)  == 80, "");

// Phase 1: 1 binding (per-vertex), 7 attributes.
// Phase 2.6: 2 bindings (per-vertex + per-instance), 13 attributes
//   binding 1: InstanceData (96 B), inputRate=INSTANCE
//     loc 5..8 = mat4 model        (4× vec4)
//     loc 9    = vec4 baseColorTint
//     loc 10   = vec4 pbrOverride  (x=metallic, y=roughness; -1 = inherit)
//
// Vectors (not std::array) because Phase 2.1's post pipeline uses an
// EMPTY vertex layout — its full-screen triangle is gl_VertexIndex-driven.
// Same struct, different sizes; one less type to plumb through Pipeline.
struct VertexInputDescription {
    std::vector<VkVertexInputBindingDescription>   bindings;
    std::vector<VkVertexInputAttributeDescription> attributes;
};

// Canonical mesh-pipeline vertex layout (binding 0 + binding 1, 13 attrs).
VertexInputDescription vertexInputDescription();

// Position-only opaque shadow layout. Fully opaque shadow casters cannot
// discard texels, so they do not need UV, vertex colour, or instance tint.
// Same bindings + strides as the mesh layout; exposed attrs are position
// (loc 0) and instance model (loc 5..8).
VertexInputDescription shadowOpaqueVertexInputDescription();

// Slim shadow-pass layout: same bindings + strides as the mesh layout (so
// the same VBO + instance arena bind without re-allocation), but only the
// attributes shadow.vert actually consumes: position (loc 0), UV/color for
// alpha-mask clipping (loc 2/3), instance model (loc 5..8), and instance
// tint alpha (loc 9). Eliminates the "attribute at location N not consumed"
// pipeline-creation warnings.
VertexInputDescription shadowVertexInputDescription();

// Slim text-pipeline layout — Phase 3.3. Same two bindings + strides as
// the canonical mesh layout, but exposes only the attributes text.vert
// reads: position (loc 0), instance model (loc 5..8), instance baseColor
// tint (loc 9, repurposed as glyph color), instance pbrOverride (loc 10,
// repurposed as the (uMin, vMin, uMax, vMax) atlas-UV rectangle).
VertexInputDescription textVertexInputDescription();

// Empty vertex layout for full-screen-triangle / compute-tail pipelines.
inline VertexInputDescription noVertexInput() { return {}; }

inline constexpr std::uint32_t kInstanceBinding = 1;

struct MeshChunk {
    std::uint32_t firstIndex;
    std::uint32_t indexCount;
    math::BoundingSphere bounds;
};

// ───────────────────────────────────────────────────────────────────────────
class Mesh {
public:
    Mesh(Context& ctx,
         const Vertex* vertices, std::uint32_t vertexCount,
         const std::uint32_t* indices, std::uint32_t indexCount,
         bool async = false,
         std::vector<MeshChunk> chunks = {});

    Mesh(Context& ctx,
         const std::vector<Vertex>& vertices,
         const std::vector<std::uint32_t>& indices,
         bool async = false,
         std::vector<MeshChunk> chunks = {})
        : Mesh(ctx, vertices.data(), static_cast<std::uint32_t>(vertices.size()),
               indices.data(),  static_cast<std::uint32_t>(indices.size()), async, std::move(chunks)) {}

    ~Mesh() = default;
    Mesh(const Mesh&)            = delete;
    Mesh& operator=(const Mesh&) = delete;
    Mesh(Mesh&&) noexcept        = default;
    Mesh& operator=(Mesh&&) noexcept = default;

    VkBuffer vertexBuffer() const noexcept { return m_vbo->handle(); }
    VkBuffer indexBuffer()  const noexcept { return m_ibo->handle(); }

    std::uint32_t vertexCount() const noexcept { return m_vertexCount; }
    std::uint32_t indexCount()  const noexcept { return m_indexCount;  }
    
    const math::BoundingSphere& bounds() const noexcept { return m_bounds; }
    std::span<const MeshChunk>  chunks() const noexcept { return m_chunks; }

    // Convenience: bind VBO+IBO and emit vkCmdDrawIndexed once.
    void draw(VkCommandBuffer cmd, std::uint32_t instanceCount = 1) const;

    // ─── Built-in primitives ──────────────────────────────────────────────
    // Unit cube centered at origin, side length 2 (vertices at ±1). 24
    // unique vertices (4 per face, distinct normals/UVs), 36 indices.
    static Mesh makeCube(Context& ctx);

    // UV sphere of `radius`, with `meridians` longitudinal lines and
    // `parallels` latitudinal rings. Pole-singular UVs (avoid this layout
    // for high-frequency normal maps; fine for material-only PBR demos).
    // Defaults give a smooth-but-cheap (32 × 16 = 562-vertex) sphere.
    static Mesh makeSphere(Context& ctx,
                            float radius = 1.0f,
                            std::uint32_t meridians = 32,
                            std::uint32_t parallels = 16);

    // XZ plane centred at origin, span `size` × `size`, normal +Y, single
    // UV-tile spanning the patch. `subdivisions` controls grid resolution
    // (>= 1 produces a regular triangle mesh; useful for tessellation tests).
    static Mesh makePlane(Context& ctx,
                           float size = 2.0f,
                           std::uint32_t subdivisions = 1);

    // Capped cylinder: Y-aligned, radius `r`, height `h` (extents ±h/2),
    // `radialSegments` around the circumference.
    static Mesh makeCylinder(Context& ctx,
                              float radius = 0.5f,
                              float height = 2.0f,
                              std::uint32_t radialSegments = 32);

    // Torus (donut shape) centered at origin, lying in the XZ plane.
    // `mainRadius` is the distance from the center to the middle of the tube.
    // `tubeRadius` is the radius of the tube itself.
    // `mainSegments` controls resolution around the main axis.
    // `tubeSegments` controls resolution around the tube.
    static Mesh makeTorus(Context& ctx,
                           float mainRadius = 1.0f,
                           float tubeRadius = 0.3f,
                           std::uint32_t mainSegments = 48,
                           std::uint32_t tubeSegments = 24);

    // Procedural Torus Knot mesh.
    // `p` and `q` determine the knot shape (e.g. p=2, q=3 is a trefoil knot).
    // `mainRadius` is the scale of the knot.
    // `tubeRadius` is the thickness of the tube.
    // `tubularSegments` is the number of segments along the knot path.
    // `radialSegments` is the number of segments around the tube circumference.
    static Mesh makeTorusKnot(Context& ctx,
                               float mainRadius = 1.0f,
                               float tubeRadius = 0.3f,
                               std::uint32_t p = 2,
                               std::uint32_t q = 3,
                               std::uint32_t tubularSegments = 128,
                               std::uint32_t radialSegments = 32);

    // Closed water-bottle silhouette — surface of revolution around the Y
    // axis. 5-point profile: straight body for ~65% of `height`, a short
    // shoulder taper, and a straight neck up to the closed mouth. Bottom
    // and mouth are closed with flat ±Y caps so the mesh is watertight
    // (suitable for translucent IoR refraction without seeing through to
    // an open interior). `radialSegments` controls circumferential density.
    static Mesh makeBottle(Context& ctx,
                            float bodyRadius   = 0.45f,
                            float neckRadius   = 0.18f,
                            float height       = 1.40f,
                            std::uint32_t radialSegments = 48);

    // 2D unit quad in the XY plane — 4 vertices at (0,0,0), (1,0,0),
    // (1,1,0), (0,1,0); 6 indices. The text pipeline (Phase 3.3) uses
    // this as a per-glyph base mesh whose corners get scaled+translated
    // to NDC per-instance via the instance model matrix. Normals/UVs/
    // colors/tangents are zeroed; only `position.xy` is meaningful. UI
    // overlay passes can reuse it the same way.
    static Mesh makeUnitQuad(Context& ctx);

    // Procedural 3D Fractal Tree mesh. Generates a trunk with recursively smaller branches,
    // using a simple L-system-like approach. Returns a single concatenated mesh of all branches.
    static Mesh makeTree(Context& ctx, float height = 4.0f, float baseRadius = 0.4f, std::uint32_t iterations = 4);

private:
    std::unique_ptr<Buffer> m_vbo;
    std::unique_ptr<Buffer> m_ibo;
    std::uint32_t           m_vertexCount = 0;
    std::uint32_t           m_indexCount  = 0;
    math::BoundingSphere    m_bounds{};
    std::vector<MeshChunk>  m_chunks;
};

}  // namespace mgfx::vk

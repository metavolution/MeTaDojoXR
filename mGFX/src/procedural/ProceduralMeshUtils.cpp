/**
 * ProceduralMeshUtils.cpp — Procedural geometry generation.
 *
 * All meshes are generated as indexed triangle lists (the Vulkan primitive
 * topology used by the main graphics pipeline).  Each function reserves
 * the exact vertex/index capacity needed to avoid reallocation.
 *
 * COORDINATE SYSTEM: Y-up, right-handed.  Normals face outward from the
 * surface.  UV coordinates are normalized [0, 1] for texturing.
 */

#include "ProceduralMeshUtils.h"
#include "../core/Logger.h"
#include <cmath>
#include <algorithm>

namespace lst {

// =============================================================================
// Validation Helpers
// =============================================================================

namespace ProceduralMesh {

int clampSegments(int segments, int minVal, int maxVal) {
    if (segments < minVal) {
        LOG_WARN(LOG_TAG_PROCEDURAL) << "Segments " << segments << " below minimum, clamping to " << minVal;
        return minVal;
    }
    if (segments > maxVal) {
        LOG_WARN(LOG_TAG_PROCEDURAL) << "Segments " << segments << " above maximum, clamping to " << maxVal;
        return maxVal;
    }
    return segments;
}

float ensurePositive(float value, float fallback) {
    if (value <= 0.0f) {
        LOG_WARN(LOG_TAG_PROCEDURAL) << "Invalid dimension " << value << ", using fallback " << fallback;
        return fallback;
    }
    return value;
}

// =============================================================================
// Grid Plane
// =============================================================================

Mesh createGridPlane(const GridPlaneParams& params) {
    Mesh mesh;
    mesh.name = "GridPlane";

    // Validate parameters
    float width = ensurePositive(params.width, 10.0f);
    float depth = ensurePositive(params.depth, 10.0f);
    int subsX = clampSegments(params.subdivisionsX, 1, 256);
    int subsZ = clampSegments(params.subdivisionsZ, 1, 256);

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Creating GridPlane: " << width << "x" << depth
                                   << " subdivisions=" << subsX << "x" << subsZ;

    // Calculate the orientation basis
    Vec3 normal = params.normal.normalized();
    Vec3 tangent, bitangent;

    // Create orthonormal basis from normal
    if (std::abs(normal.y) < 0.999f) {
        tangent = Vec3::cross(Vec3(0, 1, 0), normal).normalized();
    } else {
        tangent = Vec3::cross(Vec3(0, 0, 1), normal).normalized();
    }
    bitangent = Vec3::cross(normal, tangent).normalized();

    // Generate vertices
    int verticesPerRow = subsX + 1;
    int verticesPerCol = subsZ + 1;
    int totalVertices = verticesPerRow * verticesPerCol;
    mesh.vertices.reserve(totalVertices);

    float halfWidth = width * 0.5f;
    float halfDepth = depth * 0.5f;

    for (int z = 0; z <= subsZ; z++) {
        float zFrac = static_cast<float>(z) / subsZ;
        float localZ = -halfDepth + zFrac * depth;

        for (int x = 0; x <= subsX; x++) {
            float xFrac = static_cast<float>(x) / subsX;
            float localX = -halfWidth + xFrac * width;

            Vertex v;
            // Transform local position to world position using basis
            v.position = params.center + tangent * localX + bitangent * localZ;
            v.normal = normal;
            v.u = xFrac;
            v.v = zFrac;
            v.color = Color::white();

            mesh.vertices.push_back(v);
        }
    }

    // Generate indices (two triangles per grid cell)
    int totalQuads = subsX * subsZ;
    mesh.indices.reserve(totalQuads * 6);

    for (int z = 0; z < subsZ; z++) {
        for (int x = 0; x < subsX; x++) {
            int topLeft = z * verticesPerRow + x;
            int topRight = topLeft + 1;
            int bottomLeft = (z + 1) * verticesPerRow + x;
            int bottomRight = bottomLeft + 1;

            // First triangle
            mesh.indices.push_back(topLeft);
            mesh.indices.push_back(bottomLeft);
            mesh.indices.push_back(topRight);

            // Second triangle
            mesh.indices.push_back(topRight);
            mesh.indices.push_back(bottomLeft);
            mesh.indices.push_back(bottomRight);
        }
    }

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "GridPlane created: " << mesh.vertices.size()
                                   << " vertices, " << mesh.indices.size() / 3 << " triangles";
    mesh.recomputeTangents();
    return mesh;
}

// =============================================================================
// Adaptive Target
// =============================================================================

Mesh createAdaptiveTarget(const AdaptiveTargetParams& params) {
    const float radiusBase = 0.12f * params.reachMultiplier * params.baseScale;
    const int slices = clampSegments(static_cast<int>(params.targetSlices * params.reachMultiplier), 4, 64);

    if (params.element == "Fire") {
        return createSphere(radiusBase, std::max(4, slices / 3)); // sharply faceted
    } else if (params.element == "Earth") {
        CylinderParams cp;
        cp.radius = radiusBase * 1.25f;
        cp.height = radiusBase * 1.25f;
        cp.segments = std::max(4, slices / 2); // Heavy blocky target
        return createCylinder(cp);
    } else if (params.element == "Wind") {
        RingParams rp;
        rp.innerRadius = radiusBase * 1.15f;
        rp.outerRadius = radiusBase * 1.33f;
        rp.segments = slices * 2; // Ephemeral, high slice count
        return createRing(rp);
    }

    // Default / Water
    return createSphere(radiusBase, slices);
}

// =============================================================================
// Ring (Annulus) — used by GhostPoseSystem for weight-distribution indicator
// =============================================================================
//
// GEOMETRY: Two concentric circles (inner and outer) connected by triangles.
// Each segment produces a quad (2 triangles) between the inner and outer rings.
// The ring lies in a plane defined by params.normal; an orthonormal basis
// (tangent, bitangent) is derived via Gram-Schmidt to orient vertices.
//
// VERTEX COUNT: 2·(segments+1)   TRIANGLE COUNT: 2·segments

Mesh createRing(const RingParams& params) {
    Mesh mesh;
    mesh.name = "Ring";

    // Validate parameters
    float innerR = ensurePositive(params.innerRadius, 0.5f);
    float outerR = ensurePositive(params.outerRadius, 1.0f);
    int segments = clampSegments(params.segments, 3, 128);

    // Ensure inner < outer
    if (innerR >= outerR) {
        LOG_WARN(LOG_TAG_PROCEDURAL) << "Inner radius >= outer radius, swapping";
        std::swap(innerR, outerR);
    }

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Creating Ring: inner=" << innerR << " outer=" << outerR
                                   << " segments=" << segments;

    // Calculate the orientation basis
    Vec3 normal = params.normal.normalized();
    Vec3 tangent, bitangent;

    if (std::abs(normal.y) < 0.999f) {
        tangent = Vec3::cross(Vec3(0, 1, 0), normal).normalized();
    } else {
        tangent = Vec3::cross(Vec3(0, 0, 1), normal).normalized();
    }
    bitangent = Vec3::cross(normal, tangent).normalized();

    // Generate vertices (inner and outer rings)
    mesh.vertices.reserve((segments + 1) * 2);

    for (int i = 0; i <= segments; i++) {
        float angle = (static_cast<float>(i) / segments) * 2.0f * 3.14159265f;
        float cosA = std::cos(angle);
        float sinA = std::sin(angle);

        // Inner vertex
        Vertex vInner;
        vInner.position = params.center + tangent * (cosA * innerR) + bitangent * (sinA * innerR);
        vInner.normal = normal;
        vInner.u = static_cast<float>(i) / segments;
        vInner.v = 0.0f;
        vInner.color = Color::white();
        mesh.vertices.push_back(vInner);

        // Outer vertex
        Vertex vOuter;
        vOuter.position = params.center + tangent * (cosA * outerR) + bitangent * (sinA * outerR);
        vOuter.normal = normal;
        vOuter.u = static_cast<float>(i) / segments;
        vOuter.v = 1.0f;
        vOuter.color = Color::white();
        mesh.vertices.push_back(vOuter);
    }

    // Generate indices
    mesh.indices.reserve(segments * 6);

    for (int i = 0; i < segments; i++) {
        int innerCurrent = i * 2;
        int outerCurrent = i * 2 + 1;
        int innerNext = (i + 1) * 2;
        int outerNext = (i + 1) * 2 + 1;

        // First triangle
        mesh.indices.push_back(innerCurrent);
        mesh.indices.push_back(outerCurrent);
        mesh.indices.push_back(innerNext);

        // Second triangle
        mesh.indices.push_back(innerNext);
        mesh.indices.push_back(outerCurrent);
        mesh.indices.push_back(outerNext);
    }

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Ring created: " << mesh.vertices.size()
                                   << " vertices, " << mesh.indices.size() / 3 << " triangles";
    mesh.recomputeTangents();
    return mesh;
}

// =============================================================================
// Line Streak — camera-facing quad for line rendering
// =============================================================================
//
// TECHNIQUE: A line in 3D has zero screen-space width.  To make it visible,
// we extrude it into a thin quad oriented perpendicular to the line direction.
// The perpendicular vector is computed via cross product with the world up
// (or world right for near-vertical lines to avoid degenerate cross products).
//
// This is simpler than true billboard lines (which face the camera) but works
// well for VR where the head position varies only slightly per frame and the
// lines are short (ghost tendril connectors, debug visualizations).
//
// VERTEX COUNT: 4 (a single quad)   TRIANGLE COUNT: 2

Mesh createLineStreak(const LineStreakParams& params) {
    Mesh mesh;
    mesh.name = "LineStreak";

    // Validate parameters
    float length = ensurePositive(params.length, 1.0f);
    float width = ensurePositive(params.width, 0.02f);

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Creating LineStreak: length=" << length << " width=" << width;

    Vec3 direction = params.direction.normalized();
    Vec3 end = params.start + direction * length;

    // Create perpendicular vector for width
    Vec3 perpendicular;
    if (std::abs(direction.y) < 0.999f) {
        perpendicular = Vec3::cross(direction, Vec3(0, 1, 0)).normalized();
    } else {
        perpendicular = Vec3::cross(direction, Vec3(1, 0, 0)).normalized();
    }

    Vec3 offset = perpendicular * (width * 0.5f);

    // Create 4 vertices for the quad
    mesh.vertices.reserve(4);

    Vertex v0, v1, v2, v3;

    // Start edge
    v0.position = params.start - offset;
    v0.normal = Vec3::cross(direction, perpendicular).normalized();
    v0.u = 0.0f; v0.v = 0.0f;
    v0.color = Color::white();

    v1.position = params.start + offset;
    v1.normal = v0.normal;
    v1.u = 1.0f; v1.v = 0.0f;
    v1.color = Color::white();

    // End edge
    v2.position = end - offset;
    v2.normal = v0.normal;
    v2.u = 0.0f; v2.v = 1.0f;
    v2.color = Color::white();

    v3.position = end + offset;
    v3.normal = v0.normal;
    v3.u = 1.0f; v3.v = 1.0f;
    v3.color = Color::white();

    mesh.vertices.push_back(v0);
    mesh.vertices.push_back(v1);
    mesh.vertices.push_back(v2);
    mesh.vertices.push_back(v3);

    // Two triangles. Vertex layout: v0=start-offset, v1=start+offset,
    // v2=end-offset, v3=end+offset. Indices {0,1,2, 1,3,2} wind each
    // triangle CCW in world-space (front face visible toward the
    // computed normal), matching the rest of the mesh-generator
    // conventions. After the canonical Vulkan projection Y-flip,
    // clip-space CW is the front face — so the pipeline's
    // `frontFace = VK_FRONT_FACE_CLOCKWISE` declaration lines up
    // cleanly with this CCW-in-world authoring. The previous
    // {0,2,1, 1,2,3} ordering produced CW-in-world, which rendered
    // as back-facing under the new pipeline and made hyperspace
    // streaks invisible.
    mesh.indices = {0, 1, 2, 1, 3, 2};

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "LineStreak created: 4 vertices, 2 triangles";
    mesh.recomputeTangents();
    return mesh;
}

// =============================================================================
// Box (Positioned Cube)
// =============================================================================

Mesh createBox(const BoxParams& params) {
    Mesh mesh;
    mesh.name = "Box";

    float w = ensurePositive(params.width, 1.0f);
    float h = ensurePositive(params.height, 1.0f);
    float d = ensurePositive(params.depth, 1.0f);

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Creating Box: " << w << "x" << h << "x" << d
                                   << " at (" << params.center.x << ", "
                                   << params.center.y << ", " << params.center.z << ")";

    // Create unit cube and scale/position vertices
    mesh = Mesh::createCube(1.0f);

    // Scale and translate all vertices
    for (auto& vertex : mesh.vertices) {
        vertex.position.x = vertex.position.x * w + params.center.x;
        vertex.position.y = vertex.position.y * h + params.center.y;
        vertex.position.z = vertex.position.z * d + params.center.z;
    }

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Box created: " << mesh.vertices.size()
                                   << " vertices, " << mesh.indices.size() / 3 << " triangles";
    mesh.recomputeTangents();
    return mesh;
}

// =============================================================================
// Cylinder (Oriented)
// =============================================================================

Mesh createCylinder(const CylinderParams& params) {
    Mesh mesh;
    mesh.name = "Cylinder";

    float radius = ensurePositive(params.radius, 0.5f);
    float height = ensurePositive(params.height, 1.0f);
    int segments = clampSegments(params.segments, 3, 128);

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Creating Cylinder: radius=" << radius << " height=" << height
                                   << " segments=" << segments;

    // Create base cylinder along Y axis
    mesh = Mesh::createCylinder(radius, height, segments);

    // If axis is not Y, we need to rotate the cylinder
    Vec3 axis = params.axis.normalized();
    Vec3 yAxis(0, 1, 0);

    if (std::abs(Vec3::dot(axis, yAxis)) < 0.999f) {
        // Need to rotate
        Vec3 rotAxis = Vec3::cross(yAxis, axis).normalized();
        float angle = std::acos(Vec3::dot(yAxis, axis));
        Quat rotation = Quat::fromAxisAngle(rotAxis, angle);

        for (auto& vertex : mesh.vertices) {
            vertex.position = rotation.rotate(vertex.position);
            vertex.normal = rotation.rotate(vertex.normal);
        }
    }

    // Translate to center
    for (auto& vertex : mesh.vertices) {
        vertex.position = vertex.position + params.center;
    }

    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Cylinder created: " << mesh.vertices.size()
                                   << " vertices, " << mesh.indices.size() / 3 << " triangles";
    mesh.recomputeTangents();
    return mesh;
}

// =============================================================================
// Water Bottle (Lathed silhouette of revolution)
// =============================================================================
//
// Profile sampled at 7 height fractions, then revolved around +Y. The mesh
// is closed at top + bottom with simple fans so the volumetric refraction
// path has a sealed surface to integrate over.
//
//   y=0.00  base   r = 0.95 × bodyRadius   (slight foot inset)
//   y=0.05  shoulder lower r = 1.00
//   y=0.55  shoulder upper r = 1.00
//   y=0.65  taper start    r = 0.95
//   y=0.78  neck base      r = 0.45
//   y=0.92  neck top       r = 0.45
//   y=1.00  cap            r = 0.55
//
// The proportions are intentionally generic — close enough to a 0.5 L PET
// bottle to read at a glance, but not precise enough to need a real-world
// reference profile.
Mesh createWaterBottle(float height, float bodyRadius, int segments) {
    Mesh mesh;
    mesh.name = "WaterBottle";

    const float h = ensurePositive(height, 0.6f);
    const float r = ensurePositive(bodyRadius, 0.18f);
    const int   seg = clampSegments(segments, 6, 128);

    LOG_DEBUG(LOG_TAG_PROCEDURAL)
        << "Creating WaterBottle: height=" << h << " bodyRadius=" << r
        << " segments=" << seg;

    struct ProfilePoint { float yFrac; float rScale; };
    static const ProfilePoint kProfile[] = {
        {0.00f, 0.95f},
        {0.05f, 1.00f},
        {0.55f, 1.00f},
        {0.65f, 0.95f},
        {0.78f, 0.45f},
        {0.92f, 0.45f},
        {1.00f, 0.55f},
    };
    constexpr int kProfileCount = static_cast<int>(sizeof(kProfile) / sizeof(kProfile[0]));

    const float twoPi = 6.28318530717958647692f;

    // Side ring vertices
    for (int p = 0; p < kProfileCount; ++p) {
        const float y  = kProfile[p].yFrac * h;
        const float rr = kProfile[p].rScale * r;
        for (int s = 0; s <= seg; ++s) {
            const float theta = (static_cast<float>(s) / static_cast<float>(seg)) * twoPi;
            const float cx = std::cos(theta);
            const float cz = std::sin(theta);
            Vertex v;
            v.position = Vec3(rr * cx, y, rr * cz);
            // Approximate side normal from the profile slope. dr/dy across
            // the two adjacent profile rows; horizontal component dominates
            // along the tube body, vertical component dominates at the cap.
            const int pPrev = (p > 0) ? (p - 1) : p;
            const int pNext = (p < kProfileCount - 1) ? (p + 1) : p;
            const float dy  = (kProfile[pNext].yFrac - kProfile[pPrev].yFrac) * h;
            const float dr  = (kProfile[pNext].rScale - kProfile[pPrev].rScale) * r;
            const float nyComp = (dy > 1e-6f) ? -dr / dy : 0.0f;
            Vec3 normal = Vec3(cx, nyComp, cz).normalized();
            v.normal = normal;
            v.u = static_cast<float>(s) / static_cast<float>(seg);
            v.v = kProfile[p].yFrac;
            v.color = Color::white();
            // Tangent runs around the lathe (perpendicular to the profile).
            v.setTangent(Vec3(-cz, 0.0f, cx), 1.0f);
            mesh.vertices.push_back(v);
        }
    }

    // Side quads
    const int ringStride = seg + 1;
    for (int p = 0; p < kProfileCount - 1; ++p) {
        for (int s = 0; s < seg; ++s) {
            const uint32_t i0 = static_cast<uint32_t>(p * ringStride + s);
            const uint32_t i1 = static_cast<uint32_t>(p * ringStride + s + 1);
            const uint32_t i2 = static_cast<uint32_t>((p + 1) * ringStride + s);
            const uint32_t i3 = static_cast<uint32_t>((p + 1) * ringStride + s + 1);
            mesh.indices.push_back(i0);
            mesh.indices.push_back(i2);
            mesh.indices.push_back(i1);
            mesh.indices.push_back(i1);
            mesh.indices.push_back(i2);
            mesh.indices.push_back(i3);
        }
    }

    // Bottom fan (centered at y=0)
    const uint32_t bottomCenterIdx = static_cast<uint32_t>(mesh.vertices.size());
    {
        Vertex v;
        v.position = Vec3(0.0f, 0.0f, 0.0f);
        v.normal   = Vec3(0.0f, -1.0f, 0.0f);
        v.u = 0.5f; v.v = 0.5f;
        v.color = Color::white();
        v.setTangent(Vec3(1.0f, 0.0f, 0.0f), 1.0f);
        mesh.vertices.push_back(v);
    }
    for (int s = 0; s < seg; ++s) {
        const uint32_t i0 = bottomCenterIdx;
        const uint32_t i1 = static_cast<uint32_t>(s);
        const uint32_t i2 = static_cast<uint32_t>(s + 1);
        mesh.indices.push_back(i0);
        mesh.indices.push_back(i1);
        mesh.indices.push_back(i2);
    }

    // Top fan (centered at y=h)
    const uint32_t topRingStart = static_cast<uint32_t>((kProfileCount - 1) * ringStride);
    const uint32_t topCenterIdx = static_cast<uint32_t>(mesh.vertices.size());
    {
        Vertex v;
        v.position = Vec3(0.0f, h, 0.0f);
        v.normal   = Vec3(0.0f, 1.0f, 0.0f);
        v.u = 0.5f; v.v = 0.5f;
        v.color = Color::white();
        v.setTangent(Vec3(1.0f, 0.0f, 0.0f), 1.0f);
        mesh.vertices.push_back(v);
    }
    for (int s = 0; s < seg; ++s) {
        const uint32_t i0 = topCenterIdx;
        const uint32_t i1 = topRingStart + static_cast<uint32_t>(s + 1);
        const uint32_t i2 = topRingStart + static_cast<uint32_t>(s);
        mesh.indices.push_back(i0);
        mesh.indices.push_back(i1);
        mesh.indices.push_back(i2);
    }

    LOG_DEBUG(LOG_TAG_PROCEDURAL)
        << "WaterBottle created: " << mesh.vertices.size() << " vertices, "
        << mesh.indices.size() / 3 << " triangles";
    mesh.recomputeTangents();
    return mesh;
}

} // namespace ProceduralMesh

// =============================================================================
// Material Helpers
// =============================================================================

namespace ProceduralMaterial {

Material createUnlitColor(const Color& color) {
    Material mat;
    mat.baseColor = color;
    mat.metallic = 0.0f;
    mat.roughness = 1.0f;  // Full rough = no specular
    mat.emissive = 0.0f;
    return mat;
}

Material createEmissive(const Color& color, float emissive) {
    Material mat;
    mat.baseColor = color;
    mat.metallic = 0.0f;
    mat.roughness = 0.5f;
    mat.emissive = std::max(0.0f, emissive);
    return mat;
}

Material createPBR(const Color& baseColor, float metallic, float roughness) {
    Material mat;
    mat.baseColor = baseColor;
    mat.metallic = std::clamp(metallic, 0.0f, 1.0f);
    mat.roughness = std::clamp(roughness, 0.0f, 1.0f);
    mat.emissive = 0.0f;
    return mat;
}

Material createHolographic(const Color& color, float intensity) {
    Material mat;
    mat.baseColor = color;
    mat.metallic = 0.0f;
    mat.roughness = 0.2f;
    mat.emissive = std::max(0.0f, intensity);
    return mat;
}

// -------------------------------------------------------------------------
// Preset Materials
// -------------------------------------------------------------------------

Material wood() {
    Material mat;
    mat.name = "Wood";
    mat.baseColor = Color(0.55f, 0.35f, 0.15f);  // Brown
    mat.metallic = 0.0f;
    mat.roughness = 0.8f;
    mat.emissive = 0.0f;
    mat.ior = 1.5f;  // Wood/cellulose IOR
    return mat;
}

Material metal() {
    Material mat;
    mat.name = "Metal";
    mat.baseColor = Color(0.7f, 0.7f, 0.75f);  // Silver-gray
    mat.metallic = 0.9f;
    mat.roughness = 0.3f;
    mat.emissive = 0.0f;
    mat.ior = 2.5f;  // Typical metal IOR (chrome/steel)
    return mat;
}

Material water() {
    Material mat;
    mat.name = "Water";
    mat.baseColor = Color(0.1f, 0.3f, 0.5f, 0.8f);  // Blue, semi-transparent
    mat.metallic = 0.0f;
    mat.roughness = 0.1f;  // Smooth/reflective
    mat.emissive = 0.05f;  // Slight glow for visibility
    mat.ior = 1.33f;  // Physical water IOR
    return mat;
}

Material clearcoatedMetal() {
    Material mat;
    mat.name = "ClearcoatedMetal";
    mat.baseColor = Color(0.8f, 0.15f, 0.05f);  // Deep red (car paint)
    mat.metallic = 0.95f;
    mat.roughness = 0.15f;
    mat.emissive = 0.0f;
    mat.ior = 2.5f;  // Metal base IOR
    mat.clearcoatFactor = 1.0f;
    mat.clearcoatRoughnessFactor = 0.03f;  // Nearly mirror-smooth clearcoat
    return mat;
}

Material fabric() {
    Material mat;
    mat.name = "Fabric";
    mat.baseColor = Color(0.35f, 0.15f, 0.45f);  // Deep plum cloth
    mat.metallic = 0.0f;
    mat.roughness = 0.8f;  // Rough diffuse base
    mat.emissive = 0.0f;
    mat.ior = 1.5f;  // Standard dielectric
    // Sheen creates the characteristic fuzzy edge glow of fabric and velvet.
    // The white-ish sheen color simulates the backscatter from individual fibers
    // catching light at grazing angles (Fresnel-like, but diffuse).
    mat.sheenColorFactor = Color(0.8f, 0.75f, 0.85f, 1.0f);
    mat.sheenRoughnessFactor = 0.4f;  // Medium-rough sheen
    return mat;
}

Material brushedMetal() {
    Material mat;
    mat.name = "BrushedMetal";
    mat.baseColor = Color(0.9f, 0.88f, 0.82f);  // Warm silver
    mat.metallic = 1.0f;
    mat.roughness = 0.25f;  // Moderately smooth
    mat.emissive = 0.0f;
    mat.ior = 2.5f;  // Metal IOR
    // Anisotropy stretches the specular highlight perpendicular to the
    // brushing direction. strength=0.8 gives a pronounced but not
    // extreme elongation. rotation=0.0 aligns with the tangent
    // direction as authored by the mesh's UV layout.
    mat.anisotropyStrength = 0.8f;
    mat.anisotropyRotation = 0.0f;
    return mat;
}

Material energy() {
    Material mat;
    mat.name = "Energy";
    mat.baseColor = Color(0.2f, 0.9f, 1.0f);  // Cyan
    mat.metallic = 0.0f;
    mat.roughness = 0.5f;
    mat.emissive = 0.7f;  // Strong glow
    return mat;
}

Material darkFloor() {
    Material mat;
    mat.name = "DarkFloor";
    mat.baseColor = Color(0.15f, 0.15f, 0.2f);  // Dark blue-gray
    mat.metallic = 0.0f;
    mat.roughness = 0.7f;
    mat.emissive = 0.0f;
    return mat;
}

Material sky() {
    Material mat;
    mat.name = "Sky";
    mat.baseColor = Color(0.4f, 0.6f, 0.9f);  // Light blue
    mat.metallic = 0.0f;
    mat.roughness = 1.0f;
    mat.emissive = 0.1f;  // Slight ambient glow
    return mat;
}

Material hyperspaceStreak() {
    Material mat;
    mat.name = "HyperspaceStreak";
    mat.baseColor = Color(0.8f, 0.9f, 1.0f);  // White-blue
    mat.metallic = 0.0f;
    mat.roughness = 0.2f;
    mat.emissive = 1.0f;  // Maximum glow
    return mat;
}

Material glass() {
    Material mat;
    mat.name = "Glass";
    mat.baseColor = Color(0.9f, 0.95f, 1.0f, 1.0f); // Clear with slight tint
    mat.metallic = 0.0f;
    mat.roughness = 0.02f; // Almost perfectly smooth
    mat.emissive = 0.0f;
    mat.ior = 1.52f; // Crown glass IOR
    mat.transmissionFactor = 1.0f; // Fully transmissive
    mat.alphaMode = "BLEND"; // Force to translucent pass
    return mat;
}

Material rubyGlass() {
    Material mat;
    mat.name = "RubyGlass";
    mat.baseColor = Color::white(); // Let the volume handle the color
    mat.metallic = 0.0f;
    mat.roughness = 0.02f; // Almost perfectly smooth
    mat.emissive = 0.0f;
    mat.ior = 1.5f;
    
    // Transmission
    mat.transmissionFactor = 1.0f; // Fully transmissive
    mat.alphaMode = "BLEND"; // Force to translucent pass
    
    // Volume (Beer-Lambert attenuation)
    mat.thicknessFactor = 2.0f;
    mat.attenuationDistance = 0.5f; // Rapid absorption
    mat.attenuationColor = Color(0.8f, 0.02f, 0.05f); // Deep crimson red
    return mat;
}

Material obsidian() {
    Material mat;
    mat.name = "Obsidian";
    mat.baseColor = Color(0.01f, 0.01f, 0.01f); // Pure black base
    mat.metallic = 0.0f;
    mat.roughness = 0.05f; // Highly polished
    mat.emissive = 0.0f;
    mat.ior = 1.45f;
    
    // Specular overrides (tinted reflection)
    mat.specularFactor = 1.5f; // Boosted intensity
    mat.specularColorFactor = Color(0.6f, 0.2f, 0.8f); // Deep purple tint
    return mat;
}

Material iridescentBubble() {
    Material mat;
    mat.name = "IridescentBubble";
    mat.baseColor = Color::white();
    mat.metallic = 0.0f;
    mat.roughness = 0.0f; // Perfectly smooth
    mat.emissive = 0.0f;
    mat.ior = 1.05f; // Very thin boundary (air to soapy water)

    // Transmission
    mat.transmissionFactor = 1.0f; // Fully transparent
    mat.alphaMode = "BLEND";

    // Iridescence
    mat.iridescenceFactor = 1.0f; // Full iridescence
    mat.iridescenceIor = 1.33f;   // IOR of water
    mat.iridescenceThicknessMinimum = 300.0f; // 300nm (yields blue/magenta)
    mat.iridescenceThicknessMaximum = 600.0f; // 600nm (yields yellow/red)

    return mat;
}

// -----------------------------------------------------------------------------
// Procedural-Test-Grid Tier Presets
// -----------------------------------------------------------------------------

Material mattePlaster() {
    Material mat;
    mat.name = "MattePlaster";
    mat.baseColor = Color(0.82f, 0.80f, 0.76f);
    mat.metallic = 0.0f;
    mat.roughness = 0.95f;
    mat.emissive = 0.0f;
    mat.ior = 1.5f;
    return mat;
}

Material plastic() {
    Material mat;
    mat.name = "Plastic";
    mat.baseColor = Color(0.20f, 0.45f, 0.85f);
    mat.metallic = 0.0f;
    mat.roughness = 0.25f;
    mat.emissive = 0.0f;
    mat.ior = 1.46f; // Polycarbonate ~1.46
    return mat;
}

Material paintedWood() {
    Material mat;
    mat.name = "PaintedWood";
    mat.baseColor = Color(0.85f, 0.55f, 0.20f); // Warm tinted wood
    mat.metallic = 0.0f;
    mat.roughness = 0.55f;
    mat.emissive = 0.0f;
    mat.ior = 1.5f;
    return mat;
}

Material mirrorChrome() {
    Material mat;
    mat.name = "MirrorChrome";
    mat.baseColor = Color(0.92f, 0.92f, 0.95f);
    mat.metallic = 1.0f;
    mat.roughness = 0.04f; // Mirror-smooth
    mat.emissive = 0.0f;
    mat.ior = 2.95f; // Chrome IoR
    return mat;
}

Material emissiveBlock() {
    Material mat;
    mat.name = "EmissiveBlock";
    mat.baseColor = Color(0.05f, 0.05f, 0.05f);
    mat.metallic = 0.0f;
    mat.roughness = 0.6f;
    mat.emissive = 1.0f;
    mat.emissiveColor = Color(1.0f, 0.55f, 0.20f); // Warm orange glow
    mat.emissiveStrength = 8.0f; // Drives ACES tonemap into bloom region
    return mat;
}

Material alphaBlendPlate() {
    Material mat;
    mat.name = "AlphaBlendPlate";
    mat.baseColor = Color(0.30f, 0.85f, 0.55f, 0.55f); // Translucent green
    mat.metallic = 0.0f;
    mat.roughness = 0.3f;
    mat.emissive = 0.0f;
    mat.ior = 1.5f;
    mat.alphaMode = "BLEND";
    // No transmissionFactor — this is the legacy alpha-blend path, not IoR.
    return mat;
}

Material tintedGlass() {
    Material mat;
    mat.name = "TintedGlass";
    mat.baseColor = Color(0.30f, 0.55f, 0.95f, 1.0f); // Blue dye
    mat.metallic = 0.0f;
    mat.roughness = 0.04f;
    mat.emissive = 0.0f;
    mat.ior = 1.52f; // Crown glass
    mat.transmissionFactor = 1.0f;
    mat.alphaMode = "BLEND";
    return mat;
}

Material frostedGlass() {
    Material mat;
    mat.name = "FrostedGlass";
    mat.baseColor = Color(0.92f, 0.94f, 0.97f, 1.0f);
    mat.metallic = 0.0f;
    mat.roughness = 0.45f; // Diffuse refraction
    mat.emissive = 0.0f;
    mat.ior = 1.50f;
    mat.transmissionFactor = 1.0f;
    mat.alphaMode = "BLEND";
    return mat;
}

Material iceCube() {
    Material mat;
    mat.name = "IceCube";
    mat.baseColor = Color::white();
    mat.metallic = 0.0f;
    mat.roughness = 0.08f; // Slight surface scatter
    mat.emissive = 0.0f;
    mat.ior = 1.31f; // Physical ice IoR
    mat.transmissionFactor = 1.0f;
    mat.alphaMode = "BLEND";
    // Volume — faint blue Beer-Lambert absorption over modest thickness.
    mat.thicknessFactor = 1.0f;
    mat.attenuationDistance = 1.2f;
    mat.attenuationColor = Color(0.85f, 0.92f, 1.0f);
    return mat;
}

Material crystal() {
    Material mat;
    mat.name = "Crystal";
    mat.baseColor = Color::white();
    mat.metallic = 0.0f;
    mat.roughness = 0.0f;
    mat.emissive = 0.0f;
    mat.ior = 2.0f; // High-IoR cut crystal
    mat.transmissionFactor = 1.0f;
    mat.alphaMode = "BLEND";
    // Mild internal absorption for body — keeps a perfect-clear cube
    // from disappearing on a bright IBL background.
    mat.thicknessFactor = 0.8f;
    mat.attenuationDistance = 4.0f;
    mat.attenuationColor = Color(0.95f, 0.96f, 1.0f);
    return mat;
}

Material waterBottle() {
    Material mat;
    mat.name = "WaterBottle";
    mat.baseColor = Color::white();
    mat.metallic = 0.0f;
    mat.roughness = 0.10f; // PET shell finish
    mat.emissive = 0.0f;
    mat.ior = 1.33f; // Water IoR dominates the volume term
    mat.transmissionFactor = 1.0f;
    mat.alphaMode = "BLEND";
    // Volume — the bottle is treated as a single medium; the silhouette
    // is the main visual showcase, the blue-green tint is the readable
    // "this is a fluid" signal.
    mat.thicknessFactor = 1.5f;
    mat.attenuationDistance = 0.6f;
    mat.attenuationColor = Color(0.45f, 0.85f, 0.75f);
    mat.doubleSided = true; // Avoid back-face culling artefacts at the neck
    return mat;
}

Material lanternShell() {
    Material mat;
    mat.name = "LanternShell";
    mat.baseColor = Color(0.95f, 0.92f, 0.86f, 1.0f);
    mat.metallic = 0.0f;
    mat.roughness = 0.20f;
    mat.emissive = 0.0f;
    mat.ior = 1.50f;
    mat.transmissionFactor = 1.0f;
    mat.alphaMode = "BLEND";
    // Thin warm-tinted shell so the inner emissive core reads through it.
    mat.thicknessFactor = 0.4f;
    mat.attenuationDistance = 2.5f;
    mat.attenuationColor = Color(1.0f, 0.78f, 0.50f);
    mat.doubleSided = true;
    return mat;
}

} // namespace ProceduralMaterial

// =============================================================================
// SceneObject Builder
// =============================================================================

SceneObjectBuilder::SceneObjectBuilder(const std::string& name) {
    m_object.name = name;
    m_object.visible = true;
    m_object.isStatic = true;
}

SceneObjectBuilder& SceneObjectBuilder::mesh(const Mesh& m) {
    m_object.mesh = m;
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::material(const Material& mat) {
    m_object.material = mat;
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::color(const Color& c) {
    m_object.material.baseColor = c;
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::emissive(float e) {
    m_object.material.emissive = e;
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::position(const Vec3& pos) {
    m_object.transform.position = pos;
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::rotation(const Quat& rot) {
    m_object.transform.orientation = rot;
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::scale(const Vec3& s) {
    m_object.transform.scale = s;
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::scale(float uniformScale) {
    m_object.transform.scale = Vec3(uniformScale, uniformScale, uniformScale);
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::visible(bool v) {
    m_object.visible = v;
    return *this;
}

SceneObjectBuilder& SceneObjectBuilder::isStatic(bool s) {
    m_object.isStatic = s;
    return *this;
}

SceneObject SceneObjectBuilder::build() const {
    LOG_DEBUG(LOG_TAG_PROCEDURAL) << "Built SceneObject: " << m_object.name;
    return m_object;
}

} // namespace lst

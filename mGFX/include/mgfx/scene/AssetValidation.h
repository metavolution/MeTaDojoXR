#pragma once
//
// mgfx/scene/AssetValidation.h — format-agnostic Scene sanity sweep.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// Loaders are allowed to be lenient (per-prim try/catch in USD, fan
// triangulation in glTF). They emit *as much as they can*. Validation is
// the bouncer at the door of the engine: it sees the finished Scene and
// decides whether to let it in.
//
// What it checks:
//
//   * NaN / Inf in vertex positions, normals, tangents, UVs
//   * zero-length normals/tangents (would NaN the BRDF)
//   * non-unit quaternions in transform decomposition (loader bug)
//   * index out of range  (mesh.indices[i] >= vertices.size())
//   * degenerate triangles (i0 == i1 or i1 == i2 or i2 == i0)
//   * material/mesh handle consistency (object.mesh / object.material in range)
//   * texture handle consistency (every material slot in range or kNoTexture)
//   * per-slot texture intent consistency (role / sRGB contract matches slot)
//
// Severity policy:
//
//   * Error   — engine should refuse the asset (would crash or NaN output)
//   * Warning — engine accepts but operator should know (degenerate tris, etc.)
//   * Info    — informational ("vertex count = N", not actionable)
//
// Validation is deliberately *cheap*: a few microseconds per million verts.
// We do not do anything expensive (mesh manifoldness, UV chart overlap,
// material dedup, etc.) — those are content-pipeline concerns.
// ───────────────────────────────────────────────────────────────────────────

#include <cstdint>
#include <string>
#include <vector>

namespace mgfx::scene {

struct Scene;  // fwd

enum class IssueSeverity : std::int32_t {
    Info    = 0,
    Warning = 1,
    Error   = 2,
};

struct ValidationIssue {
    IssueSeverity severity = IssueSeverity::Info;
    std::string   where;     // "objects[3].mesh" / "meshes[7].vertices[42].normal"
    std::string   message;   // human-readable
};

struct ValidationReport {
    std::vector<ValidationIssue> issues;

    bool hasErrors() const noexcept {
        for (const auto& i : issues)
            if (i.severity == IssueSeverity::Error) return true;
        return false;
    }

    std::size_t errorCount()   const noexcept { return countOf(IssueSeverity::Error); }
    std::size_t warningCount() const noexcept { return countOf(IssueSeverity::Warning); }

private:
    std::size_t countOf(IssueSeverity s) const noexcept {
        std::size_t n = 0;
        for (const auto& i : issues) if (i.severity == s) ++n;
        return n;
    }
};

// Run the full sweep. Returns the report; the caller (UniversalAssetLoader)
// decides whether `hasErrors()` aborts the load. Each issue is also emitted
// via mgfx::log under tag "VALIDATE".
ValidationReport validateScene(const Scene& scene);

}  // namespace mgfx::scene

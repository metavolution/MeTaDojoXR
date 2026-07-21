// src/scene/asset_inspect/AutoFit.cpp — see AutoFit.h for the mental model.

#include "mgfx/scene/asset_inspect/AutoFit.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <string>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/quaternion.hpp>

namespace mgfx::scene::asset_inspect {

namespace {

struct LabelOverride {
    bool       skipPca       = false;
    math::quat extraRot      = math::quat(1.0f, 0.0f, 0.0f, 0.0f);
    math::vec3 axisScale     = math::vec3(1.0f);
    float      extraScaleMul = 1.0f;
};

LabelOverride lookupOverride(std::string_view rawLabel) {
    // Tolerant match: lowercase + strip extension + substring lookup.
    std::string s(rawLabel);
    std::transform(s.begin(), s.end(), s.begin(),
                    [](unsigned char c) { return std::tolower(c); });
    if (auto dot = s.rfind('.'); dot != std::string::npos) s.resize(dot);

    LabelOverride o;
    if (s.find("archon") != std::string::npos) {
        // T-pose character — PCA picks the arm-span axis and tips the
        // model on its side. Trust the authored frame instead.
        o.skipPca = true;
    } else if (s.find("artanis") != std::string::npos
            || s.find("sc2")     != std::string::npos) {
        o.skipPca = true;
        // Source authored Z-up; rotate +90° about +X to stand up,
        // then +180° about +Y to face the camera. Combined as
        // `(faceCam * standUp)` matches the legacy combination order.
        const math::quat standUp = glm::angleAxis(glm::radians(90.0f),
                                                    math::vec3(1.0f, 0.0f, 0.0f));
        const math::quat faceCam = glm::angleAxis(glm::radians(180.0f),
                                                    math::vec3(0.0f, 1.0f, 0.0f));
        o.extraRot  = glm::normalize(faceCam * standUp);
        // USDZ packaging compressed Y to ~3.1% of frame height — restoring
        // 10× along Y produces a plausible humanoid silhouette.
        o.axisScale = math::vec3(1.0f, 10.0f, 1.0f);
    } else if (s.find("room") != std::string::npos) {
        // Rooms are definitionally wider than tall, so PCA's "longest
        // axis = up" reading would tip them sideways. Skip PCA and trust
        // the authored frame. Plus the legacy 3× multiplier so rooms
        // read clearly alongside saber-class assets in the same grid.
        o.skipPca       = true;
        o.extraScaleMul = 3.0f;
    } else if (s.find("drone1")  != std::string::npos
            || s.find("drone01") != std::string::npos) {
        // Drone1 variants over-fill their cell at 1× — half size reads
        // as the intended "small UAV".
        o.extraScaleMul = 0.5f;
    }
    return o;
}

// Two-pass PCA via 30-step power iteration on the symmetric 3×3 vertex
// covariance matrix. Returns the dominant variance direction, sign-
// canonicalised so result.y > 0. Robust to mesh density variation —
// the iteration converges to the largest-eigenvalue eigenvector of the
// covariance regardless of how many vertices hit the same point.
math::vec3 computePrincipalAxis(const Scene& s) {
    // First pass: world-space mean.
    math::vec3 mean(0.0f);
    std::uint64_t n = 0;
    for (const auto& o : s.objects) {
        if (o.mesh < 0 || std::size_t(o.mesh) >= s.meshes.size()) continue;
        const auto& mesh = s.meshes[std::size_t(o.mesh)];
        for (const auto& v : mesh.vertices) {
            const math::vec4 pw = o.transform * math::vec4(v.position, 1.0f);
            mean += math::vec3(pw); ++n;
        }
    }
    if (n == 0) return math::vec3(0.0f, 1.0f, 0.0f);
    mean /= static_cast<float>(n);

    // Second pass: symmetric covariance (upper triangle suffices).
    float c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (const auto& o : s.objects) {
        if (o.mesh < 0 || std::size_t(o.mesh) >= s.meshes.size()) continue;
        const auto& mesh = s.meshes[std::size_t(o.mesh)];
        for (const auto& v : mesh.vertices) {
            const math::vec4 pw = o.transform * math::vec4(v.position, 1.0f);
            const math::vec3 d  = math::vec3(pw) - mean;
            c00 += d.x * d.x; c01 += d.x * d.y; c02 += d.x * d.z;
            c11 += d.y * d.y; c12 += d.y * d.z;
            c22 += d.z * d.z;
        }
    }

    // Power iteration. Start from (1,1,1) — biased so the result, if
    // ambiguous between the three principal axes, prefers a balanced
    // direction over a pathological axis-aligned one. 30 steps is the
    // legacy constant; converges well within numerical precision for
    // typical asset covariances even when two eigenvalues are close.
    math::vec3 v(1.0f, 1.0f, 1.0f);
    for (int i = 0; i < 30; ++i) {
        const math::vec3 nv(
            c00 * v.x + c01 * v.y + c02 * v.z,
            c01 * v.x + c11 * v.y + c12 * v.z,
            c02 * v.x + c12 * v.y + c22 * v.z);
        const float L = glm::length(nv);
        if (L < 1e-12f) return math::vec3(0.0f, 1.0f, 0.0f);
        v = nv / L;
    }
    if (v.y < 0.0f) v = -v;        // canonicalise toward +Y
    return v;
}

}  // anon namespace

AutoFit computeAutoFit(const Scene& s,
                        std::string_view label,
                        float targetHalfExtent) {
    AutoFit f;
    if (s.objects.empty()) return f;

    // AABB sweep — feeds both `meshCentre` and the uniform-scale
    // denominator. Computed in world-space (positions transformed by
    // per-object matrices) so multi-mesh scenes get a coherent scale.
    math::vec3 lo( std::numeric_limits<float>::max());
    math::vec3 hi(-std::numeric_limits<float>::max());
    bool any = false;
    for (const auto& o : s.objects) {
        if (o.mesh < 0 || std::size_t(o.mesh) >= s.meshes.size()) continue;
        const auto& mesh = s.meshes[std::size_t(o.mesh)];
        for (const auto& v : mesh.vertices) {
            const math::vec4 pw = o.transform * math::vec4(v.position, 1.0f);
            lo = math::vec3(std::min(lo.x, pw.x), std::min(lo.y, pw.y), std::min(lo.z, pw.z));
            hi = math::vec3(std::max(hi.x, pw.x), std::max(hi.y, pw.y), std::max(hi.z, pw.z));
            any = true;
        }
    }
    if (!any) return f;
    f.meshCentre = (lo + hi) * 0.5f;
    const math::vec3 ext = (hi - lo) * 0.5f;
    const float maxHalf = std::max({ext.x, ext.y, ext.z, 1e-6f});
    f.uniformScale = targetHalfExtent / maxHalf;

    // Manual overrides. `skipPca` decides whether PCA even runs.
    const LabelOverride ov = lookupOverride(label);
    f.extraRot      = ov.extraRot;
    f.axisScale     = ov.axisScale;
    f.extraScaleMul = ov.extraScaleMul;
    f.appliedExtraRot      = (ov.extraRot != math::quat(1.0f, 0.0f, 0.0f, 0.0f));
    f.appliedAxisScale     = (ov.axisScale != math::vec3(1.0f));
    f.appliedExtraScaleMul = (ov.extraScaleMul != 1.0f);
    f.skippedPca           = ov.skipPca;

    if (!ov.skipPca) {
        const math::vec3 pca = computePrincipalAxis(s);
        f.pcaYDot = pca.y;
        // 30° threshold: cos(30°) ≈ 0.866. Within 30° of +Y, the asset
        // was authored upright; applying a tiny correction would just
        // add jitter.
        if (pca.y < 0.866f) {
            f.uprightRot     = glm::rotation(pca, math::vec3(0.0f, 1.0f, 0.0f));
            f.appliedUpright = true;
        }
    }
    return f;
}

math::mat4 autoFitMatrix(const AutoFit& f, const math::vec3& cellPos) {
    // Right-to-left = innermost first. Vertex pipeline:
    //   v → recentre at origin → axisScale → uniformScale × extraScaleMul
    //     → upright rot       → extra rot  → translate to cell.
    math::mat4 M(1.0f);
    M = glm::translate(M, cellPos);
    M = glm::scale    (M, math::vec3(f.uniformScale * f.extraScaleMul));
    M = M * glm::mat4_cast(f.extraRot);
    M = M * glm::mat4_cast(f.uprightRot);
    M = glm::scale    (M, f.axisScale);
    M = glm::translate(M, -f.meshCentre);
    return M;
}

}  // namespace mgfx::scene::asset_inspect

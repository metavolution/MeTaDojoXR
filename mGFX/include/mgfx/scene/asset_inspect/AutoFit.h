#pragma once
//
// mgfx/scene/asset_inspect/AutoFit.h — auto-orient + auto-scale helper
//
// ─────────────────────────────────────────────────────────────────────────────
// MENTAL MODEL — what AutoFit *is*
// ─────────────────────────────────────────────────────────────────────────────
//
// `AutoFit` answers a single question: "I want to drop a procedurally-loaded
// asset into a fixed-size cell at a known world position. What transform do
// I apply so it sits centred, upright, and roughly cell-sized — regardless
// of how the asset was authored?"
//
// Inputs:
//   * a `scene::Scene` (the loader's CPU-side output, before `Engine::adopt`
//     consumes its vertex buffers)
//   * a label string (filename or basename — used to look up per-asset
//     manual overrides)
//   * a target half-extent (the cell radius the asset should fit into)
//
// Output:
//   * a packed `AutoFit` struct with mesh-centre, uniform-scale, two
//     rotations, a per-axis stretch, a uniform multiplier, plus six
//     diagnostic flags for terminal observation.
//
// Apply via `autoFitMatrix(fit, cellPos)` to get a single 4×4 transform
// composed in legacy semantics:
//
//     T_cellPos · uniformScale·extraScaleMul
//               · R_extra · R_upright · S_axis · T_-meshCentre
//
// (Right-to-left, vertex-pipeline order: recentre, axis-stretch, scale,
// upright rotation, manual rotation override, translate to cell.)
//
// ─────────────────────────────────────────────────────────────────────────────
// ALGORITHM
// ─────────────────────────────────────────────────────────────────────────────
//
// 1. AABB sweep across all `Scene::objects`' world-transformed vertex
//    positions → `meshCentre` and longest extent for `uniformScale`.
//
// 2. Manual override lookup keyed on `label` (substring match,
//    case-tolerant): four channels — `skipPca`, `extraRot`, `axisScale`,
//    `extraScaleMul`. Known asset categories: archon, SC2Artanis, rooms,
//    drone1.
//
// 3. PCA via 30-step power iteration on the 3×3 vertex covariance:
//    finds the dominant variance direction. If it disagrees with +Y by
//    more than ~30° (threshold `pca.y < cos(30°) ≈ 0.866`), the asset
//    was authored sideways and we compute `Quat::fromToRotation(pca, +Y)`
//    to stand it up. Skipped when the override table set `skipPca = true`
//    (T-pose characters and rooms — both known to give wrong PCA results).
//
// ─────────────────────────────────────────────────────────────────────────────
// REFERENCES
// ─────────────────────────────────────────────────────────────────────────────
//
//   Ported from the parent project's
//   src/systems/asset_inspect/AssetGridLoader.cpp (legacy `computePrincipalAxis`,
//   lines 426–461) plus AssetGridManualOverrides.cpp (the four override
//   channels and the canonical asset names).
//
//   One deliberate deviation from the legacy port: rooms also skip PCA
//   here. Observed `pcaY ≈ 0.00` on every room asset confirmed PCA was
//   about to flip them on their side — the legacy demo lived with that;
//   we don't have to.
//
#include <string_view>

#include "../../math/Types.h"
#include "../Scene.h"

namespace mgfx::scene::asset_inspect {

struct AutoFit {
    math::vec3 meshCentre    = math::vec3(0.0f);
    float      uniformScale  = 1.0f;
    math::quat uprightRot    = math::quat(1.0f, 0.0f, 0.0f, 0.0f);
    math::quat extraRot      = math::quat(1.0f, 0.0f, 0.0f, 0.0f);
    math::vec3 axisScale     = math::vec3(1.0f);
    float      extraScaleMul = 1.0f;

    // ─── Diagnostics (filled by `computeAutoFit`) ────────────────────────
    // Read by callers that want to log per-asset behaviour (see
    // mgfx_demo_asset_grid for the canonical "fit=[UPRAM] pcaY=±0.XX"
    // signature). All flags default false; `pcaYDot` defaults to 1
    // (perfectly upright, identity rotation).
    float pcaYDot                = 1.0f;
    bool  skippedPca             = false;
    bool  appliedUpright         = false;
    bool  appliedExtraRot        = false;
    bool  appliedAxisScale       = false;
    bool  appliedExtraScaleMul   = false;
};

// Compute an `AutoFit` for `scene` so its rendered footprint fits in a
// cell of half-extent `targetHalfExtent`. The `label` string is matched
// against the override table — pass the asset's basename (e.g.
// "obi-wan-saber.glb") rather than the full path; substring matching is
// case-tolerant, so both "SC2Artanis.usdz" and "sc2artanis.usdz" pick up
// the SC2Artanis override.
//
// Cheap to call (two passes over the scene's vertex buffers + 30 power
// iteration steps). Walks `scene.meshes[i].vertices` directly, so callers
// must invoke this *before* `Engine::adopt(scene)` — adopt discards the
// CPU-side vertex data once the meshes are uploaded to the GPU.
AutoFit computeAutoFit(const Scene& scene,
                       std::string_view label,
                       float targetHalfExtent);

// Build the final 4×4 cell transform. Composes `fit`'s scales + rotations
// + the recentring translation, then translates to `cellPos`. Ready to
// pass to `Drawable::draw(mesh, mat, M, ...)` as the per-object matrix.
math::mat4 autoFitMatrix(const AutoFit& fit, const math::vec3& cellPos);

}  // namespace mgfx::scene::asset_inspect

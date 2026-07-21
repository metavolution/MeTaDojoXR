#include "mgfx/math/Types.h"
#include <iostream>
#include <cmath>
#include <algorithm>

// CPU mirror of shaders/volumetric_fog_inject.comp — must stay 1:1 with the GLSL.
// Complements the accum-side parity test: pins the Henyey-Greenstein Mie phase
// and the froxel-grid -> cluster-grid index flattening used to gather lights.

// GLSL uses the truncated literal 3.14159 (NOT full pi) — mirror it exactly.
float fogPhaseMie(float cosAngle) {
    const float g = 0.5f;          // G_SCATTERING
    float g2 = g * g;
    float denom = 1.0f + g2 - 2.0f * g * cosAngle;
    return (1.0f - g2) / (4.0f * 3.14159f * std::pow(denom, 1.5f));
}

// Froxel -> clustered-light cell. De-stubbed alongside the GLSL: the froxel XY
// map linearly to the 16×9 tiles, but Z now uses the SAME log-depth slicing
// light_cull.comp used to build the grid (near/far = 0.1/1000) so a froxel
// gathers the lights that actually reach its depth. Mirrors GLSL
// froxelClusterIndex(uv, viewDepth) 1:1.
//   uv    = (froxelX + 0.5)/160 , (froxelY + 0.5)/90   (froxel-centre, matches shader)
//   depth = froxel-centre view-space linear depth over the fog band [0.1,100]
int fogClusterIndex(int fx, int fy, int fz) {
    const int GX = 160, GY = 90, GZ = 64;
    const int CX = 16,  CY = 9,  CZ = 24;
    const float FOG_ZNEAR = 0.1f, FOG_ZFAR = 100.0f;      // froxel grid band
    const float CL_ZNEAR  = 0.1f, CL_ZFAR  = 1000.0f;     // cluster grid range

    float uvx = (float(fx) + 0.5f) / float(GX);
    float uvy = (float(fy) + 0.5f) / float(GY);
    int ccx = std::min(std::max(int(uvx * float(CX)), 0), CX - 1);
    int ccy = std::min(std::max(int(uvy * float(CY)), 0), CY - 1);

    float zSlice = (float(fz) + 0.5f) / float(GZ);
    float viewDepth = FOG_ZNEAR * std::pow(FOG_ZFAR / FOG_ZNEAR, zSlice);
    float cz = std::log(std::max(viewDepth, CL_ZNEAR) / CL_ZNEAR)
             / std::log(CL_ZFAR / CL_ZNEAR);
    int ccz = std::min(std::max(int(cz * float(CZ)), 0), CZ - 1);

    return ccx + ccy * CX + ccz * CX * CY;
}

int main() {
    // Mie phase must be strictly positive across the full angular domain.
    for (int i = 0; i <= 20; ++i) {
        float c = -1.0f + 2.0f * (float(i) / 20.0f);
        if (!(fogPhaseMie(c) > 0.0f)) return 1;
    }

    // Forward-scattering peak: phase strictly decreases from cos=+1 to cos=-1.
    if (!(fogPhaseMie(1.0f) > fogPhaseMie(0.0f))) return 2;
    if (!(fogPhaseMie(0.0f) > fogPhaseMie(-1.0f))) return 3;

    // Exact pin at forward peak: 0.75 / (4*3.14159 * 0.25^1.5) = 0.75/1.570795 ≈ 0.477465.
    if (std::abs(fogPhaseMie(1.0f) - 0.477465f) > 1e-4f) return 4;

    // Froxel -> cluster mapping. Near corner (froxel 0,0,0 ≈ 0.106m) lands in the
    // first cell.
    if (fogClusterIndex(0, 0, 0) != 0) return 5;
    // Far corner (froxel 159,89,63 ≈ 94.7m) -> tile (15,8); depth 94.7m sits in
    // cluster Z-slice 17 of the 0.1..1000m log grid (the fog band tops out at
    // 100m, so it never reaches the far cluster slices) -> 15 + 8*16 + 17*144 = 2591.
    if (fogClusterIndex(159, 89, 63) != 2591) return 6;
    // Every flattened index stays inside the cluster grid [0, 16*9*24).
    if (!(fogClusterIndex(159, 89, 63) < 16 * 9 * 24)) return 7;
    // Monotonic in depth: deeper froxels never map to a shallower cluster slice.
    if (!(fogClusterIndex(80, 45, 0) <= fogClusterIndex(80, 45, 63))) return 8;

    std::cout << "test_postfx_volumetricfog_inject_parity passed\n";
    return 0;
}

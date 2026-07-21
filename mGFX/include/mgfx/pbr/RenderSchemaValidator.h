// mgfx/pbr/RenderSchemaValidator.h — runtime contract enforcement.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// `RenderSchema.h` already locks the C++ side with `static_assert` on every
// UBO size and offset. That guarantees the C++ struct is bit-exact std140;
// it does NOT guarantee that the GLSL the shaders compile from agrees.
//
// This file closes that gap. At engine init we open every shader source,
// scan it as text, and verify:
//
//   1. Every binding the C++ side declares (atmosphere, lights, view,
//      material, albedo, …) appears at the right (set, binding) tuple.
//   2. The active-lights array is sized to `kMaxActiveLights` — divergence
//      here silently truncates lights (or runs off the end of the UBO).
//   3. The push-constant layout name matches what the pipeline expects.
//   4. Every compiled .spv next to a .vert/.frag is at least as new as its
//      source — stale .spv is the most insidious "I edited the shader and
//      nothing changed" bug class.
//
// Failures throw `std::runtime_error` with the exact mismatch and the file
// + line where the offending declaration lives. We surface this BEFORE the
// first frame so a broken contract can never make it to a GPU validation
// layer or — worse — silent wrong-pixel output.
//
// References:
//   src/rendering/vulkan/RenderSchemaShaderValidator.{h,cpp} (older engine)
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace mgfx::pbr {

struct ShaderValidationFailure {
    std::string shaderRelPath;   // "shaders/mesh.frag"
    std::string rule;            // "missing-binding", "wrong-set", "stale-spv", …
    std::string detail;          // human-readable mismatch
};

// Scan one shader-source directory (e.g. CMAKE_CURRENT_SOURCE_DIR/shaders)
// against `RenderSchema.h`. Returns a list of failures; an empty vector
// means the contract holds.
//
// `spvDir` is optional; when provided, mtimes of `<spvDir>/<name>.spv` are
// compared against the source to catch the stale-build trap.
std::vector<ShaderValidationFailure> validateShaderContract(
    const std::filesystem::path& shaderSourceDir,
    const std::filesystem::path& spvDir = {});

// Convenience: same as `validateShaderContract`, but throws `std::runtime_error`
// summarising every failure if the vector is non-empty.
void validateShaderContractOrThrow(
    const std::filesystem::path& shaderSourceDir,
    const std::filesystem::path& spvDir = {});

}  // namespace mgfx::pbr

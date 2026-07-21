// Engine_IBL.cpp — real prefiltered cubemap IBL (Phase 3.7+).
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// The earlier mGFX ambient term sampled the *analytical* sky (host
// `sampleAtmosphere` mirrored as shader `sampleAnalyticalSky`) once for
// the surface normal and once for the reflection vector. That gives the
// shader something better than vec3(0) when no real cubemap is bound, but
// it is two-sample radiance, not integrated irradiance — diffuse looks
// flat and specular is a hard mirror with no roughness response.
//
// Real IBL fixes both at the cost of two prefiltered cubes:
//
//   * irradiance cube  (32×32×6, single mip)
//       For each output direction N, the integrated diffuse irradiance:
//           E(N) = ∫_Ω L(ω) · max(0, N·ω) dω
//       Estimated with cosine-weighted importance sampling — the Monte-
//       Carlo PDF `cos(θ)/π` cancels the cosine factor, so the estimator
//       collapses to `(π/N_samples) · Σ L(ω_i)`. We store *without* the
//       leading π so the shader can multiply by albedo · (1-metallic) and
//       call it ambient diffuse (consistent with the earlier shader).
//
//   * radiance cube    (128×128×6, 6 mips)
//       For each (output direction N, roughness α), the GGX-prefiltered
//       specular incoming radiance:
//           Lr(N, α) ≈ (Σ L(L_i) · NoL_i) / (Σ NoL_i)
//       with H importance-sampled from D_GGX, L = reflect(-N, H), and
//       Karis's V=N approximation. Mip i corresponds to roughness =
//           i / (mipLevels - 1)         ∈ [0, 1]
//       so mip 0 is a perfect mirror (sharp reflection) and the smallest
//       mip is full diffuse. mesh.frag picks its mip with
//           textureLod(cube, R, roughness * (mipLevels - 1)).
//
// Both cubes consume the same `Atmosphere` struct that the analytical-sky
// path uses, so flipping `quality.envIBLEnabled` is a pure quality lift
// without changing the visual identity of the scene.
//
// ─── COST ──────────────────────────────────────────────────────────────────
// Bake runs on the CPU during init (and on `setAtmosphere` if envIBL is
// active). Sample budget per output texel:
//   irradiance:  64 cosine-weighted Hammersley samples
//   radiance:    32 GGX-importance Hammersley samples per mip
// Total work is ≈ 32×32×6 · 64  +  Σ_i (size_i² · 6 · 32) ≈ 1.5M sky
// evaluations; each evaluation is a smoothstep blend of three tinted
// vec3s plus a worldRadiance multiply. Wall-clock: a couple of ms on a
// modern CPU. Idempotent — `bakeEnvCubes` short-circuits when the supplied
// atmosphere matches `m_lastBakedAtmosphere` byte-for-byte.
//
// ─── DESCRIPTOR LAYOUT ─────────────────────────────────────────────────────
// View set 0 grows two new combined-image-sampler bindings (one per cube):
//
//      binding 5 = samplerCube envIrradianceMap
//      binding 6 = samplerCube envRadianceMap
//
// When `quality.envIBLEnabled = false` the engine binds the 1×1 black
// stub cube into both slots — the shader's `envIBLActive` gate (packed
// into AtmosphereBlock.atmosControl.z by `packAtmosphere`) then routes
// ambient through the analytical-sky fallback so disabling the toggle is
// bit-identical to the pre-Phase-3.7+ path.
//
// ─── REFERENCES ────────────────────────────────────────────────────────────
//   "Real Shading in Unreal Engine 4", Brian Karis 2013          — split-sum
//                                                                   prefilter
//   "Image-Based Lighting with the GGX Microfacet Model", Krivanek 2014
//   Filament documentation §4.6 (Prefiltered importance-sampling)
//   learnopengl.com/PBR/IBL/Specular-IBL                          — practical
//                                                                   recipe

#include "EnginePrivate.h"

#include "IBLPass.h"
#include "mgfx/Engine.h"
#include "mgfx/pbr/Atmosphere.h"
#include "mgfx/pbr/IBLBakeDriver.h"
#include "mgfx/pbr/IBLBakeScheduler.h"
#include "mgfx/pbr/RenderSchema.h"
#include "mgfx/vk/Common.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace mgfx {

namespace {

// ─── Half-float pack ──────────────────────────────────────────────────────
// IEEE 754 binary16. Branchless variant; finite/normal range covers everything
// the bake produces (radiance ≤ ~10 from a worldRadiance≤8 atmosphere fits in
// half-float without saturation).
std::uint16_t packHalf(float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    std::uint32_t sign = (bits >> 31) & 0x1u;
    std::int32_t  exp  = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFu;
    if (exp >= 31) {
        // Inf or NaN, or overflow. Clamp to half-max with sign preserved.
        return static_cast<std::uint16_t>((sign << 15) | (30u << 10) | 0x3FFu);
    } else if (exp <= 0) {
        // Subnormal or underflow → zero.
        return static_cast<std::uint16_t>(sign << 15);
    }
    return static_cast<std::uint16_t>(
        (sign << 15) | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

void packRGBA16F(const math::vec4& v, std::uint16_t out[4]) {
    out[0] = packHalf(v.x);
    out[1] = packHalf(v.y);
    out[2] = packHalf(v.z);
    out[3] = packHalf(v.w);
}

// ─── Hammersley low-discrepancy sequence (Karis split-sum recipe) ─────────
math::vec2 hammersley(std::uint32_t i, std::uint32_t N) {
    std::uint32_t bits = i;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u)  | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u)  | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u)  | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u)  | ((bits & 0xFF00FF00u) >> 8u);
    return math::vec2(static_cast<float>(i) / static_cast<float>(N),
                       static_cast<float>(bits) * 2.3283064365386963e-10f);
}

// ─── Cube face → world-direction mapping ───────────────────────────────────
// Vulkan inherits OpenGL/D3D cube-face convention. For face index f and
// pixel coordinate (px, py) in [0, size), the per-texel sampled direction is:
//   u = 2 (px + 0.5) / size - 1
//   v = 2 (py + 0.5) / size - 1
//   face 0 (+X):  ( +1, -v, -u )
//   face 1 (-X):  ( -1, -v,  u )
//   face 2 (+Y):  (  u, +1,  v )      // Y-up
//   face 3 (-Y):  (  u, -1, -v )
//   face 4 (+Z):  (  u, -v, +1 )
//   face 5 (-Z):  ( -u, -v, -1 )
math::vec3 cubeFaceDirection(std::uint32_t face, std::uint32_t px, std::uint32_t py,
                              std::uint32_t size) {
    const float fSize = static_cast<float>(size);
    const float u = 2.0f * (static_cast<float>(px) + 0.5f) / fSize - 1.0f;
    const float v = 2.0f * (static_cast<float>(py) + 0.5f) / fSize - 1.0f;
    math::vec3 d;
    switch (face) {
        case 0: d = math::vec3( 1.0f, -v, -u); break;
        case 1: d = math::vec3(-1.0f, -v,  u); break;
        case 2: d = math::vec3( u,  1.0f,  v); break;
        case 3: d = math::vec3( u, -1.0f, -v); break;
        case 4: d = math::vec3( u, -v,  1.0f); break;
        default:d = math::vec3(-u, -v, -1.0f); break;  // face 5
    }
    return glm::normalize(d);
}

// Build a tangent-space basis (T, B, N) for a unit normal — used to rotate
// hemisphere samples from local-Z-up into world space.
void tangentFrame(const math::vec3& N, math::vec3& T, math::vec3& B) {
    const math::vec3 up = std::fabs(N.y) < 0.999f
                            ? math::vec3(0.0f, 1.0f, 0.0f)
                            : math::vec3(1.0f, 0.0f, 0.0f);
    T = glm::normalize(glm::cross(up, N));
    B = glm::cross(N, T);
}

// ─── Bake helpers ──────────────────────────────────────────────────────────
math::vec3 bakeIrradianceForDirection(const pbr::Atmosphere& a, const math::vec3& N,
                                      std::uint32_t numSamples) {
    math::vec3 T, B;
    tangentFrame(N, T, B);
    math::vec3 sum(0.0f);
    for (std::uint32_t i = 0; i < numSamples; ++i) {
        const math::vec2 xi      = hammersley(i, numSamples);
        const float       phi     = math::kTwoPi * xi.x;
        const float       cosTh   = std::sqrt(1.0f - xi.y);     // cosine-weighted
        const float       sinTh   = std::sqrt(xi.y);
        const math::vec3  Llocal  = math::vec3(sinTh * std::cos(phi),
                                                sinTh * std::sin(phi),
                                                cosTh);
        const math::vec3  L       = T * Llocal.x + B * Llocal.y + N * Llocal.z;
        sum += pbr::sampleAtmosphere(a, L);
    }
    // Cosine-weighted importance sampling cancels the dω·cos factor; the
    // per-sample weight is 1, so the raw average is the correct estimator
    // for E(N) / π. The shader multiplies by albedo · (1-metallic) and
    // expects the cube to encode irradiance / π — so do *not* multiply by π.
    return sum * (1.0f / static_cast<float>(numSamples));
}

math::vec3 bakeRadianceForDirection(const pbr::Atmosphere& a, const math::vec3& N,
                                    float roughness, std::uint32_t numSamples) {
    // Mip 0 (roughness == 0) collapses to a delta — Monte-Carlo with importance
    // sampling underestimates because no sample lands exactly on the mirror
    // direction. Special-case to a single sky lookup along R = reflect(-V, N)
    // with V == N (Karis), which simplifies to L = N.
    if (roughness <= 1.0e-3f) {
        return pbr::sampleAtmosphere(a, N);
    }
    const float alpha  = roughness * roughness;
    const float alpha2 = alpha * alpha;
    math::vec3 T, B;
    tangentFrame(N, T, B);
    math::vec3 sumL(0.0f);
    float       sumW = 0.0f;
    const math::vec3 V = N;   // Karis split-sum approximation
    for (std::uint32_t i = 0; i < numSamples; ++i) {
        const math::vec2 xi   = hammersley(i, numSamples);
        const float       phi  = math::kTwoPi * xi.x;
        // GGX importance sampling — H from D_GGX(NoH) cosθ.
        const float cosTh = std::sqrt((1.0f - xi.y) / (1.0f + (alpha2 - 1.0f) * xi.y));
        const float sinTh = std::sqrt(std::max(0.0f, 1.0f - cosTh * cosTh));
        const math::vec3 Hlocal = math::vec3(sinTh * std::cos(phi),
                                              sinTh * std::sin(phi),
                                              cosTh);
        const math::vec3 H = T * Hlocal.x + B * Hlocal.y + N * Hlocal.z;
        const math::vec3 L = glm::normalize(2.0f * glm::dot(V, H) * H - V);
        const float NoL = std::max(0.0f, glm::dot(N, L));
        if (NoL > 0.0f) {
            sumL += pbr::sampleAtmosphere(a, L) * NoL;
            sumW += NoL;
        }
    }
    return sumW > 0.0f ? sumL * (1.0f / sumW) : pbr::sampleAtmosphere(a, N);
}

// Emit a layout transition for the entire cube (all 6 layers, all mips).
void recordCubeTransitionAll(VkCommandBuffer cmd, VkImage img,
                              std::uint32_t mipLevels,
                              VkImageLayout oldL, VkImageLayout newL,
                              VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                              VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkImageMemoryBarrier2 b{};
    b.sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask     = srcStage;
    b.srcAccessMask    = srcAccess;
    b.dstStageMask     = dstStage;
    b.dstAccessMask    = dstAccess;
    b.oldLayout        = oldL;
    b.newLayout        = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image            = img;
    b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 6 };
    VkDependencyInfo di{};
    di.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers    = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

}  // namespace

// ─── allocCube helper (file-scope) ──────────────────────────────────────────
// Allocates a cube image with kCubeCompatible flag, 6 array layers, and
// `mipLevels` mips. Returns a CUBE-typed view spanning all faces and mips.
// Image usage is TRANSFER_DST + SAMPLED so the bake (vkCmdCopyBufferToImage)
// works and shaders can sample it.
static void allocCubeImage(vk::Device& dev, VkFormat fmt,
                           std::uint32_t edge, std::uint32_t mipLevels,
                           VkImage& outImg, VkDeviceMemory& outMem,
                           VkImageView& outView) {
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags         = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = fmt;
    ici.extent        = { edge, edge, 1 };
    ici.mipLevels     = mipLevels;
    ici.arrayLayers   = 6;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT
                      | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev.logical(), &ici, nullptr, &outImg));

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev.logical(), outImg, &mr);
    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = mr.size;
    mai.memoryTypeIndex = vk::findMemoryType(dev.memoryProps(), mr.memoryTypeBits,
                                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev.logical(), &mai, nullptr, &outMem));
    VK_CHECK(vkBindImageMemory(dev.logical(), outImg, outMem, 0));

    VkImageViewCreateInfo ivi{};
    ivi.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivi.image    = outImg;
    ivi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    ivi.format   = fmt;
    ivi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 6 };
    VK_CHECK(vkCreateImageView(dev.logical(), &ivi, nullptr, &outView));
}

void IBLPass::initialize() {
    auto& dev = m_ctx->device();

    // Cube sampler — LINEAR + LINEAR mip filtering, edge-clamp on every
    // axis (cube edge seams are handled by VK_TRUE on the cube; clamp keeps
    // off-face filtering from picking up garbage).
    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.minLod       = 0.0f;
        sci.maxLod       = static_cast<float>(pbr::kEnvRadianceMips);
        sci.borderColor  = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        VK_CHECK(vkCreateSampler(dev.logical(), &sci, nullptr, &m_envCubeSampler));
    }

    // Always allocate the 1×1×6 stub — bound at both bindings when envIBL
    // is off, so the descriptor set stays valid even at Basic tier.
    {
        m_envCubeStub.size      = 1;
        m_envCubeStub.mipLevels = 1;
        allocCubeImage(dev, m_cfg.hdrFormat, 1, 1,
                       m_envCubeStub.image, m_envCubeStub.memory, m_envCubeStub.view);

        // Upload 6 zero pixels (RGBA16F, all faces black) and transition to
        // SHADER_READ_ONLY so the descriptor write is immediately valid.
        constexpr VkDeviceSize kFaceBytes = 8;   // 1 px × RGBA16F
        constexpr VkDeviceSize kBytes     = kFaceBytes * 6;
        std::array<std::uint8_t, kBytes> zeros{};
        vk::Buffer staging(*m_ctx, kBytes,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            vk::BufferLocation::HostVisible);
        std::memcpy(staging.mapped(), zeros.data(), kBytes);

        engine_priv::oneShotSubmit(*m_ctx, [&](VkCommandBuffer cmd) {
            recordCubeTransitionAll(cmd, m_envCubeStub.image, 1,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

            VkBufferImageCopy regions[6]{};
            for (std::uint32_t f = 0; f < 6; ++f) {
                regions[f].bufferOffset      = f * kFaceBytes;
                regions[f].imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, f, 1 };
                regions[f].imageExtent       = { 1, 1, 1 };
            }
            vkCmdCopyBufferToImage(cmd, staging.handle(), m_envCubeStub.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 6, regions);

            recordCubeTransitionAll(cmd, m_envCubeStub.image, 1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        });
    }

    // Phase 3.8 — persistent staging buffer shared by the boot-path bake
    // and the per-frame amortized path. One allocation; never reallocated.
    // Sized to hold one complete irradiance+radiance bake in RGBA16F:
    //   irradiance: 6 × 32² × 8B   =    49,152 B
    //   radiance  : 6 × (128²+64²+32²+16²+8²+4²) × 8B  = 1,048,320 B
    //   total                                            = 1,097,472 B  (≈1 MB)
    {
        auto faceBytes = [](std::uint32_t e) -> VkDeviceSize {
            return static_cast<VkDeviceSize>(e) * e * 4 * 2;  // RGBA16F
        };
        VkDeviceSize totalBytes = 6 * faceBytes(pbr::kEnvIrradianceSize);
        for (std::uint32_t mip = 0; mip < pbr::kEnvRadianceMips; ++mip)
            totalBytes += 6 * faceBytes(std::max(1u, pbr::kEnvRadianceSize >> mip));

        m_iblStagingBuf = std::make_unique<vk::Buffer>(
            *m_ctx, totalBytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            vk::BufferLocation::HostVisible);
    }

    // Real cubes are only allocated when envIBL is requested — saves
    // ~550 KB at Basic/Standard tiers. The bake fills them at the tail of
    // the engine constructor (before validatePostInit), and again via
    // tickIBL whenever setAtmosphere detects drift.
    if (m_cfg.enabled) {
        m_envIrradianceCube.size      = pbr::kEnvIrradianceSize;
        m_envIrradianceCube.mipLevels = 1;
        allocCubeImage(dev, m_cfg.hdrFormat, pbr::kEnvIrradianceSize, 1,
                       m_envIrradianceCube.image, m_envIrradianceCube.memory,
                       m_envIrradianceCube.view);

        m_envRadianceCube.size      = pbr::kEnvRadianceSize;
        m_envRadianceCube.mipLevels = pbr::kEnvRadianceMips;
        allocCubeImage(dev, m_cfg.hdrFormat, pbr::kEnvRadianceSize, pbr::kEnvRadianceMips,
                       m_envRadianceCube.image, m_envRadianceCube.memory,
                       m_envRadianceCube.view);

        // Initial transition to SHADER_READ_ONLY so descriptor writes are
        // valid even before the first bake.
        engine_priv::oneShotSubmit(*m_ctx, [&](VkCommandBuffer cmd) {
            recordCubeTransitionAll(cmd, m_envIrradianceCube.image,
                m_envIrradianceCube.mipLevels,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            recordCubeTransitionAll(cmd, m_envRadianceCube.image,
                m_envRadianceCube.mipLevels,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        });

        // Phase 3.8 — amortized-bake driver. tilePixels = max(irr,rad) so
        // each tile covers exactly one full face, preserving the canonical
        // cursor layout that uploadBakedCubes depends on.
        constexpr std::uint32_t kIrradianceSamples = 64;
        constexpr std::uint32_t kRadianceSamples   = 32;
        pbr::IBLBakeDriverConfig driverCfg{};
        driverCfg.scheduler.tilePixels = static_cast<std::uint16_t>(
            std::max(pbr::kEnvIrradianceSize, pbr::kEnvRadianceSize));
        driverCfg.scheduler.irradianceSamples =
            static_cast<std::uint16_t>(kIrradianceSamples);
        driverCfg.scheduler.radianceSamples =
            static_cast<std::uint16_t>(kRadianceSamples);
        // coldBudget=64 > 42-tile plan → drains in one Cold tick (fast first
        // convergence after a new atmosphere). warmBudget=8 → gentle 6-frame
        // refresh pace while a valid cube is already live.
        driverCfg.coldBudget           = 64;
        driverCfg.warmBudget           = 8;
        driverCfg.coldEscalationFrames = 16;
        m_iblDriver.emplace(driverCfg);

        // Pre-size the tile scratch to the largest batch the driver can
        // ever emit in one tick — derived from the config so it stays
        // correct if budgets are changed. tickIBL passes scratch.size() as
        // maxOut; the driver caps its output to min(budget, maxOut), so a
        // scratch smaller than coldBudget would silently cap cold-phase
        // throughput.
        const std::size_t scratchCap = static_cast<std::size_t>(
            std::max(driverCfg.coldBudget, driverCfg.warmBudget));
        m_iblTileScratch.resize(scratchCap);
    }
}

IBLPass::IBLPass(vk::Context* ctx, const IBLPassConfig& cfg)
    : m_ctx(ctx), m_cfg(cfg)
{}

IBLPass::~IBLPass() {
    destroy();
}

void IBLPass::destroy() {
    if (!m_ctx) return;
    auto dev = m_ctx->device().logical();
    auto destroyCube = [&](EnvCube& c) {
        if (c.view)   { vkDestroyImageView(dev, c.view, nullptr);  c.view = VK_NULL_HANDLE; }
        if (c.image)  { vkDestroyImage(dev, c.image, nullptr);     c.image = VK_NULL_HANDLE; }
        if (c.memory) { vkFreeMemory(dev, c.memory, nullptr);      c.memory = VK_NULL_HANDLE; }
    };
    destroyCube(m_envIrradianceCube);
    destroyCube(m_envRadianceCube);
    destroyCube(m_envCubeStub);
    if (m_envCubeSampler) {
        vkDestroySampler(dev, m_envCubeSampler, nullptr);
        m_envCubeSampler = VK_NULL_HANDLE;
    }
    // Phase 3.8: release driver + staging buffer (driver is optional, staging
    // is a unique_ptr — both tolerate being already-empty on double-destroy).
    m_iblDriver.reset();
    m_iblStagingBuf.reset();
}

// ─── uploadBakedCubes ─────────────────────────────────────────────────────
//
// Records the GPU-side blit of the pre-filled `m_iblStagingBuf` into the
// live irradiance + radiance cube images. Caller supplies the command
// buffer; this function only records barriers + copies — no submit, no wait.
//
// Layout contract: m_iblStagingBuf must contain a complete bake in canonical
// order — irradiance face 0..5 (single mip), then radiance face 0..5 for
// mip 0, face 0..5 for mip 1, ..., face 0..5 for mip kEnvRadianceMips-1.
// Both bakeEnvCubes (via oneShot) and tickIBL (incremental) guarantee this.
//
// Both cubes are assumed to be in SHADER_READ_ONLY_OPTIMAL on entry (the
// layout left by initEnvCubes' initial transition or by the previous upload).
// On exit they are back in SHADER_READ_ONLY_OPTIMAL, ready to be sampled.
void IBLPass::uploadBakedCubes(VkCommandBuffer cmd) {
    const std::uint32_t irrEdge  = m_envIrradianceCube.size;
    const std::uint32_t radEdge0 = m_envRadianceCube.size;
    const std::uint32_t radMips  = m_envRadianceCube.mipLevels;

    auto faceBytes = [](std::uint32_t edge) -> VkDeviceSize {
        return static_cast<VkDeviceSize>(edge) * edge * 4 * 2;  // RGBA16F
    };

    recordCubeTransitionAll(cmd, m_envIrradianceCube.image,
        m_envIrradianceCube.mipLevels,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    recordCubeTransitionAll(cmd, m_envRadianceCube.image,
        m_envRadianceCube.mipLevels,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    // Irradiance: 6 regions (face-major, single mip).
    VkDeviceSize bufCursor = 0;
    VkBufferImageCopy irrRegions[6]{};
    for (std::uint32_t f = 0; f < 6; ++f) {
        irrRegions[f].bufferOffset     = bufCursor;
        irrRegions[f].imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, f, 1 };
        irrRegions[f].imageExtent      = { irrEdge, irrEdge, 1 };
        bufCursor += faceBytes(irrEdge);
    }
    vkCmdCopyBufferToImage(cmd, m_iblStagingBuf->handle(),
        m_envIrradianceCube.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        6, irrRegions);

    // Radiance: one vkCmdCopyBufferToImage per mip (Vulkan requires uniform
    // imageExtent within a single call, so one call per mip level).
    for (std::uint32_t mip = 0; mip < radMips; ++mip) {
        const std::uint32_t edge = std::max(1u, radEdge0 >> mip);
        VkBufferImageCopy radRegions[6]{};
        for (std::uint32_t f = 0; f < 6; ++f) {
            radRegions[f].bufferOffset     = bufCursor;
            radRegions[f].imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, f, 1 };
            radRegions[f].imageExtent      = { edge, edge, 1 };
            bufCursor += faceBytes(edge);
        }
        vkCmdCopyBufferToImage(cmd, m_iblStagingBuf->handle(),
            m_envRadianceCube.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            6, radRegions);
    }

    recordCubeTransitionAll(cmd, m_envIrradianceCube.image,
        m_envIrradianceCube.mipLevels,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    recordCubeTransitionAll(cmd, m_envRadianceCube.image,
        m_envRadianceCube.mipLevels,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

// ─── bakeEnvCubes ────────────────────────────────────────────────────────
//
// Boot-path synchronous bake. Called once from the Engine constructor
// (before the first runFrame) so the cubes are valid when the first frame
// records its draw commands. Uses IBLBakeDriver::oneShot to drain the
// entire plan in one call, then submits uploadBakedCubes via oneShotSubmit.
//
// setAtmosphere() no longer calls this — runtime atmosphere drift is
// handled incrementally by tickIBL(), which rides inside the per-frame
// command buffer (zero extra queue submits per drift event).
void IBLPass::bakeEnvCubes(const pbr::Atmosphere& atmos) {
    if (!m_cfg.enabled) return;
    if (m_envIrradianceCube.image == VK_NULL_HANDLE ||
        m_envRadianceCube.image   == VK_NULL_HANDLE) {
        return;   // initEnvCubes was skipped — nothing to bake
    }

    // Cheap dirty-check: same atmosphere → no work.
    if (m_envCubesBaked &&
        std::memcmp(&atmos, &m_lastBakedAtmosphere, sizeof(pbr::Atmosphere)) == 0) {
        return;
    }

    constexpr std::uint32_t kIrradianceSamples = 64;
    constexpr std::uint32_t kRadianceSamples   = 32;

    const std::uint32_t irrEdge  = m_envIrradianceCube.size;
    const std::uint32_t radEdge0 = m_envRadianceCube.size;

    // ── 1. CPU bake → m_iblStagingBuf (persistent; no local allocation) ──
    //
    // tilePixels = max(irrEdge, radEdge0) → one tile per face per mip, so
    // the sequential cursor packing matches the copy-region layout that
    // uploadBakedCubes relies on. Pinned by test_engine_sync_mode +
    // test_oneshot_helper in the test suite.
    pbr::IBLBakeSchedulerConfig schedCfg{};
    schedCfg.tilePixels        = static_cast<std::uint16_t>(std::max(irrEdge, radEdge0));
    schedCfg.irradianceSamples = static_cast<std::uint16_t>(kIrradianceSamples);
    schedCfg.radianceSamples   = static_cast<std::uint16_t>(kRadianceSamples);

    auto* basePtr  = static_cast<std::uint16_t*>(m_iblStagingBuf->mapped());
    VkDeviceSize cursor = 0;
    pbr::IBLBakeDriver::oneShot(atmos, schedCfg,
        [&](const pbr::IBLBakeTile& T, const pbr::Atmosphere& planAtm) {
            const std::uint32_t edge = T.edge;
            for (std::uint32_t y = T.y0; y < T.y1; ++y) {
                for (std::uint32_t x = T.x0; x < T.x1; ++x) {
                    const math::vec3 N = cubeFaceDirection(T.face, x, y, edge);
                    const math::vec3 px3 = (T.cube == pbr::IBLBakeTile::Cube::Irradiance)
                        ? bakeIrradianceForDirection(planAtm, N, T.samples)
                        : bakeRadianceForDirection(planAtm, N, T.roughness, T.samples);
                    std::uint16_t px[4];
                    packRGBA16F(math::vec4(px3, 1.0f), px);
                    std::memcpy(basePtr + cursor / 2, px, 8);
                    cursor += 8;
                }
            }
        });
    // No flush needed — host-coherent memory.

    // ── 2. GPU transfer: staging → cube images ────────────────────────────
    engine_priv::oneShotSubmit(*m_ctx, [&](VkCommandBuffer cmd) {
        uploadBakedCubes(cmd);
    });

    m_lastBakedAtmosphere = atmos;
    m_envCubesBaked       = true;
}

// ─── tickIBL ─────────────────────────────────────────────────────────────
//
// Per-frame amortized IBL path (Phase 3.8). Called at the very top of the
// per-frame command buffer (before writeViewUBO) so any descriptor swap
// happens before the fragment stage reads the cubes this frame.
//
// Algorithm:
//   1. Fast-path: atmosphere unchanged + no in-progress driver plan → return.
//   2. Tick m_iblDriver with the current atmosphere. The driver handles
//      fingerprint-based drift detection internally (hard vs soft drift,
//      Cold/Warm/Idle phase selection, budget gating).
//   3. For each released tile: CPU-bake into m_iblStagingBuf at the running
//      cursor offset, then commit to the driver.
//   4. When the driver reports swapReady (all tiles committed): record
//      uploadBakedCubes into `cmd`, consumeSwap, update m_lastBakedAtmosphere.
//
// No extra vkQueueSubmit — the transfer commands ride in the regular
// per-frame command buffer, ordered before the fragment-shader reads by
// the Vulkan barriers inside uploadBakedCubes.
//
// Cursor invariant: m_iblBakeCursor is reset to 0 whenever the driver
// starts a fresh plan (planRetargeted) and advances by edge²×8 per tile,
// matching the copy-region layout uploadBakedCubes relies on.
void IBLPass::tickIBL(VkCommandBuffer cmd, const pbr::Atmosphere& currentAtmosphere) {
    if (!m_cfg.enabled) return;
    if (!m_iblDriver) return;
    if (!m_envCubesBaked) return;  // boot bake not yet done

    // Fast path: no drift and no in-progress plan.
    const bool atmosphereChanged = std::memcmp(
        &currentAtmosphere, &m_lastBakedAtmosphere,
        sizeof(pbr::Atmosphere)) != 0;
    {
        const auto& ss = m_iblDriver->scheduler().stats();
        const bool planInProgress = ss.pendingTiles > 0
                                 || m_iblDriver->scheduler().swapReady();
        if (!atmosphereChanged && !planInProgress) return;
    }

    // Pop up to kBatchCap tiles — m_iblTileScratch pre-sized in initEnvCubes.
    const auto status = m_iblDriver->tick(
        currentAtmosphere,
        m_iblTileScratch.data(),
        m_iblTileScratch.size());

    // Cursor resets only on a hard drift or first plan start — NOT on soft
    // drift. Soft drift (status.planRetargeted = true, planDone > 0) keeps
    // the existing tile queue intact; resetting the cursor here would
    // overwrite already-baked staging data from byte 0 while copy-regions
    // still expect the original layout (data corruption).
    //
    // Discriminator: after a hard drift / new plan, buildPlan() resets
    // m_planDone = 0, so completedTiles == 0. After soft drift, planDone
    // is unchanged and completedTiles > 0.
    if (status.planRetargeted &&
        m_iblDriver->scheduler().stats().completedTiles == 0) {
        m_iblBakeCursor = 0;
    }

    // Bake each released tile into the persistent staging buffer.
    auto* basePtr = static_cast<std::uint16_t*>(m_iblStagingBuf->mapped());
    const pbr::Atmosphere& planAtm = m_iblDriver->scheduler().planAtmosphere();
    for (std::size_t i = 0; i < status.tilesReleased; ++i) {
        const pbr::IBLBakeTile& T = m_iblTileScratch[i];
        const std::uint32_t edge = T.edge;
        for (std::uint32_t y = T.y0; y < T.y1; ++y) {
            for (std::uint32_t x = T.x0; x < T.x1; ++x) {
                const math::vec3 N = cubeFaceDirection(T.face, x, y, edge);
                const math::vec3 px3 = (T.cube == pbr::IBLBakeTile::Cube::Irradiance)
                    ? bakeIrradianceForDirection(planAtm, N, T.samples)
                    : bakeRadianceForDirection(planAtm, N, T.roughness, T.samples);
                std::uint16_t px[4];
                packRGBA16F(math::vec4(px3, 1.0f), px);
                std::memcpy(basePtr + m_iblBakeCursor / 2, px, 8);
                m_iblBakeCursor += 8;
            }
        }
        m_iblDriver->commit(T);
    }

    // When the plan is fully committed, upload staging → cubes inside this
    // frame's command buffer (no extra submit), then acknowledge the swap.
    if (m_iblDriver->lastStatus().swapReady) {
        uploadBakedCubes(cmd);
        m_iblDriver->consumeSwap();
        m_lastBakedAtmosphere = currentAtmosphere;
        m_iblBakeCursor       = 0;
    }
}

void IBLPass::validate(std::vector<std::string>& failures) const {
    if (m_envCubeStub.view == VK_NULL_HANDLE || m_envCubeSampler == VK_NULL_HANDLE) {
        failures.push_back("Env-IBL stub cube + sampler missing");
    }
    if (m_cfg.enabled) {
        if (m_envIrradianceCube.view == VK_NULL_HANDLE || m_envRadianceCube.view == VK_NULL_HANDLE) {
            failures.push_back("quality.envIBLEnabled but real cube views missing");
        }
        if (!envCubesBaked()) {
            failures.push_back("quality.envIBLEnabled but cubes never baked (initial setAtmosphere skipped?)");
        }
    }
}

}  // namespace mgfx

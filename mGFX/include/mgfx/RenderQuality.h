// mgfx/RenderQuality.h — AAA-style render-feature toggle & preset config.
//
// ─── PHILOSOPHY ────────────────────────────────────────────────────────────
// Most AAA games ship a *Basic* render path that is unconditional: a small
// set of features that is guaranteed to look good and run fast on every
// machine. Everything beyond that — Ambient Occlusion, Screen-Space
// Reflections, Volumetric Lighting, IoR Refraction, FXAA, etc. — is an
// *opt-in* toggle exposed through the in-game Settings UI, the CLI, and
// the config file. The user can flip any one of them independently.
//
// `RenderQuality` is mGFX's single source of truth for that contract.
// Instead of scattering `bloomEnabled` / `shadowsEnabled` / etc. through
// the Engine::Config, every advanced feature lives behind one struct field
// and is reachable from three places:
//
//   1. C++ code      — `cfg.quality.shadowsEnabled = false;`
//   2. Command line  — `--no-shadows`, `--quality=basic`, `--ao`
//   3. Config file   — `shadows = false` on its own line
//
// At Engine construction the struct is *resolved* once: any feature whose
// implementation is shipping today is wired up; any feature reserved for
// the future logs a one-shot "feature not yet implemented" warning when
// requested but is otherwise inert. This keeps the toggle surface forward
// stable — demo authors can already write `quality.refractionEnabled = true`
// today and it will silently start doing the right thing when the engine
// gains real refraction support, without changing a line of demo code.
//
// ─── TIERS ──────────────────────────────────────────────────────────────────
// `QualityTier` is a coarse preset; each preset is a named *combination* of
// the per-feature flags. After applying a tier you can still flip any
// individual flag — the tier is just a starting point.
//
//   Basic    — opaque PBR + tonemap. No shadows, no bloom, no translucent,
//              no atmosphere IBL. Smallest Vulkan footprint, ~100% portable
//              fallback. Equivalent to a console-launch-day "Low" preset.
//   Mobile   — Android/portable profile: one cheap shadow path, tonemap,
//              analytical sky, text, and FXAA; no bloom, translucent,
//              atlas, env IBL, SSR, volumetrics, or refraction.
//   Standard — current mGFX default: shadows + bloom + translucent + tonemap
//              + analytical-sky IBL fallback. Reads as a calm, photographic
//              render with single directional + cascaded soft shadows.
//   High     — Standard with bigger shadow map (4096) and a 6-mip bloom
//              chain for softer halos at higher resolutions.
//   Ultra    — High plus the advanced toggles (AO/SSR/Volumetric/FXAA/
//              Refraction/Vignette) preflipped. All seven are real today
//              as of Phase 3.7+ — Ultra now turns on the entire advanced
//              feature set with no reserved-feature WARNs. The Custom
//              tier is what you reach for if you want an a-la-carte
//              configuration outside the five named tiers.
//   Custom   — sentinel meaning "trust the flags as authored, don't snap
//              to a preset". `RenderQuality::fromTier(Custom)` is a no-op.
//
// ─── CLI / CONFIG-FILE GRAMMAR ──────────────────────────────────────────────
//   --quality=<basic|mobile|standard|high|ultra> — apply a preset
//   --shadows / --no-shadows                  — flip shadowsEnabled
//   --bloom   / --no-bloom                    — flip bloomEnabled
//   --translucent / --no-translucent
//   --tonemap     / --no-tonemap
//   --atmosphere-ibl / --no-atmosphere-ibl
//   --env-ibl        / --no-env-ibl           — real prefiltered cubemap IBL
//   --text-overlay   / --no-text-overlay
//   --ao             / --no-ao                — post-pass AO toggle
//   --ao-mode=<depth|gtao>                    — AO kernel select (Phase 3.7)
//   --shadow-filter=<hard|pcf9|pcf13|pcf21>   — PCF kernel select (Phase 3.7+)
//   --ssr            / --no-ssr               — world-space SSR post pass
//   --volumetric     / --no-volumetric        — height fog + atmospheric persp.
//   --refraction     / --no-refraction        — IoR refraction (post-opaque copy)
//   --vignette       / --no-vignette          — post vignette
//   --fxaa           / --no-fxaa              — post-tonemap FXAA edge AA
//   --shadow-map-size=N
//   --bloom-mip-count=N
//
// Config file is the same grammar with `=` instead of `--`, e.g.:
//
//      # mgfx-render.conf
//      quality = standard
//      shadows = true
//      bloom   = false
//      shadow-map-size = 4096
//
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <cstdint>
#include <string>

namespace mgfx {

enum class QualityTier : std::uint8_t {
    Basic    = 0,
    Standard = 1,
    High     = 2,
    Ultra    = 3,
    Mobile   = 4,
    Custom   = 5,    // sentinel — flags are authoritative, no preset snap
};

const char* qualityTierName(QualityTier t) noexcept;
bool        parseQualityTier(const char* s, QualityTier& out) noexcept;

// Phase 3.7 — switchable ambient-occlusion kernel. `Depth` is the
// Phase-3.5 baseline (8-tap Vogel disc on the depth attachment, no
// normals needed — works at every tier including Basic if you opt in).
// `GTAO` is the Phase-3.7 normal-aware kernel that consumes the SSR
// normal G-buffer at binding 3 — rejects taps below the tangent plane
// and weights occluders by their angle to the surface, producing a
// visibly cleaner contact-shadow look (no false darkening on coplanar
// neighbours, proper AO around edges of round surfaces).
//
// Both kernels share the same `aoStrength`/`aoRadius` knobs and the
// same `quality.ambientOcclusionEnabled` gate — toggling between them
// at runtime is one push update, no pipeline rebuild. The setter
// `Engine::setAoMode` lets demo authors A/B the kernels live.
enum class AmbientOcclusionMode : std::uint8_t {
    Depth = 0,   // 8-tap Vogel disc on depth (cheap baseline, Phase 3.5)
    GTAO  = 1,   // normal-aware horizon-style kernel (Phase 3.7)
};

const char* aoModeName(AmbientOcclusionMode m) noexcept;
bool        parseAoMode(const char* s, AmbientOcclusionMode& out) noexcept;

// Phase 3.7+ / Phase 3.8 — shadow filter kernel select. Higher modes spend
// more shadow-map taps per fragment with a Vogel golden-angle disc +
// per-fragment rotation (interleaved gradient noise) for less banding.
//   `Hard1Tap` — no PCF, single texel compare. Sharp shadow edge,
//                cheap, occasional acne on grazing surfaces. Used at
//                Basic tier (where shadows are off anyway).
//   `PCF9`     — 9-tap Vogel disc, ~1.5 texel radius. Cost-equivalent to
//                the previous 3×3 box filter. Standard tier default.
//   `PCF13`    — 13-tap Vogel disc, ~2.5 texel radius. Visibly softer
//                edges, no banding artifacts. High tier default.
//   `PCF21`    — 21-tap Vogel disc, ~3.5 texel radius. Soft penumbra;
//                reads as a true area-light boundary.
//   `PCSS`     — Percentage-Closer Soft Shadows (Phase 3.8). Two-pass
//                contact-hardening: 16-tap blocker search derives average
//                occluder depth; penumbra radius =
//                clamp((receiver − avgBlocker) × kPCSSLightWidth, 1, 28)
//                texels; 21-tap adaptive Vogel PCF runs at that radius.
//                Tight contact shadows, wide soft distant-caster penumbrae.
//                Ultra tier default.
// Both the cascade and atlas shadow paths read the same enum at runtime
// via `view.shadowAtlasParams.y` (host packs the int into the previously
// reserved float slot, so no UBO ABI bump).
enum class ShadowFilterMode : std::uint8_t {
    Hard1Tap = 0,
    PCF9     = 1,
    PCF13    = 2,
    PCF21    = 3,
    PCSS     = 4,   // contact-hardening; blocker search → adaptive PCF radius
};

const char* shadowFilterModeName(ShadowFilterMode m) noexcept;
bool        parseShadowFilterMode(const char* s, ShadowFilterMode& out) noexcept;

struct RenderQuality {
    // The preset bucket this struct *currently* matches, or Custom if any
    // flag has been hand-tweaked. Cosmetic only — the engine reads the
    // individual flags, not this field.
    QualityTier tier = QualityTier::Standard;

    // ─── Implemented today ─────────────────────────────────────────────────
    // Toggling these has visible runtime effect through the Engine wiring.
    bool shadowsEnabled       = true;   // cascade shadow + (optionally) atlas
    bool shadowAtlasEnabled   = true;   // multi-light atlas; falls back to 1×1 stub if off
    bool bloomEnabled         = true;   // mip-chain bloom + post composite
    bool translucentEnabled   = true;   // alpha-blended bucket + 2nd dynamic-render pass
    bool tonemapEnabled       = true;   // false → Linear curve passthrough
    bool atmosphereIBLEnabled = true;   // analytical-sky tints fed to mesh.frag ambient
    bool envIBLEnabled        = false;  // real prefiltered cubemap IBL (Phase 3.7+)
                                         // when on, the engine bakes irradiance + radiance
                                         // cubes from `Atmosphere` and binds them at
                                         // set=0 binding=5/6, replacing the analytical
                                         // sky fallback in mesh.frag. Adds ~6 MB at
                                         // 32×32 irradiance + 128×128 (6-mip) radiance.
                                         // Cubes are re-baked on `setAtmosphere(...)`.
    bool textOverlayEnabled   = true;   // Drawable::drawText pipeline + arena
    bool vignetteEnabled      = false;  // post-tonemap radial darken (Phase 3.4)
    bool ambientOcclusionEnabled       = false;  // post-pass AO (kernel below)
    AmbientOcclusionMode ambientOcclusionMode = AmbientOcclusionMode::Depth;
                                                  // Phase 3.7 — kernel select
    ShadowFilterMode shadowFilterMode  = ShadowFilterMode::PCF9;
                                                  // Phase 3.7+ — PCF kernel size
    bool screenSpaceReflectionsEnabled = false;  // post-pass world-space SSR (Phase 3.6)
    bool volumetricLightingEnabled     = false;  // height fog + atmospheric persp. (Phase 3.7+)
    bool antialiasingFXAA              = false;  // post-tonemap fast-approximate AA (Phase 3.7+)
    bool antialiasingTAA               = false;  // Phase 8 — Temporal Anti-Aliasing
    bool refractionEnabled             = false;  // post-opaque-copy IoR refraction (Phase 3.7+, §7.4)
    bool chromaticAberrationEnabled    = false;  // Phase 3.9 — Chromatic Aberration
    bool filmGrainEnabled              = false;  // Phase 3.9 — Film Grain
    bool lensFlaresEnabled             = false;  // Phase 4.0 — Lens Flares
    bool depthOfFieldEnabled           = false;  // Phase 4.1 — Depth of Field
    bool godRaysEnabled                = false;  // Phase 4.2 — Screen Space God Rays
    bool volumetricCloudsEnabled       = false;  // Phase 4.3 — Volumetric Clouds
    bool stylizedOutlinesEnabled       = false;  // Phase 4.4 — Screen Space Stylized Outlines
    bool retroCrtEnabled               = false;  // Phase 4.5 — Retro CRT / Glitch Effect
    bool motionBlurEnabled             = false;  // Phase 9.0 — Cinematic Motion Blur
    bool kuwaharaFilterEnabled         = false;  // Phase 10.0 — Kuwahara Filter (Painterly Effect)
    bool nightVisionEnabled            = false;  // Phase 12.0 — Night Vision Goggles Effect
    bool screenSpaceGlobalIlluminationEnabled = false; // Phase 13.0 — Screen Space Global Illumination (SSGI)
    bool scannerVisionEnabled                 = false; // Phase 14.0 — Scanner Vision (Pulse Ping)
    bool contactShadowsEnabled                = false; // Phase 16.0 — Screen Space Contact Shadows (SSCS)
    bool variableRateShadingEnabled           = false; // Phase 83 — Variable Rate Shading. Off by default:
                                                         // when off, ScenePass skips the VRS compute pass and
                                                         // ViewOrchestrator binds the 1×1 rate stub, so the
                                                         // rasterizer shades every pixel at full rate. P1
                                                         // sentinel discipline — a disabled feature costs
                                                         // zero GPU work, not a masked/no-op dispatch.
    bool clusteredVolumetricFogEnabled        = false; // Phase 81 — froxel-based volumetric fog.
                                                         // ClusterGrid-driven inject/accumulate compute
                                                         // pair (`VolumetricFogPass`) producing real
                                                         // in-scattered light + Mie phase; distinct from
                                                         // the cheaper analytical height-fog post-pass
                                                         // (`volumetricLightingEnabled` above). Off by
                                                         // default: two extra compute dispatches plus a
                                                         // 3D-texture froxel grid, opt in at High/Ultra.
    bool cinematicHalationEnabled             = false; // Phase 17.0 — Cinematic Film Halation
    bool colorGradingEnabled                  = false; // Phase 18.0 — Cinematic Color Grading (ASC CDL)
    bool sharpeningEnabled                    = false; // Phase 19.0 — Contrast Adaptive Sharpening (CAS)
    bool lensDropletsEnabled                  = false; // Phase 20.0 — Screen Space Lens Droplets
    bool causticsEnabled                      = false; // Phase 22.0 — Procedural Screen Space Caustics
    bool thermalVisionEnabled                 = false; // Phase 23.0 — Thermal Vision
    bool digitalGlitchEnabled                 = false; // Phase 24.0 — Digital Glitch Effect
    bool vhsDistortionEnabled                 = false; // Phase 25.0 — VHS/Analog Video Distortion
    bool halftoneEnabled                      = false; // Phase 26.0 — Comic Book Halftone Print
    bool pixelationEnabled                    = false; // Phase 27.0 — 8-bit Pixelation / Posterization
    bool asciiArtEnabled                      = false; // Phase 28.0 — ASCII Art Post Process
    bool radialBlurEnabled                    = false; // Phase 30.0 — Screen Space Radial Blur
    bool kaleidoscopeEnabled                  = false; // Phase 31.0 — Screen Space Kaleidoscope / Prism Effect
    bool crosshatchEnabled                    = false; // Phase 32.0 — Screen Space Crosshatch
    bool heatHazeEnabled                      = false; // Phase 33.0 — Screen Space Heat Haze
    bool speedLinesEnabled                    = false; // Phase 34.0 — Screen Space Speed Lines
    bool lensFrostEnabled                     = false; // Phase 35.0 — Screen Space Lens Frost
    bool filmDamageEnabled                    = false; // Phase 36.0 — Screen Space Cinematic Film Damage
    bool hologramEnabled                      = false;  // Phase 37.0 — Screen Space Hologram
    bool colorBlindnessEnabled                = false;  // Phase 38.0 — Color Blindness Simulation Effect
    bool blueprintEnabled                     = false;  // Phase 39.0 — Screen Space Blueprint Effect
    bool ditheringEnabled                     = false;  // Phase 40.0 — Screen Space Dithering Effect
    bool selectiveColorEnabled                = false;  // Phase 41.0 — Screen Space Selective Color
    bool synthwaveEnabled                     = false;  // Phase 42.0 — Screen Space Synthwave / Outrun Grid Effect
    bool fisheyeEnabled                       = false;  // Phase 43.0 — Screen Space Fisheye Lens Distortion
    bool tvStaticEnabled                      = false;  // Phase 44.0 — Screen Space TV Static
    bool tiltShiftEnabled                     = false;  // Phase 45.0 — Screen Space Tilt-Shift Effect
    bool stainedGlassEnabled                  = false;  // Phase 46.0 — Screen Space Stained Glass Effect
    bool matrixRainEnabled                    = false;  // Phase 47.0 — Screen Space Matrix Digital Rain Effect
    bool pointillismEnabled                   = false;  // Phase 48.0 — Screen Space Pointillism Stylization Effect
    bool gameboyEnabled                       = false;  // Phase 49.0 — Screen Space Gameboy Stylization Effect
    bool celShadingEnabled                    = false;  // Phase 50.0 — Screen Space Cel Shading Stylization Effect
    bool watercolorEnabled                    = false;  // Phase 51.0 — Screen Space Watercolor Stylization Effect
    bool popArtEnabled                        = false;  // Phase 52.0 — Screen Space Pop Art Stylization Effect
    bool pencilSketchEnabled                  = false;  // Phase 53.0 — Screen Space Pencil Sketch Stylization Effect
    bool filmBurnEnabled                      = false;  // Phase 54.0 — Screen Space Cinematic Film Burn Effect
    bool swirlEnabled                         = false;  // Phase 55.0 — Screen Space Swirl Distortion Effect
    bool colorInvertEnabled                   = false;  // Phase 56.0 — Screen Space Color Invert Effect
    bool duotoneEnabled                       = false;  // Phase 58.0 — Screen Space Duotone Effect
    bool embossEnabled                        = false;  // Phase 59.0 — Screen Space Emboss Stylization Effect
    bool sobelEnabled                         = false;  // Phase 60.0 — Screen Space Sobel Edge Detection
    bool ortonEnabled                         = false;  // Phase 61.0 — Screen Space Dream / Soft Focus (Orton Effect)
    bool bleachBypassEnabled                  = false;  // Phase 62.0 — Screen Space Bleach Bypass Effect
    bool phosphorMaskEnabled                  = false;  // Phase 63.0 — Screen Space CRT Phosphor Mask Effect
    bool infraredEnabled                      = false;  // Phase 64.0 — Screen Space Infrared (Aerochrome) Effect
    bool technicolorEnabled                   = false;  // Phase 65.0
    bool drunkVisionEnabled                   = false;  // Phase 66.0 — Screen Space Drunk Vision
    bool drosteEnabled                        = false;  // Phase 67.0 — Screen Space Droste Effect
    bool pixelSortEnabled                     = false;  // Phase 68.0 — Screen Space Pixel Sorting Effect
    bool sepiaEnabled                         = false;  // Phase 69.0 — Screen Space Sepia Effect
    bool solarizeEnabled                      = false;  // Phase 70.0 — Screen Space Solarize Effect
    bool underwaterEnabled                    = false;  // Phase 71.0 — Screen Space Underwater Effect
    bool cctvEnabled                          = false;  // Phase 72.0 — Screen Space CCTV / Security Camera Effect
    bool blackHoleEnabled                     = false;  // Phase 73.0 — Screen Space Gravitational Lensing / Black Hole
    // ─── Reserved for future implementation ────────────────────────────────
    // (None today — every advanced feature has been wired through Phase 3.7+.
    // Keeping the section header for future-feature toggles; demo code that
    // sets any future-reserved flag will trigger a single LOG_WARN at Engine
    // construction listing exactly which reserved features were requested.)

    // ─── Quality knobs (scale with tier; freely overrideable) ─────────────
    std::uint32_t shadowMapSize = 2048;
    std::uint32_t bloomMipCount = 5;

    // Preset factories. Each returns a fully-populated struct. Tiers are
    // *combinations of flags*, not opaque magic — you can read each one
    // below to see exactly what's flipped.
    static RenderQuality basic();
    static RenderQuality mobile();
    static RenderQuality standard();
    static RenderQuality high();
    static RenderQuality ultra();
    static RenderQuality fromTier(QualityTier t);

    // Apply the named tier in-place, then return *this. Useful for
    // `RenderQuality::standard().withTier(QualityTier::High)` chains.
    RenderQuality& applyTier(QualityTier t);

    // Parse `argc`/`argv` and flip flags accordingly. Unrecognized args
    // are silently ignored — caller can pre-strip non-render flags. Returns
    // true if at least one render-related arg was consumed (handy for
    // "did the user override anything?" branches in main()).
    bool parseFromArgv(int argc, const char* const* argv);

    // Read a `key = value` config file. `#` introduces a comment. Lines
    // that are blank or all-whitespace are skipped. Returns true if the
    // file was opened and parsed without a hard error; missing/invalid
    // files return false and leave the struct unchanged.
    bool loadFromFile(const char* path);

    // Human-readable boot-banner one-liner. Lists the tier + every feature
    // flag with its current state.
    std::string summary() const;

    // True if any *reserved* (not-yet-implemented) feature is flipped on.
    // The Engine uses this to emit one consolidated LOG_WARN at startup
    // listing exactly which reserved flags were requested.
    bool hasReservedFeatures() const noexcept;

    // Comma-separated list of reserved features that are flipped on.
    // Empty string when none. Used in the consolidated warning.
    std::string reservedFeaturesSummary() const;
};

} // namespace mgfx

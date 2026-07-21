// src/RenderQuality.cpp — preset factories + CLI / config-file parsing.
//
// The implementation is deliberately tiny and self-contained: no streams,
// no regex, no allocations beyond the std::string return values. Anything
// fancier would over-spend the design budget for what is, structurally, a
// "is this string equal to that string?" parser.

#include "mgfx/RenderQuality.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace mgfx {

const char* qualityTierName(QualityTier t) noexcept {
    switch (t) {
        case QualityTier::Basic:    return "basic";
        case QualityTier::Mobile:   return "mobile";
        case QualityTier::Standard: return "standard";
        case QualityTier::High:     return "high";
        case QualityTier::Ultra:    return "ultra";
        case QualityTier::Custom:   return "custom";
    }
    return "unknown";
}

bool parseQualityTier(const char* s, QualityTier& out) noexcept {
    if (!s) return false;
    if (std::strcmp(s, "basic")    == 0) { out = QualityTier::Basic;    return true; }
    if (std::strcmp(s, "mobile")   == 0) { out = QualityTier::Mobile;   return true; }
    if (std::strcmp(s, "android")  == 0) { out = QualityTier::Mobile;   return true; }
    if (std::strcmp(s, "standard") == 0) { out = QualityTier::Standard; return true; }
    if (std::strcmp(s, "high")     == 0) { out = QualityTier::High;     return true; }
    if (std::strcmp(s, "ultra")    == 0) { out = QualityTier::Ultra;    return true; }
    if (std::strcmp(s, "custom")   == 0) { out = QualityTier::Custom;   return true; }
    return false;
}

const char* aoModeName(AmbientOcclusionMode m) noexcept {
    switch (m) {
        case AmbientOcclusionMode::Depth: return "depth";
        case AmbientOcclusionMode::GTAO:  return "gtao";
    }
    return "unknown";
}

bool parseAoMode(const char* s, AmbientOcclusionMode& out) noexcept {
    if (!s) return false;
    if (std::strcmp(s, "depth") == 0 || std::strcmp(s, "ssao") == 0) {
        out = AmbientOcclusionMode::Depth; return true;
    }
    if (std::strcmp(s, "gtao") == 0 || std::strcmp(s, "hbao") == 0) {
        // hbao alias accepted for muscle-memory; the kernel is GTAO-family.
        out = AmbientOcclusionMode::GTAO;  return true;
    }
    return false;
}

const char* shadowFilterModeName(ShadowFilterMode m) noexcept {
    switch (m) {
        case ShadowFilterMode::Hard1Tap: return "hard";
        case ShadowFilterMode::PCF9:     return "pcf9";
        case ShadowFilterMode::PCF13:    return "pcf13";
        case ShadowFilterMode::PCF21:    return "pcf21";
        case ShadowFilterMode::PCSS:     return "pcss";
    }
    return "unknown";
}

bool parseShadowFilterMode(const char* s, ShadowFilterMode& out) noexcept {
    if (!s) return false;
    // Accept compact aliases first, then the canonical names.
    if (std::strcmp(s, "hard") == 0 || std::strcmp(s, "1tap") == 0) {
        out = ShadowFilterMode::Hard1Tap; return true;
    }
    if (std::strcmp(s, "pcf9")  == 0 || std::strcmp(s, "9")  == 0) {
        out = ShadowFilterMode::PCF9;  return true;
    }
    if (std::strcmp(s, "pcf13") == 0 || std::strcmp(s, "13") == 0) {
        out = ShadowFilterMode::PCF13; return true;
    }
    if (std::strcmp(s, "pcf21") == 0 || std::strcmp(s, "21") == 0) {
        out = ShadowFilterMode::PCF21; return true;
    }
    if (std::strcmp(s, "pcss") == 0) { out = ShadowFilterMode::PCSS; return true; }
    return false;
}

// ── Preset factories ────────────────────────────────────────────────────────

RenderQuality RenderQuality::basic() {
    RenderQuality q;
    q.tier                          = QualityTier::Basic;
    q.shadowsEnabled                = false;
    q.shadowAtlasEnabled            = false;
    q.bloomEnabled                  = false;
    q.translucentEnabled            = false;
    q.tonemapEnabled                = true;   // tonemap is cheap and ALWAYS desirable
    q.atmosphereIBLEnabled          = true;   // analytical sky is essentially free
    q.textOverlayEnabled            = true;   // text overlay is cheap; HUD always works
    q.ambientOcclusionEnabled       = false;
    q.screenSpaceReflectionsEnabled = false;
    q.volumetricLightingEnabled     = false;
    q.refractionEnabled             = false;
    q.antialiasingFXAA              = false;
    q.antialiasingTAA               = false;
    q.shadowMapSize                 = 1024;   // smaller — basic doesn't draw it
    q.bloomMipCount                 = 4;      // unused unless bloom flipped on
    q.shadowFilterMode              = ShadowFilterMode::Hard1Tap;
                                                // shadows are off; mode irrelevant.
    return q;
}

RenderQuality RenderQuality::mobile() {
    RenderQuality q                  = basic();
    q.tier                           = QualityTier::Mobile;
    q.shadowsEnabled                 = true;
    q.shadowAtlasEnabled             = false;
    q.bloomEnabled                   = false;
    q.translucentEnabled             = false;
    q.tonemapEnabled                 = true;
    q.textOverlayEnabled             = true;
    q.antialiasingFXAA               = true;
    q.antialiasingTAA                = false;
    q.shadowMapSize                  = 1024;
    q.bloomMipCount                  = 4;
    q.shadowFilterMode               = ShadowFilterMode::PCF9;
    return q;
}

RenderQuality RenderQuality::standard() {
    RenderQuality q;
    q.tier                          = QualityTier::Standard;
    q.shadowsEnabled                = true;
    q.shadowAtlasEnabled            = true;
    q.bloomEnabled                  = true;
    q.translucentEnabled            = true;
    q.tonemapEnabled                = true;
    q.atmosphereIBLEnabled          = true;
    q.textOverlayEnabled            = true;
    q.shadowMapSize                 = 2048;
    q.bloomMipCount                 = 5;
    return q;
}

RenderQuality RenderQuality::high() {
    RenderQuality q                  = standard();
    q.tier                           = QualityTier::High;
    q.shadowMapSize                  = 4096;
    q.bloomMipCount                  = 6;
    q.envIBLEnabled                  = true;   // real prefiltered cubes
    q.shadowFilterMode               = ShadowFilterMode::PCF13;
    return q;
}

RenderQuality RenderQuality::ultra() {
    RenderQuality q                          = high();
    q.tier                                   = QualityTier::Ultra;
    // Ultra preflips the *reserved* toggles. The engine will warn-once
    // that they are not yet wired; demo code that wants to "request the
    // future" picks Ultra.
    q.ambientOcclusionEnabled                = true;
    q.ambientOcclusionMode                   = AmbientOcclusionMode::GTAO;
    q.screenSpaceReflectionsEnabled          = true;
    q.refractionEnabled                      = true;
    q.vignetteEnabled                        = true;
    q.antialiasingFXAA                       = false;  // TAA generally replaces FXAA at Ultra
    q.antialiasingTAA                        = true;   // Phase 8 TAA
    q.chromaticAberrationEnabled             = true;
    q.filmGrainEnabled                       = true;
    q.lensFlaresEnabled                      = true;
    q.depthOfFieldEnabled                    = true;
    q.godRaysEnabled                         = true;
    q.volumetricLightingEnabled              = true;
    q.volumetricCloudsEnabled                = true;
    q.motionBlurEnabled                      = false;  // disabled by user preference (disliked look)
    q.shadowFilterMode                       = ShadowFilterMode::PCSS;
                                                       // contact-hardening; Phase 3.8
    q.screenSpaceGlobalIlluminationEnabled   = true;   // Phase 13.0 SSGI
    q.scannerVisionEnabled                   = true;   // Phase 14.0 Scanner Vision
    q.contactShadowsEnabled                  = true;   // Phase 16.0 SSCS
    q.clusteredVolumetricFogEnabled          = true;   // Phase 81 froxel volumetric fog
    q.cinematicHalationEnabled               = true;   // Phase 17.0 Halation
    q.colorGradingEnabled                    = true;   // Phase 18.0 ASC CDL
    q.sharpeningEnabled                      = true;   // Phase 19.0 CAS Sharpening
    q.lensDropletsEnabled                    = true;   // Phase 20.0 Lens Droplets
    q.causticsEnabled                        = true;   // Phase 22.0 Caustics
    q.thermalVisionEnabled                   = false;  // Disabled by default in Ultra; stylized effect
    q.digitalGlitchEnabled                   = false;  // Disabled by default in Ultra; stylized effect
    q.vhsDistortionEnabled                   = false;  // Disabled by default in Ultra; stylized effect
    q.halftoneEnabled                        = false;  // Disabled by default in Ultra; stylized effect
    q.pixelationEnabled                      = false;  // Disabled by default in Ultra; stylized effect
    q.asciiArtEnabled                        = false;  // Disabled by default in Ultra; stylized effect
    q.radialBlurEnabled                      = false;  // Disabled by default in Ultra; stylized effect
    q.kaleidoscopeEnabled                    = false;  // Disabled by default in Ultra; stylized effect
    q.crosshatchEnabled                      = false;  // Disabled by default in Ultra; stylized effect
    q.heatHazeEnabled                        = false;  // Disabled by default in Ultra; stylized effect
    q.speedLinesEnabled                      = false;  // Disabled by default in Ultra; stylized effect
    q.lensFrostEnabled                       = false;  // Disabled by default in Ultra; stylized effect
    q.filmDamageEnabled                      = false;  // Disabled by default in Ultra; stylized effect
    q.blueprintEnabled                       = false;  // Disabled by default in Ultra; stylized effect
    q.ditheringEnabled                       = false;  // Disabled by default in Ultra; stylized effect
    q.selectiveColorEnabled                  = false;  // Disabled by default
    q.synthwaveEnabled                       = false;  // Disabled by default
    q.tiltShiftEnabled                       = false;  // Disabled by default
    q.stainedGlassEnabled                    = false;  // Disabled by default
    q.matrixRainEnabled                      = false;  // Disabled by default
    q.pointillismEnabled                     = false;  // Disabled by default
    q.gameboyEnabled                         = false;  // Disabled by default
    q.celShadingEnabled                      = false;  // Disabled by default
    q.watercolorEnabled                      = false;  // Disabled by default
    q.pencilSketchEnabled                    = false;  // Disabled by default
    q.filmBurnEnabled                        = false;  // Disabled by default
    q.swirlEnabled                           = false;  // Disabled by default
    q.colorInvertEnabled                     = false;  // Disabled by default
    q.duotoneEnabled                         = false;  // Disabled by default
    q.embossEnabled                          = false;  // Disabled by default
    q.sobelEnabled                           = false;  // Disabled by default
    q.ortonEnabled                           = false;  // Disabled by default
    q.bleachBypassEnabled                    = false;  // Disabled by default
    q.phosphorMaskEnabled                    = false;  // Disabled by default
    q.infraredEnabled                        = false;  // Disabled by default
    q.technicolorEnabled                     = false;  // Disabled by default
    q.drunkVisionEnabled                     = false;  // Disabled by default
    q.drosteEnabled                          = false;  // Disabled by default
    q.pixelSortEnabled                       = false;  // Disabled by default
    q.sepiaEnabled                           = false;  // Disabled by default
    q.solarizeEnabled                        = false;  // Disabled by default
    q.underwaterEnabled                      = false;  // Disabled by default
    q.cctvEnabled                            = false;  // Disabled by default
    q.blackHoleEnabled                       = false;  // Disabled by default
    return q;
}

RenderQuality RenderQuality::fromTier(QualityTier t) {
    switch (t) {
        case QualityTier::Basic:    return basic();
        case QualityTier::Mobile:   return mobile();
        case QualityTier::Standard: return standard();
        case QualityTier::High:     return high();
        case QualityTier::Ultra:    return ultra();
        case QualityTier::Custom:   return RenderQuality{};   // defaults match Standard, tier=Custom below
    }
    return RenderQuality{};
}

RenderQuality& RenderQuality::applyTier(QualityTier t) {
    if (t == QualityTier::Custom) {
        tier = QualityTier::Custom;
        return *this;
    }
    *this = fromTier(t);
    return *this;
}

// ── Argument-style parsing ─────────────────────────────────────────────────

namespace {

// trim leading/trailing whitespace from a string_view in-place
std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))  s.remove_suffix(1);
    return s;
}

bool parseBoolToken(std::string_view v, bool& out) {
    auto t = trim(v);
    std::string lower(t);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                    [](unsigned char c){ return std::tolower(c); });
    if (lower == "1" || lower == "true"  || lower == "on"  || lower == "yes") { out = true;  return true; }
    if (lower == "0" || lower == "false" || lower == "off" || lower == "no")  { out = false; return true; }
    return false;
}

// Apply a single canonical key/value flip. `key` is the dash-stripped
// canonical name (e.g. "shadows", "no-bloom", "shadow-map-size"). Returns
// true if at least one render flag was changed.
bool applyOne(RenderQuality& q, std::string_view key, std::string_view val) {
    auto eq = [&](const char* k){ return key == k; };

    // Tier preset
    if (eq("quality")) {
        QualityTier t;
        std::string vs(trim(val));
        if (parseQualityTier(vs.c_str(), t)) {
            q.applyTier(t);
            return true;
        }
        return false;
    }

    // Phase 3.7 — switchable AO kernel. `--ao-mode=depth|gtao` (also
    // accepts `ssao` / `hbao` aliases). Setting the mode does *not*
    // toggle `ambientOcclusionEnabled` — the user is selecting the
    // kernel; whether AO actually runs is still a separate flag (so
    // `--ao-mode=gtao --no-ao` is valid and means "if AO ever flips on,
    // use GTAO"). Tier-snap is preserved when the picked mode matches
    // the preset's default; otherwise the struct lifts to Custom.
    if (key == "ao-mode") {
        AmbientOcclusionMode m;
        std::string vs(trim(val));
        if (!parseAoMode(vs.c_str(), m)) return false;
        q.ambientOcclusionMode = m;
        if (q.tier != QualityTier::Custom) {
            const RenderQuality preset = RenderQuality::fromTier(q.tier);
            if (preset.ambientOcclusionMode != m) q.tier = QualityTier::Custom;
        }
        return true;
    }

    // Phase 3.7+ — shadow PCF kernel select. Same Custom-lift rule as
    // `ao-mode`: lifts to Custom only when the picked mode differs from
    // the active preset's default. `--shadow-filter=pcf21` on Standard
    // lifts to Custom; `--shadow-filter=pcf21` on Ultra (where pcf21 is
    // already the default) keeps the tier intact.
    if (key == "shadow-filter") {
        ShadowFilterMode m;
        std::string vs(trim(val));
        if (!parseShadowFilterMode(vs.c_str(), m)) return false;
        q.shadowFilterMode = m;
        if (q.tier != QualityTier::Custom) {
            const RenderQuality preset = RenderQuality::fromTier(q.tier);
            if (preset.shadowFilterMode != m) q.tier = QualityTier::Custom;
        }
        return true;
    }

    // Numeric keys come *before* bool parsing — "--shadow-map-size=8192"
    // would otherwise be rejected by parseBoolToken("8192") and never
    // reach the numeric branch.
    if (key == "shadow-map-size") {
        if (val.empty()) return false;
        std::string vs(trim(val));
        char* end = nullptr;
        unsigned long n = std::strtoul(vs.c_str(), &end, 10);
        if (end == vs.c_str() || n == 0 || n > 16384) return false;
        q.shadowMapSize = static_cast<std::uint32_t>(n);
        if (q.tier != QualityTier::Custom) q.tier = QualityTier::Custom;
        return true;
    }
    if (key == "bloom-mip-count") {
        if (val.empty()) return false;
        std::string vs(trim(val));
        char* end = nullptr;
        unsigned long n = std::strtoul(vs.c_str(), &end, 10);
        if (end == vs.c_str() || n == 0 || n > 16) return false;
        q.bloomMipCount = static_cast<std::uint32_t>(n);
        if (q.tier != QualityTier::Custom) q.tier = QualityTier::Custom;
        return true;
    }

    // Pure on/off keys — value optional (no value = on for plain `--shadows`,
    // off for `--no-shadows` thanks to the canonicalization in the caller).
    auto setBool = [&](bool RenderQuality::* field, bool on) {
        q.*field = on;
        if (q.tier != QualityTier::Custom) {
            const RenderQuality preset = RenderQuality::fromTier(q.tier);
            if (preset.*field != on) q.tier = QualityTier::Custom;
        }
    };

    bool prefixedNo = (key.substr(0, 3) == "no-");
    std::string_view feat = prefixedNo ? key.substr(3) : key;

    bool desired = !prefixedNo;       // "--shadows" → true; "--no-shadows" → false
    if (!val.empty()) {                // explicit "key=value" overrides
        bool parsed;
        if (!parseBoolToken(val, parsed)) return false;
        desired = prefixedNo ? !parsed : parsed;   // "--no-foo=true" reads weird; collapse
    }

    if (feat == "shadows")              { setBool(&RenderQuality::shadowsEnabled,                desired); return true; }
    if (feat == "shadow-atlas")         { setBool(&RenderQuality::shadowAtlasEnabled,            desired); return true; }
    if (feat == "bloom")                { setBool(&RenderQuality::bloomEnabled,                  desired); return true; }
    if (feat == "translucent")          { setBool(&RenderQuality::translucentEnabled,            desired); return true; }
    if (feat == "tonemap")              { setBool(&RenderQuality::tonemapEnabled,                desired); return true; }
    if (feat == "atmosphere-ibl")       { setBool(&RenderQuality::atmosphereIBLEnabled,          desired); return true; }
    if (feat == "env-ibl")              { setBool(&RenderQuality::envIBLEnabled,                 desired); return true; }
    if (feat == "text-overlay")         { setBool(&RenderQuality::textOverlayEnabled,            desired); return true; }
    if (feat == "ao")                   { setBool(&RenderQuality::ambientOcclusionEnabled,       desired); return true; }
    if (feat == "ssr")                  { setBool(&RenderQuality::screenSpaceReflectionsEnabled, desired); return true; }
    if (feat == "volumetric")           { setBool(&RenderQuality::volumetricLightingEnabled,     desired); return true; }
    if (feat == "vignette")             { setBool(&RenderQuality::vignetteEnabled,               desired); return true; }
    if (feat == "fxaa")                 { setBool(&RenderQuality::antialiasingFXAA,              desired); return true; }
    if (feat == "taa")                  { setBool(&RenderQuality::antialiasingTAA,               desired); return true; }
    if (feat == "chromatic-aberration") { setBool(&RenderQuality::chromaticAberrationEnabled,    desired); return true; }
    if (feat == "refraction")           { setBool(&RenderQuality::refractionEnabled,             desired); return true; }
    if (feat == "film-grain") { setBool(&RenderQuality::filmGrainEnabled,              desired); return true; }
    if (feat == "lens-flares") { setBool(&RenderQuality::lensFlaresEnabled,             desired); return true; }
    if (feat == "dof" || feat == "depth-of-field") { setBool(&RenderQuality::depthOfFieldEnabled, desired); return true; }
    if (feat == "god-rays") { setBool(&RenderQuality::godRaysEnabled, desired); return true; }
    if (feat == "volumetric-clouds" || feat == "clouds") { setBool(&RenderQuality::volumetricCloudsEnabled, desired); return true; }
    if (feat == "stylized-outlines" || feat == "outlines") { setBool(&RenderQuality::stylizedOutlinesEnabled, desired); return true; }
    if (feat == "retro-crt" || feat == "crt") { setBool(&RenderQuality::retroCrtEnabled, desired); return true; }
    if (feat == "motion-blur" || feat == "mblur") { setBool(&RenderQuality::motionBlurEnabled, desired); return true; }
    if (feat == "kuwahara" || feat == "painterly") { setBool(&RenderQuality::kuwaharaFilterEnabled, desired); return true; }
    if (feat == "night-vision" || feat == "nvg") { setBool(&RenderQuality::nightVisionEnabled, desired); return true; }
    if (feat == "ssgi") { setBool(&RenderQuality::screenSpaceGlobalIlluminationEnabled, desired); return true; }
    if (feat == "scanner-vision" || feat == "scanner") { setBool(&RenderQuality::scannerVisionEnabled, desired); return true; }
    if (feat == "contact-shadows" || feat == "sscs") { setBool(&RenderQuality::contactShadowsEnabled, desired); return true; }
    if (feat == "volumetric-fog" || feat == "froxel-fog") { setBool(&RenderQuality::clusteredVolumetricFogEnabled, desired); return true; }
    if (feat == "halation" || feat == "cinematic-halation") { setBool(&RenderQuality::cinematicHalationEnabled, desired); return true; }
    if (feat == "color-grading" || feat == "cdl") { setBool(&RenderQuality::colorGradingEnabled, desired); return true; }
    if (feat == "sharpening" || feat == "cas") { setBool(&RenderQuality::sharpeningEnabled, desired); return true; }
    if (feat == "lens-droplets" || feat == "raindrops") { setBool(&RenderQuality::lensDropletsEnabled, desired); return true; }
    if (feat == "caustics") { setBool(&RenderQuality::causticsEnabled, desired); return true; }
    if (feat == "thermal-vision") { setBool(&RenderQuality::thermalVisionEnabled, desired); return true; }
    if (feat == "digital-glitch" || feat == "glitch") { setBool(&RenderQuality::digitalGlitchEnabled, desired); return true; }
    if (feat == "vhs-distortion" || feat == "vhs") { setBool(&RenderQuality::vhsDistortionEnabled, desired); return true; }
    if (feat == "halftone" || feat == "comic-book") { setBool(&RenderQuality::halftoneEnabled, desired); return true; }
    if (feat == "pixelation") { setBool(&RenderQuality::pixelationEnabled, desired); return true; }
    if (feat == "ascii-art" || feat == "ascii") { setBool(&RenderQuality::asciiArtEnabled, desired); return true; }
    if (feat == "radial-blur") { setBool(&RenderQuality::radialBlurEnabled, desired); return true; }
    if (feat == "kaleidoscope") { setBool(&RenderQuality::kaleidoscopeEnabled, desired); return true; }
    if (feat == "crosshatch") { setBool(&RenderQuality::crosshatchEnabled, desired); return true; }
    if (feat == "heat-haze") { setBool(&RenderQuality::heatHazeEnabled, desired); return true; }
    if (feat == "speed-lines" || feat == "anime-lines") { setBool(&RenderQuality::speedLinesEnabled, desired); return true; }
    if (feat == "lens-frost" || feat == "frost") { setBool(&RenderQuality::lensFrostEnabled, desired); return true; }
    if (feat == "film-damage" || feat == "damage") { setBool(&RenderQuality::filmDamageEnabled, desired); return true; }
    if (feat == "hologram") { setBool(&RenderQuality::hologramEnabled, desired); return true; }
    if (feat == "color-blindness" || feat == "colorblind") { setBool(&RenderQuality::colorBlindnessEnabled, desired); return true; }
    if (feat == "blueprint" || feat == "blueprint-effect") { setBool(&RenderQuality::blueprintEnabled, desired); return true; }
    if (feat == "dithering" || feat == "dither") { setBool(&RenderQuality::ditheringEnabled, desired); return true; }
    if (feat == "selective-color" || feat == "sincity") { setBool(&RenderQuality::selectiveColorEnabled, desired); return true; }
    if (feat == "synthwave" || feat == "outrun") { setBool(&RenderQuality::synthwaveEnabled, desired); return true; }
    if (feat == "fisheye" || feat == "barrel-distortion") { setBool(&RenderQuality::fisheyeEnabled, desired); return true; }
    if (feat == "tv-static" || feat == "static") { setBool(&RenderQuality::tvStaticEnabled, desired); return true; }
    if (feat == "tilt-shift" || feat == "tiltshift") { setBool(&RenderQuality::tiltShiftEnabled, desired); return true; }
    if (feat == "stained-glass" || feat == "stainedglass") { setBool(&RenderQuality::stainedGlassEnabled, desired); return true; }
    if (feat == "matrix-rain" || feat == "matrixrain") { setBool(&RenderQuality::matrixRainEnabled, desired); return true; }
    if (feat == "pointillism") { setBool(&RenderQuality::pointillismEnabled, desired); return true; }
    if (feat == "gameboy") { setBool(&RenderQuality::gameboyEnabled, desired); return true; }
    if (feat == "cel-shading" || feat == "celshading") { setBool(&RenderQuality::celShadingEnabled, desired); return true; }
    if (feat == "pop-art" || feat == "popart") { setBool(&RenderQuality::popArtEnabled, desired); return true; }
    if (feat == "pencil-sketch" || feat == "pencilsketch") { setBool(&RenderQuality::pencilSketchEnabled, desired); return true; }
    if (feat == "film-burn" || feat == "filmburn") { setBool(&RenderQuality::filmBurnEnabled, desired); return true; }
    if (feat == "swirl" || feat == "swirl-distortion") { setBool(&RenderQuality::swirlEnabled, desired); return true; }
    if (feat == "color-invert" || feat == "negative") { setBool(&RenderQuality::colorInvertEnabled, desired); return true; }
    if (feat == "duotone") { setBool(&RenderQuality::duotoneEnabled, desired); return true; }
    if (feat == "emboss") { setBool(&RenderQuality::embossEnabled, desired); return true; }
    if (feat == "sobel") { setBool(&RenderQuality::sobelEnabled, desired); return true; }
    if (feat == "orton") { setBool(&RenderQuality::ortonEnabled, desired); return true; }
    if (feat == "bleach-bypass" || feat == "bleachbypass") { setBool(&RenderQuality::bleachBypassEnabled, desired); return true; }
    if (feat == "phosphor-mask" || feat == "phosphormask") { setBool(&RenderQuality::phosphorMaskEnabled, desired); return true; }
    if (feat == "infrared" || feat == "aerochrome") { setBool(&RenderQuality::infraredEnabled, desired); return true; }
    if (feat == "technicolor" || feat == "3strip") { setBool(&RenderQuality::technicolorEnabled, desired); return true; }
    if (feat == "drunk-vision" || feat == "drunkvision") { setBool(&RenderQuality::drunkVisionEnabled, desired); return true; }
    if (feat == "droste") { setBool(&RenderQuality::drosteEnabled, desired); return true; }
    if (feat == "pixel-sort") { setBool(&RenderQuality::pixelSortEnabled, desired); return true; }
    if (feat == "pixel-sorting") { setBool(&RenderQuality::pixelSortEnabled, desired); return true; }
    if (feat == "sepia") { setBool(&RenderQuality::sepiaEnabled, desired); return true; }
    if (feat == "solarize") { setBool(&RenderQuality::solarizeEnabled, desired); return true; }
    if (feat == "underwater") { setBool(&RenderQuality::underwaterEnabled, desired); return true; }
    if (feat == "cctv") { setBool(&RenderQuality::cctvEnabled, desired); return true; }
    if (feat == "black-hole") { setBool(&RenderQuality::blackHoleEnabled, desired); return true; }
    if (feat == "vignette") { setBool(&RenderQuality::vignetteEnabled, desired); return true; }

    return false;
}

} // namespace

bool RenderQuality::parseFromArgv(int argc, const char* const* argv) {
    bool consumed = false;
    // Pass 1 — `--config=path` is processed *before* per-flag args so
    // explicit CLI flags always win over file values. Multiple --config
    // arguments load in left-to-right order; the last file's values win
    // for keys it sets, then CLI args override on top.
    for (int i = 1; i < argc; ++i) {
        std::string_view a(argv[i] ? argv[i] : "");
        if (a.size() < 10 || a.substr(0, 9) != "--config=") continue;
        std::string path(a.substr(9));
        if (!path.empty() && loadFromFile(path.c_str())) consumed = true;
    }
    // Pass 2 — per-flag args (CLI wins last).
    for (int i = 1; i < argc; ++i) {
        std::string_view a(argv[i] ? argv[i] : "");
        if (a.size() < 3 || a[0] != '-' || a[1] != '-') continue;
        a.remove_prefix(2);                    // strip "--"
        auto eqPos = a.find('=');
        std::string_view key = (eqPos == std::string_view::npos) ? a : a.substr(0, eqPos);
        std::string_view val = (eqPos == std::string_view::npos) ? std::string_view{} : a.substr(eqPos + 1);
        if (key == "config") continue;          // already handled in pass 1
        if (applyOne(*this, key, val)) consumed = true;
    }
    return consumed;
}

bool RenderQuality::loadFromFile(const char* path) {
    if (!path) return false;
    std::ifstream in(path);
    if (!in.is_open()) return false;

    std::string line;
    while (std::getline(in, line)) {
        // strip comment
        auto hashPos = line.find('#');
        if (hashPos != std::string::npos) line.resize(hashPos);
        std::string_view sv = trim(line);
        if (sv.empty()) continue;

        auto eqPos = sv.find('=');
        if (eqPos == std::string::npos) {
            // bare key = on
            applyOne(*this, trim(sv), {});
        } else {
            applyOne(*this, trim(sv.substr(0, eqPos)), trim(sv.substr(eqPos + 1)));
        }
    }
    return true;
}

std::string RenderQuality::summary() const {
    std::ostringstream s;
    s << "RenderQuality{tier=" << qualityTierName(tier)
      << ", shadows="     << (shadowsEnabled       ? "on" : "off")
      << ", atlas="       << (shadowAtlasEnabled   ? "on" : "off")
      << ", bloom="       << (bloomEnabled         ? "on" : "off")
      << ", translucent=" << (translucentEnabled   ? "on" : "off")
      << ", tonemap="     << (tonemapEnabled       ? "on" : "off")
      << ", atmoIBL="     << (atmosphereIBLEnabled ? "on" : "off")
      << ", envIBL="      << (envIBLEnabled        ? "on" : "off")
      << ", text="        << (textOverlayEnabled   ? "on" : "off")
      << ", ao="          << (ambientOcclusionEnabled       ? "on" : "off")
      << ", aoMode="      << aoModeName(ambientOcclusionMode)
      << ", shadowFilter=" << shadowFilterModeName(shadowFilterMode)
      << ", ssr="         << (screenSpaceReflectionsEnabled ? "on" : "off")
      << ", vol="         << (volumetricLightingEnabled     ? "on" : "off")
      << ", vignette="    << (vignetteEnabled               ? "on" : "off")
      << ", fxaa="        << (antialiasingFXAA              ? "on" : "off")
      << ", taa="         << (antialiasingTAA               ? "on" : "off")
      << ", chroma="      << (chromaticAberrationEnabled    ? "on" : "off")
      << ", grain="       << (filmGrainEnabled              ? "on" : "off")
      << ", flares="      << (lensFlaresEnabled             ? "on" : "off")
      << ", dof="         << (depthOfFieldEnabled           ? "on" : "off")
      << ", godRays="     << (godRaysEnabled                ? "on" : "off")
      << ", clouds="      << (volumetricCloudsEnabled       ? "on" : "off")
      << ", outlines="    << (stylizedOutlinesEnabled       ? "on" : "off")
      << ", retroCrt="    << (retroCrtEnabled               ? "on" : "off")
      << ", mblur="       << (motionBlurEnabled             ? "on" : "off")
      << ", kuwahara="    << (kuwaharaFilterEnabled         ? "on" : "off")
      << ", nvg="         << (nightVisionEnabled            ? "on" : "off")
      << ", ssgi="        << (screenSpaceGlobalIlluminationEnabled ? "on" : "off")
      << ", scanner="     << (scannerVisionEnabled          ? "on" : "off")
      << ", sscs="        << (contactShadowsEnabled         ? "on" : "off")
      << ", clusterFog="  << (clusteredVolumetricFogEnabled ? "on" : "off")
      << ", halation="    << (cinematicHalationEnabled      ? "on" : "off")
      << ", cdl="         << (colorGradingEnabled           ? "on" : "off")
      << ", sharpen="     << (sharpeningEnabled             ? "on" : "off")
      << ", droplets="    << (lensDropletsEnabled           ? "on" : "off")
      << ", caustics="    << (causticsEnabled               ? "on" : "off")
      << ", thermal="     << (thermalVisionEnabled          ? "on" : "off")
      << ", glitch="      << (digitalGlitchEnabled          ? "on" : "off")
      << ", vhs="         << (vhsDistortionEnabled          ? "on" : "off")
      << ", halftone="    << (halftoneEnabled               ? "on" : "off")
      << ", pixelation="  << (pixelationEnabled             ? "on" : "off")
      << ", ascii="       << (asciiArtEnabled               ? "on" : "off")
      << ", radialBlur="  << (radialBlurEnabled             ? "on" : "off")
      << ", kaleidoscope="<< (kaleidoscopeEnabled           ? "on" : "off")
      << ", speedLines="  << (speedLinesEnabled             ? "on" : "off")
      << ", lensFrost="   << (lensFrostEnabled              ? "on" : "off")
      << ", filmDamage="  << (filmDamageEnabled             ? "on" : "off")
      << ", hologram="    << (hologramEnabled               ? "on" : "off")
      << ", colorBlind="  << (colorBlindnessEnabled         ? "on" : "off")
      << ", blueprint="   << (blueprintEnabled              ? "on" : "off")
      << ", dithering="   << (ditheringEnabled              ? "on" : "off")
      << ", selective_color="<< (selectiveColorEnabled         ? "on" : "off")
      << ", synthwave="   << (synthwaveEnabled              ? "on" : "off")
      << ", fisheye="     << (fisheyeEnabled                ? "on" : "off")
      << ", tvStatic="    << (tvStaticEnabled               ? "on" : "off")
      << ", tiltShift="   << (tiltShiftEnabled              ? "on" : "off")
      << ", stainedGlass="<< (stainedGlassEnabled           ? "on" : "off")
      << ", matrixRain="  << (matrixRainEnabled             ? "on" : "off")
      << ", pointillism=" << (pointillismEnabled            ? "on" : "off")
      << ", gameboy="     << (gameboyEnabled                ? "on" : "off")
      << ", cel-shading=" << (celShadingEnabled             ? "on" : "off")
      << ", popArt="<< (popArtEnabled                 ? "on" : "off")
      << ", pencilSketch="<< (pencilSketchEnabled           ? "on" : "off")
      << ", filmBurn="<< (filmBurnEnabled                   ? "on" : "off")
      << ", swirl="<< (swirlEnabled                         ? "on" : "off")
      << ", colorInvert=" << (colorInvertEnabled        ? "on" : "off")
      << ", duotone="     << (duotoneEnabled            ? "on" : "off")
      << ", emboss="      << (embossEnabled             ? "on" : "off")
      << ", sobel="       << (sobelEnabled              ? "on" : "off")
      << ", orton="       << (ortonEnabled              ? "on" : "off")
      << ", bleachBypass="<< (bleachBypassEnabled       ? "on" : "off")
      << ", phosphorMask="<< (phosphorMaskEnabled       ? "on" : "off")
      << ", infrared="    << (infraredEnabled           ? "on" : "off")
      << ", technicolor=" << (technicolorEnabled        ? "on" : "off")
      << ", drunkVision=" << (drunkVisionEnabled        ? "on" : "off")
      << ", droste="      << (drosteEnabled             ? "on" : "off")
      << ", pixelSort="   << (pixelSortEnabled          ? "on" : "off")
      << ", sepia="       << (sepiaEnabled              ? "on" : "off")
      << ", solarize="    << (solarizeEnabled           ? "on" : "off")
      << ", underwater="  << (underwaterEnabled         ? "on" : "off")
      << ", cctv="        << (cctvEnabled               ? "on" : "off")
      << ", black-hole="  << (blackHoleEnabled          ? "on" : "off")
      << ", shadowMap="   << shadowMapSize
      << ", bloomMips="   << bloomMipCount
      << "}";
    return s.str();
}

bool RenderQuality::hasReservedFeatures() const noexcept {
    // Phase 3.7+ closed §7.4: refraction is now real (post-opaque
    // vkCmdCopyImage + mesh.frag screen-space refraction sample). Every
    // §7-roadmap feature that was reserved is now wired — this function
    // returns false unconditionally today. Future advanced toggles plug
    // in here when added.
    return false;
}

std::string RenderQuality::reservedFeaturesSummary() const {
    // No reserved features as of Phase 3.7+. See `hasReservedFeatures()`.
    return {};
}

} // namespace mgfx

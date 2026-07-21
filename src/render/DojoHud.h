#pragma once

// Screen-space HUD layout for the desktop preview.
//
// Pure presentation math: reads gameplay state, emits fixed-capacity text
// lines (pixel anchor + size + color) that DojoApp replays through
// mgfx::Drawable::drawText. No mgfx/Vulkan dependencies, so tests can
// validate the layout headless. The font atlas bakes ASCII 32..126 only,
// so the HUD "symbols" are glyph-built: bars like [########--], markers
// like <HP> and <EN>.

#include <algorithm>
#include <cstdio>
#include <cstring>

#include <glm/glm.hpp>

#include "gameplay/GameSystem.h"
#include "tracking/TrackingFrame.h"

namespace mdojo {

struct HudLine {
    char      text[64] = {};
    glm::vec2 anchorPx{0.0f};
    float     pxSize = 24.0f;
    glm::vec4 color{1.0f};
};

struct HudLayout {
    // 8 lines covers every per-mode HudModel line at once (hp, energy, score,
    // combo, levelLabel, stats, critical, movementPrompt); +3 headroom keeps
    // app-owned training-focus, achievement, and tracking-truth overlays
    // independent of a mode's read model, even when every base line is live.
    static constexpr std::size_t kMaxLines = 11;
    HudLine     lines[kMaxLines];
    std::size_t count = 0;

    HudLine* add() { return count < kMaxLines ? &lines[count++] : nullptr; }
};

namespace hud {

constexpr int   kBarSlots   = 10;
constexpr float kMarginPx   = 28.0f;
constexpr float kTextPx     = 30.0f;
constexpr float kScorePx    = 40.0f;
constexpr float kComboPx    = 34.0f;
constexpr float kLineGapPx  = 40.0f;
// DejaVu Sans Mono: 0.602 em advance × ~1.17 em per stb pixel-height →
// ~0.70 of the pixel size per glyph; good enough to right-align / centre
// fixed-format strings without real font metrics.
constexpr float kGlyphAspect = 0.70f;

constexpr glm::vec4 kHpColor{0.95f, 0.25f, 0.20f, 1.0f};
constexpr glm::vec4 kEnergyColor{0.25f, 0.65f, 1.0f, 1.0f};
constexpr glm::vec4 kEnergyEmptyColor{0.55f, 0.55f, 0.60f, 1.0f};
constexpr glm::vec4 kScoreColor{1.0f, 0.85f, 0.30f, 1.0f};
constexpr glm::vec4 kComboColor{1.0f, 0.55f, 0.15f, 1.0f};
constexpr glm::vec4 kStatsColor{0.75f, 0.78f, 0.85f, 0.9f};
constexpr glm::vec4 kCriticalColor{1.0f, 0.15f, 0.10f, 1.0f};
constexpr glm::vec4 kMovementColor{0.55f, 0.90f, 0.65f, 0.85f};
// Distinct from kScoreColor (gold) so a fresh unlock reads as its own event,
// not just a louder score line.
constexpr glm::vec4 kAchievementColor{0.55f, 1.0f, 0.55f, 1.0f};
constexpr glm::vec4 kFocusColor{0.65f, 0.80f, 1.0f, 0.92f};
constexpr glm::vec4 kTrackingLiveColor{0.50f, 1.0f, 0.72f, 0.90f};
constexpr glm::vec4 kTrackingSyntheticColor{0.55f, 0.82f, 1.0f, 0.90f};
constexpr glm::vec4 kTrackingReplayColor{0.82f, 0.66f, 1.0f, 0.90f};
constexpr float     kBottomMarginPx = 44.0f;

// "[####------]" for value01 in 0..1 over kBarSlots cells.
inline void barInto(char* out, std::size_t outSize, float value01) {
    const int filled = static_cast<int>(
        std::clamp(value01, 0.0f, 1.0f) * kBarSlots + 0.5f);
    std::size_t i = 0;
    auto put = [&](char c) { if (i + 1 < outSize) out[i++] = c; };
    put('[');
    for (int s = 0; s < kBarSlots; ++s) put(s < filled ? '#' : '-');
    put(']');
    out[i] = '\0';
}

inline float textWidthPx(const char* text, float pxSize) {
    return static_cast<float>(std::strlen(text)) * pxSize * kGlyphAspect;
}

}  // namespace hud

// Build the frame's HUD from a system-agnostic HudModel. fbWidth/fbHeight are
// the framebuffer size in pixels (anchors are top-left based). Both game
// systems populate a HudModel, so this builder never names a concrete mode.
inline HudLayout buildDojoHud(const HudModel& m,
                              float fbWidth, float fbHeight) {
    HudLayout layout;
    char bar[hud::kBarSlots + 4];

    // ── Top-left: hull integrity + saber energy ─────────────────────────
    if (HudLine* hp = layout.add()) {
        hud::barInto(bar, sizeof(bar), m.maxHealth > 0.0f ? m.health / m.maxHealth : 0.0f);
        std::snprintf(hp->text, sizeof(hp->text), "<HP> %s %3.0f", bar, m.health);
        hp->anchorPx = {hud::kMarginPx, hud::kMarginPx};
        hp->pxSize   = hud::kTextPx;
        // Pulse towards white while the player-hit flash is live.
        hp->color = glm::mix(hud::kHpColor, glm::vec4(1.0f), m.playerHitFlash01);
    }
    if (HudLine* en = layout.add()) {
        hud::barInto(bar, sizeof(bar), m.maxEnergy > 0.0f ? m.energy / m.maxEnergy : 0.0f);
        std::snprintf(en->text, sizeof(en->text), "<EN> %s %3.0f", bar, m.energy);
        en->anchorPx = {hud::kMarginPx, hud::kMarginPx + hud::kLineGapPx};
        en->pxSize   = hud::kTextPx;
        en->color = m.energy > 0.0f ? hud::kEnergyColor : hud::kEnergyEmptyColor;
    }

    // ── Top-centre: score, then the flow combo while it lives ───────────
    if (HudLine* score = layout.add()) {
        std::snprintf(score->text, sizeof(score->text), "SCORE %u", m.score);
        score->pxSize   = hud::kScorePx;
        score->anchorPx = {(fbWidth - hud::textWidthPx(score->text, score->pxSize)) * 0.5f,
                           hud::kMarginPx};
        score->color = hud::kScoreColor;
    }
    if (m.combo >= 2) {
        if (HudLine* combo = layout.add()) {
            std::snprintf(combo->text, sizeof(combo->text), "COMBO x%u", m.combo);
            combo->pxSize   = hud::kComboPx;
            combo->anchorPx = {(fbWidth - hud::textWidthPx(combo->text, combo->pxSize)) * 0.5f,
                               hud::kMarginPx + hud::kLineGapPx + 6.0f};
            combo->color = hud::kComboColor;
        }
    }

    // ── Top-centre banner: current level (MeTaImmOrTaL only) ─────────────
    if (m.levelLabel[0] != '\0') {
        if (HudLine* lvl = layout.add()) {
            std::snprintf(lvl->text, sizeof(lvl->text), "%s", m.levelLabel);
            lvl->pxSize   = hud::kTextPx;
            lvl->anchorPx = {(fbWidth - hud::textWidthPx(lvl->text, lvl->pxSize)) * 0.5f,
                             hud::kMarginPx + 2.0f * hud::kLineGapPx + 12.0f};
            lvl->color = hud::kStatsColor;
        }
    }

    // ── Top-right: session stats ─────────────────────────────────────────
    // BLOCK (off-hand guard) only earns screen space once it has ever fired
    // this session -- FlowGuideMode and a marksman-only run never touch it,
    // so a permanent "BLOCK 0" would just be noise on top of DEFLECT/HITS.
    if (HudLine* stats = layout.add()) {
        if (m.offHandBlocks > 0) {
            std::snprintf(stats->text, sizeof(stats->text), "DEFLECT %u  HITS %u  BLOCK %u",
                          m.deflections, m.hitsTaken, m.offHandBlocks);
        } else {
            std::snprintf(stats->text, sizeof(stats->text), "DEFLECT %u  HITS %u",
                          m.deflections, m.hitsTaken);
        }
        stats->pxSize   = hud::kTextPx;
        stats->anchorPx = {fbWidth - hud::textWidthPx(stats->text, stats->pxSize) -
                               hud::kMarginPx,
                           hud::kMarginPx};
        stats->color = hud::kStatsColor;
    }

    // ── Centre: integrity depleted ───────────────────────────────────────
    if (m.health <= 0.0f) {
        if (HudLine* crit = layout.add()) {
            std::snprintf(crit->text, sizeof(crit->text), "!! SYSTEMS CRITICAL !!");
            crit->pxSize   = hud::kScorePx;
            crit->anchorPx = {(fbWidth - hud::textWidthPx(crit->text, crit->pxSize)) * 0.5f,
                              hud::kMarginPx + 3.0f * hud::kLineGapPx};
            crit->color = hud::kCriticalColor;
        }
    }

    // ── Bottom-centre: live movement coaching cue (MovementCoverage) ────
    if (m.movementPrompt[0] != '\0') {
        if (HudLine* move = layout.add()) {
            std::snprintf(move->text, sizeof(move->text), "%s", m.movementPrompt);
            move->pxSize   = hud::kTextPx;
            move->anchorPx = {(fbWidth - hud::textWidthPx(move->text, move->pxSize)) * 0.5f,
                              fbHeight - hud::kBottomMarginPx};
            move->color = hud::kMovementColor;
        }
    }

    return layout;
}

// One bounded presentation primitive for app-owned overlays. GameSystem HUD
// state is built above; the composition root may append independent events
// (career context, achievement unlocks) without making either one gameplay
// truth. Returning false makes a full layout or empty text a harmless no-op.
inline bool appendCenteredHudLine(HudLayout& layout, const char* text, float fbWidth,
                                  float y, const glm::vec4& color,
                                  float pxSize = hud::kTextPx) {
    if (text == nullptr || text[0] == '\0') return false;
    HudLine* line = layout.add();
    if (line == nullptr) return false;
    std::snprintf(line->text, sizeof(line->text), "%s", text);
    line->pxSize   = pxSize;
    line->anchorPx = {(fbWidth - hud::textWidthPx(line->text, line->pxSize)) * 0.5f, y};
    line->color    = color;
    return true;
}

// Optional app-owned cue for the carried training plan. It deliberately stays
// outside HudModel: the plan is derived from career persistence in DojoApp's
// composition root, not from the per-frame GameSystem truth. `reviewOnly`
// makes a replay honest: it can show the prior career context without claiming
// the neutral replay simulation is being tuned by it.
inline void appendTrainingFocusBanner(HudLayout& layout, const char* title,
                                      bool reviewOnly, bool hasLevelBanner,
                                      float fbWidth) {
    if (title == nullptr || title[0] == '\0') return;
    char text[sizeof(HudLine::text)] = {};
    std::snprintf(text, sizeof(text), "%s%s", reviewOnly ? "REVIEW: " : "", title);
    (void)appendCenteredHudLine(
        layout, text, fbWidth,
        hud::kMarginPx + (hasLevelBanner ? 3.0f : 2.0f) * hud::kLineGapPx + 12.0f,
        hud::kFocusColor);
}

// Optional extra line the app loop appends when a fresh achievement unlock is
// on screen. Achievements and training focus are both app-owned presentation
// glue, but have independent data ownership; reserve separate lines for them.
inline void appendAchievementBanner(HudLayout& layout, const char* text, float fbWidth) {
    (void)appendCenteredHudLine(layout, text, fbWidth,
                                hud::kMarginPx + 4.0f * hud::kLineGapPx,
                                hud::kAchievementColor);
}

// Presentation-only provenance for the desktop preview. This deliberately
// reads the canonical frame but never changes it: an operator can see whether
// a session is driven by live XR, desktop input, scripted mock, or replay and
// which poses are actually valid without confusing that status with gameplay
// authority.
enum class TrackingHudSource : uint8_t {
    LiveXR,
    Desktop,
    Mock,
    Replay,
};

inline void appendTrackingStatus(HudLayout& layout, const TrackingFrame& frame,
                                 TrackingHudSource source, float fbWidth,
                                 float fbHeight) {
    const char* sourceLabel = "MOCK";
    glm::vec4 color = hud::kTrackingSyntheticColor;
    switch (source) {
        case TrackingHudSource::LiveXR:
            sourceLabel = "LIVE XR";
            color = hud::kTrackingLiveColor;
            break;
        case TrackingHudSource::Desktop:
            sourceLabel = "DESKTOP";
            break;
        case TrackingHudSource::Replay:
            sourceLabel = "REPLAY";
            color = hud::kTrackingReplayColor;
            break;
        case TrackingHudSource::Mock:
            break;
    }

    char text[sizeof(HudLine::text)] = {};
    std::snprintf(text, sizeof(text), "TRACK %s  H%c L%c R%c", sourceLabel,
                  frame.headsetTracked ? '+' : '-',
                  frame.leftControllerTracked ? '+' : '-',
                  frame.rightControllerTracked ? '+' : '-');
    (void)appendCenteredHudLine(layout, text, fbWidth,
                                fbHeight - hud::kBottomMarginPx - hud::kLineGapPx,
                                color, hud::kTextPx);
}

}  // namespace mdojo
